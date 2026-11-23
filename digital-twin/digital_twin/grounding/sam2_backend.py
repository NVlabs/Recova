# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SAM 2.1 (through Hugging Face transformers) as the segmentation backend.

Images are segmented with box-and-point prompts (`Sam2Model`); videos are tracked
with the streaming video API (`Sam2VideoModel`), one frame at a time, so a long
recording never has to be loaded onto the GPU at once. Grounding DINO can turn a
text phrase into a box when a simulated prompt is unusable.
"""

from __future__ import annotations

import sys

import numpy as np

from .masks import Segmenter

DEFAULT_MODEL = "facebook/sam2.1-hiera-large"
DEFAULT_DETECTOR = "IDEA-Research/grounding-dino-base"
EXTERNAL_MATERIALS_NOTICE = (
    "NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or "
    "interacts with external materials. Those retrieved materials are not "
    "distributed with this software and are governed solely by separate terms, "
    "conditions and licenses. You are solely responsible for finding, reviewing and "
    "complying with all applicable terms, conditions, and licenses, and for "
    "verifying the security, integrity and suitability of any retrieved materials "
    "for your specific use case. This software is provided \"AS IS\", without "
    "warranty of any kind. The author makes no representations or warranties "
    "regarding any retrieved materials, and assumes no liability for any losses, "
    "damages, liabilities or legal consequences from your use or inability to use "
    "this software or any retrieved materials. Use this software and the retrieved "
    "materials at your own risk."
)
KEEP_FRAMES = 4  # raw frames kept in the streaming session
LOST_PIXELS = 30  # a mask this small counts as lost
LOST_FRAMES = 15  # half a second at 30 fps before a re-detection is attempted
RETRY_EVERY = 15
REDETECT_SCORE = 0.45
KEEP_OUTPUTS = (
    48  # per-frame outputs kept for the memory bank (SAM 2 attends to the last 7 + 16 pointers)
)


def _point_prompts(prompts, names):
    """Per-object point lists (the centroid positive, overlapping neighbours negative), padded
    to the same length as the processor requires."""
    points, labels = [], []
    for name in names:
        prompt = prompts[name]
        own = [[float(v) for v in prompt["point"]]]
        negatives = [[float(v) for v in p] for p in prompt.get("negative_points") or []]
        points.append(own + negatives)
        labels.append([1] + [0] * len(negatives))
    longest = max(len(p) for p in points)
    for p, label_list in zip(points, labels, strict=True):
        while len(p) < longest:
            p.append([0.0, 0.0])
            label_list.append(-1)  # padding points are ignored by SAM
    return points, labels


def _prune(session, index):
    """Drop raw frames and non-conditioning outputs older than the memory window."""
    for key in [k for k in list(session.processed_frames or {}) if k < index - KEEP_FRAMES]:
        session.processed_frames.pop(key, None)
    for outputs in getattr(session, "output_dict_per_obj", {}).values():
        try:
            old = outputs.get("non_cond_frame_outputs", {})
            for key in [k for k in list(old) if k < index - KEEP_OUTPUTS]:
                old.pop(key, None)
        except (AttributeError, TypeError):
            return


class Sam2Segmenter(Segmenter):
    name = "sam2"

    def __init__(self, model_id=DEFAULT_MODEL, device=None, detector_id=DEFAULT_DETECTOR):
        import torch

        self.torch = torch
        self.model_id = model_id
        self.detector_id = detector_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.name = f"sam2:{model_id}"
        self._image = None
        self._video = None
        self._detector = None

    # ------------------------------------------------------------ models

    def _image_model(self):
        if self._image is None:
            from transformers import Sam2Model, Sam2Processor

            print(EXTERNAL_MATERIALS_NOTICE, file=sys.stderr, flush=True)
            processor = Sam2Processor.from_pretrained(self.model_id)
            model = Sam2Model.from_pretrained(self.model_id).to(self.device).eval()
            self._image = (processor, model)
        return self._image

    def _video_model(self):
        if self._video is None:
            from transformers import Sam2VideoModel, Sam2VideoProcessor

            print(EXTERNAL_MATERIALS_NOTICE, file=sys.stderr, flush=True)
            processor = Sam2VideoProcessor.from_pretrained(self.model_id)
            model = (
                Sam2VideoModel.from_pretrained(self.model_id, dtype=self.dtype)
                .to(self.device)
                .eval()
            )
            self._video = (processor, model)
        return self._video

    def _detector_model(self):
        if self._detector is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            print(EXTERNAL_MATERIALS_NOTICE, file=sys.stderr, flush=True)
            processor = AutoProcessor.from_pretrained(self.detector_id)
            model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(self.detector_id)
                .to(self.device)
                .eval()
            )
            self._detector = (processor, model)
        return self._detector

    # --------------------------------------------------------------- image

    def segment(self, image, prompts):
        """{object: mask} for one RGB frame from {object: {"box": [u0, v0, u1, v1], ...}}."""
        names = [name for name, prompt in prompts.items() if prompt and prompt.get("box")]
        if not names:
            return {}
        processor, model = self._image_model()
        boxes = [[float(v) for v in prompts[name]["box"]] for name in names]
        points, point_labels = _point_prompts(prompts, names)
        inputs = processor(
            images=np.asarray(image), input_boxes=[boxes], input_points=[points],
            input_labels=[point_labels], return_tensors="pt",
        ).to(self.device)  # fmt: skip
        with self.torch.inference_mode():
            out = model(
                pixel_values=inputs["pixel_values"],
                input_boxes=inputs["input_boxes"],
                input_points=inputs["input_points"],
                input_labels=inputs["input_labels"],
                multimask_output=False,
            )
        masks = processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[
            0
        ]
        masks = masks[:, 0].numpy().astype(bool)
        return {name: masks[index] for index, name in enumerate(names)}

    # --------------------------------------------------------------- video

    def track(self, frames, prompts, progress=None, labels=None, reprompts=None):
        """Yield (frame_index, {object: mask}) over `frames`, prompting on the first one.

        When an object's mask stays empty for LOST_FRAMES frames and `labels` gives it
        text phrases, Grounding DINO looks for it every RETRY_EVERY frames and a
        confident detection re-prompts the tracker on that frame. `reprompts`, if a
        list, receives one record per re-prompt.
        """
        names = [name for name, prompt in prompts.items() if prompt and prompt.get("box")]
        if not names:
            return
        labels = {k: v for k, v in (labels or {}).items() if k in names and v}
        lost = dict.fromkeys(names, 0)
        last_try = dict.fromkeys(names, -RETRY_EVERY)
        processor, model = self._video_model()
        session = processor.init_video_session(
            inference_device=self.device, dtype=self.dtype, video_storage_device="cpu"
        )
        ids = list(range(1, len(names) + 1))
        by_id = dict(zip(ids, names, strict=True))
        boxes = [[float(v) for v in prompts[name]["box"]] for name in names]
        with self.torch.inference_mode():
            for index, frame in enumerate(frames):
                frame = np.asarray(frame)
                height, width = frame.shape[:2]
                inputs = processor(images=frame, device=self.device, return_tensors="pt")
                if index == 0:
                    points, point_labels = _point_prompts(prompts, names)
                    processor.add_inputs_to_inference_session(
                        session, frame_idx=0, obj_ids=list(ids), input_boxes=[boxes],
                        input_points=[points], input_labels=[point_labels],
                        original_size=(height, width),
                    )  # fmt: skip
                out = model(
                    inference_session=session, frame=inputs.pixel_values[0], frame_idx=index
                )
                masks = (
                    processor.post_process_masks(
                        [out.pred_masks.float()], original_sizes=[[height, width]], binarize=True
                    )[0][:, 0]
                    .cpu()
                    .numpy()
                    .astype(bool)
                )
                object_ids = list(getattr(out, "object_ids", None) or ids)
                result = {}
                for position, object_id in enumerate(object_ids):
                    name = by_id.get(int(object_id))
                    if name is not None and position < len(masks):
                        result[name] = masks[position]
                for name in labels:
                    area = int(result[name].sum()) if result.get(name) is not None else 0
                    lost[name] = lost[name] + 1 if area < LOST_PIXELS else 0
                    if lost[name] < LOST_FRAMES or index - last_try[name] < RETRY_EVERY:
                        continue
                    last_try[name] = index
                    try:
                        found = self.text_boxes(frame, labels[name], threshold=REDETECT_SCORE)
                        if not found:
                            continue
                        phrase, score, box = max(found, key=lambda item: item[1])
                        object_id = ids[names.index(name)]
                        processor.add_inputs_to_inference_session(
                            session, frame_idx=index, obj_ids=[object_id], input_boxes=[[box]],
                            original_size=(height, width),
                        )  # fmt: skip
                        again = model(inference_session=session, frame_idx=index)
                        again_masks = (
                            processor.post_process_masks(
                                [again.pred_masks.float()],
                                original_sizes=[[height, width]],
                                binarize=True,
                            )[0][:, 0]
                            .cpu()
                            .numpy()
                            .astype(bool)
                        )
                        again_ids = list(getattr(again, "object_ids", None) or ids)
                        for position, oid in enumerate(again_ids):
                            if int(oid) == object_id and position < len(again_masks):
                                result[name] = again_masks[position]
                        lost[name] = 0
                        if reprompts is not None:
                            reprompts.append(
                                {"frame": index, "object": name, "phrase": phrase, "score": round(score, 3),
                                 "box": [round(v, 1) for v in box], "mask_px": int(result[name].sum())}
                            )  # fmt: skip
                        if progress:
                            progress(
                                f"frame {index}: re-prompted {name} from '{phrase}' ({score:.2f})"
                            )
                    except Exception as error:  # noqa: BLE001 - re-detection is a bonus
                        if progress:
                            progress(f"frame {index}: re-detection of {name} failed: {error}")
                        lost[name] = 0
                _prune(session, index)
                yield index, result
                if progress and index and index % 300 == 0:
                    progress(f"frame {index}")

    # ---------------------------------------------------------------- text

    def text_boxes(self, image, phrases, threshold=0.3, text_threshold=0.25):
        """[(phrase, score, [u0, v0, u1, v1])] detections of each phrase (one query per phrase)."""
        processor, model = self._detector_model()
        image = np.asarray(image)
        height, width = image.shape[:2]
        found = []
        for phrase in phrases:
            inputs = processor(images=image, text=[[phrase]], return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                out = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                out,
                threshold=threshold,
                text_threshold=text_threshold,
                target_sizes=[(height, width)],
            )[0]
            for box, score, label in zip(
                result["boxes"], result["scores"], result["text_labels"], strict=True
            ):
                found.append((label, float(score), [float(v) for v in box]))
        return found
