# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encode all frames at the requested playback rate, then verify and publish H.264."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import CancelledError
from contextlib import contextmanager
from fractions import Fraction

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageStat

from ..analysis.views import reference_frame_index
from ..storage import sha256


def frame_path(directory, i):
    """Zero-based frame index outside Blender."""
    return directory / f"frame_{i + 1:05d}.jpg"


def damaged(directory, count, size):
    """Validate saved frames including those left by an interrupted render."""
    bad = []
    for i in range(count):
        try:
            with Image.open(frame_path(directory, i)) as im:
                if im.size != size or max(ImageStat.Stat(im.resize((24, 14))).stddev) < 0.65:
                    raise ValueError("Blank or mis-sized output")
        except (OSError, ValueError):
            bad.append(i + 1)
    return bad


@contextmanager
def _frames(folder, size, reference, times, action_times):
    reader = None
    try:
        if reference is not None:
            reader = imageio.get_reader(str(reference.path))
            count = reader.count_frames()
            fps = reader.get_meta_data()["fps"]
            if reference.timing == "action_samples" and count != len(action_times):
                raise ValueError(f"Reference has {count} frames for {len(action_times)} commands")
            if not count:
                raise ValueError("Empty reference video")

        def frame(i):
            with Image.open(frame_path(folder, i)) as im:
                sim = im.convert("RGB")
            if reader is None:
                return np.asarray(sim)
            # Map to recorded samples, including irregular timestamps or an affine video clock.
            t = times[i]
            index = reference_frame_index(
                reference, t / action_times[-1], t, action_times, count, fps
            )
            index = int(np.clip(index, 0, count - 1))
            actual = Image.fromarray(reader.get_data(index)).resize(size, Image.Resampling.LANCZOS)
            return np.hstack([np.asarray(actual), np.asarray(sim)])

        yield frame
    finally:
        if reader is not None:
            reader.close()


def inspect(movie, count, size, fps):
    check = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,nb_frames,pix_fmt,r_frame_rate,duration",
            "-of",
            "json",
            movie,
        ],
        capture_output=True,
        check=True,
    )
    stream = json.loads(check.stdout)["streams"][0]
    if not (
        stream["codec_name"] == "h264"
        and stream["pix_fmt"] == "yuv420p"
        and (stream["width"], stream["height"]) == size
        and int(stream["nb_frames"]) == count
        and Fraction(stream["r_frame_rate"]) == fps
        and abs(float(stream["duration"]) - count / fps) < 0.001
    ):
        raise ValueError(f"Unexpected stream for {movie.name} {stream}")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "3",
            "-i",
            movie,
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )


def encode(
    folder, media, key, size, grid, fps, speed, boundary, reference, action_times, *, cancelled=None
):
    """A pair partitions a single render at the first frame controlled by the recovery."""
    cuts = (
        [("", 0, len(grid), 0.45)]
        if boundary is None
        else [
            ("-failure", 0, boundary, 0.84),
            ("-repair", boundary, len(grid), 0.72),
        ]
    )
    width, height = size
    output_size = width * (2 if reference is not None else 1), height
    rate = fps * speed
    output = []
    with _frames(folder, size, reference, grid, action_times) as frame:
        for suffix, start, stop, where in cuts:
            name = key + suffix
            count = stop - start
            dest = media / f".{name}.part.mp4"
            poster = media / f".{name}.part.jpg"
            writer = imageio_ffmpeg.write_frames(
                str(dest),
                output_size,
                fps=rate,
                codec="libx264",
                quality=None,
                macro_block_size=1,
                ffmpeg_log_level="error",
                output_params=[
                    "-an",
                    "-crf",
                    "15",
                    "-threads",
                    "4",
                    "-preset",
                    "medium",
                    "-g",
                    str(rate),
                    "-movflags",
                    "+faststart",
                ],
            )
            try:
                writer.send(None)
                for i in range(start, stop):
                    if cancelled is not None and cancelled.is_set():
                        raise CancelledError("Encode cancelled")
                    writer.send(np.ascontiguousarray(frame(i)))
            finally:
                writer.close()
            inspect(dest, count, output_size, rate)
            index = round(where * (count - 1))
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-y",
                    "-ss",
                    str(index / rate),
                    "-i",
                    dest,
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    poster,
                ],
                check=True,
            )
            with Image.open(poster) as image:
                image.verify()
            info = dict(
                file=name,
                speed=speed,
                duration=count / rate,
                fps=rate,
                frames=count,
                start_frame=start,
                width=output_size[0],
                height=output_size[1],
                sha256=sha256(dest),
                poster_sha256=sha256(poster),
                poster_frame=index,
            )
            poster.replace(media / f"{name}.jpg")
            dest.replace(media / f"{name}.mp4")
            output.append(info)
    return output
