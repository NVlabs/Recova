# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render saved skill episodes to video, without simulating again.

    MUJOCO_GL=egl python -m digital_twin.skills.render runs/rings_task

For every episode of an evaluation run (see `evaluate.py`) this writes, next
to its states.npz:

    rollout.mp4               the whole episode (plus a 1 s hold on the end state)
    recovery_XX_<skill>.mp4   one clip per recovery, from 4 s before it starts
                              to 1 s after it ends
    first.png, last.png       first and last frames
    videos.json               timing, camera and clip metadata

and an `index.html` gallery in the run directory. Frames are native 1280x720
renders: a full-frame inspection view with the twin's top camera as a
384x216 inset in the top-left corner, no captions. The top camera keeps its
calibrated extrinsics and vertical field of view; only its horizontal field
is widened to 16:9. Each frame restores a saved state and runs mj_forward;
no physics step is taken.
"""

from __future__ import annotations

import argparse
import html
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 1280, 720
INSET_WIDTH, INSET_HEIGHT = 384, 216
INSET_X, INSET_Y = 16, 16
FPS = 20
END_HOLD_S = 1.0  # extra time showing the final state
CLIP_LEAD_S = 4.0  # clip starts this long before a recovery begins
CLIP_TAIL_S = 1.0  # and ends this long after it finishes

# Free inspection cameras (lookat m, distance m, azimuth/elevation degrees).
PENCIL_TASK_VIEW = {
    "lookat": [0.32, 0.075, 0.76],
    "distance": 0.52,
    "azimuth": 45,
    "elevation": -35,
}
PENCIL_SCENARIO_VIEW = {
    "lookat": [0.33, 0.03, 0.76],
    "distance": 0.64,
    "azimuth": 45,
    "elevation": -55,
}
PENCIL_JAM_VIEW = {"lookat": [0.31, -0.01, 0.76], "distance": 0.70, "azimuth": 0, "elevation": -55}
RING_VIEW = {"lookat": [0.33, -0.08, 0.89], "distance": 0.65, "azimuth": 135, "elevation": -25}
RING_RELAY_VIEW = {"lookat": [0.29, 0.02, 0.85], "distance": 0.88, "azimuth": 135, "elevation": -36}
MAHJONG_VIEW = {"lookat": [0.55, 0.0, 0.77], "distance": 0.90, "azimuth": 15, "elevation": -48}


def inspection_view(suite, mode):
    if suite == "pencil_box_task":
        return PENCIL_TASK_VIEW
    if suite == "pencil_box_recoveries":
        return PENCIL_SCENARIO_VIEW
    if suite == "pencil_box_more_recoveries":
        return PENCIL_JAM_VIEW
    if suite.startswith("rings"):
        return RING_RELAY_VIEW if mode == "relay_unreachable_ring" else RING_VIEW
    return MAHJONG_VIEW


# ----- recovery segments ------------------------------------------------------------

# Recovery start events whose end events do not follow "<skill>_succeeded/_failed".
SPECIAL_ENDINGS = {
    "recovery_reacquire_pickup": ("reacquire_pickup", {"grasp_verified"}, {"empty_grasp"}),
    "recovery_funnel_rim": ("funnel_rim", {"funnel_succeeded"}, {"funnel_failed"}),
}


def recovery_segments(result):
    """Every recovery attempt in an episode: skill, success, start_s, end_s, aborted.

    Recognises the three event conventions used by the skills: mahjong's
    recovery_start/recovery_end pairs, the pencil task's reacquire/funnel
    events, and `recovery_<skill>` ... `<skill>_succeeded|_failed`. A recovery
    without an end event (e.g. stopped by an execution error) ends at the
    error, or at the end of the episode, and counts as aborted.
    """
    events, duration = result["events"], result["duration_s"]
    segments = []
    for i, event in enumerate(events):
        name = event["event"]
        later = events[i + 1 :]
        if name == "recovery_start":
            skill = event["skill"]
            end = next(
                (
                    e
                    for e in later
                    if (e["event"] == "recovery_end" and e.get("skill") == skill)
                    or e["event"] == "execution_error"
                ),
                None,
            )
            success = bool(end and end["event"] == "recovery_end" and end.get("success"))
        elif name in SPECIAL_ENDINGS:
            skill, good, bad = SPECIAL_ENDINGS[name]
            end = next((e for e in later if e["event"] in good | bad | {"execution_error"}), None)
            success = bool(end and end["event"] in good)
        elif name.startswith("recovery_") and name != "recovery_end":
            skill = name.removeprefix("recovery_")
            endings = {skill + "_succeeded", skill + "_failed", "execution_error"}
            end = next((e for e in later if e["event"] in endings), None)
            success = bool(end and end["event"] == skill + "_succeeded")
        else:
            continue
        aborted = end is None or end["event"] == "execution_error"
        segments.append(
            {
                "skill": skill,
                "success": success,
                "aborted": aborted,
                "start_s": event["time_s"],
                "end_s": end["time_s"] if end else duration,
            }
        )
    return segments


def clip_window(segment, first_time, duration):
    """Time window shown by a recovery clip."""
    start = max(first_time, segment["start_s"] - CLIP_LEAD_S)
    end = min(duration, segment["end_s"] + CLIP_TAIL_S)
    return start, end


# ----- rendering ------------------------------------------------------------------


def _top_camera(model):
    for name in ("top_camera", "top_camera_d405"):
        try:
            return model.camera(name).id
        except KeyError:
            continue
    raise KeyError("Scene has no top camera")


def _widen_to_16x9(model, cam_id):
    """Keep the camera's extrinsics and vertical field of view; widen a 4:3 image to 16:9.

    Applies to calibrated cameras whose sensor size and intrinsics are given in
    pixels (sensor size == resolution), like the pencil-box and ring top cameras.
    """
    width, height = model.cam_resolution[cam_id]
    if width * 9 == height * 16 or not np.array_equal(
        model.cam_sensorsize[cam_id], [width, height]
    ):
        return
    model.cam_resolution[cam_id] = [WIDTH, HEIGHT]
    model.cam_sensorsize[cam_id] = [WIDTH, HEIGHT]
    model.cam_intrinsic[cam_id] *= HEIGHT / height


def _match_gripper_to_arm(model):
    """Mahjong twins: give the grippers the arm's dark finish, as in the published videos."""
    try:
        arm = model.material("black").id
        gripper = model.material("recorded_gripper_finish").id
    except KeyError:
        return
    for name in ("mat_rgba", "mat_specular", "mat_shininess", "mat_reflectance", "mat_emission"):
        values = getattr(model, name)
        values[gripper] = values[arm]
    model.geom_rgba[model.geom_matid == gripper] = model.mat_rgba[arm]


def _writer(path):
    import imageio.v2 as imageio

    return imageio.get_writer(
        str(path),
        fps=FPS,
        codec="libx264",
        quality=7,
        pixelformat="yuv420p",
        macro_block_size=2,
        ffmpeg_params=["-threads", "1", "-movflags", "+faststart"],
    )


def render_episode(run, episode, all_views=False):
    """Render one saved episode directory; returns its videos.json content."""
    import imageio.v2 as imageio
    import mujoco

    run, episode = Path(run), Path(episode)
    result = json.loads((episode / "result.json").read_text())
    protocol_file = run / "protocol.json"
    suite = json.loads(protocol_file.read_text())["suite"] if protocol_file.is_file() else ""
    mode = result.get("mode", result.get("case", ""))
    with np.load(episode / "states.npz") as states:
        qpos, qvel, times = states["qpos"], states["qvel"], states["times"]

    model = mujoco.MjModel.from_xml_path(str(run / "scene/model.xml"))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    top = _top_camera(model)
    _widen_to_16x9(model, top)
    if suite.startswith("mahjong"):
        _match_gripper_to_arm(model)
    data = mujoco.MjData(model)
    view = inspection_view(suite, mode)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = view["lookat"]
    camera.distance, camera.azimuth, camera.elevation = (
        view["distance"],
        view["azimuth"],
        view["elevation"],
    )
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0

    # Uniform 20 Hz sampling of the saved states, then a hold on the last one.
    first_time, duration = float(times[0]), float(result["duration_s"])
    sample = np.arange(first_time, float(times[-1]) + 1e-8, 1 / FPS)
    indices = np.minimum(np.searchsorted(times, sample), len(times) - 1)
    hold = int(round(END_HOLD_S * FPS))
    sample = np.r_[sample, np.full(hold, sample[-1])]
    indices = np.r_[indices, np.full(hold, indices[-1])]

    segments = recovery_segments(result)
    clips = []
    for number, segment in enumerate(segments):
        start, end = clip_window(segment, first_time, duration)
        clips.append(
            {
                **segment,
                "video": f"recovery_{number:02d}_{segment['skill']}.mp4",
                "clip_start_s": start,
                "clip_end_s": end,
            }
        )
    last_sample_time = sample[-1]

    with ExitStack() as stack:
        rollout = stack.enter_context(_writer(episode / "rollout.mp4"))
        clip_writers = [stack.enter_context(_writer(episode / c["video"])) for c in clips]
        extra = {}
        if all_views:
            extra = {
                name: stack.enter_context(_writer(episode / f"{name}.mp4"))
                for name in ("inspection", "top_camera")
            }
        renderer = stack.enter_context(mujoco.Renderer(model, height=HEIGHT, width=WIDTH))
        inset_renderer = stack.enter_context(
            mujoco.Renderer(model, height=INSET_HEIGHT, width=INSET_WIDTH)
        )
        for frame_number, (time, index) in enumerate(zip(sample, indices, strict=True)):
            data.qpos[:] = qpos[index]
            data.qvel[:] = qvel[index]
            data.time = times[index]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=option)
            inspection = renderer.render().copy()
            inset_renderer.update_scene(data, camera=top, scene_option=option)
            frame = inspection.copy()
            frame[INSET_Y : INSET_Y + INSET_HEIGHT, INSET_X : INSET_X + INSET_WIDTH] = (
                inset_renderer.render()
            )
            rollout.append_data(frame)
            in_hold = frame_number >= len(sample) - hold
            for clip, writer in zip(clips, clip_writers, strict=True):
                ends_episode = clip["clip_end_s"] >= duration
                if clip["clip_start_s"] <= time <= clip["clip_end_s"] and (
                    ends_episode or not in_hold
                ):
                    writer.append_data(frame)
            if all_views:
                extra["inspection"].append_data(inspection)
                renderer.update_scene(data, camera=top, scene_option=option)
                extra["top_camera"].append_data(renderer.render())
            if frame_number == 0:
                imageio.imwrite(episode / "first.png", frame)
        imageio.imwrite(episode / "last.png", frame)

    info = {
        "fps": FPS,
        "size": [WIDTH, HEIGHT],
        "frames": len(sample),
        "first_state_time_s": first_time,
        "last_state_time_s": float(last_sample_time),
        "end_hold_s": END_HOLD_S,
        "layout": "inspection view with the top camera as a 384x216 inset at (16, 16)",
        "inspection_camera": view,
        "videos": ["rollout.mp4"]
        + [c["video"] for c in clips]
        + ([f"{n}.mp4" for n in ("inspection", "top_camera")] if all_views else []),
        "clips": clips,
    }
    (episode / "videos.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


# ----- gallery ---------------------------------------------------------------------


def write_gallery(run):
    """Write <run>/index.html listing every episode with its videos."""
    run = Path(run)
    summary_file = run / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.is_file() else {}
    title = summary.get("suite", run.name)
    cards = []
    for episode in sorted(p.parent for p in run.glob("episodes/*/result.json")):
        result = json.loads((episode / "result.json").read_text())
        videos_file = episode / "videos.json"
        clips = json.loads(videos_file.read_text())["clips"] if videos_file.is_file() else []
        failures = [
            e["failure"] for e in result.get("events", []) if e["event"] == "failure_checkpoint"
        ]
        outcome = "success" if result.get("success") else "failure"
        rel = episode.relative_to(run).as_posix()
        clip_html = "".join(
            f'<figure><video src="{rel}/{html.escape(c["video"])}" controls preload="none" muted>'
            f"</video><figcaption>{html.escape(c['skill'])}: "
            f"{'recovered' if c['success'] else 'not recovered'}</figcaption></figure>"
            for c in clips
        )
        rollout = (
            f'<video src="{rel}/rollout.mp4" controls preload="none" muted></video>'
            if (episode / "rollout.mp4").is_file()
            else "<p>(not rendered)</p>"
        )
        cards.append(
            f'<section class="{outcome}"><h2>{html.escape(episode.name)} — {outcome}</h2>'
            f"<p>Failures: {html.escape(', '.join(failures) or 'none')}</p>"
            f"{rollout}<div class=clips>{clip_html}</div></section>"
        )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body {{ font: 15px/1.4 system-ui, sans-serif; margin: 16px; background: #f6f7f9; color: #1d2329; }}
section {{ background: #fff; border-left: 4px solid #2f855a; margin: 0 0 16px; padding: 12px; }}
section.failure {{ border-left-color: #c53030; }}
video {{ width: 100%; max-width: 960px; display: block; }}
.clips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.clips figure {{ margin: 8px 0 0; width: min(100%, 470px); }}
h2 {{ font-size: 16px; margin: 0 0 4px; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>{len(cards)} episodes. Videos are rendered from saved simulator states.</p>
{"".join(cards)}
</body></html>
"""
    (run / "index.html").write_text(page)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, help="evaluation output directory")
    parser.add_argument("--episodes", nargs="+", help="render only these episode ids")
    parser.add_argument(
        "--all-views", action="store_true", help="also write separate camera videos"
    )
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true", help="re-render episodes that have videos")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    episodes = sorted(p.parent for p in args.run.glob("episodes/*/states.npz"))
    if args.episodes:
        episodes = [e for e in episodes if e.name in set(args.episodes)]
    if not args.force:
        episodes = [e for e in episodes if not (e / "videos.json").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(render_episode, args.run, e, args.all_views): e for e in episodes}
        for future in as_completed(futures):
            future.result()
            print("rendered", futures[future].name, flush=True)
    write_gallery(args.run)
    print("gallery:", args.run / "index.html")


if __name__ == "__main__":
    main()
