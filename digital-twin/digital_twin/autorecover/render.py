# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render clips and still frames from the saved states of a trial.

A clip shows two views side by side: the twin's own top camera and an oblique
view of the work area, with the time and a caption burned into the frame.
Rendering only replays saved joint and object positions; no physics runs here.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ["ClipRenderer", "contact_sheet"]

WIDTH, HEIGHT = 640, 480
FPS = 20
_FONT = None


def _font():
    global _FONT
    if _FONT is None:
        try:
            _FONT = ImageFont.load_default(size=18)
        except TypeError:  # Pillow before 10.1 has only the small bitmap font
            _FONT = ImageFont.load_default()
    return _FONT


class ClipRenderer:
    """Renders saved states of one scene; create once per process and reuse."""

    def __init__(self, scene, focus=None):
        self.scene = scene
        self.model = mujoco.MjModel.from_xml_path(str(scene.model_path))
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, WIDTH)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, HEIGHT)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0
        self.top = scene.meta.get("camera") or "top_camera"
        self.side = mujoco.MjvCamera()
        self.side.type = mujoco.mjtCamera.mjCAMERA_FREE
        focus = np.asarray(focus if focus is not None else [0.40, 0.03, 0.80], dtype=float)
        self.side.lookat[:] = focus
        self.side.distance = 1.05
        self.side.azimuth = 152.0
        self.side.elevation = -32.0

    def close(self):
        self.renderer.close()

    def frame(self, qpos, caption=None, time_s=None):
        """One 1280 x 480 image: top camera on the left, oblique view on the right."""
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.top, scene_option=self.option)
        top = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera=self.side, scene_option=self.option)
        side = self.renderer.render().copy()
        image = Image.fromarray(np.hstack([top, side]))
        if caption or time_s is not None:
            draw = ImageDraw.Draw(image)
            text = "   ".join(
                part
                for part in (f"{time_s:6.1f} s" if time_s is not None else None, caption)
                if part
            )
            draw.rectangle([0, 0, 2 * WIDTH, 30], fill=(12, 17, 16))
            draw.text((10, 5), text, fill=(236, 242, 240), font=_font())
        return np.asarray(image)

    def clip(
        self, log, start_s, end_s, path, caption=None, poster=None, poster_at=None, clock="sim"
    ):
        """Write the frames with simulation time in [start_s, end_s] as an H.264 clip.

        `log` is a saved trial log (``times``, ``qpos``, ``demo_times``). The clock
        shown in the frame is the simulation time, or the recording's own time with
        ``clock="demo"``. A poster image is written from the frame nearest `poster_at`.
        """
        import imageio.v2 as imageio

        times = log["times"]
        chosen = np.flatnonzero((times >= start_s - 1e-9) & (times <= end_s + 1e-9))
        if len(chosen) == 0:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shown = log["demo_times"] if clock == "demo" else times
        writer = imageio.get_writer(
            str(path),
            fps=FPS,
            codec="libx264",
            quality=7,
            pixelformat="yuv420p",
            macro_block_size=2,
            ffmpeg_params=["-threads", "1", "-movflags", "+faststart"],
        )
        poster_index = chosen[len(chosen) // 2]
        if poster_at is not None:
            poster_index = chosen[int(np.argmin(np.abs(times[chosen] - poster_at)))]
        try:
            last = None
            for index in chosen:
                last = self.frame(log["qpos"][index], caption, float(shown[index]))
                writer.append_data(last)
                if poster and index == poster_index:
                    Image.fromarray(last).save(poster, quality=86)
            for _ in range(FPS // 2):  # hold the last frame for half a second
                writer.append_data(last)
        finally:
            writer.close()
        return {
            "frames": int(len(chosen)),
            "start_s": float(times[chosen[0]]),
            "end_s": float(times[chosen[-1]]),
        }


def contact_sheet(renderer, log, moments, path, caption=None, columns=3):
    """A grid of frames at the given simulation times (for looking at a case or an attempt)."""
    times = log["times"]
    tiles = []
    for moment in moments:
        index = int(np.argmin(np.abs(times - moment)))
        tiles.append(
            Image.fromarray(
                renderer.frame(log["qpos"][index], caption, float(times[index]))
            ).resize((960, 360))
        )
    if not tiles:
        return None
    columns = max(1, min(columns, len(tiles)))
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (960 * columns, 360 * rows), (12, 17, 16))
    for number, tile in enumerate(tiles):
        sheet.paste(tile, (960 * (number % columns), 360 * (number // columns)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path
