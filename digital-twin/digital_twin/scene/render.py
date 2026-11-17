# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offscreen MuJoCo rendering for keyframes and the monitor's orbit view."""

from __future__ import annotations

import io
import threading

import mujoco
from PIL import Image

# One offscreen GL context at a time; the monitor renders from worker threads.
RENDER_LOCK = threading.Lock()


def camera_for(model, render, orbit=None):
    """The configured named camera, or a free camera from `render` / an orbit override."""
    if not orbit and render.camera:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, render.camera) < 0:
            raise ValueError("Configured camera is absent")
        return render.camera
    orbit = orbit or {}
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = orbit.get("azimuth", render.azimuth)
    camera.elevation = orbit.get("elevation", render.elevation)
    camera.distance = orbit.get("distance", render.distance)
    camera.lookat[:] = orbit.get("lookat", render.lookat)
    return camera


def render_image(model, data, render, orbit=None, width=None, height=None):
    """Render one RGB frame of `data`."""
    with RENDER_LOCK:
        with mujoco.Renderer(
            model, height=height or render.height, width=width or render.width
        ) as renderer:
            renderer.update_scene(data, camera=camera_for(model, render, orbit))
            return renderer.render().copy()


def png_bytes(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()
