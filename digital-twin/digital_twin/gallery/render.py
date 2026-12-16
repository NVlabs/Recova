# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render reusable clips from saved states, outside the MuJoCo stepping loop."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from ..autobuild import TWIN_ROOT
from ..scene.render import RENDER_LOCK, camera_for
from ..storage import read_json, sha256, write_json
from . import export, movie

PRESETS = {"draft": (640, 8, 4), "standard": (1280, 30, 24), "high": (1920, 30, 40)}
SCRIPT = Path(__file__).with_name("cycles.py")


@dataclass(frozen=True)
class Settings:
    engine: str = "cycles"
    blender: str | None = None
    device: str = "auto"
    width: int = 1280
    fps: int = 30
    samples: int = 24
    speed: int = 2

    def __post_init__(self):
        if self.engine not in ("cycles", "mujoco") or self.device not in ("auto", "cpu", "gpu"):
            raise ValueError("Select cycles or mujoco and an auto, cpu or gpu device")
        if self.width % 2 or not 160 <= self.width <= 3840:
            raise ValueError("Width must be an even number between 160 and 3840")
        if not (1 <= self.fps <= 60 and 1 <= self.speed <= 4 and 1 <= self.samples <= 4096):
            raise ValueError("Use 1–60 fps, 1–4× speed and 1–4096 samples")


def check_tools(settings):
    if not shutil.which("ffprobe"):
        raise FileNotFoundError("Install FFmpeg with ffprobe on PATH to verify the videos")
    if settings.engine == "mujoco":
        return None, mj.__version__
    override = settings.blender or os.getenv("BLENDER_BIN")
    local = TWIN_ROOT / ".tools/blender"
    requested = str(override or (local if local.is_file() else "blender"))
    binary = shutil.which(os.path.expanduser(requested))
    if not binary:
        raise FileNotFoundError(
            f"Blender not found ({requested}). Install Blender 4.4+ or set --blender /path/to/blender."
        )
    result = subprocess.run(
        [binary, "--version"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode or "Blender " not in result.stdout:
        raise RuntimeError(f"Cannot start {binary}. Check --blender or BLENDER_BIN.")
    version = next(s for s in result.stdout.splitlines() if s.startswith("Blender "))
    return os.path.abspath(binary), version


def _blender(command, log, root, count, stop=None):
    with log.open("a") as output:
        with subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT) as child:
            finished = False
            next_update = time.monotonic() + 20
            try:
                while True:
                    if stop is not None and stop.is_set():
                        raise CancelledError("Render cancelled")
                    try:
                        return child.wait(timeout=1 if stop is not None else 20)
                    except subprocess.TimeoutExpired:
                        if time.monotonic() < next_update:
                            continue
                        next_update = time.monotonic() + 20
                        # Some audio libraries can hang at shutdown in a headless container.
                        # Only accept the sentinel written *after* render() returned.
                        if (root / "device.json").is_file():
                            if finished:
                                child.terminate()
                                return 0
                            finished = True
                            continue
                        done = sum(1 for _ in root.glob("frame_*.jpg"))
                        print(f"[cycles] {done}/{count} frames", flush=True)
            except BaseException:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                raise


def _cycles(
    folder,
    blender,
    settings,
    model,
    grid,
    qpos,
    size,
    camera,
    focus,
    boundary,
    orbit=None,
    stop=None,
):
    packed = folder / "scene.npz"
    export.export(
        packed,
        model,
        grid,
        qpos,
        settings.fps,
        camera=camera,
        focus=focus,
        boundary=boundary,
        size=size,
        orbit=orbit,
    )
    log = folder / "cycles.log"
    marker = folder / "device.json"
    command = [
        blender,
        "-b",
        "--factory-startup",
        "-noaudio",
        "-t",
        str(min(os.cpu_count() or 4, 12)),
        "--python-exit-code",
        "1",
        "-P",
        str(SCRIPT),
        "--",
        str(packed),
        str(folder),
        "--width",
        str(size[0]),
        "--height",
        str(size[1]),
        "--samples",
        str(settings.samples),
    ]

    def draw(device, frames=()):
        marker.unlink(missing_ok=True)
        argv = [*command, "--device", device]
        if frames:
            argv.extend(["--frames", *map(str, frames)])
        if stop is not None and stop.is_set():
            raise CancelledError("Render cancelled")
        return _blender(argv, log, folder, len(grid), stop) == 0 and marker.is_file()

    device = settings.device
    if not draw(device):
        if device != "auto" or not draw("cpu"):
            raise RuntimeError(f"Blender Cycles failed. See {log}")
        device = "cpu"
    bad = movie.damaged(folder, len(grid), size)
    if bad:
        for offset in range(0, len(bad), 128):
            if not draw(device, bad[offset : offset + 128]):
                raise RuntimeError(f"Cycles could not replace damaged frames. See {log}")
        if movie.damaged(folder, len(grid), size):
            raise RuntimeError(f"Missing, blank or invalid Cycles frames in {folder}")
    return read_json(marker)


def replay_movie(model, render, directory, times, positions):
    """Render the exact diagnostic frames, including the endpoint, at simulation speed."""
    settings = Settings(
        blender=render.blender,
        device=render.device,
        width=render.width,
        fps=render.fps,
        samples=4,
        speed=1,
    )
    blender, _ = check_tools(settings)
    size = (render.width, render.height)
    directory = Path(directory).resolve()
    with TemporaryDirectory(prefix=".cycles-", dir=directory) as tmp:
        folder = Path(tmp)
        try:
            device = _cycles(
                folder,
                blender,
                settings,
                model,
                times,
                positions,
                size,
                render.camera,
                None,
                None,
                orbit=render,
            )
            movie.encode(folder, folder, "replay", size, times, render.fps, 1, None, None, None)
            (folder / "replay.mp4").replace(directory / "replay.mp4")
        except Exception as error:
            if (folder / "cycles.log").is_file():
                log = directory / "cycles.log"
                (folder / "cycles.log").replace(log)
                raise RuntimeError(f"Cycles replay failed. See {log}") from error
            raise
    return device


def _legacy(folder, model, render, camera, qpos, size, stop=None):
    """Explicit opt-in for the original diagnostic renderer."""
    width, height = size
    with RENDER_LOCK:
        vis = model.vis.global_
        before = vis.offwidth, vis.offheight
        vis.offwidth, vis.offheight = max(vis.offwidth, width), max(vis.offheight, height)
        data = mj.MjData(model)
        try:
            with mj.Renderer(model, height=height, width=width) as renderer:
                for i, row in enumerate(qpos):
                    if stop is not None and stop.is_set():
                        raise CancelledError("Render cancelled")
                    data.qpos[:] = row
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera or camera_for(model, render))
                    Image.fromarray(renderer.render()).save(movie.frame_path(folder, i), quality=96)
        finally:
            vis.offwidth, vis.offheight = before
    return {"engine": "MuJoCo", "version": mj.__version__}


def _cached(media, record):
    for item in record["clips"]:
        for suffix, digest in ((".mp4", "sha256"), (".jpg", "poster_sha256")):
            src = media / (item["file"] + suffix)
            if not src.is_file() or sha256(src) != item[digest]:
                return False
    return True


class Renderer:
    def __init__(self, media, cache, model, scene_id, render, settings, tools=None, *, stop=None):
        self.media = Path(media)
        self.stop = stop
        self.cache = Path(cache).resolve()
        self.model = model
        self.scene_id = scene_id
        self.render = render
        self.settings = settings
        self.blender, self.version = tools or check_tools(settings)
        self.code = [sha256(p) for p in (SCRIPT, export.__file__, movie.__file__, __file__)]

    def clips(
        self,
        label,
        times,
        qpos,
        *,
        camera=None,
        reference=None,
        action_times=None,
        focus=None,
        split=None,
    ):
        opts = self.settings
        grid, positions = export.sample(self.model, times, qpos, opts.fps)
        boundary = None
        if split is not None:
            boundary = int(np.searchsorted(grid, split - 1e-8))
            if not 0 < boundary < len(grid):
                raise ValueError(
                    f"{label} has no frames on one side of the failure at {opts.fps} fps"
                )
        width = opts.width
        aspect = 9 / 16
        if reference is not None:
            if not camera or action_times is None:
                raise ValueError("Paired comparisons need a named camera and the recorded clock")
            cam = self.model.camera(camera)
            w, h = self.model.cam_resolution[cam.id]
            aspect = h / w if min(w, h) > 1 else self.render.height / self.render.width
            width = max(160, round(width * 9 / 16 / aspect / 2) * 2)
        size = (width, round(width * aspect / 2) * 2)
        spec = dict(
            scene=self.scene_id,
            version=self.version,
            code=self.code,
            settings={k: v for k, v in asdict(opts).items() if k != "blender"},
            camera=camera,
            size=size,
            focus=focus,
            boundary=boundary,
            render=self.render.model_dump() if opts.engine == "mujoco" else None,
            reference=(
                dict(metadata=reference.model_dump(exclude={"path"}), hash=sha256(reference.path))
                if reference
                else None
            ),
        )
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
        for a in [grid, positions, *([action_times] if reference else [])]:
            digest.update(np.ascontiguousarray(a).tobytes())
        key = f"clip-{digest.hexdigest()[:24]}"
        folder = self.cache / key
        folder.mkdir(exist_ok=True, parents=True)
        save = folder / "render.json"
        if save.exists():
            record = read_json(save)
            if _cached(self.media, record):
                print(f"[gallery] verified existing {label}", flush=True)
                return record["clips"]
        print(f"[{opts.engine}] {label} · {len(grid)} frames · {size[0]}×{size[1]}", flush=True)
        if opts.engine == "cycles":
            device = _cycles(
                folder,
                self.blender,
                opts,
                self.model,
                grid,
                positions,
                size,
                camera,
                focus,
                boundary,
                stop=self.stop,
            )
        else:
            device = _legacy(folder, self.model, self.render, camera, positions, size, self.stop)
        clips = movie.encode(
            folder,
            self.media,
            key,
            size,
            grid,
            opts.fps,
            opts.speed,
            boundary,
            reference,
            action_times,
            cancelled=self.stop,
        )
        for clip in clips:
            clip["device"] = device.get("device", device["engine"])
        write_json(save, dict(spec=spec, device=device, label=label, clips=clips))
        # Incomplete renders retain their resumable frames. Verified videos need no duplicates.
        for i in range(len(grid)):
            movie.frame_path(folder, i).unlink(missing_ok=True)
        return clips
