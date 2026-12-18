# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize GPU work and catalog updates while the CPU tests recovery controllers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from ..autobuild.preview import _cameras
from ..gallery.cases import render_cases
from ..gallery.render import Renderer

TITLES = {
    "top": "Overhead comparison",
    "left": "Left wrist",
    "right": "Right wrist",
    "bottom": "Table edge",
}


def _discard_finished_exports(cache):
    """Retain resumable renders and failure logs until their clips are verified."""
    for record in cache.glob("clip-*/render.json"):
        if record.parent.is_symlink() or record.is_symlink() or not record.is_file():
            continue
        # Renderer writes render.json only after verifying every encoded clip.
        files = [record.with_name(name) for name in ("scene.npz", "cycles.log")]
        scratch = [path for path in files if path.is_file() and not path.is_symlink()]
        # A retry may have started after a previous successful export.
        finished = record.stat().st_mtime_ns
        if any(path.stat().st_mtime_ns > finished for path in scratch):
            continue
        for path in scratch:
            path.unlink(missing_ok=True)


def views(cfg, requested):
    choices = {}
    for name, camera, video in _cameras(cfg):
        if not camera or not Path(video.path).is_file():
            continue
        key = camera.removesuffix("_camera") if name == "main" else name
        choices[key] = (camera, video)
    if requested.strip() == "all":
        keys = [k for k in TITLES if k in choices] + [k for k in choices if k not in TITLES]
    else:
        keys = list(dict.fromkeys(k.strip() for k in requested.split(",") if k.strip() != "film"))
    for key in keys:
        if key not in choices:
            raise ValueError(
                f"Unavailable comparison {key!r}. Choose film or {', '.join(choices)}."
            )
        yield key, TITLES.get(key, key.replace("_", " ").capitalize()), *choices[key]


class Publisher:
    def __init__(self, gallery, opts, cfg, trace, work, recovery, tools):
        self.gallery = gallery
        self.opts = opts
        self.trace = trace
        self.recovery = recovery
        self.angles = list(views(cfg, opts.views))
        self.stop = Event()
        self.futures = []
        self.published = set()
        self.renders = []
        final = opts.settings(cfg.render)
        first = opts.settings(cfg.render, draft=opts.previews)
        for settings in dict.fromkeys((first, final)):
            self.renders.append(
                Renderer(
                    gallery.media,
                    work / "renders",
                    trace.model,
                    trace.scene_id,
                    cfg.render,
                    settings,
                    tools,
                    stop=self.stop,
                )
            )
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gallery")

    def _submit(self, job, *args):
        # Surface an earlier failed render before scheduling more work or starting another agent.
        for pending in self.futures:
            if pending.done():
                pending.result()
        self.futures.append(self.pool.submit(job, *args))

    def _view(self, renderer, key="film", title="Film", camera=None, reference=None):
        self.gallery.publish(
            "Rendering " + ("the digital twin" if key == "film" else title.lower())
        )
        (clip,) = renderer.clips(
            title,
            self.trace.times,
            self.trace.qpos,
            camera=camera,
            reference=reference,
            action_times=self.trace.clock,
        )
        self.gallery.view(key, title, clip, comparison=reference is not None)

    def start(self):
        self._submit(self._view, self.renders[0])

    def status(self, message):
        self._submit(self.gallery.publish, message)

    def _cases(self, renderer, seen):
        render_cases(
            self.gallery, renderer, self.recovery, self.opts.examples_per_mode, already=seen
        )

    def cases(self):
        self._submit(self._cases, self.renders[0], self.published)

    def finish(self, recoveries):
        if recoveries:
            self.cases()
        for i, renderer in enumerate(self.renders):
            if i:
                self._submit(self._view, renderer)
                if recoveries:
                    self._submit(self._cases, renderer, set())
            for view in self.angles:
                self._submit(self._view, renderer, *view)
        for pending in self.futures:
            pending.result()
        _discard_finished_exports(self.renders[0].cache)

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
