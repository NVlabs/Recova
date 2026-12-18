# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One atomic catalog for the live page and its offline twin."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..storage import safe_file, write_json

TEMPLATE = Path(__file__).with_name("template.html")
STEM = re.compile(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*")


def render_html(catalog, *, live=True):
    """Fill the same template for a running server, a local file or a portable archive."""
    html = TEMPLATE.read_text(encoding="utf-8")
    if not live:
        html = re.sub(r"// RECOVA_LIVE_BEGIN.*?// RECOVA_LIVE_END\n", "", html, flags=re.S)
    data = json.dumps(catalog, allow_nan=False, ensure_ascii=False).replace("<", "\\u003c")
    return html.replace("__RECOVA_CATALOG__", data)


def write_gallery(directory, catalog):
    """Render the packaged template. All user and agent text stays in a JSON data block."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    videos = list(catalog["twin"])
    cases = set()
    for item in catalog["recovery"]:
        if not item["instruction"].strip() or item["case"] in cases:
            raise ValueError("A recovery needs a unique case and a text instruction")
        cases.add(item["case"])
        videos.extend([item["failure"], item["repair"]])
    grouped = [c["case"] for group in catalog["skills"] for c in group["cases"]]
    if len(grouped) != len(cases) or set(grouped) != cases:
        raise ValueError("Every published recovery must appear in one skill")
    for video in videos:
        stem = video["file"]
        if not STEM.fullmatch(stem) or not 0 < video["duration"] < float("inf"):
            raise ValueError(f"Invalid media entry {stem!r}")
        for ext in (".mp4", ".jpg"):
            path = safe_file(directory / "media", stem + ext)
            if not path.stat().st_size:
                raise ValueError(f"Empty video or poster {path}")
    html = render_html(catalog)
    index = directory / "index.html"
    tmp = directory / "index.html.tmp"
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(index)
    write_json(directory / "gallery.json", catalog)
    return index


class Gallery:
    """Publish complete pairs only. The order of completed skills stays stable across updates."""

    def __init__(self, directory, title, instruction, *, speed=2):
        self.directory = Path(directory)
        self.media = self.directory / "media"
        self.media.mkdir(parents=True, exist_ok=True)
        self.data = dict(
            title=title,
            instruction=instruction,
            speed=speed,
            renderer="Blender Cycles",
            physics="MuJoCo",
            state="running",
            message="",
            twin=[],
            skills=[],
            recovery=[],
        )

    @property
    def index(self):
        return self.directory / "index.html"

    def publish(self, message=None, state="running"):
        if message is not None:
            self.data.update(message=message, state=state)
        return write_gallery(self.directory, self.data)

    def view(self, key, label, video, *, comparison=False):
        views = self.data["twin"]
        item = dict(video, camera=key, name=label, comparison=comparison)
        for i, old in enumerate(views):
            if old["camera"] == key:
                views[i] = item
                break
        else:
            views.append(item)
        self.publish()

    def pair(self, *, skill, title, case, name, instruction, failure, repair):
        groups = self.data["skills"]
        group = next((g for g in groups if g["id"] == skill), None)
        if group is None:
            group = dict(id=skill, title=title, cases=[])
            groups.append(group)
        pairs = self.data["recovery"]
        item = dict(case=case, name=name, instruction=instruction, failure=failure, repair=repair)
        for i, old in enumerate(pairs):
            if old["case"] == case:
                if {"case": case} not in group["cases"]:
                    raise ValueError(f"Case {case} belongs to another skill")
                pairs[i] = item
                break
        else:
            pairs.append(item)
            group["cases"].append({"case": case})
        self.publish()
