# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Text phrases that describe the tracked objects, for re-detecting a lost track.

A twin may ship `grounding_labels.json` ({object: [phrase, ...]}) next to its
config; otherwise phrases are guessed from the object names of the known
families. Grounding DINO is sensitive to wording ("pencil" fails on the Apple
Pencil, "white stylus" works), so the phrases are concrete descriptions.
"""

from __future__ import annotations

from pathlib import Path

from ..storage import read_json

DEFAULT_PHRASES = (
    (("pencil_sleeve", "sleeve"), ["white box"]),
    (("pencil_tray", "tray"), ["white tray", "white box"]),
    (("apple_pencil", "pencil", "stylus", "pen"), ["white stylus", "white pen"]),
    (("ring",), ["ring"]),
    (("peg_stand", "peg"), ["peg stand"]),
    (("tile", "mahjong"), ["mahjong tile"]),
)


def labels_for(twin_folder, objects):
    """{object: [phrases]} for every object that has a description."""
    overrides = {}
    path = Path(twin_folder) / "grounding_labels.json"
    if path.is_file():
        try:
            overrides = {k: list(v) for k, v in read_json(path).items()}
        except (OSError, ValueError, AttributeError, TypeError):
            overrides = {}
    result = {}
    for name in objects:
        if name in overrides:
            result[name] = overrides[name]
            continue
        lowered = name.lower()
        for keys, phrases in DEFAULT_PHRASES:
            if any(key in lowered for key in keys):
                result[name] = list(phrases)
                break
    return result
