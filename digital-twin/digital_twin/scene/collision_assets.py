# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the convex decomposition of the Linear 4310 finger tips.

Ordinary use never needs this: the decomposition is vendored in
scene/assets/linear4310_collision with its settings and hashes. Regeneration
needs the optional dependencies (`pip install -e ".[collision-assets]"`):

    python -m digital_twin.scene.collision_assets
"""

from __future__ import annotations

import importlib.metadata
import shutil

from ..storage import sha256, write_json
from .hardware import ASSET_ROOT, COLLISION_ROOT

UPSTREAM_COMMIT = "5b72c47239bd056d0fa6c1a39edeb0537c89443c"
COACD_SETTINGS = dict(
    threshold=0.0005,
    real_metric=True,
    max_convex_hull=32,
    preprocess_mode="auto",
    preprocess_resolution=100,
    resolution=4000,
    mcts_nodes=20,
    mcts_iterations=60,
    mcts_max_depth=3,
    seed=20260917,
)


def main():
    import coacd
    import trimesh

    destination = COLLISION_ROOT
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {
        "basis": "Convex decomposition of official finger CAD; no enlarged contact pads or task-outcome fitting.",
        "source_commit": UPSTREAM_COMMIT,
        "units": "m",
        "settings": COACD_SETTINGS,
        "limitations": [
            "Requested concavity threshold is not a certified surface error; the hull-count cap may force merges. Validate the distal contact surfaces against the source CAD."
        ],
        "generator": {
            "coacd": importlib.metadata.version("coacd"),
            "trimesh": importlib.metadata.version("trimesh"),
        },
        "parts": {},
        "source_hashes": {},
        "files_sha256": {},
    }
    coacd.set_log_level("warn")
    for name in ("tip_left", "tip_right"):
        source = ASSET_ROOT / "assets" / (name + ".stl")
        mesh = trimesh.load(source, force="mesh")
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **COACD_SETTINGS)
        manifest["source_hashes"][name] = sha256(source)
        manifest["parts"][name] = []
        for index, (vertices, faces) in enumerate(parts):
            filename = f"{name}_{index:03d}.obj"
            trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(
                destination / filename
            )
            manifest["parts"][name].append(filename)
            manifest["files_sha256"][filename] = sha256(destination / filename)
        print(name, len(parts), "convex components", flush=True)
    shutil.copy2(ASSET_ROOT / "LICENSE", destination / "LICENSE")
    write_json(destination / "manifest.json", manifest)


if __name__ == "__main__":
    main()
