# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay a saved round folder again, without any agent call.

    python -m digital_twin.replay.saved runs/<run-id>/round_001 --output /tmp/check

Keep the whole round folder together so its relative asset paths resolve. The
MJCF is portable; model.mjb is tied to the MuJoCo version that wrote it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco

from ..config import Config
from ..storage import read_json
from .simulate import replay


def replay_saved(directory, output):
    """Replay `directory`'s saved model, trajectory and settings into a new `output`."""
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new output directory; saved revisions are never overwritten")
    simulation = read_json(directory / "simulation_config.json")
    recorded = read_json(directory / "replay_config.json")
    config = Config.model_validate(
        {
            "task": "Replay saved revision",
            "scene": {**simulation["scene"], "model": str(directory / "model.xml")},
            "replay": {**recorded["replay"], "path": str(directory / "trajectory.npz")},
            "render": simulation["render"],
        }
    )
    model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
    output.mkdir(parents=True)
    observations = read_json(directory / "observations.json")
    return replay(model, config, recorded["inspection"], directory, observations, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path, help="saved round folder, e.g. runs/<id>/round_001")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = replay_saved(args.round, args.output)
    print("Replay complete:", result["duration_s"], "seconds; action hash", result["action_hash"])


if __name__ == "__main__":
    main()
