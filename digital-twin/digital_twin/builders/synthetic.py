# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the self-contained synthetic task used by the tests and the quick start.

    python -m digital_twin.builders.synthetic --output tasks/synthetic

A one-axis Cartesian pusher moves a block across a table. The configuration
starts from deliberately wrong block dimensions and lateral position; the
"measured" reference poses and the reference video come from a replay of the
true values, so the refinement agent can recover them. Everything is labeled
synthetic and never counts as real-world validation.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import tempfile
from pathlib import Path

from ..config import load_config
from ..replay.inputs import inspect_actions
from ..replay.simulate import replay
from ..scene.model import build_scene, bundle_model
from ..storage import relative_path, write_json
from .common import RUNS_DIR, astra_agent, parameter

STATION = """<mujoco model="synthetic_cartesian_pusher">
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="0 -0.4 1.5"/>
    <geom name="table" type="box" size="0.45 0.3 0.025" pos="0 0 -0.025" rgba="0.12 0.27 0.3 1" friction="0.4 0.005 0.0001"/>
    <body name="pusher" pos="-0.15 0 0.028">
      <joint name="slide_x" type="slide" axis="1 0 0" range="0 0.4" damping="3"/>
      <geom name="pusher_pad" type="box" size="0.01 0.045 0.027" mass="0.4" rgba="0.3 0.55 0.85 1"/>
    </body>
    <geom name="rail" type="box" size="0.22 0.01 0.01" pos="0 -0.1 0.02" rgba="0.5 0.6 0.7 1"/>
  </worldbody>
  <actuator><position name="pusher_x" joint="slide_x" kp="800" kv="45" ctrlrange="0 0.4" forcerange="-30 30"/></actuator>
</mujoco>
"""
TIMESTAMPS = [0, 0.6, 1.8, 2.3, 2.8, 3.2]
PUSHER_TARGETS = [[0], [0.1], [0.3], [0.3], [0.02], [0.02]]
TRUE_BLOCK_SIZE = [0.018, 0.022, 0.022]
TRUE_BLOCK_POSITION = [0, 0, 0.022]
POSITION_TOLERANCE_M = 0.003
ANGLE_TOLERANCE_RAD = 0.1


def _config(output, runs_dir):
    objects = [
        {
            "name": "block",
            "size": [0.023, 0.022, 0.022],
            "position": [0, 0.012, 0.022],
            "mass": 0.06,
            "friction": [0.4, 0.005, 0.0001],
            "evidence": "Synthetic test object. Baseline intentionally has wrong width and lateral position.",
        }
    ]
    params = [
        parameter(
            "block_size",
            "geom",
            "block_collision",
            "size",
            [0.023, 0.022, 0.022],
            [0.015, 0.018, 0.018],
            [0.028, 0.028, 0.028],
            "half-extents m",
            "Synthetic fixture caliper dimensions are 0.036 x 0.044 x 0.044 m; adjust half-extents accordingly.",
        ),  # fmt: skip
        parameter(
            "block_initial_position",
            "body",
            "block",
            "pos",
            [0, 0.012, 0.022],
            [-0.01, -0.02, 0.022],
            [0.01, 0.02, 0.028],
            "m",
            "Synthetic initial reference centre is [0,0,0.022] m; reference poses are simulated, not real.",
        ),  # fmt: skip
    ]
    return {
        "task": "Synthetic fixture: replay the recorded Cartesian pusher moving a block across the table.",
        "scene": {
            "model": "station.xml",
            "objects": objects,
            "parameters": params,
            "tracked_bodies": ["block"],
        },
        "replay": {
            "format": "json",
            "path": "actions.json",
            "timing": "timestamps",
            "last_hold_s": 0,
            "interpolation": "linear",
            "initial_state": "provided",
            "initial_qpos": {"slide_x": [0]},
            "channels": [
                {
                    "actuator": "pusher_x",
                    "column": 0,
                    "semantics": "position",
                    "unit": "m",
                    "mapping_evidence": "Recorded absolute translation target for the synthetic prismatic axis.",
                }
            ],
        },
        "agent": astra_agent(),
        "render": {
            "width": 480,
            "height": 360,
            "fps": 15,
            "lookat": [0.04, 0, 0.025],
            "distance": 0.65,
        },
        "output_dir": relative_path(runs_dir, output),
        "assumptions": [
            "This entire example is synthetic and cannot establish real-world agreement."
        ],
    }


def synthetic(output, runs_dir=RUNS_DIR):
    """Write station.xml, actions.json, observations.json, reference.mp4 and config.json."""
    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=True)
    (output / "station.xml").write_text(STATION)
    write_json(output / "actions.json", {"timestamps": TIMESTAMPS, "actions": PUSHER_TARGETS})
    config = _config(output, runs_dir)
    write_json(output / "config.json", config)

    # Replay the true geometry once to produce the synthetic measurements and video.
    truth = load_config(output / "config.json")
    truth.scene.parameters[0].initial = TRUE_BLOCK_SIZE
    truth.scene.parameters[1].initial = TRUE_BLOCK_POSITION
    reference = Path(tempfile.mkdtemp(prefix=".reference_build_", dir=output))
    try:
        inputs = reference / "inputs"
        inspection = inspect_actions(truth, inputs)
        bundle_model(truth.scene.model, inputs / "base_scene")
        values = {p.name: p.initial for p in truth.scene.parameters}
        model = build_scene(inputs / "base_scene", truth, values, reference)
        result = replay(model, truth, inspection, inputs, {"samples": []}, reference)
        observations = {"source": "synthetic", "frame": "world", "length_unit": "m", "samples": []}
        for sample in result["samples"]:
            bodies = copy.deepcopy(sample["bodies"])
            for pose in bodies.values():
                pose.update(
                    position_tolerance_m=POSITION_TOLERANCE_M,
                    angle_tolerance_rad=ANGLE_TOLERANCE_RAD,
                )
            observations["samples"].append({"time_s": sample["time_s"], "bodies": bodies})
        write_json(output / "observations.json", observations)
        shutil.copy2(reference / "replay.mp4", output / "reference.mp4")
    finally:
        shutil.rmtree(reference)

    config["observations"] = "observations.json"
    config["video"] = {
        "path": "reference.mp4",
        "source": "synthetic",
        "time_offset_s": 0,
        "alignment_evidence": "Generated from the exact same synthetic action timeline; endpoint display is rounded to video FPS.",
    }
    write_json(output / "config.json", config)
    return output / "config.json"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True, help="task folder to write")
    parser.add_argument(
        "--runs", type=Path, default=RUNS_DIR, help="where runs of this task are written"
    )
    args = parser.parse_args()
    print(synthetic(args.output, args.runs))


if __name__ == "__main__":
    main()
