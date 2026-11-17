# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a skill evaluation suite and save every episode.

    python -m digital_twin.skills.evaluate rings_task --output runs/rings_task

Each suite reproduces one frozen evaluation from the paper's twins: the same
episodes (modes and seeds), the same layout sampling and the same failure
induction. With the pinned MuJoCo and NumPy versions the saved states,
controls and results match the original evaluation bit for bit.

Output layout:

    <output>/scene/              copy of the scene the episodes ran in
    <output>/protocol.json       what the suite does and how success is judged
    <output>/summary.json        one row per episode plus per-mode/per-skill counts
    <output>/episodes/<mode>_<seed>/
        states.npz               20 Hz qpos/qvel/phase (plus initial_qpos)
        controls.npz             every actuator command transition with its time
        failure_XX.npz           exact MuJoCo integration state at each detected failure
        result.json              outcome, failures, recoveries, events, metrics
        events.log               the same events, one JSON line each

`--count`, `--seed-offset` and `--modes` run fresh or partial variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np

from . import SCENES_DIR, pencil_box, rings
from . import mahjong as mahjong_skills

# ----- episode runners -------------------------------------------------------------
# Each returns the result dict it saved; failures inside a policy become an
# `execution_error` event plus a checkpoint, and the episode is still saved.


def _record_error(env, exc):
    env.event("execution_error", error=str(exc))
    env.checkpoint("execution_error")


def _write_initialization_error(directory, exc):
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"error": str(exc), "traceback": traceback.format_exc()}
    (directory / "initialization_error.json").write_text(json.dumps(payload, indent=2) + "\n")


def pencil_task_episode(model, mode, seed, directory, log):
    randomize = mode != "nominal"
    env = pencil_box.PencilEnvironment(model, seed, randomize)
    env.event_log = log
    try:
        result = pencil_box.run_task_policy(env, cached_targets=mode == "cached_pose")
    except Exception as exc:
        # The failed motion and every earlier attempt stay in the record; a
        # failed episode is never counted as recovered.
        _record_error(env, exc)
        result = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failures": [f for f, _, _ in env.checkpoints],
            "recoveries": pencil_box.recovery_attempts(env.events),
        }
    result.update(mode=mode, case_id=directory.name, randomize=randomize)
    env.save(directory, result)
    return result


def pencil_handling_episode(model, skill, seed, directory, log):
    layout = pencil_box.scenario_layout(skill, seed)
    try:
        env = pencil_box.PencilEnvironment(model, seed, layout=layout)
    except Exception as exc:
        _write_initialization_error(directory, exc)
        raise
    env.event_log = log
    try:
        result = pencil_box.run_scenario(env, skill)
    except Exception as exc:
        _record_error(env, exc)
        result = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failures": [f for f, _, _ in env.checkpoints],
            "recoveries": pencil_box.recovery_attempts(env.events),
        }
    result.update(mode=skill, case_id=directory.name, randomize=True)
    env.save(directory, result)
    return result


def pencil_jam_episode(model, skill, seed, directory, log):
    env = pencil_box.PencilEnvironment(model, seed, layout=pencil_box.scenario_layout(skill, seed))
    env.event_log = log
    try:
        result = pencil_box.run_scenario(env, skill)
    except Exception as exc:
        _record_error(env, exc)
        attempts = [e for e in env.events if e["event"] == "recovery_" + skill]
        result = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failures": [c[0] for c in env.checkpoints],
            "recoveries": [
                {
                    "skill": skill,
                    "success": False,
                    "aborted": True,
                    "start_s": e["time_s"],
                    "end_s": float(env.d.time),
                }
                for e in attempts
            ],
        }
    result.update(mode=skill, case_id=directory.name)
    env.save(directory, result)
    return result


# Uniform XY half-widths (m) of the ring-task layout perturbations, per mode.
RING_TASK_RANGES = {
    "online_pose": {"ring_xy": 0.010, "peg_xy": 0.006, "orange_xy": 0.006},
    "cached_pick": {"ring_xy": 0.035, "peg_xy": 0.006, "orange_xy": 0.006},
    "cached_peg": {"ring_xy": 0.010, "peg_xy": 0.012, "orange_xy": 0.006},
    "idle_blockage": {"ring_xy": 0.010, "peg_xy": 0.006, "orange_xy": 0.006},
}


def ring_task_episode(model, mode, seed, directory, log):
    try:
        if mode == "nominal":
            layout, rejected = None, []
        else:
            layout, rejected = rings.sample_layout(model, seed, **RING_TASK_RANGES[mode])
        env = rings.RingEnvironment(model, seed, layout)
    except Exception as exc:
        _write_initialization_error(directory, exc)
        raise
    env.event_log = log
    cached_pick = env.m.body(rings.TARGET).pos.copy() if mode == "cached_pick" else None
    cached_peg = env.m.body("peg_stand").pos.copy() if mode == "cached_peg" else None
    try:
        result = rings.run_task_policy(
            env, cached_pick=cached_pick, cached_peg=cached_peg, clear_idle=mode != "idle_blockage"
        )
    except Exception as exc:
        _record_error(env, exc)
        result = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failures": [f for f, _, _ in env.checkpoints],
            "recoveries": rings.recovery_attempts(env.events),
        }
    result.update(mode=mode, case_id=directory.name, rejected_layout_candidates=rejected)
    env.save(directory, result)
    return result


def ring_scenario_episode(model, scenario, seed, directory, log):
    layout, rejected = rings.scenario_layout(model, scenario, seed)
    env = rings.RingEnvironment(model, seed, layout)
    env.event_log = log
    try:
        result = rings.run_scenario(env, scenario)
    except Exception as exc:
        _record_error(env, exc)
        result = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failures": [f for f, _, _ in env.checkpoints],
            "recoveries": rings.recovery_attempts(env.events),
        }
    result.update(mode=scenario, case_id=directory.name, rejected_layout_candidates=rejected)
    env.save(directory, result)
    return result


MAX_PENETRATION = 0.004  # deepest contact allowed anywhere in a valid mahjong episode (m)


def _mahjong_episode(task, model, case, seed, directory, log):
    result = {
        "case": case,
        "seed": seed,
        "skill": mahjong_skills.CASES[task].get(case),
        "success": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "controlled_stress_test": case != "nominal",
    }
    env = None
    try:
        env = mahjong_skills.MahjongEnvironment(model, task, seed=seed, randomize=True)
        env.event_log = log
        result["success"] = bool(mahjong_skills.run_case(env, case))
        env.hold(1.0)
        result["task_success"] = bool(result["success"] and env.metrics()["success"])
        result["physics_valid"] = env.max_penetration <= MAX_PENETRATION
        result["success"] = result["task_success"] and result["physics_valid"]
        if not result["success"]:
            env.checkpoint("terminal_verification_failure")
    except Exception as exc:
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        if env is not None:
            env.event("execution_error", error=str(exc))
            env.checkpoint("terminal_execution_error")
    finally:
        if env is not None:
            result["recoveries"] = [e for e in env.events if e["event"] == "recovery_end"]
            result["failure_count"] = len(env.checkpoints)
            env.save(directory, result)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def mahjong_draw_episode(model, case, seed, directory, log):
    return _mahjong_episode("draw", model, case, seed, directory, log)


def mahjong_discard_episode(model, case, seed, directory, log):
    return _mahjong_episode("discard", model, case, seed, directory, log)


# ----- suites --------------------------------------------------------------------


@dataclass(frozen=True)
class Suite:
    """One frozen evaluation: which episodes to run and how to run one."""

    scene: str  # directory name under scenes/
    episode: object  # episode runner (module-level function, so workers can pickle it)
    modes: dict  # mode -> first seed; a run uses `count` consecutive seeds per mode
    count: int  # seeds per mode in the frozen evaluation
    fixed: tuple = ()  # (mode, seed) episodes that are run once, unrandomized
    protocol: dict = field(default_factory=dict)

    def jobs(self, count=None, seed_offset=0, modes=None):
        count = self.count if count is None else count
        selected = [(mode, seed) for mode, seed in self.fixed if modes is None or mode in modes]
        for mode, first in self.modes.items():
            if modes is None or mode in modes:
                selected += [(mode, first + seed_offset + i) for i in range(count)]
        return selected


PENCIL_SUCCESS = (
    "Released pencil on the recess floor: centre 4.8-7.5 mm above the tray origin, axis "
    "tilt < 1 degree, both ends within |x| < 96 mm and |y| < 6 mm of the recess, checked "
    "after settling."
)
RING_SUCCESS = (
    "Released green ring supported by the blue ring with the peg shaft inside its "
    "8 mm-radius, 11 mm straight bore (0.15 mm contact tolerance); ring and peg tilt "
    "< 5 degrees; ring centre 15 +/- 2.5 mm above blue."
)
MAHJONG_SUCCESS = {
    "target": "discard: face up and supported in x 0.59-0.73 m, |y| < 0.075 m; "
    "draw: upright at the hand-row end",
    "row": "Intended order, upright and facing the robot; x spread < 6 mm; consecutive "
    "edge gaps -1 to 4 mm; supported by the mat.",
    "release_and_settle": "No finger contact; row and target tile speeds < 0.015 after settling.",
    "background": "Every other tile within 6 mm and 10 degrees of its reset pose.",
    "physics": "No MuJoCo warnings; deepest contact <= 4 mm over the whole episode.",
}
STATE_ACCESS = (
    "Simulator object poses, contacts and contact forces; no camera images, no learned "
    "perception, and no claim about real-robot transfer."
)
INTEGRITY = (
    "Only the reset writes object poses. After it, all motion comes from the twin's "
    "position actuators: no demonstration actions, object forces, welds or mocap "
    "constraints. A recovery continues the same physics episode as the failure."
)

SUITES = {
    "pencil_box_task": Suite(
        scene="pencil_box",
        episode=pencil_task_episode,
        fixed=(("nominal", 0),),
        modes={"online_pose": 100, "cached_pose": 100},
        count=12,
        protocol={
            "task": "Place the Apple Pencil into the exposed tray (sleeve parked beside it).",
            "conditions": {
                "nominal": "Nominal layout; pickup and placement use the observed poses.",
                "online_pose": "Randomized layout; pickup and placement use the observed poses.",
                "cached_pose": "Same randomized layouts, but pickup and placement use the "
                "cached nominal poses; real misses and misplacements trigger "
                "reacquire_pickup and funnel_rim.",
            },
            "randomization": "Pencil, tray and sleeve XY uniform +/-25 mm and yaw +/-12 "
            "degrees, independently; layouts with > 0.1 mm initial overlap are rejected "
            "(and recorded) before any physics step.",
            "success": PENCIL_SUCCESS,
        },
    ),
    "pencil_box_recoveries": Suite(
        scene="pencil_box",
        episode=pencil_handling_episode,
        modes={"grasp_rebalance": 300, "clear_sleeve": 300, "relocate_tray": 300},
        count=6,
        protocol={
            "task": "Recover an induced failure, then place the Apple Pencil into the tray.",
            "conditions": {
                "grasp_rebalance": "A cached grasp on a pencil shifted 22-30 mm along its "
                "barrel holds it off-centre; it tilts under gravity and fails the "
                "grasp-quality check.",
                "clear_sleeve": "The sleeve covers the intended pencil centreline; the "
                "placement preflight detects it before any placement attempt.",
                "relocate_tray": "The tray sits outside the left arm's placing reach; IK "
                "for the placing pose fails.",
            },
            "randomization": "Per-scenario layouts seeded by the episode seed; see "
            "pencil_box.episodes.scenario_layout.",
            "success": PENCIL_SUCCESS,
        },
    ),
    "pencil_box_more_recoveries": Suite(
        scene="pencil_box",
        episode=pencil_jam_episode,
        modes={"rock_tray": 800, "relay_pen": 800},
        count=6,
        protocol={
            "task": "Recover an induced failure, then place the Apple Pencil into the tray.",
            "conditions": {
                "rock_tray": "Normal pickup, then placement with a stale target 22 mm past "
                "the tray centre; the pencil end catches on the rounded tray end.",
                "relay_pen": "The pencil lies at about XY (0.43, -0.19) m, outside the left "
                "arm's pickup reach.",
            },
            "randomization": "Pencil and tray XY uniform +/-6 mm and yaw +/-0.04 rad; see "
            "pencil_box.episodes.scenario_layout.",
            "success": PENCIL_SUCCESS,
        },
    ),
    "rings_task": Suite(
        scene="rings",
        episode=ring_task_episode,
        fixed=(("nominal", 0),),
        modes={"cached_pick": 100, "cached_peg": 200, "idle_blockage": 300, "online_pose": 400},
        count=4,
        protocol={
            "task": "Insert the green ring over the peg and leave it supported on the blue ring.",
            "conditions": {
                "nominal": "Original layout; observed targets; idle arm cleared first.",
                "online_pose": "Randomized layout; observed targets; idle arm cleared first.",
                "cached_pick": "Randomized ring, cached nominal grasp target; a real missed "
                "pickup triggers reacquire_ring.",
                "cached_peg": "Randomized peg group, cached nominal insertion target; a "
                "blocked entry triggers recenter_ring.",
                "idle_blockage": "Both arms start in the ready posture; contact with the "
                "idle arm during the approach triggers yield_workspace.",
            },
            "randomization": {
                "xy_half_width_m": RING_TASK_RANGES,
                "peg_group": ["peg_stand", "purple_ring", "blue_ring"],
                "rejection": "Layouts with > 0.1 mm initial overlap are rejected (and "
                "recorded) before any physics step.",
            },
            "failure_detectors": {
                "pickup": "Ring lifted and touched by both fingers.",
                "interarm": "Left/right arm contact with normal force > 0.02 N before descent.",
                "rim": "Ring/peg contact force > 0.55 N before the shaft is threaded.",
            },
            "success": RING_SUCCESS,
        },
    ),
    "rings_recoveries": Suite(
        scene="rings",
        episode=ring_scenario_episode,
        modes={
            "level_released_ring": 1000,
            "relay_unreachable_ring": 1000,
            "clear_neighbor_ring": 1000,
        },
        count=4,
        protocol={
            "task": "Recover an induced failure, then insert the green ring.",
            "conditions": {
                "level_released_ring": "Insertion at a stale peg estimate (peg group shifted "
                "7.8-8.8 mm), released without the threading guard; the ring stays tilted "
                "on the peg tip.",
                "relay_unreachable_ring": "Green ring at about XY (0.30, 0.23) m; the right "
                "arm's pickup IK fails.",
                "clear_neighbor_ring": "Orange ring 56-60 mm from green along the closing "
                "axis; the green pickup fails.",
            },
            "randomization": "Per-scenario layouts seeded by the episode seed; see "
            "rings.episodes.scenario_layout.",
            "success": RING_SUCCESS,
        },
    ),
    "mahjong_draw": Suite(
        scene="mahjong_draw",
        episode=mahjong_draw_episode,
        modes={"nominal": 600, **{case: 500 for case in mahjong_skills.CASES["draw"]}},
        count=3,
        protocol={
            "task": "Draw the exposed wall tile, stand it up and add it to the end of the hand.",
            "conditions": {"nominal": "Nominal task policy.", **mahjong_skills.CASES["draw"]},
            "randomization": "Hand group and wall group each translated rigidly, XY uniform "
            "+/-6 mm; tile dimensions, masses, friction and hand order are fixed.",
            "fault_injection": "Each fault case injects one bounded control or pose-estimate "
            "error (grasp too high, wrong tile, early release, short pivot, yawed or short "
            "insertion); the listed skill recovers it.",
            "success": MAHJONG_SUCCESS,
        },
    ),
    "mahjong_discard": Suite(
        scene="mahjong_discard",
        episode=mahjong_discard_episode,
        modes={"nominal": 600, **{case: 500 for case in mahjong_skills.CASES["discard"]}},
        count=3,
        protocol={
            "task": "Discard the third hand tile face up and close the gap in the hand.",
            "conditions": {"nominal": "Nominal task policy.", **mahjong_skills.CASES["discard"]},
            "randomization": "Hand group and wall group each translated rigidly, XY uniform "
            "+/-6 mm; tile dimensions, masses, friction and hand order are fixed.",
            "fault_injection": "Each fault case injects one bounded control or pose-estimate "
            "error (grasp too high, wrong tile, early release, short tip, partial row slide, "
            "toppled neighbour); the listed skill recovers it.",
            "success": MAHJONG_SUCCESS,
        },
    ),
}


# ----- running a suite -------------------------------------------------------------


def episode_id(mode, seed):
    return f"{mode}_{seed:03d}"


def summary_row(result, case_id, mode):
    """Compact per-episode row for summary.json."""
    events = result.get("events", [])
    failures = result.get("failures")
    if failures is None:
        failures = [e["failure"] for e in events if e["event"] == "failure_checkpoint"]
    recoveries = [
        {
            "skill": r["skill"],
            "success": r["success"],
            **({"aborted": True} if r.get("aborted") else {}),
        }
        for r in result.get("recoveries", [])
    ]
    return {
        "case_id": case_id,
        "mode": mode,
        "seed": result.get("seed"),
        "success": bool(result.get("success")),
        "failures": failures,
        "recoveries": recoveries,
        "duration_s": result.get("duration_s"),
        "max_penetration_m": result.get("max_penetration_m"),
        **({"error": result["error"]} if "error" in result else {}),
    }


def summarize(rows):
    """Per-mode outcome counts and per-skill recovery counts."""
    groups = {}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        group = [r for r in rows if r["mode"] == mode]
        groups[mode] = {
            "episodes": len(group),
            "successes": sum(r["success"] for r in group),
            "first_attempt_successes": sum(r["success"] and not r["failures"] for r in group),
            "episodes_with_failures": sum(bool(r["failures"]) for r in group),
            "recovered_episodes": sum(r["success"] and bool(r["failures"]) for r in group),
        }
    skills = {}
    for row in rows:
        for recovery in row["recoveries"]:
            counts = skills.setdefault(recovery["skill"], {"attempts": 0, "successes": 0})
            counts["attempts"] += 1
            counts["successes"] += int(recovery["success"])
    return {"groups": groups, "recovery_skills": skills}


def _run_job(name, model, mode, seed, directory):
    suite = SUITES[name]
    directory = Path(directory)
    directory.mkdir(parents=True)
    with (directory / "events.log").open("w", buffering=1) as log:
        result = suite.episode(Path(model), mode, seed, directory, log)
    return summary_row(result, directory.name, mode)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


FROZEN_DIGESTS = Path(__file__).with_name("frozen_digests.json")


def episode_digest(directory):
    """SHA-256 over every array in an episode's states.npz and controls.npz.

    Covers names, dtypes, shapes and raw bytes, so equal digests mean
    bitwise-equal trajectories and command streams.
    """
    digest = hashlib.sha256()
    for filename in ("states.npz", "controls.npz"):
        with np.load(Path(directory) / filename, allow_pickle=False) as arrays:
            for key in sorted(arrays.files):
                value = arrays[key]
                digest.update(f"{filename}/{key}/{value.dtype.str}/{value.shape}".encode())
                digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def check_against_frozen(name, output):
    """Compare each episode of a run with the frozen evaluation; returns (identical, compared)."""
    expected = json.loads(FROZEN_DIGESTS.read_text()).get(name, {})
    identical = compared = 0
    for states in sorted(Path(output).glob("episodes/*/states.npz")):
        reference = expected.get(states.parent.name)
        if reference is None:
            continue
        compared += 1
        same = episode_digest(states.parent) == reference
        identical += same
        if not same:
            print("differs from the frozen evaluation:", states.parent.name, flush=True)
    return identical, compared


def run_suite(name, output, count=None, seed_offset=0, modes=None, workers=4, scene=None):
    """Run suite `name` into a new directory `output`; returns the summary."""
    suite = SUITES[name]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(scene) if scene else SCENES_DIR / suite.scene, output / "scene")
    model = output / "scene" / "model.xml"
    jobs = suite.jobs(count, seed_offset, modes)
    write_json(
        output / "protocol.json",
        {
            "suite": name,
            "scene": suite.scene,
            "mujoco_version": mujoco.__version__,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "episodes": [{"mode": mode, "seed": seed} for mode, seed in jobs],
            **suite.protocol,
            "state_access": STATE_ACCESS,
            "integrity": INTEGRITY,
            "scope": "Targeted, seeded stress tests of specific failures. Success counts "
            "are not estimates of natural failure frequency.",
        },
    )
    rows = {}

    def save_summary(status):
        ordered = [rows[job] for job in jobs if job in rows]
        write_json(
            output / "summary.json",
            {
                "suite": name,
                "status": status,
                "planned_episodes": len(jobs),
                "episodes": ordered,
                **summarize(ordered),
            },
        )

    save_summary("running")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {
            pool.submit(
                _run_job,
                name,
                str(model),
                mode,
                seed,
                str(output / "episodes" / episode_id(mode, seed)),
            ): (mode, seed)
            for mode, seed in jobs
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                rows[job] = future.result()
            except Exception as exc:  # initialization errors stop only that episode
                rows[job] = {
                    "case_id": episode_id(*job),
                    "mode": job[0],
                    "seed": job[1],
                    "success": False,
                    "failures": [],
                    "recoveries": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            save_summary("running")
            print("EPISODE", json.dumps(rows[job]), flush=True)
    save_summary("complete")
    return json.loads((output / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("suite", choices=sorted(SUITES))
    parser.add_argument("--output", type=Path, required=True, help="new directory for this run")
    parser.add_argument("--count", type=int, help="seeds per mode (default: the frozen count)")
    parser.add_argument(
        "--seed-offset", type=int, default=0, help="shift every seed, e.g. for fresh trials"
    )
    parser.add_argument("--modes", nargs="+", help="run only these modes / scenarios / cases")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--scene", type=Path, help="scene directory (default: scenes/<suite scene>)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare every episode bitwise with the frozen evaluation (frozen_digests.json)",
    )
    args = parser.parse_args()
    suite = SUITES[args.suite]
    known = {mode for mode, _ in suite.fixed} | set(suite.modes)
    if args.modes and not set(args.modes) <= known:
        parser.error(
            f"unknown modes {sorted(set(args.modes) - known)}; choose from {sorted(known)}"
        )
    if (args.count is not None and args.count < 0) or args.workers < 1:
        parser.error("--count must be >= 0 and --workers >= 1")
    summary = run_suite(
        args.suite, args.output, args.count, args.seed_offset, args.modes, args.workers, args.scene
    )
    print(
        json.dumps(
            {"groups": summary["groups"], "recovery_skills": summary["recovery_skills"]}, indent=2
        )
    )
    if args.check:
        identical, compared = check_against_frozen(args.suite, args.output)
        print(f"{identical}/{compared} episodes bitwise identical to the frozen evaluation")


if __name__ == "__main__":
    main()
