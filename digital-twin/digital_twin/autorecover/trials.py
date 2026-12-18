# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run layouts: the unchanged replay of each, and recoveries from the failures it leaves.

Every layout (trial) has a folder ``<twin>/recovery/trials/tNNN/``:

    trial.json           the layout, what each grasp did, every failure case and every recovery attempt
    open_loop.npz        20 Hz states and contact log of the unchanged replay
    case_pK.npz          exact simulation state when grasp K was found to have failed
    rollout_NN.npz       states of a recovery and of the demonstration continued after it

`run_open_loop` replays the recorded actions once and stores the first failure
as a case. `advance_trial` loads the case a trial is stuck at, runs the saved
solution for its failure mode, and, if the grasp's goal is then met, continues
the demonstration until the next failure or the end. `try_case` runs one
solution file on one case without touching the trial's record. All three are
plain functions of a job dictionary so they can run in worker processes.
"""

from __future__ import annotations

import os
import signal
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..skills.core import MotionError
from ..storage import read_json, write_json
from . import SCENE_DIRNAME, SOLUTIONS_DIRNAME, TASK_FILENAME, TRIAL_FILENAME, TRIALS_DIRNAME
from .env import TwinEnvironment
from .perturb import Perturbation
from .scene import load_scene
from .solutions import load_solutions, make_case, match
from .task import TaskModel

__all__ = [
    "advance_trial",
    "attempt_recovery",
    "load_task",
    "read_trials",
    "run_jobs",
    "run_open_loop",
    "trial_dir",
    "try_case",
]

NUDGE_SCALES = (1.0, 0.6, 0.35)  # a nudge that does not settle in place is retried smaller
RECOVERY_SIM_LIMIT_S = 150.0
RECOVERY_WALL_LIMIT_S = 900


def trial_dir(recovery_dir, index):
    return Path(recovery_dir) / TRIALS_DIRNAME / f"t{int(index):03d}"


def load_task(recovery_dir):
    return TaskModel.from_dict(read_json(Path(recovery_dir) / TASK_FILENAME))


def read_trials(recovery_dir):
    """Every trial record, in index order."""
    root = Path(recovery_dir) / TRIALS_DIRNAME
    return (
        [read_json(p) for p in sorted(root.glob(f"t*/{TRIAL_FILENAME}"))] if root.is_dir() else []
    )


def _save_log(env, path, events_from=0):
    log = env.log()
    np.savez_compressed(path, **log)
    return env.events[events_from:]


def _save_snapshot(snapshot, path):
    np.savez_compressed(path, **snapshot)


def _load_snapshot(path):
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


def _case_entry(trial, perturbation, outcome):
    return {
        "id": f"t{int(trial):03d}_p{outcome.phase}",
        "trial": int(trial),
        "phase": outcome.phase,
        "object": outcome.object,
        "mode": outcome.mode,
        "label": outcome.label,
        "state": outcome.state,
        "blocker": outcome.blocker,
        "metrics": outcome.metrics,
        "perturbation": perturbation,
        "snapshot": f"case_p{outcome.phase}.npz",
        "attempts": [],
        "resolved": False,
    }


class _WallClock:
    """Raise in the worker if a recovery runs away (a solution that never returns)."""

    def __init__(self, seconds):
        self.seconds = seconds

    def _expired(self, *_):
        raise TimeoutError(f"the recovery did not finish within {self.seconds} s of wall time")

    def __enter__(self):
        self.usable = hasattr(signal, "SIGALRM")
        if self.usable:
            try:
                self.previous = signal.signal(signal.SIGALRM, self._expired)
                signal.alarm(int(self.seconds))
            except ValueError:  # not the main thread
                self.usable = False
        return self

    def __exit__(self, *_):
        if self.usable:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self.previous)


def attempt_recovery(env, task, phase, solution, case):
    """Run `solution` in the failed state `env` is in and judge the phase's goal afterwards."""
    env.event("recovery_" + solution.name, mode=case.mode, case=case.id)
    start, error = float(env.d.time), None
    env.deadline = start + RECOVERY_SIM_LIMIT_S
    try:
        with _WallClock(RECOVERY_WALL_LIMIT_S):
            solution.recover(env, case)
            env._override = None
            env.hold(0.5)
    except MotionError as problem:
        error = f"{problem}"
    except Exception as problem:  # noqa: BLE001 - a bug in a solution is a failed attempt
        where = traceback.extract_tb(problem.__traceback__)[-1]
        error = f"{type(problem).__name__}: {problem} (line {where.lineno} of {Path(where.filename).name})"
    finally:
        env.deadline = None
        env._override = None
    goal = regressions = None
    try:
        goal = task.goal_error(env, phase)
        regressions = task.regressions(env, phase.index)
    except Exception as problem:  # noqa: BLE001
        error = error or f"{type(problem).__name__}: {problem}"
    ok = error is None and goal is not None and goal["ok"] and not regressions
    if error:
        reason = error
    elif regressions:
        reason = "it disturbed " + ", ".join(name.replace("_", " ") for name in regressions)
    elif not goal["ok"]:
        if goal["held"]:
            reason = f"the {phase.object.replace('_', ' ')} was not released"
        elif goal["tilt_deg"] > task.settings["tilt_tolerance_deg"]:
            reason = (
                f"the {phase.object.replace('_', ' ')} ended tilted by {goal['tilt_deg']:.0f} deg"
            )
        else:
            reason = (
                f"the {phase.object.replace('_', ' ')} ended {goal['distance_mm']:.0f} mm from its place "
                f"(allowed {goal['tolerance_mm']:.0f} mm)"
            )
    else:
        reason = None
    env.event(solution.name + ("_succeeded" if ok else "_failed"), reason=reason)
    return {
        "ok": bool(ok),
        "reason": reason,
        "goal": goal,
        "regressions": regressions,
        "start_s": start,
        "end_s": float(env.d.time),
    }


def _worker_setup():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("MUJOCO_GL", "egl")


def run_open_loop(job):
    """Replay the recorded actions in one perturbed layout; record what every grasp did."""
    _worker_setup()
    recovery = Path(job["recovery_dir"])
    scene = load_scene(recovery / SCENE_DIRNAME)
    task = load_task(recovery)
    planned = Perturbation.from_dict(job["perturbation"])
    directory = trial_dir(recovery, planned.index)
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("*"):  # an earlier run of this layout
        stale.unlink()
    started = time.time()
    record = {
        "index": planned.index,
        "planned": planned.as_dict(),
        "cases": [],
        "blocked": None,
        "rollout": None,
        "segments": [],
    }
    env, used = None, planned
    try:
        for scale in NUDGE_SCALES:
            used = (
                planned
                if scale == 1.0
                else replace(
                    planned, dx=planned.dx * scale, dy=planned.dy * scale, dyaw=planned.dyaw * scale
                )
            )
            env = TwinEnvironment(scene, task, used, settle_s=job.get("settle_s", 4.0))
            if env.layout["valid"] or planned.kind != "object":
                break
        record["perturbation"] = used.as_dict()
        record["layout"] = env.layout
        if not env.layout["valid"]:
            record["status"] = "invalid_layout"
            write_json(directory / TRIAL_FILENAME, record)
            return {
                "index": planned.index,
                "status": "invalid_layout",
                "wall_s": round(time.time() - started, 1),
            }
        outcomes = []
        for phase in task.phases:
            env.play_demo(phase.check_s)
            outcome = task.classify(env, phase)
            entry = outcome.as_dict()
            entry["secondary"] = bool(record["blocked"]) and not outcome.ok
            outcomes.append(entry)
            if not outcome.ok and record["blocked"] is None:
                case = _case_entry(planned.index, used.as_dict(), outcome)
                case.update(log="open_loop.npz", found_at_s=float(env.d.time))
                _save_snapshot(env.snapshot(), directory / case["snapshot"])
                record["cases"].append(case)
                record["blocked"] = case["id"]
        env.play_demo()
        final = {phase.object: task.goal_error(env, phase) for phase in task.phases}
        success = all(o["ok"] for o in outcomes) and all(g["ok"] for g in final.values())
        record["open_loop"] = {
            "phases": outcomes,
            "success": bool(success),
            "final": final,
            "max_penetration_mm": round(1000 * env.max_penetration, 2),
        }
        record["status"] = "done"
    except (MotionError, RuntimeError) as problem:
        record["status"] = "error"
        record["error"] = f"{type(problem).__name__}: {problem}"
    if env is not None:
        record["open_loop_events"] = _save_log(env, directory / "open_loop.npz")
    record["rollout"] = _initial_rollout(record)
    record["wall_s"] = round(time.time() - started, 1)
    write_json(directory / TRIAL_FILENAME, record)
    return {
        "index": planned.index,
        "status": record["status"],
        "success": record.get("open_loop", {}).get("success"),
        "blocked": record["blocked"],
        "labels": [o["label"] for o in record.get("open_loop", {}).get("phases", [])],
        "wall_s": record["wall_s"],
    }


def _initial_rollout(record):
    """The with-recoveries view before any recovery ran: stop at the first failure."""
    phases = record.get("open_loop", {}).get("phases")
    if not phases:
        return None
    rows, stopped = [], False
    for outcome in phases:
        if stopped:
            rows.append({"label": "skipped"})
        elif outcome["ok"]:
            rows.append({"label": "ok"})
        else:
            rows.append({"label": outcome["label"], "mode": outcome["mode"]})
            stopped = True
    return {"phases": rows, "success": bool(record["open_loop"]["success"])}


def _find_case(record, case_id):
    for case in record["cases"]:
        if case["id"] == case_id:
            return case
    raise KeyError(case_id)


def advance_trial(job):
    """Recover from the failure a trial is stuck at and continue the demonstration."""
    _worker_setup()
    recovery = Path(job["recovery_dir"])
    directory = trial_dir(recovery, job["index"])
    record = read_json(directory / TRIAL_FILENAME)
    summary = {"index": record["index"], "changed": False, "attempts": []}
    if not record.get("blocked"):
        return summary
    scene = load_scene(recovery / SCENE_DIRNAME)
    task = load_task(recovery)
    solutions, _ = load_solutions(recovery / SOLUTIONS_DIRNAME)
    case = _find_case(record, record["blocked"])

    def usable(candidate_case):
        solution = match(solutions, candidate_case["mode"])
        if solution is None or any(
            a["digest"] == solution.digest for a in candidate_case["attempts"]
        ):
            return None
        return solution

    if usable(case) is None:
        return summary
    started = time.time()
    env = TwinEnvironment(scene, task)
    env.restore(_load_snapshot(directory / case["snapshot"]))
    rollout = record["rollout"]
    segment = {"index": len(record["segments"]), "from_case": case["id"], "steps": []}
    continuing = None  # the recovered case whose demonstration is being continued
    name = f"rollout_{segment['index']:02d}.npz"
    try:
        while case is not None:
            solution = usable(case)
            if solution is None:
                break
            phase = task.phases[case["phase"]]
            result = attempt_recovery(env, task, phase, solution, make_case(task, case))
            attempt = {
                "solution": solution.name,
                # Snapshot the instructions with the tested version, even if it is revised later.
                "title": solution.title,
                "instruction": solution.instruction or solution.description,
                "digest": solution.digest,
                "source": solution.source,
                "ok": result["ok"],
                "reason": result["reason"],
                "goal": result["goal"],
                "segment": segment["index"],
                "start_s": result["start_s"],
                "end_s": result["end_s"],
            }
            case["attempts"].append(attempt)
            segment["steps"].append({"case": case["id"], **attempt})
            summary["attempts"].append(
                {
                    "case": case["id"],
                    "mode": case["mode"],
                    "solution": solution.name,
                    "ok": result["ok"],
                    "reason": result["reason"],
                }
            )
            summary["changed"] = True
            if not result["ok"]:
                break
            case["resolved"] = True
            continuing = case
            rollout["phases"][phase.index] = {
                "label": "ok",
                "recovered": True,
                "failure_label": case["label"],
                "mode": case["mode"],
                "solution": solution.name,
            }
            record["blocked"], case = None, None
            env.return_to_demo(phase.check_s)
            for later in task.phases[phase.index + 1 :]:
                mark = len(env.frames)
                env.play_demo(later.check_s)
                outcome = task.classify(env, later, since_frame=mark)
                if outcome.ok:
                    rollout["phases"][later.index] = {"label": "ok"}
                    continue
                case = _case_entry(record["index"], record["perturbation"], outcome)
                case.update(log=name, found_at_s=float(env.d.time))
                existing = [c for c in record["cases"] if c["id"] == case["id"]]
                if existing:  # the same grasp failed again in a later round: keep its history
                    case["attempts"] = existing[0]["attempts"]
                    record["cases"].remove(existing[0])
                _save_snapshot(env.snapshot(), directory / case["snapshot"])
                record["cases"].append(case)
                record["blocked"] = case["id"]
                rollout["phases"][later.index] = {"label": outcome.label, "mode": outcome.mode}
                continuing = None
                break
            else:
                env.play_demo()
                final = {p.object: task.goal_error(env, p) for p in task.phases}
                rollout["final"] = final
                rollout["success"] = all(row["label"] == "ok" for row in rollout["phases"]) and all(
                    g["ok"] for g in final.values()
                )
                continuing = None
    except (MotionError, RuntimeError, TimeoutError) as problem:
        segment["error"] = f"{type(problem).__name__}: {problem}"
        if continuing is not None:
            # The object reached its goal, but the demonstration could not go on from the state
            # the recovery left. The trial stays stuck at this case and the attempt counts as failed.
            attempt = continuing["attempts"][-1]
            attempt["ok"] = False
            attempt["reason"] = (
                f"the demonstration could not continue after the recovery ({problem})"
            )
            continuing["resolved"] = False
            record["blocked"] = continuing["id"]
            rollout["phases"][continuing["phase"]] = {
                "label": continuing["label"],
                "mode": continuing["mode"],
            }
            summary["attempts"][-1].update(ok=False, reason=attempt["reason"])
    segment["log"] = name
    segment["events"] = _save_log(env, directory / name)
    segment["wall_s"] = round(time.time() - started, 1)
    record["segments"].append(segment)
    write_json(directory / TRIAL_FILENAME, record)
    summary["blocked"] = record["blocked"]
    summary["success"] = rollout.get("success")
    summary["wall_s"] = segment["wall_s"]
    return summary


def try_case(job):
    """Run one solution file on one saved failure case; the trial's record is left alone."""
    _worker_setup()
    recovery = Path(job["recovery_dir"])
    index = int(job["case"].split("_")[0][1:])
    directory = trial_dir(recovery, index)
    record = read_json(directory / TRIAL_FILENAME)
    case = _find_case(record, job["case"])
    scene = load_scene(recovery / SCENE_DIRNAME)
    task = load_task(recovery)
    solutions, problems = load_solutions(Path(job["solution"]).parent)
    chosen = [s for s in solutions if s.path.resolve() == Path(job["solution"]).resolve()]
    if not chosen:
        detail = next(
            (p["error"] for p in problems if p["file"] == Path(job["solution"]).name), "not found"
        )
        return {
            "case": case["id"],
            "ok": False,
            "reason": f"solution file could not be loaded: {detail}",
        }
    started = time.time()
    env = TwinEnvironment(scene, task)
    env.restore(_load_snapshot(directory / case["snapshot"]))
    result = attempt_recovery(
        env, task, task.phases[case["phase"]], chosen[0], make_case(task, case)
    )
    output = job.get("output")
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        events = _save_log(env, output / f"{case['id']}.npz")
        write_json(
            output / f"{case['id']}.json", {"case": case, "result": result, "events": events}
        )
    return {
        "case": case["id"],
        "mode": case["mode"],
        "perturbation": case["perturbation"].get("label"),
        "ok": result["ok"],
        "reason": result["reason"],
        "goal": result["goal"],
        "sim_s": round(result["end_s"] - result["start_s"], 1),
        "wall_s": round(time.time() - started, 1),
        "log": str(Path(output) / f"{case['id']}.npz") if output else None,
    }


def run_jobs(function, jobs, workers, progress=None):
    """Run `function(job)` for every job in worker processes; results come back in completion order."""
    results = []
    if not jobs:
        return results
    workers = max(1, min(int(workers), len(jobs)))
    if workers == 1:
        for job in jobs:
            result = function(job)
            results.append(result)
            if progress:
                progress(result, len(results), len(jobs))
        return results
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(function, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as problem:  # noqa: BLE001 - one failed worker must not lose the others
                job = futures[future]
                result = {
                    "index": job.get("index", job.get("perturbation", {}).get("index")),
                    "case": job.get("case"),
                    "status": "error",
                    "ok": False,
                    "error": f"{type(problem).__name__}: {problem}",
                    "reason": f"{type(problem).__name__}: {problem}",
                }
            results.append(result)
            if progress:
                progress(result, len(results), len(jobs))
    return results
