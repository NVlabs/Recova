# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The stages of a failure-discovery and recovery run, in the order `run` calls them.

    prepare   compile the twin, replay the original layout, derive the task model
    sweep     replay the recorded actions in every perturbed layout
    recover   write the built-in recovery for new failure modes and let every stuck
              trial try the saved solution for its failure, round after round
    solve     (agent.py) the selected coding agent writes solutions for open modes
    report    render clips and write the HTML report

Everything is stored under ``<twin>/recovery/`` and every stage can be run again
on its own; finished trials are kept.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from ..storage import now, read_json, write_json
from . import (
    PLAN_FILENAME,
    RECOVERY_DIRNAME,
    SOLUTIONS_DIRNAME,
    TASK_FILENAME,
    TRIAL_FILENAME,
    TRIALS_DIRNAME,
)
from .catalog import build_catalog
from .env import TwinEnvironment
from .perturb import DEFAULT_GROUP_LEVELS, sample_plan
from .scene import prepare_scene
from .solutions import baseline_applies, load_solutions, match, write_baseline
from .task import derive_task
from .trials import (
    advance_trial,
    load_task,
    read_trials,
    run_jobs,
    run_open_loop,
    trial_dir,
)

__all__ = ["default_workers", "prepare", "recover_rounds", "say", "sweep"]


def say(text=""):
    print(text, flush=True)


def default_workers():
    # More than about a dozen replays at once gain little on one desktop CPU.
    return max(1, min(12, (os.cpu_count() or 4) - 2))


def prepare(twin_folder, force=False):
    """Compile the scene and derive the task model from the original layout (kept if up to date)."""
    twin_folder = Path(twin_folder)
    recovery = twin_folder / RECOVERY_DIRNAME
    scene = prepare_scene(twin_folder, recovery, force=force)
    task_path = recovery / TASK_FILENAME
    stale = True
    if task_path.is_file() and not force:
        stale = read_json(task_path).get("model_sha256") != scene.meta["model_sha256"]
    if stale:
        say(
            f"[prepare] replaying the original layout once to read the task ({scene.duration:.0f} s of recording)"
        )
        started = time.time()
        env = TwinEnvironment(scene)
        env.play_demo()
        task = derive_task(env)
        data = task.as_dict()
        data["model_sha256"] = scene.meta["model_sha256"]
        data["derived_at"] = now()
        write_json(task_path, data)
        say(f"[prepare] done in {time.time() - started:.0f} s")
    task = load_task(recovery)
    for phase in task.phases:
        goal = phase.goal
        where = (
            f"on the {goal['support'].replace('_', ' ')}" if goal.get("support") else "on the table"
        )
        say(
            f"  grasp {phase.index + 1}: {phase.arm} arm, {phase.object.replace('_', ' ')}, "
            f"closes {phase.close_s:.1f} s, opens {phase.open_s:.1f} s, ends {where}"
        )
    return recovery, scene, task


def sweep(recovery, task, *, group_levels=DEFAULT_GROUP_LEVELS, per_level=6, object_trials=3,
          seed=0, workers=None, settle_s=4.0, force=False):  # fmt: skip
    """Replay the recorded actions in every layout of the plan; finished trials are kept."""
    recovery = Path(recovery)
    plan = sample_plan(
        [phase.object for phase in task.phases],
        task.pivot,
        group_levels=group_levels,
        per_level=per_level,
        object_trials=object_trials,
        seed=seed,
    )
    settings = {
        "seed": seed,
        "group_levels": [[float(a), float(b)] for a, b in group_levels],
        "per_level": per_level,
        "object_trials": object_trials,
        "settle_s": settle_s,
    }
    plan_path = recovery / PLAN_FILENAME
    previous = read_json(plan_path) if plan_path.is_file() else None
    if previous and previous.get("settings") != settings:
        if not force:
            raise ValueError(
                "This twin already has a sweep with different settings; pass --force to start "
                "a new one (its trials are replaced) or repeat the earlier settings."
            )
    if force and (recovery / TRIALS_DIRNAME).is_dir():
        shutil.rmtree(recovery / TRIALS_DIRNAME)
    write_json(
        plan_path, {"settings": settings, "written_at": now(), "plan": [p.as_dict() for p in plan]}
    )
    jobs = []
    for perturbation in plan:
        record = trial_dir(recovery, perturbation.index) / TRIAL_FILENAME
        if record.is_file() and not force:
            existing = read_json(record)
            if existing.get("planned") == perturbation.as_dict() and existing.get("status") in (
                "done",
                "invalid_layout",
            ):
                continue
        jobs.append(
            {
                "recovery_dir": str(recovery),
                "perturbation": perturbation.as_dict(),
                "settle_s": settle_s,
            }
        )
    workers = workers or default_workers()
    say(
        f"[sweep] {len(plan)} layouts in the plan, {len(jobs)} to run on {min(workers, max(1, len(jobs)))} workers"
    )
    started = time.time()

    def progress(result, done, total):
        labels = " ".join(f"{label:<12}" for label in result.get("labels") or [])
        outcome = (
            result.get("status")
            if result.get("status") != "done"
            else ("task done" if result.get("success") else "fails")
        )
        say(
            f"  [{done:>3}/{total}] trial {result.get('index'):>3}: {outcome:<14} {labels} ({result.get('wall_s', '?')} s)"
        )

    run_jobs(run_open_loop, jobs, workers, progress)
    if jobs:
        say(f"[sweep] finished in {time.time() - started:.0f} s")
    return plan


def recover_rounds(recovery, *, workers=None, max_rounds=8, baseline=True, on_round=None):
    """Give every stuck trial the saved solution for its failure, writing the built-in one for new modes."""
    recovery = Path(recovery)
    workers = workers or default_workers()
    solutions_dir = recovery / SOLUTIONS_DIRNAME
    solutions_dir.mkdir(parents=True, exist_ok=True)
    # Modes on which the built-in recovery was already tried without recovering a single case.
    rejected = set()
    for trial in read_trials(recovery):
        for case in trial.get("cases", []):
            if not case["resolved"] and any(
                a["source"] == "baseline" and not a["ok"] for a in case["attempts"]
            ):
                rejected.add(case["mode"])
    for mode in build_catalog(recovery, write=False)["modes"]:
        if mode["recovered"]:
            rejected.discard(mode["id"])
    for round_number in range(1, max_rounds + 1):
        catalog = build_catalog(recovery)
        solutions, _ = load_solutions(solutions_dir)
        written = []
        if baseline:
            for mode in catalog["modes"]:
                if (
                    mode["open_cases"]
                    and match(solutions, mode["id"]) is None
                    and mode["id"] not in rejected
                    and baseline_applies(mode["label"], mode["state"])
                ):
                    write_baseline(
                        solutions_dir,
                        mode["id"],
                        mode["label"],
                        mode["object"],
                        mode["state"],
                        mode["blocker"],
                    )
                    written.append(mode["id"])
            if written:
                solutions, _ = load_solutions(solutions_dir)
        jobs = []
        for trial in read_trials(recovery):
            blocked = trial.get("blocked")
            if trial.get("status") != "done" or not blocked:
                continue
            case = next(c for c in trial["cases"] if c["id"] == blocked)
            solution = match(solutions, case["mode"])
            if solution is not None and not any(
                a["digest"] == solution.digest for a in case["attempts"]
            ):
                jobs.append({"recovery_dir": str(recovery), "index": trial["index"]})
        if not jobs:
            break
        say(
            f"[recover] round {round_number}: {len(jobs)} stuck trials have a solution to try"
            + (f"; new built-in recoveries: {', '.join(written)}" if written else "")
        )
        started = time.time()

        def progress(result, done, total):
            for attempt in result.get("attempts", []):
                verdict = "recovered" if attempt["ok"] else f"not recovered ({attempt['reason']})"
                say(
                    f"  [{done:>3}/{total}] trial {result['index']:>3}: {attempt['mode']} -> {verdict}"
                )
            if result.get("error"):
                say(f"  [{done:>3}/{total}] trial {result.get('index')}: {result['error']}")

        run_jobs(advance_trial, jobs, workers, progress)
        if on_round:
            on_round()
        say(f"[recover] round {round_number} finished in {time.time() - started:.0f} s")
        # A built-in recovery that recovered none of its cases is withdrawn, so the mode
        # shows up as unsolved (for the solving session and in the report).
        catalog = build_catalog(recovery)
        for mode in catalog["modes"]:
            solution = mode.get("solution")
            if (
                solution
                and solution["source"] == "baseline"
                and mode["attempted"]
                and not mode["recovered"]
            ):
                path = recovery / solution["file"]
                if path.is_file() and mode["id"] in path.read_text():
                    path.unlink()
                    rejected.add(mode["id"])
                    say(f"[recover] the built-in recovery did not work for {mode['id']}; withdrawn")
    return build_catalog(recovery)
