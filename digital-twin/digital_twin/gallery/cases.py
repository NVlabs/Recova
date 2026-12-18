# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover the exact failed branch and its successful continuation from a trial."""

from __future__ import annotations

import ast
import hashlib
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from ..autorecover.solutions import baseline_title, mode_title
from ..autorecover.trials import read_trials, trial_dir
from ..storage import read_json, safe_file


def examples(recovery, per_mode=1):
    """Show every working controller. Limit repeat examples of one mode, never skill count."""
    used = Counter()
    for trial in read_trials(recovery):
        if trial.get("status") != "done":
            continue
        for case in trial["cases"]:
            if not case.get("resolved"):
                continue
            attempt = next((a for a in reversed(case["attempts"]) if a["ok"]), None)
            if attempt is None:
                raise ValueError(f"No successful attempt for {case['id']}")
            group = (attempt["solution"], case["mode"])
            if per_mode and used[group] >= per_mode:
                continue
            used[group] += 1
            yield trial, case, attempt


def _legacy_text(root, attempt):
    """Older logs carry only a digest. Never execute a solution to read its display text."""
    try:
        path = safe_file(root / "solutions", attempt["solution"] + ".py")
        text = path.read_text()
        if hashlib.sha256(text.encode()).hexdigest()[:16] != attempt["digest"]:
            return {}
        out = {}
        for line in ast.parse(text).body:
            if isinstance(line, ast.Assign) and isinstance(line.value, ast.Constant):
                name = getattr(line.targets[0], "id", "")
                if name in ("TITLE", "INSTRUCTION", "DESCRIPTION") and isinstance(
                    line.value.value, str
                ):
                    out[name] = line.value.value.strip()
        return out
    except (FileNotFoundError, SyntaxError, UnicodeError):
        return {}


def _case_name(mode, obj):
    label, _, rest = mode.partition(":")
    subject = obj[:1].upper() + obj[1:]
    blocker = rest.partition("@")[0].partition(":")[2].replace("_", " ")
    phrase = {
        "failed_lift": f"{subject} stayed in place during lift",
        "missed_grasp": f"Gripper missed the {obj}",
        "obstructed": f"{blocker.capitalize() or 'Obstacle'} blocked the {obj}",
        "toppled": f"{subject} tipped over",
        "misplaced": f"{subject} landed off target",
        "dropped": f"{subject} slipped from the gripper",
        "not_released": f"{subject} stuck in the gripper",
    }.get(label, mode_title(mode))
    if mode.endswith("@shifted"):
        phrase += " · shifted"
    elif mode.endswith("@in_place"):
        phrase += " · in place"
    return phrase


def labels(root, case, attempt, arm):
    obj = case["object"].replace("_", " ")
    solution = attempt["solution"]
    prior = {} if attempt.get("instruction") else _legacy_text(root, attempt)
    title = attempt.get("title") or prior.get("TITLE")
    instruction = attempt.get("instruction") or prior.get("INSTRUCTION")
    if attempt.get("source") == "baseline" and not instruction:
        title = title or baseline_title(case["mode"], obj)
        instruction = (
            f"Open the {arm} gripper, lift clear and line up with the {obj} in its new position. "
            "Repeat the grasp and carry it back to the recorded placement."
        )
    if not title:
        title = solution.replace("_", " ").strip().capitalize()
    instruction = instruction or prior.get("DESCRIPTION")
    if not instruction:
        instruction = f"Use the {arm} arm to return the {obj} to its recorded placement."
    name = _case_name(case["mode"], obj)
    return dict(skill=solution, case=case["id"], title=title, instruction=instruction, name=name)


def _part(path, start, end, *, before):
    with np.load(path, allow_pickle=False) as h:
        t = h["times"]
        mask = ((t >= start) & (t < end - 1e-8)) if before else ((t > start + 1e-8) & (t <= end))
        return t[mask], h["qpos"][mask]


def branch(recovery, model, trial, case, attempt, phase):
    """Never splice the failed open-loop continuation into a recovery trajectory."""
    folder = trial_dir(recovery, trial["index"])
    start, end = attempt["start_s"], attempt["end_s"]
    if (
        not attempt["ok"]
        or not case["resolved"]
        or end <= start
        or abs(start - case["found_at_s"]) > 0.001
    ):
        raise ValueError(f"Unverified recovery or mismatched clock for {case['id']}")
    segment = next((s for s in trial["segments"] if s["index"] == attempt["segment"]), None)
    if not segment:
        raise ValueError(f"Missing recovery segment for {case['id']}")
    # This can be a later checkpoint in a trial that already had another recovery.
    prior = safe_file(folder, case["log"])
    continuation = safe_file(folder, segment["log"])
    lead = max(4.0, phase["check_s"] - phase["close_s"] + 2.0)
    a, qa = _part(prior, start - lead, start, before=True)
    b, qb = _part(continuation, start, end, before=False)
    if not len(a) or not len(b) or end - b[-1] > 0.106:
        raise ValueError(f"Missing states around {case['id']}")
    data = mj.MjData(model)
    with np.load(safe_file(folder, case["snapshot"]), allow_pickle=False) as h:
        mj.mj_setState(model, data, h["state"], int(h["state_spec"].item()))
    if abs(data.time - start) > 0.001:
        raise ValueError(f"Snapshot time mismatch for {case['id']}")
    times = np.r_[a, start, b]
    if np.diff(times).min() <= 0 or np.diff(times).max() > 0.106:
        raise ValueError(f"Gap in saved states for {case['id']}")
    poses = np.concatenate([qa, data.qpos[None, :], qb])
    return times - times[0], poses, start - times[0]


def render_cases(gallery, renderer, recovery, per_mode, *, already=None):
    recovery = Path(recovery)
    phases = read_json(recovery / "task.json")["phases"]
    if already is None:
        already = set()
    for trial, case, attempt in examples(recovery, per_mode):
        if case["id"] in already:
            continue
        phase = phases[case["phase"]]
        info = labels(recovery, case, attempt, phase["arm"])
        gallery.publish("Rendering recovery · " + info["title"])
        times, poses, split = branch(recovery, renderer.model, trial, case, attempt, phase)
        failure, repair = renderer.clips(
            case["id"], times, poses, focus=case["object"], split=split
        )
        gallery.pair(**info, failure=failure, repair=repair)
        already.add(case["id"])
    return already
