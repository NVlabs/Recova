# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sort the failure cases of all trials into failure modes (``recovery/failures.json``).

A case is one grasp of one trial that did not reach its goal, with the exact
state it left. A mode collects the cases that failed the same way on the same
object, e.g. ``missed_grasp:teal_plate``. The catalog also says, per mode,
which saved solution covers it and how many of its cases that solution has
recovered so far.
"""

from __future__ import annotations

from pathlib import Path

from ..storage import now, write_json
from . import CATALOG_FILENAME, SOLUTIONS_DIRNAME
from .solutions import describe_failure, load_solutions, match, mode_title, slug
from .trials import read_trials

__all__ = ["build_catalog"]

SOLVED_FRACTION = 0.6  # a mode counts as solved when this share of its cases is recovered


def build_catalog(recovery_dir, write=True):
    recovery_dir = Path(recovery_dir)
    trials = read_trials(recovery_dir)
    solutions, problems = load_solutions(recovery_dir / SOLUTIONS_DIRNAME)
    modes = {}
    for trial in trials:
        for case in trial.get("cases", []):
            mode = modes.setdefault(
                case["mode"],
                {
                    "id": case["mode"],
                    "slug": slug(case["mode"]),
                    "title": mode_title(case["mode"]),
                    "label": case["label"],
                    "object": case["object"],
                    "state": case["state"],
                    "blocker": case.get("blocker"),
                    "phase": case["phase"],
                    "what_happens": describe_failure(
                        case["label"], case["object"], case.get("blocker")
                    ),
                    "cases": [],
                },
            )
            tried = [a for a in case["attempts"]]
            mode["cases"].append(
                {
                    "id": case["id"],
                    "trial": case["trial"],
                    "perturbation": case["perturbation"].get("label"),
                    "kind": case["perturbation"].get("kind"),
                    "shift_mm": case["perturbation"].get("shift_mm"),
                    "yaw_deg": case["perturbation"].get("yaw_deg"),
                    "open": trial.get("blocked") == case["id"],
                    "resolved": bool(case["resolved"]),
                    "attempts": len(tried),
                    "last_attempt": tried[-1] if tried else None,
                }
            )
    entries = []
    for mode in modes.values():
        cases = mode["cases"]
        solution = match(solutions, mode["id"])
        attempted = [c for c in cases if c["attempts"]]
        recovered = [c for c in cases if c["resolved"]]
        smallest = min(cases, key=lambda c: (c["shift_mm"] or 0.0, abs(c["yaw_deg"] or 0.0)))
        if solution is None:
            status = "unsolved"
        elif not attempted:
            status = "untested"
        elif len(recovered) >= max(1, SOLVED_FRACTION * len(attempted)):
            status = "solved"
        elif recovered:
            status = "partial"
        else:
            status = "failing"
        mode.update(
            count=len(cases),
            trials=sorted({c["trial"] for c in cases}),
            open_cases=[c["id"] for c in cases if c["open"]],
            first_seen=smallest["perturbation"],
            solution=(
                {
                    "name": solution.name,
                    "file": f"{SOLUTIONS_DIRNAME}/{solution.path.name}",
                    "source": solution.source,
                    "description": solution.description,
                    "digest": solution.digest,
                }
                if solution
                else None
            ),
            attempted=len(attempted),
            recovered=len(recovered),
            status=status,
        )
        entries.append(mode)
    entries.sort(key=lambda m: (m["phase"], -m["count"], m["id"]))
    done = [t for t in trials if t.get("status") == "done"]
    catalog = {
        "written_at": now(),
        "trials": len(trials),
        "trials_done": len(done),
        "trials_invalid": [t["index"] for t in trials if t.get("status") == "invalid_layout"],
        "trials_error": [t["index"] for t in trials if t.get("status") == "error"],
        "open_loop_success": sum(1 for t in done if t["open_loop"]["success"]),
        "rollout_success": sum(1 for t in done if (t.get("rollout") or {}).get("success")),
        "blocked": {t["blocked"]: t["index"] for t in done if t.get("blocked")},
        "modes": entries,
        "solution_problems": problems,
    }
    if write:
        write_json(recovery_dir / CATALOG_FILENAME, catalog)
    return catalog
