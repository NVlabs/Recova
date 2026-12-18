# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved recoveries: one small Python file per failure mode.

A solution file lives in ``<twin>/recovery/solutions/`` and looks like this::

    \"\"\"Why the failure happens and what the recovery does.\"\"\"

    MODE = "missed_grasp:teal_plate"       # or MODES = [...]; shell-style patterns are allowed
    SOURCE = "baseline"                    # who wrote it: "baseline" or "agent"
    DESCRIPTION = "One or two sentences for the report."

    def recover(env, case):
        env.retry_phase(case.phase)

`recover` gets the live `TwinEnvironment` in the failed state and a `Case`
(the failed phase, its object, the label and the measurements). It may only
command the robot. When it returns, the harness lets the scene rest and checks
the phase's goal; raising `MotionError` reports the attempt as failed.
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from .task import PRE_CARRY

__all__ = [
    "Solution",
    "baseline_applies",
    "load_solutions",
    "make_case",
    "match",
    "slug",
    "write_baseline",
]

# A recovery may only command the robot. This catches the obvious ways of moving objects
# or changing the physics directly; it is a guard against mistakes, not a sandbox.
FORBIDDEN = re.compile(
    r"\.q(pos|vel|acc)\s*\[[^\]]*\]\s*[-+*/]?=[^=]|\.q(pos|vel)\s*=[^=]|xfrc_applied|qfrc_applied|mocap_|"
    r"mj_setState|mj_resetData|mj_setKeyframe|\.restore\s*\(|eq_active|eq_data|body_mass|body_inertia|"
    r"geom_friction|geom_size|dof_frictionloss|dof_damping|actuator_(gainprm|biasprm|forcerange)|"
    r"opt\.(gravity|timestep)|\.snapshot\s*\("
)
LABEL_TEXT = {
    "missed_grasp": "the gripper closed without touching the {object}",
    "obstructed": "the gripper ran into the {blocker} before it reached the {object}",
    "failed_lift": "the gripper touched the {object} but did not lift it",
    "dropped": "the {object} was lifted and lost before the release",
    "not_released": "the {object} was carried but was still touching the gripper when the grasp was judged",
    "misplaced": "the {object} was released away from its place",
    "toppled": "the {object} was released in the wrong orientation",
}

BASELINE_TEMPLATE = '''# Written by the built-in recovery of digital_twin.autorecover (baseline).

"""{title}

Failure: {failure}. The {object_text} is still {state_text}, so the grasp the
demonstration recorded is still valid in the object's own frame.

Recovery: open the gripper, lift the arm clear, and run that one grasp of the
demonstration again with the approach, grasp and lift moved to where the
{object_text} is now. The carry blends back to the recorded path, so the object
is put down where the demonstration puts it, and the arm ends on the recorded
path so the demonstration continues.
"""

MODE = {mode!r}
SOURCE = "baseline"
TITLE = {skill_title!r}
INSTRUCTION = (
    "Open the gripper and lift clear. Align with the current position of the {object_text}, "
    "repeat the grasp, then return to the recorded path to place it."
)
DESCRIPTION = (
    "Re-run the recorded grasp of the {object_text}, moved to where the object is now "
    "(env.retry_phase)."
)


def recover(env, case):
    env.retry_phase(case.phase)
'''


@dataclass
class Solution:
    name: str
    path: Path
    modes: list
    description: str
    source: str
    digest: str
    recover: object = field(repr=False, default=None)
    doc: str = ""
    title: str = ""
    instruction: str = ""

    def matches(self, mode):
        return any(mode == pattern or fnmatch.fnmatchcase(mode, pattern) for pattern in self.modes)

    def exact(self, mode):
        return mode in self.modes


def slug(mode):
    """File-name form of a mode id: ``missed_grasp:teal_plate@shifted`` -> ``missed_grasp__teal_plate__shifted``."""
    return re.sub(r"[^a-z0-9_]+", "__", mode.lower()).strip("_")


def load_solutions(directory):
    """Every usable solution file in `directory`; files that fail to import are reported, not raised."""
    directory = Path(directory)
    solutions, problems = [], []
    for path in sorted(directory.glob("*.py")):
        text = path.read_text()
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        try:
            hit = FORBIDDEN.search(text)
            if hit:
                raise ValueError(
                    f"writes simulator state directly ({hit.group(0).strip()}); a recovery may only command the robot"
                )
            module = types.ModuleType(f"autorecover_solution_{path.stem}_{digest}")
            module.__file__ = str(path)
            exec(compile(text, str(path), "exec"), module.__dict__)  # noqa: S102 - the user's own solution files
            modes = getattr(module, "MODES", None) or [module.MODE]
            if isinstance(modes, str):
                modes = [modes]
            if not callable(getattr(module, "recover", None)):
                raise AttributeError("no recover(env, case) function")
        except Exception as error:  # noqa: BLE001 - a broken solution file must not stop the run
            problems.append({"file": path.name, "error": f"{type(error).__name__}: {error}"})
            continue
        solutions.append(
            Solution(
                name=path.stem,
                path=path,
                modes=[str(m) for m in modes],
                description=str(
                    getattr(module, "DESCRIPTION", "")
                    or (module.__doc__ or "").strip().split("\n")[0]
                ),
                source=str(getattr(module, "SOURCE", "agent")),
                digest=digest,
                recover=module.recover,
                doc=(module.__doc__ or "").strip(),
                title=str(getattr(module, "TITLE", "") or "").strip(),
                instruction=str(getattr(module, "INSTRUCTION", "") or "").strip(),
            )
        )
    return solutions, problems


def match(solutions, mode):
    """The solution for `mode`: an exact one first, an agent-written one before the baseline."""
    candidates = [s for s in solutions if s.matches(mode)]
    if not candidates:
        return None
    candidates.sort(key=lambda s: (not s.exact(mode), s.source == "baseline", s.name))
    return candidates[0]


def baseline_applies(label, state):
    """The built-in recovery re-runs the recorded grasp, so the object must still be graspable in place."""
    return label in PRE_CARRY and state in ("in_place", "shifted")


def describe_failure(label, object_name, blocker=None):
    text = LABEL_TEXT.get(label, label.replace("_", " "))
    return text.format(
        object=object_name.replace("_", " "),
        blocker=(blocker or "another object").replace("_", " "),
    )


def mode_title(mode):
    head, _, state = mode.partition("@")
    parts = head.split(":")
    label = parts[0].replace("_", " ").capitalize()
    title = f"{label}: {parts[1].replace('_', ' ')}" if len(parts) > 1 else label
    if len(parts) > 2:
        title += f", blocked by the {parts[2].replace('_', ' ')}"
    if state:
        title += f" (left {state.replace('_', ' ')})"
    return title


def baseline_title(mode, object_name):
    """Keep the built-in retry skills distinguishable when a grasp fails in different ways."""
    obj = object_name.replace("_", " ")
    label = mode.partition(":")[0]
    if label == "failed_lift":
        return f"Retry the {obj} lift"
    if label == "obstructed":
        return f"Reach around the obstruction for the {obj}"
    if mode.endswith("@shifted"):
        return f"Follow the shifted {obj}"
    return f"Retry the {obj} grasp"


def write_baseline(directory, mode, label, object_name, state, blocker=None):
    """Write the built-in recovery for `mode` as a solution file and return its path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug(mode)}.py"
    object_text = object_name.replace("_", " ")
    path.write_text(
        BASELINE_TEMPLATE.format(
            title=mode_title(mode),
            skill_title=baseline_title(mode, object_name),
            failure=describe_failure(label, object_name, blocker),
            object_text=object_text,
            state_text="where it started" if state == "in_place" else "in the rack, slightly moved",
            mode=mode,
        )
    )
    return path


def make_case(task, entry):
    """The `case` argument of `recover`: the failed phase plus what was measured."""
    return SimpleNamespace(
        id=entry["id"],
        trial=entry["trial"],
        phase=task.phases[entry["phase"]],
        object=entry["object"],
        mode=entry["mode"],
        label=entry["label"],
        state=entry["state"],
        blocker=entry.get("blocker"),
        metrics=entry.get("metrics", {}),
        perturbation=entry.get("perturbation", {}),
    )
