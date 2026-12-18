# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The solving session writes recoveries for unsolved failure modes.

It reuses the build harness (digital_twin/autobuild): the same session driver,
guard hooks, lock and records, with its own playbook (RECOVERY_PLAYBOOK.md),
its own report schema and a guard that lets the session write only inside
``<twin>/recovery/``. The session's records are ``recovery/session.json``,
``report.json``, ``history.jsonl`` and ``work/`` (transcript, log, scratch).

What the session reports is not taken on trust: after it ends, the pipeline
runs every saved solution on the stuck trials again and the report shows those
results.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..autobuild import BUILD_DIRNAME, TWIN_ROOT
from ..autobuild.guard import Guard
from ..autobuild.orchestrate import RESUMABLE, _run_locked
from ..autobuild.providers import SessionSettings
from ..autobuild.recordings import manifest
from ..autobuild.twin import Twin, relative_to_root
from . import RECOVERY_DIRNAME, SOLUTIONS_DIRNAME
from .solutions import load_solutions

__all__ = ["DEFAULT_MAX_BUDGET_USD", "DEFAULT_MAX_TURNS", "RecoveryTwin", "SOLVE_SCHEMA", "solve"]

PLAYBOOK_PATH = Path(__file__).with_name("RECOVERY_PLAYBOOK.md")
DEFAULT_MAX_TURNS = 400
DEFAULT_MAX_BUDGET_USD = 80.0

SOLVE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "summary", "modes", "open_issues"],
    "properties": {
        "status": {
            "type": "string",
            "enum": ["completed", "partial", "failed"],
            "description": "completed: every mode you were given has a tested solution or a stated reason why not; partial: you ran out of budget; failed: nothing usable was written",
        },
        "summary": {
            "type": "string",
            "description": "Three to eight sentences a reviewer reads first, with numbers",
        },
        "modes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "mode",
                    "result",
                    "solution_file",
                    "cases_passed",
                    "cases_tried",
                    "notes",
                ],
                "properties": {
                    "mode": {"type": "string"},
                    "result": {
                        "type": "string",
                        "enum": ["solved", "partial", "unsolved", "not_attempted"],
                    },
                    "solution_file": {
                        "type": ["string", "null"],
                        "description": "Path relative to the component root, or null",
                    },
                    "cases_passed": {"type": "integer"},
                    "cases_tried": {"type": "integer"},
                    "notes": {
                        "type": "string",
                        "description": "What the recovery does, or why the mode could not be solved",
                    },
                },
            },
        },
        "open_issues": {"type": "array", "items": {"type": "string"}},
    },
}


@dataclass
class RecoveryTwin(Twin):
    """A twin whose session records live in ``recovery/`` instead of ``build/``."""

    @property
    def build_dir(self):
        return self.folder / RECOVERY_DIRNAME

    @property
    def lock_path(self):  # one lock per twin: the file the build harness checks
        return self.folder / BUILD_DIRNAME / "session.lock"


def _guard(twin, recording):
    recovery = twin.folder / RECOVERY_DIRNAME
    guard = Guard.for_output(
        recovery,
        recordings=[recording] if recording else [],
        extra_protected=[
            twin.folder,
            TWIN_ROOT / "digital_twin",
            TWIN_ROOT / "tests",
            TWIN_ROOT / "recover_digital_twin.sh",
        ],
    )
    guard.writable = [Path("/tmp").resolve(), guard.output]
    return guard


def _verify(report, twin, started_at, known_runs):
    """Problems with the session's report; the solutions themselves are re-tested by the pipeline."""
    if not isinstance(report, dict):
        return ["no structured report was returned"]
    problems = []
    solutions_dir = twin.folder / RECOVERY_DIRNAME / SOLUTIONS_DIRNAME
    for entry in report.get("modes", []):
        name = entry.get("solution_file")
        # The session may give the path from the component root, the twin folder or the recovery folder.
        places = (TWIN_ROOT, twin.folder, twin.folder / RECOVERY_DIRNAME, solutions_dir)
        if name and not any((place / name).is_file() for place in places):
            problems.append(f"reported solution file {name} does not exist")
    _, broken = load_solutions(solutions_dir)
    problems += [f"solution file {item['file']} does not load: {item['error']}" for item in broken]
    return problems


def solve_prompt(twin, catalog, modes, try_limit):
    folder = relative_to_root(twin.folder)
    lines = [
        "# Task: write recoveries for the unsolved failure modes of one twin",
        "",
        f"- Twin folder: `{folder}` (read-only)",
        f"- Recovery folder (yours): `{folder}/recovery`; solution files go to `{folder}/recovery/solutions/`, scratch to `{folder}/recovery/work/`",
        f"- Layouts tried so far: {catalog['trials_done']}; the task succeeds with the recorded actions in {catalog['open_loop_success']} and with the saved recoveries in {catalog['rollout_success']}",
        f"- Budget: about {try_limit} `try` runs per failure mode",
        "",
        "Failure modes to solve, most frequent first (`open` = trials currently stuck at this failure):",
        "",
        "| mode | cases | open | what happens | built-in recovery |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mode in modes:
        tried = [c for c in mode["cases"] if c["last_attempt"]]
        baseline = (
            f"tried, failed: {tried[0]['last_attempt']['reason']}" if tried else "does not apply"
        )
        lines.append(
            f"| `{mode['id']}` | {mode['count']} | {len(mode['open_cases'])} | {mode['what_happens']} | {baseline} |"
        )
    solved = [m for m in catalog["modes"] if m["status"] == "solved"]
    if solved:
        lines += [
            "",
            "Already solved (leave these alone unless a change of yours needs them): "
            + ", ".join(f"`{m['id']}`" for m in solved),
        ]
    lines += [
        "",
        "Follow the playbook in your instructions: look at a case, form one hypothesis, write the solution file, "
        "`try` it on a few cases, look at the result sheets, revise, then `try` it on every case of the mode. "
        "Work through the modes in the order given and move on when a mode is solved or clearly out of reach. "
        "Finish by returning the structured report. Do not ask questions; nobody is watching.",
    ]
    return "\n".join(lines)


def continue_prompt(twin):
    folder = relative_to_root(twin.folder)
    return (
        "# Task: continue writing recoveries for this twin\n\n"
        f"- Twin folder: `{folder}`; recovery folder: `{folder}/recovery`\n\n"
        f"The earlier session stopped before it finished. Run `python -m digital_twin.autorecover modes --twin {folder}` "
        "to see which failure modes are still unsolved, read the solution files that exist, and carry on following the playbook. "
        "Finish by returning the structured report. Do not ask questions; nobody is watching."
    )


AGENT_STATUSES = ("unsolved", "failing", "partial")


def targets(catalog, limit):
    targets = [m for m in catalog["modes"] if m["status"] in AGENT_STATUSES and m["open_cases"]]
    targets.sort(key=lambda m: (-len(m["open_cases"]), -m["count"], m["id"]))
    return targets[:limit]


def solve(twin_folder, catalog, modes, args):
    """Run the solving session; returns the harness exit code (0 done, 2 stopped or unverified, 3 session error)."""
    twin = RecoveryTwin(Path(twin_folder).resolve())
    session_id = (twin.session() or {}).get("session_id")
    provider = getattr(args, "provider", "claude")
    resume = None
    if (
        provider == "claude"
        and getattr(args, "continue_", False)
        and session_id
        and (twin.session() or {}).get("settings", {}).get("provider", "claude") == "claude"
    ):
        from ..autobuild.session import session_exists

        if session_exists(session_id):
            resume = session_id
    recording = twin.recording()
    expected = manifest(recording) if recording and recording.is_dir() else None
    budget = args.max_budget_usd
    settings = SessionSettings(
        model=args.model,
        stage="recover",
        provider=provider,
        agent_command=getattr(args, "agent_command", None),
        effort=args.effort,
        max_turns=args.max_turns,
        max_budget_usd=None if budget is not None and budget <= 0 else budget,
        fallback_model=getattr(args, "fallback_model", None),
        resume=resume,
        permission_mode=args.permission_mode,
    )
    twin.acquire_lock("recover")
    twin.update_session(
        kind="recover",
        status="running",
        settings=settings.as_dict(),
        modes=[m["id"] for m in modes],
        **({} if resume else {"session_cost_total_usd": None}),
    )
    prompt = continue_prompt(twin) if resume else solve_prompt(twin, catalog, modes, args.try_limit)
    folder = relative_to_root(twin.folder)
    return _run_locked(
        twin,
        "recover",
        prompt,
        settings,
        _guard(twin, recording),
        [],
        args.quiet,
        recording=recording,
        expected=expected,
        playbook_text=PLAYBOOK_PATH.read_text(),
        output_schema=SOLVE_SCHEMA,
        verify=_verify,
        discover=lambda twin, started_at: [],
        hints=lambda folder_, status, run_directory: (
            [f"resume it:  ./recover_digital_twin.sh --twin {folder} --continue"]
            if status in RESUMABLE
            else []
        ),
    )
