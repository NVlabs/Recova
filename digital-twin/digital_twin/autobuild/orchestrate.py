# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The build / improve / continue / rerun / status flows behind build_digital_twin.sh."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..config import load_config
from ..storage import now, read_json, write_json
from . import RUNS_DIR, TASKS_DIR, TWIN_ROOT
from .defaults import DEFAULT_PERMISSION_MODE, EXIT_FAILED, EXIT_OK, EXIT_SESSION_ERROR, EXIT_USAGE
from .guard import Guard, inventory, inventory_changes
from .headless import run_headless, stderr_progress
from .playbook import REPORT_SCHEMA, build_prompt, continue_prompt, improve_prompt, playbook
from .recordings import (
    changed_files,
    check_episode,
    link_into_data,
    link_known_recordings,
    manifest,
    summarize,
)
from .twin import (
    Twin,
    default_output,
    from_root,
    is_run_dir,
    portable_path,
    relative_to_root,
    resolve_twin,
    run_recording_name,
    run_state,
)

FINISHED = "waiting_for_feedback"
STOPPED_STATUS = {
    "error_max_budget_usd": "stopped_budget",
    "error_max_turns": "stopped_turns",
    "error_max_structured_output_retries": "stopped_no_report",
    "interrupted": "interrupted",
}
RESUMABLE = {"stopped_budget", "stopped_turns", "stopped_no_report", "interrupted", "running"}


_ROOT_PATTERN = re.compile(re.escape(str(TWIN_ROOT.resolve())) + r"(?=[\s'\"`,;:)\]]|$)")


def _portable(value):
    """Component-internal absolute paths in agent output, spelled relative to the root; the
    home directory (a denied write outside the component) is spelled `~`."""
    prefix = str(TWIN_ROOT.resolve()) + "/"
    if isinstance(value, str):
        value = _ROOT_PATTERN.sub(".", value.replace(prefix, ""))
        return value.replace(str(Path.home()), "~")
    if isinstance(value, list):
        return [_portable(v) for v in value]
    if isinstance(value, dict):
        return {k: _portable(v) for k, v in value.items()}
    return value


def _git_changes():
    """Paths changed in the repository (for the session record)."""
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", "."],
            cwd=TWIN_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode:
        return None
    return [line[3:] for line in completed.stdout.splitlines() if line.strip()]


# ------------------------------------------------------------------ preflight


def check_output_folder(output):
    """Refuse output folders that would unprotect accepted twins or land in data folders."""
    output = Path(output).resolve()
    tasks = TASKS_DIR.resolve()
    if output == tasks or output.parent == tasks:
        raise ValueError(
            "--output must name a task folder two levels below tasks/, e.g. "
            f"tasks/<task>/<episode-id>, not {relative_to_root(output)}"
        )
    for root in (RUNS_DIR, TWIN_ROOT / "data", TWIN_ROOT / "scenes", TWIN_ROOT / "digital_twin"):
        resolved = root.resolve()
        if output == resolved or resolved in output.parents:
            raise ValueError(f"--output cannot lie inside {relative_to_root(resolved)}")
    if output.is_dir():
        for config in output.rglob("config.json"):
            if config.parent != output and "build" not in config.relative_to(output).parts:
                raise ValueError(
                    f"--output contains another twin ({relative_to_root(config.parent)}); "
                    "choose an empty folder"
                )
    return output


def check_template(template):
    """Resolve --template and make sure it is a valid twin whose recording is available."""
    if not template:
        return None
    twin = Twin(from_root(template))
    if not twin.exists():
        raise FileNotFoundError(f"--template {template} has no config.json")
    error = twin.config_error()
    if error:
        raise ValueError(f"--template {template} does not validate: {error}")
    recording = twin.recording()
    if recording is None or not recording.is_dir():
        raise FileNotFoundError(
            f"--template {template} replays {recording}, which is not available; link that "
            "recording into data/recordings first (see data/README.md)"
        )
    return relative_to_root(twin.folder)


def _settings(args, resume=None):
    from .providers import SessionSettings

    budget = args.max_budget_usd
    return SessionSettings(
        model=args.model,
        provider=getattr(args, "provider", "claude"),
        agent_command=getattr(args, "agent_command", None),
        renderer=getattr(args, "renderer", None),
        blender=str(args.blender) if getattr(args, "blender", None) else None,
        device=getattr(args, "device", None),
        effort=args.effort,
        max_turns=args.max_turns,
        max_budget_usd=None if budget is not None and budget <= 0 else budget,
        fallback_model=args.fallback_model,
        resume=resume,
        permission_mode=getattr(args, "permission_mode", DEFAULT_PERMISSION_MODE),
    )


# --------------------------------------------------------------- verification


def check_run(run_path, twin, started_at=None, label=None, known_runs=()):
    """Problems with a run folder the agent reported for `twin` (empty when it is sound).

    A run must have been created during the session, unless the twin already
    knows it (an improvement that needs no new replay may keep the previous run).
    """
    label = label or relative_to_root(run_path)
    if not is_run_dir(run_path):
        return [f"run_directory {label} is not a run folder"]
    problems = []
    allowed = [RUNS_DIR.resolve()]
    try:
        allowed.append(Path(load_config(twin.config).output_dir).resolve())
    except Exception:  # noqa: BLE001 - a broken config is reported elsewhere
        pass
    if not any(run_path == root or root in run_path.parents for root in allowed):
        problems.append(f"run_directory {label} is outside runs/")
    state = run_state(run_path) or {}
    if state.get("status") != FINISHED:
        problems.append(
            f"run_directory {label} did not finish its replay (status {state.get('status')})"
        )
    if not (run_path / "round_001" / "replay_result.json").is_file():
        problems.append(f"run_directory {label} has no completed replay round")
    known = relative_to_root(run_path) in {relative_to_root(from_root(r)) for r in known_runs}
    if started_at and state.get("created_at") and state["created_at"] < started_at and not known:
        problems.append(f"run_directory {label} predates this session")
    name = twin.recording_name()
    replayed = run_recording_name(run_path)
    if name and replayed and replayed != name:
        problems.append(f"run_directory {label} replays {replayed}, not {name}")
    return problems


def verify_report(report, twin, started_at=None, known_runs=None):
    """Check the paths the agent reported; return a list of problems.

    `known_runs` are the runs recorded before the session (a resumed
    improvement may keep its previous run); when None they are read from the
    twin's session record.
    """
    if not isinstance(report, dict):
        return ["no structured report was returned"]
    if known_runs is None:
        known_runs = list((twin.session() or {}).get("runs", []))
    problems = []
    folder = from_root(report.get("task_folder") or "")
    if folder != twin.folder.resolve():
        problems.append(
            f"report task_folder {report.get('task_folder')!r} differs from {relative_to_root(twin.folder)}"
        )
    error = twin.config_error()
    if error:
        problems.append(f"config.json does not validate: {error}")
    run = report.get("run_directory")
    if run:
        problems += check_run(from_root(run), twin, started_at, label=run, known_runs=known_runs)
    elif report.get("status") != "failed":
        problems.append("status is not failed but no run_directory was reported")
    return problems


def discover_runs(twin, started_at=None):
    """Finished runs of this twin's recording created since `started_at` (oldest first)."""
    found = []
    if not RUNS_DIR.is_dir():
        return found
    name = twin.recording_name()
    for run in sorted(RUNS_DIR.iterdir()):
        if not is_run_dir(run):
            continue
        state = run_state(run) or {}
        if started_at and (state.get("created_at") or "") < started_at:
            continue
        if name and run_recording_name(run) != name:
            continue
        if state.get("status") != FINISHED:
            continue
        found.append(relative_to_root(run))
    return found


def _monitor_feedback(twin):
    """Feedback typed into the monitor for the twin's latest run (oldest first)."""
    run = twin.latest_run()
    if run is None:
        return []
    path = run / "review_feedback.json"
    if not path.is_file():
        return []
    entries = read_json(path)
    return [
        {
            "text": item.get("text", ""),
            "created_at": item.get("created_at"),
            "base_round": item.get("base_round"),
            "request_id": item.get("request_id"),
            "run": relative_to_root(run),
        }
        for item in entries
        if isinstance(item, dict) and item.get("text")
    ]


# ------------------------------------------------------------------- outcome


def _stored_result(result):
    """The session result as stored in session.json: portable paths, no raw tool inputs."""
    data = result.as_dict()
    data["result_text"] = _portable(data.get("result_text"))
    data["structured_output"] = _portable(data.get("structured_output"))
    data["errors"] = _portable(data.get("errors"))
    data["failure"] = _portable(data.get("failure"))
    denials = []
    for denial in data.get("permission_denials") or []:
        if not isinstance(denial, dict):
            continue
        tool_input = denial.get("tool_input")
        summary = _portable(json.dumps(tool_input, default=str)) if tool_input else None
        denials.append(
            {
                "tool_name": denial.get("tool_name"),
                "tool_use_id": denial.get("tool_use_id"),
                "summary": summary[:200] if summary else None,
            }
        )
    data["permission_denials"] = denials
    return data


def finish(twin, result, kind, *, started_at, instruction=None, recording=None, expected=None,
           inventory_before=None, guard=None, verify=None, discover=None, hints=None,
           known_runs=None, confirm=None):  # fmt: skip
    """Persist the session outcome, verify what it left behind, print a summary; return the exit code.

    `verify(report, twin, started_at, known_runs)` and `discover(twin, started_at)`
    default to the replay-run checks. `hints(folder,
    status, run_directory)` returns the follow-up commands to print. A report
    with verification problems is recorded with status `unverified` (its own
    claim kept as `reported_status`) and the exit code is 2.
    """
    result.structured_output = _portable(result.structured_output)
    result.result_text = _portable(result.result_text)
    report = result.structured_output
    problems, modified, integrity, discovered = [], [], [], []
    try:
        problems = list((verify or verify_report)(report, twin, started_at, known_runs))
        if recording and expected:
            modified = changed_files(recording, expected)
            if modified:
                problems.append(
                    f"recording files changed during the session: {', '.join(modified)}"
                )
        if inventory_before is not None and guard is not None:
            integrity = inventory_changes(inventory_before, inventory(guard))
            if integrity:
                shown = ", ".join(integrity[:10]) + (" ..." if len(integrity) > 10 else "")
                problems.append(f"protected files changed during the session: {shown}")
        discovered = (discover or discover_runs)(twin, started_at)
        if confirm and report and not problems:
            problems += list(confirm(report, twin))
    except Exception as error:  # noqa: BLE001 - the outcome must be recorded either way
        problems.append(f"verification could not run: {type(error).__name__}: {error}")
    reported_status = report.get("status") if report else None
    status = reported_status or STOPPED_STATUS.get(result.subtype or "", "failed")
    if not report and result.failure == "interrupted":
        status = "interrupted"
    if report and problems:
        status = "unverified"
    if report:
        report = dict(report)
        if report.get("config") and not from_root(report["config"]).is_file() and twin.exists():
            report["config"] = relative_to_root(twin.config)
        report.update(
            status=status,
            reported_status=reported_status,
            session_id=result.session_id,
            kind=kind,
            finished_at=now(),
            verification_problems=problems,
        )
        twin.save_report(report)
    if result.result_text and not twin.report_markdown.is_file():
        twin.report_markdown.write_text(result.result_text + "\n")
    run_directory = (report or {}).get("run_directory") or (discovered[-1] if discovered else None)
    session = twin.session() or {}
    runs = list(session.get("runs", []))
    for run in [*discovered, run_directory]:
        if run and run not in runs:
            runs.append(run)
    # The CLI reports the whole conversation's cost; a resumed session's own share is the delta.
    total = result.total_cost_usd
    previous_total = session.get("session_cost_total_usd")
    same_session = session.get("session_id") == result.session_id and previous_total is not None
    cost = (total - previous_total) if (total is not None and same_session) else total
    twin.update_session(
        kind=kind,
        status=status,
        session_id=result.session_id or session.get("session_id"),
        last_result=_stored_result(result),
        runs=runs,
        latest_run=run_directory or session.get("latest_run"),
        session_cost_total_usd=total if total is not None else previous_total,
        repository_changes=[
            change
            for change in (_git_changes() or [])
            if not change.startswith(relative_to_root(twin.folder))
        ],
        verification_problems=problems,
        recording_modified=modified,
        integrity_changes=integrity,
    )
    twin.append_history(
        {
            "kind": kind,
            "instruction": instruction,
            "status": status,
            "reported_status": reported_status,
            "session_id": result.session_id,
            "subtype": result.subtype,
            "turns": result.num_turns,
            "cost_usd": cost,
            "session_cost_total_usd": total,
            "duration_s": result.duration_s,
            "run_directory": run_directory,
            "problems": problems,
        }
    )
    alignment = None
    if kind in {"build", "improve", "continue"}:
        from ..grounding.hooks import finalize as finalize_alignment

        alignment = finalize_alignment(twin, run_directory, kind=kind)
        if alignment:
            twin.update_session(alignment=alignment)
    folder = relative_to_root(twin.folder)
    _print_summary(
        twin, result, status, run_directory, problems, cost,
        (hints or build_hints)(folder, status, run_directory), reported_status,
        alignment=alignment,
    )  # fmt: skip
    if result.is_error and not report and status not in RESUMABLE:
        return EXIT_SESSION_ERROR
    if status == "failed" or status in RESUMABLE or problems:
        return EXIT_FAILED
    return EXIT_OK


def build_hints(folder, status, run_directory):
    """Follow-up commands printed after a build or improve session."""
    hints = []
    if status in RESUMABLE:
        hints.append(f"resume it:          ./build_digital_twin.sh --twin {folder} --continue")
    if run_directory:
        hints.append(f"serve the monitor:  ./serve_digital_twin.sh --twin {folder}")
        hints.append(f"alignment curve:    ./build_digital_twin.sh --twin {folder} --curve")
    hints.append(f'improve it:         ./build_digital_twin.sh --twin {folder} --instruction "..."')
    return hints


def _print_summary(
    twin, result, status, run_directory, problems, cost, hints=(), reported_status=None,
    alignment=None,
):  # fmt: skip
    cost_text = f"${cost:.2f}" if cost is not None else "n/a"
    folder = relative_to_root(twin.folder)
    print()
    print("=" * 72)
    print(f"twin:        {folder}")
    print(
        f"status:      {status}  (session {result.subtype}, {result.num_turns} turns, "
        f"{cost_text}, {result.duration_s:.0f}s)"
    )
    if reported_status and reported_status != status:
        print(f"reported:    {reported_status} (not verified, see problems)")
    print(f"run:         {run_directory or 'none'}")
    print(
        f"report:      {relative_to_root(twin.report_markdown)} / {relative_to_root(twin.report_path)}"
    )
    print(f"session id:  {result.session_id or 'unknown'}")
    if problems:
        print("problems:")
        for problem in problems:
            print(f"  - {problem}")
    if result.failure:
        print(f"failure:     {result.failure}")
    if alignment:
        from ..grounding.curve import history, render_markdown
        from ..grounding.scorecard import thresholds

        print(
            "alignment curve (static position mm / phase displacement mm / EE RMS mm per iteration):"
        )
        for line in render_markdown(history(twin.folder), thresholds(twin.folder)).splitlines():
            if line.strip():
                print("  " + line)
        print(
            f"  curve image: {relative_to_root(twin.build_dir / 'alignment' / 'alignment_curve.png')}"
        )
    if hints:
        print()
        for hint in hints:
            print(hint)
    print("=" * 72)


def _archive_previous(twin):
    """Move the previous build's records aside before building again into the same folder."""
    stamp = now().replace(":", "").replace("-", "")[:15]
    archive = twin.build_dir / "previous" / stamp
    moved = []
    for path in (twin.report_path, twin.report_markdown, twin.session_path):
        if path.is_file():
            archive.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(archive / path.name))
            moved.append(path.name)
    if moved:
        twin.append_history(
            {"kind": "overwrite", "archived": relative_to_root(archive), "files": moved}
        )


def _run_locked(twin, kind, prompt, settings, guard, add_dirs, quiet, *, instruction=None,
                recording=None, expected=None, playbook_text=None, output_schema=None,
                verify=None, discover=None, hints=None, confirm=None):  # fmt: skip
    from .providers import run_session

    twin.acquire_lock(kind)
    try:
        started_at = now()
        session_before = twin.session() or {}  # the session may rewrite its own record
        inventory_before = inventory(guard)
        twin.work_dir.mkdir(parents=True, exist_ok=True)
        result = run_session(
            prompt,
            settings=settings,
            guard=guard,
            playbook_text=playbook() if playbook_text is None else playbook_text,
            output_schema=REPORT_SCHEMA if output_schema is None else output_schema,
            transcript_path=twin.work_dir / "transcript.jsonl",
            log_path=twin.work_dir / "session.log",
            add_dirs=add_dirs,
            on_session_id=lambda session_id: twin.update_session(session_id=session_id),
            quiet=quiet,
        )
        return finish(
            twin,
            result,
            kind,
            started_at=started_at,
            instruction=instruction,
            recording=recording,
            expected=expected,
            inventory_before=inventory_before,
            guard=guard,
            verify=verify,
            discover=discover,
            hints=hints,
            known_runs=list(session_before.get("runs", [])),
            confirm=confirm,
        )
    finally:
        twin.release_lock()


def _add_dirs_for(recording):
    """Directories outside the component the session must be allowed to read."""
    if recording is None:
        return []
    root = Path(recording).resolve().parent.parent
    if root == TWIN_ROOT.resolve() or root.is_relative_to(TWIN_ROOT.resolve()):
        return []
    return [root]


# --------------------------------------------------------------------- flows


def build(args):
    episode = check_episode(args.recording)
    linked, canonical = [], episode
    if not args.no_link:
        canonical = link_into_data(episode)
        root = from_root(args.recordings_root) if args.recordings_root else episode.parent.parent
        # Session records stay free of machine-local paths; the symlinks hold the sources.
        linked = [
            {"recording": item["recording"], "status": item["status"]}
            for item in link_known_recordings(root)
        ]
    template = check_template(args.template)
    output = check_output_folder(
        from_root(args.output) if args.output else default_output(canonical)
    )
    twin = Twin(output)
    if twin.exists() or twin.session():
        if not args.overwrite:
            print(
                f"{relative_to_root(output)} already holds a twin. Use --instruction to improve it, "
                "--continue to resume its session, --rerun to replay it, or --overwrite to build again.",
                file=sys.stderr,
            )
            return EXIT_USAGE
        _archive_previous(twin)
    twin.acquire_lock("build")  # before any record is written; _run_locked re-takes it
    twin.work_dir.mkdir(parents=True, exist_ok=True)
    expected = manifest(episode)
    write_json(
        twin.manifest_path,
        {"recording": portable_path(canonical), "hashed_at": now(), "files": expected},
    )
    summary = summarize(canonical)
    write_json(twin.work_dir / "recording_summary.json", summary)
    settings = _settings(args)
    twin.save_session(
        {
            "kind": "build",
            "status": "running",
            "created_at": now(),
            "recording": portable_path(canonical),
            "linked_recordings": linked,
            "output": relative_to_root(output),
            "template": template,
            "settings": settings.as_dict(),
            "max_rounds": args.max_rounds,
            "runs": [],
        }
    )
    digest = {k: v for k, v in summary.items() if k not in {"frames", "cameras"}}
    prompt = build_prompt(
        canonical,
        output,
        args.max_rounds,
        template=template,
        notes=args.notes,
        summary=json.dumps(digest, indent=1),
    )
    raw_root = episode.parent.parent
    guard = Guard.for_output(output, recordings=[episode, canonical], extra_protected=[raw_root])
    return _run_locked(
        twin, "build", prompt, settings, guard, _add_dirs_for(episode), args.quiet,
        recording=episode, expected=expected,
    )  # fmt: skip


def improve(args):
    twin = resolve_twin(args.twin)
    session = twin.session() or {}
    instruction = (args.instruction or "").strip() or None
    feedback = _monitor_feedback(twin) if args.from_monitor else []
    if args.from_monitor and not feedback:
        raise ValueError(
            f"{relative_to_root(twin.folder)} has no feedback saved from the monitor for its latest run"
        )
    continuing = bool(args.continue_) or (not instruction and not feedback)
    if continuing and not session.get("session_id") and not twin.exists():
        raise ValueError(
            f"{relative_to_root(twin.folder)} has nothing to continue: no session and no config.json"
        )
    if not continuing and not twin.exists():
        raise ValueError(
            f"{relative_to_root(twin.folder)} has no config.json; build it first or use --continue"
        )
    resume = None
    if (
        not args.fresh
        and session.get("session_id")
        and getattr(args, "provider", "claude") == "claude"
        and session.get("settings", {}).get("provider", "claude") == "claude"
    ):
        from .session import session_exists

        if session_exists(session["session_id"]):
            resume = session["session_id"]
        else:
            print(
                f"previous session {session['session_id']} is not on this machine; starting fresh",
                file=sys.stderr,
            )
    recording = twin.recording()
    expected = None
    if recording and recording.is_dir():
        expected = manifest(recording)
        saved = read_json(twin.manifest_path) if twin.manifest_path.is_file() else None
        if saved and saved.get("files") and saved["files"] != expected:
            changed = sorted(
                n
                for n in set(saved["files"]) | set(expected)
                if saved["files"].get(n) != expected.get(n)
            )
            print(
                f"note: the recording changed since the last session ({', '.join(changed[:6])}"
                f"{' ...' if len(changed) > 6 else ''}); the new content is the baseline now",
                file=sys.stderr,
            )
            twin.update_session(recording_changed_before_session=changed)
        write_json(
            twin.manifest_path,
            {
                "recording": twin.recording_portable() or portable_path(recording),
                "hashed_at": now(),
                "files": expected,
            },
        )
    settings = _settings(args, resume=resume)
    kind = "continue" if continuing else "improve"
    twin.acquire_lock(kind)  # before any record is written; _run_locked re-takes it
    twin.update_session(
        kind=kind,
        status="running",
        settings=settings.as_dict(),
        instruction=instruction,
        max_rounds=args.max_rounds,
    )
    previous = twin.report()
    previous_json = json.dumps(previous, indent=1) if previous else None
    run_directory = twin.latest_run()
    if continuing:
        prompt = continue_prompt(
            twin,
            previous=previous_json,
            run_directory=run_directory,
            reason=session.get("status"),
            config_error=twin.config_error(),
            max_rounds=args.max_rounds,
        )
        instruction_text = None
    else:
        feedback_text = "\n".join(f"- {entry['text']}" for entry in feedback) if feedback else None
        instruction_text = instruction or feedback_text
        prompt = improve_prompt(
            twin,
            instruction_text,
            args.max_rounds,
            previous=previous_json,
            run_directory=run_directory,
            feedback_entries=feedback,
            config_error=twin.config_error(),
        )
    guard = Guard.for_output(
        twin.folder,
        recordings=[recording] if recording else [],
        extra_protected=[recording.resolve().parent.parent] if recording else [],
    )
    return _run_locked(
        twin, kind, prompt, settings, guard, _add_dirs_for(recording), args.quiet,
        instruction=instruction_text, recording=recording, expected=expected,
    )  # fmt: skip


def rerun(args):
    twin = resolve_twin(args.twin)
    if not twin.exists():
        raise FileNotFoundError(
            f"{relative_to_root(twin.folder)} has no config.json; build it first"
        )
    error = twin.config_error()
    if error:
        raise ValueError(f"{relative_to_root(twin.config)} does not validate: {error}")
    result = run_headless(
        twin.config,
        runs_dir=args.runs or RUNS_DIR,
        progress=stderr_progress,
        renderer=getattr(args, "renderer", None),
        blender=getattr(args, "blender", None),
        device=getattr(args, "device", None),
    )
    run = relative_to_root(result["run_directory"])
    session = twin.session() or {}
    runs = list(session.get("runs", []))
    if run not in runs:
        runs.append(run)
    twin.update_session(
        latest_run=run if result["completed"] else session.get("latest_run"),
        runs=runs,
        last_rerun=result,
    )
    twin.append_history(
        {
            "kind": "rerun",
            "status": result["status"],
            "run_directory": run,
            "error": result["error"],
        }
    )
    print(json.dumps({**result, "run_directory": run}, indent=1))
    if result["completed"]:
        print(
            f"\nserve the monitor:  ./serve_digital_twin.sh --twin {relative_to_root(twin.folder)}"
        )
        return EXIT_OK
    return EXIT_FAILED


def status(args):
    twin = resolve_twin(args.twin)
    lock = read_json(twin.lock_path) if twin.lock_path.is_file() else None
    latest = twin.latest_run()
    info = {
        "twin": relative_to_root(twin.folder),
        "config_present": twin.exists(),
        "config_error": twin.config_error() if twin.exists() else None,
        "lock": lock,
        "session": twin.session(),
        "report": twin.report(),
        "latest_run": relative_to_root(latest) if latest else None,
        "monitor_feedback": _monitor_feedback(twin),
        "history": twin.history(),
    }
    print(json.dumps(info, indent=1, default=str))
    return EXIT_OK
