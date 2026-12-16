# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failure discovery and recovery for a built twin.

    python -m digital_twin.autorecover run --twin tasks/<task>/<episode-id>   # everything, once

`run` is what ./recover_digital_twin.sh calls. The single stages and the helper
commands the solving session uses are available as their own commands:

    prepare   compile the twin and read the task from the original layout
    sweep     replay the recorded actions in perturbed layouts
    recover   try the saved solutions on the stuck trials (built-in recovery for new modes)
    solve     ask the selected coding agent for solutions to unsolved modes
    report    render the clips and publish build/gallery/index.html
    status    what exists so far
    modes, cases, show, try    inspect failure modes and test a solution file
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..autobuild.defaults import (
    DEFAULT_EFFORT,
    DEFAULT_PERMISSION_MODE,
    EFFORT_LEVELS,
    EXIT_OK,
    EXIT_USAGE,
    PERMISSION_MODES,
)
from ..autobuild.twin import relative_to_root, resolve_twin
from ..storage import read_json, write_json
from . import (
    RECOVERY_DIRNAME,
    REPORT_DIRNAME,
    SCENE_DIRNAME,
    TASK_FILENAME,
    TRIAL_FILENAME,
    pipeline,
)
from .catalog import build_catalog
from .perturb import DEFAULT_GROUP_LEVELS, parse_levels
from .pipeline import say
from .solutions import load_solutions
from .trials import load_task, read_trials, run_jobs, trial_dir, try_case

USER_ERRORS = (
    FileNotFoundError,
    FileExistsError,
    ValueError,
    RuntimeError,
    NotADirectoryError,
    KeyError,
)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)


def _twin(parser):
    parser.add_argument("--twin", required=True, help="twin task folder (or its config.json)")


def _sweep_arguments(parser):
    parser.add_argument(
        "--levels",
        default=None,
        help='rack perturbation levels as "shift_mm:yaw_deg,..." (default 5:2,10:4,20:6,40:10)',
    )
    parser.add_argument(
        "--per-level", type=int, default=6, help="layouts per level (default %(default)s)"
    )
    parser.add_argument(
        "--object-trials",
        type=int,
        default=3,
        help="single-object nudges per grasped object (default %(default)s)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="seed of the layout plan (default %(default)s)"
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=4.0,
        help="seconds a nudged layout settles (default %(default)s)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="start over: recompile, replace the sweep and its trials",
    )


def _worker_arguments(parser):
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="parallel simulations (default: CPU count - 2, at most 12)",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=8, help="recovery rounds per stage (default %(default)s)"
    )


def _session_arguments(parser):
    from ..autobuild.providers import PROVIDERS
    from .agent import DEFAULT_MAX_TURNS

    parser.add_argument("--provider", choices=PROVIDERS, default="auto")
    parser.add_argument("--model", help="Model ID for the chosen provider")
    parser.add_argument(
        "--agent-command", help="Trusted local command for a different coding agent"
    )
    parser.add_argument(
        "--effort",
        default=DEFAULT_EFFORT,
        choices=EFFORT_LEVELS,
        help=f"reasoning effort (default {DEFAULT_EFFORT})",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help=f"Claude turns per session ({DEFAULT_MAX_TURNS})",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Claude spend limit per session in USD (80, 0 disables)",
    )
    parser.add_argument(
        "--fallback-model", default=None, help="model to use if the primary one is unavailable"
    )
    parser.add_argument(
        "--permission-mode",
        default=DEFAULT_PERMISSION_MODE,
        choices=PERMISSION_MODES,
        help="as in build_digital_twin.sh (default %(default)s)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="do not echo the session to the terminal (the log is still written)",
    )
    parser.add_argument(
        "--modes-limit",
        type=int,
        default=8,
        help="most failure modes handed to one session (default %(default)s)",
    )
    parser.add_argument(
        "--try-limit",
        type=int,
        default=20,
        help="`try` runs per mode the session is told to budget (default %(default)s)",
    )
    parser.add_argument(
        "--continue",
        dest="continue_",
        action="store_true",
        help="resume the stopped solving session instead of starting the sweep again",
    )


def make_parser():
    parser = _Parser(
        prog="python -m digital_twin.autorecover",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="the whole process: sweep, recover, solve, report")
    _twin(run)
    _sweep_arguments(run)
    _worker_arguments(run)
    _session_arguments(run)
    run.add_argument(
        "--no-agent", action="store_true", help="skip the solving session (built-in recovery only)"
    )
    run.add_argument("--report", action="store_true", help="only write the report again")
    run.add_argument("--status", action="store_true", help="only print what exists so far")

    prepare = commands.add_parser(
        "prepare", help="compile the twin and read the task from the original layout"
    )
    _twin(prepare)
    prepare.add_argument("--force", action="store_true")

    sweep = commands.add_parser("sweep", help="replay the recorded actions in perturbed layouts")
    _twin(sweep)
    _sweep_arguments(sweep)
    _worker_arguments(sweep)

    recover = commands.add_parser("recover", help="try the saved solutions on the stuck trials")
    _twin(recover)
    _worker_arguments(recover)
    recover.add_argument(
        "--no-baseline",
        action="store_true",
        help="do not write the built-in recovery for new modes",
    )

    solve = commands.add_parser(
        "solve", help="start the session that writes solutions for unsolved modes"
    )
    _twin(solve)
    _worker_arguments(solve)
    _session_arguments(solve)

    report = commands.add_parser("report", help="render the clips and write the HTML report")
    _twin(report)

    status = commands.add_parser("status", help="what exists so far")
    _twin(status)

    modes = commands.add_parser("modes", help="list the failure modes")
    _twin(modes)
    modes.add_argument("--json", action="store_true")

    cases = commands.add_parser("cases", help="list the cases of one failure mode")
    _twin(cases)
    cases.add_argument("--mode", required=True)

    show = commands.add_parser("show", help="write images and measurements of one failure case")
    _twin(show)
    show.add_argument("--case", required=True)
    show.add_argument("--output", required=True)

    attempt = commands.add_parser("try", help="run a solution file on failure cases")
    _twin(attempt)
    attempt.add_argument("--solution", required=True, help="solution .py file")
    attempt.add_argument(
        "--mode", default=None, help="only cases of this mode (default: every mode the file names)"
    )
    attempt.add_argument("--cases", default=None, help="comma-separated case ids")
    attempt.add_argument("--limit", type=int, default=None, help="at most this many cases")
    attempt.add_argument("--output", required=True, help="folder for the result images and logs")
    attempt.add_argument("--workers", type=int, default=6)
    attempt.add_argument("--no-images", action="store_true")
    return parser


# ----- stages -----------------------------------------------------------------------


def _levels(args):
    return parse_levels(args.levels) if args.levels else DEFAULT_GROUP_LEVELS


def _folder(args):
    twin = resolve_twin(args.twin)
    if not twin.exists():
        raise FileNotFoundError(
            f"{relative_to_root(twin.folder)} has no config.json; build the twin first"
        )
    return twin.folder


def _run_sweep(args, recovery, task):
    return pipeline.sweep(
        recovery,
        task,
        group_levels=_levels(args),
        per_level=args.per_level,
        object_trials=args.object_trials,
        seed=args.seed,
        workers=args.workers,
        settle_s=args.settle,
        force=args.force,
    )


def _summary(catalog):
    say()
    say(
        f"layouts: {catalog['trials_done']}   task done as recorded: {catalog['open_loop_success']}   with recoveries: {catalog['rollout_success']}"
    )
    for mode in catalog["modes"]:
        solution = mode["solution"]["name"] if mode["solution"] else "-"
        say(
            f"  {mode['id']:<48} cases {mode['count']:>3}  stuck {len(mode['open_cases']):>3}  "
            f"recovered {mode['recovered']}/{mode['attempted']}  {mode['status']:<9} {solution}"
        )


def _solve(args, folder, recovery, catalog):
    from ..autobuild.providers import check_driver
    from ..workflow.options import Options
    from ..workflow.pipeline import _session_options
    from . import agent

    targets = agent.targets(catalog, args.modes_limit)
    if not targets and not args.continue_:
        say(
            "[solve] every failure mode with stuck trials has a working solution; no session needed"
        )
        return EXIT_OK, catalog
    say(
        f"[solve] starting a session for {len(targets)} failure modes: "
        + ", ".join(m["id"] for m in targets)
    )
    options = Options(
        twin=folder,
        provider=args.provider,
        model=args.model,
        agent_command=args.agent_command,
        max_turns=args.max_turns,
        max_budget_usd=args.max_budget_usd,
        effort=args.effort,
        permission_mode=args.permission_mode,
        fallback_model=args.fallback_model,
        quiet=args.quiet,
        continue_recovery=args.continue_,
        try_limit=args.try_limit,
        modes_limit=args.modes_limit,
    )
    check_driver(options.provider, options.agent_command)
    code = agent.solve(folder, catalog, targets, _session_options(options, solving=True))
    if code:
        return code, catalog
    catalog = pipeline.recover_rounds(recovery, workers=args.workers, max_rounds=args.max_rounds)
    return code, catalog


def command_prepare(args):
    pipeline.prepare(_folder(args), force=args.force)
    return EXIT_OK


def command_sweep(args):
    recovery, _, task = pipeline.prepare(_folder(args), force=args.force)
    _run_sweep(args, recovery, task)
    _summary(build_catalog(recovery))
    return EXIT_OK


def command_recover(args):
    recovery = _folder(args) / RECOVERY_DIRNAME
    _summary(
        pipeline.recover_rounds(
            recovery,
            workers=args.workers,
            max_rounds=args.max_rounds,
            baseline=not args.no_baseline,
        )
    )
    return EXIT_OK


def command_solve(args):
    folder = _folder(args)
    recovery = folder / RECOVERY_DIRNAME
    code, catalog = _solve(args, folder, recovery, build_catalog(recovery))
    _summary(catalog)
    return code


def command_status(args):
    folder = _folder(args)
    recovery = folder / RECOVERY_DIRNAME
    if not (recovery / TASK_FILENAME).is_file():
        say(
            f"{relative_to_root(folder)} has no recovery run yet; start one with ./recover_digital_twin.sh --twin {relative_to_root(folder)}"
        )
        return EXIT_OK
    catalog = build_catalog(recovery, write=False)
    _summary(catalog)
    session = recovery / "session.json"
    if session.is_file():
        info = read_json(session)
        say(
            f"solving session: {info.get('status')}  (session id {info.get('session_id')}, cost so far {info.get('session_cost_total_usd')})"
        )
    index = folder / "build" / "gallery" / "index.html"
    if not index.is_file():
        index = recovery / REPORT_DIRNAME / "index.html"
    say(f"report: {relative_to_root(index) if index.is_file() else 'not written yet'}")
    return EXIT_OK


# ----- helpers of the solving session -------------------------------------------------


def command_modes(args):
    catalog = build_catalog(_folder(args) / RECOVERY_DIRNAME, write=False)
    if args.json:
        print(json.dumps(catalog["modes"], indent=1))
    else:
        _summary(catalog)
    return EXIT_OK


def command_cases(args):
    recovery = _folder(args) / RECOVERY_DIRNAME
    catalog = build_catalog(recovery, write=False)
    mode = next((m for m in catalog["modes"] if m["id"] == args.mode), None)
    if mode is None:
        raise ValueError(f"no failure mode {args.mode!r}; `modes` lists them")
    trials = {t["index"]: t for t in read_trials(recovery)}
    say(f"{mode['id']}: {mode['what_happens']}")
    for entry in mode["cases"]:
        case = next(c for c in trials[entry["trial"]]["cases"] if c["id"] == entry["id"])
        metrics = case["metrics"]
        last = entry["last_attempt"]
        state = (
            "recovered"
            if entry["resolved"]
            else f"not recovered: {last['reason']}"
            if last
            else "no attempt yet"
        )
        say(
            f"  {entry['id']:<10} {entry['perturbation']:<44} lift {metrics['lift_mm']:>6.1f} mm  "
            f"moved {metrics['moved_mm']:>6.1f} mm / {metrics['turned_deg']:>5.1f} deg  {case['state']:<9} {state}"
        )
    return EXIT_OK


def _renderer(recovery):
    from .render import ClipRenderer
    from .scene import load_scene

    return ClipRenderer(load_scene(recovery / SCENE_DIRNAME))


def command_show(args):
    from .env import TwinEnvironment
    from .render import contact_sheet
    from .scene import load_scene
    from .trials import _find_case, _load_snapshot

    recovery = _folder(args) / RECOVERY_DIRNAME
    index = int(args.case.split("_")[0][1:])
    directory = trial_dir(recovery, index)
    record = read_json(directory / TRIAL_FILENAME)
    case = _find_case(record, args.case)
    task = load_task(recovery)
    phase = task.phases[case["phase"]]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    scene = load_scene(recovery / SCENE_DIRNAME)
    env = TwinEnvironment(scene, task)
    env.restore(_load_snapshot(directory / case["snapshot"]))
    state = {
        "case": case,
        "phase": asdict(phase),
        "goal_now": task.goal_error(env, phase),
        "objects": {
            name: [round(float(v), 5) for v in np.concatenate(env.pose(name))]
            for name in env.objects
        },
        "grasp_sites": {
            arm: {
                "position": [round(float(v), 5) for v in env.site(arm)[0]],
                "rotation": np.round(env.site(arm)[1], 4).tolist(),
                "gap_m": round(env.gripper_gap(arm), 4),
            }
            for arm in ("left", "right")
        },
    }
    write_json(output / "case.json", state)
    renderer = _renderer(recovery)
    try:
        log_path = directory / case.get("log", "open_loop.npz")
        with np.load(log_path, allow_pickle=False) as raw:
            log = {key: raw[key] for key in ("times", "qpos", "demo_times")}
        found = case.get("found_at_s", float(log["times"][-1]))
        span = phase.check_s - phase.close_s
        contact_sheet(
            renderer,
            log,
            np.linspace(found - span - 1.5, found, 6),
            output / "failure.png",
            caption=f"{case['id']}: {case['mode']}",
            columns=2,
        )
        contact_sheet(
            renderer,
            log,
            [found],
            output / "state.png",
            caption=f"{case['id']}: failed state",
            columns=1,
        )
    finally:
        renderer.close()
    say(f"{case['id']}  {case['mode']}  layout: {record['perturbation']['label']}")
    say(f"  goal now: {state['goal_now']}")
    say(f"  wrote {output}/failure.png, state.png, case.json")
    return EXIT_OK


def command_try(args):
    from .render import contact_sheet

    recovery = _folder(args) / RECOVERY_DIRNAME
    solution_path = Path(args.solution).resolve()
    solutions, problems = load_solutions(solution_path.parent)
    solution = next((s for s in solutions if s.path.resolve() == solution_path), None)
    if solution is None:
        detail = next(
            (p["error"] for p in problems if p["file"] == solution_path.name), "file not found"
        )
        raise ValueError(f"{args.solution} could not be loaded: {detail}")
    catalog = build_catalog(recovery, write=False)
    if args.cases:
        chosen = [c.strip() for c in args.cases.split(",") if c.strip()]
    else:
        chosen = []
        for mode in catalog["modes"]:
            if (args.mode and mode["id"] != args.mode) or (
                not args.mode and not solution.matches(mode["id"])
            ):
                continue
            chosen += [
                c["id"]
                for c in sorted(mode["cases"], key=lambda c: (c["shift_mm"] or 0.0, c["trial"]))
            ]
    if args.limit:
        chosen = chosen[: args.limit]
    if not chosen:
        raise ValueError("no cases to try: name a --mode the catalog has, or pass --cases")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "recovery_dir": str(recovery),
            "case": case,
            "solution": str(solution_path),
            "output": str(output),
        }
        for case in chosen
    ]
    started = time.time()

    def progress(result, done, total):
        verdict = "recovered" if result.get("ok") else f"NOT recovered: {result.get('reason')}"
        say(
            f"  [{done}/{total}] {result.get('case')}  {result.get('perturbation') or ''}  {verdict}"
        )

    results = run_jobs(try_case, jobs, args.workers, progress)
    if not args.no_images:
        renderer = _renderer(recovery)
        try:
            for result in results:
                if not result.get("log"):
                    continue
                with np.load(result["log"], allow_pickle=False) as raw:
                    log = {key: raw[key] for key in ("times", "qpos", "demo_times")}
                moments = np.linspace(float(log["times"][0]), float(log["times"][-1]), 8)
                contact_sheet(
                    renderer,
                    log,
                    moments,
                    output / f"{result['case']}.png",
                    caption=f"{result['case']}: {'recovered' if result['ok'] else 'not recovered'}",
                    columns=2,
                )
        finally:
            renderer.close()
    passed = sum(1 for r in results if r.get("ok"))
    write_json(
        output / "summary.json",
        {"solution": solution.name, "passed": passed, "tried": len(results), "results": results},
    )
    say(
        f"{solution.name}: recovered {passed} of {len(results)} cases ({time.time() - started:.0f} s); images and logs in {output}"
    )
    return EXIT_OK


COMMANDS = {
    "run": command_status,
    "prepare": command_prepare,
    "sweep": command_sweep,
    "recover": command_recover,
    "solve": command_solve,
    "status": command_status,
    "modes": command_modes,
    "cases": command_cases,
    "show": command_show,
    "try": command_try,
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and (argv[0] == "report" or (argv[0] == "run" and "--status" not in argv)):
        from ..workflow.cli import main as workflow

        aliases = {"--continue": "--continue-recovery", "--max-rounds": "--recovery-rounds"}
        flags = []
        for flag in argv[1:]:
            name, sep, value = flag.partition("=")
            flags.append(aliases.get(name, name) + sep + value)
        if argv[0] == "report":
            flags.append("--report-only")
        return workflow(flags)
    args = make_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except USER_ERRORS as problem:
        print(f"error: {problem}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print(
            "interrupted; finished trials are kept, run the command again to continue",
            file=sys.stderr,
        )
        return 130


if __name__ == "__main__":
    sys.exit(main())
