# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command line of the automated twin builder.

    python -m digital_twin.autobuild build --recording <episode> [--effort max] ...
    python -m digital_twin.autobuild improve --twin <task folder> --instruction "..."
    python -m digital_twin.autobuild improve --twin <task folder> --continue
    python -m digital_twin.autobuild rerun --twin <task folder>
    python -m digital_twin.autobuild serve --twin <task folder> [--port 8765]
    python -m digital_twin.autobuild doctor

Helpers used by the agent sessions (and useful by hand): inspect-recording,
preview, locate, replay, compare, review, status, and the alignment tools
ground, score, curve, fit-layout, divergence, window, search, oracle-replay,
calibrate-thresholds (docs/building.md, "Sim-vs-real alignment"). `run` dispatches
on the flags given, which is what build_digital_twin.sh calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from .defaults import (  # noqa: E402
    DEFAULT_EFFORT,
    DEFAULT_MAX_BUDGET_USD,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_MAX_TURNS,
    DEFAULT_MODEL,
    DEFAULT_PERMISSION_MODE,
    EFFORT_LEVELS,
    EXIT_USAGE,
    PERMISSION_MODES,
)

USER_ERRORS = (FileNotFoundError, FileExistsError, ValueError, RuntimeError, NotADirectoryError)


def _session_arguments(parser):
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"Model id or alias (Claude default {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--effort",
        default=DEFAULT_EFFORT,
        choices=EFFORT_LEVELS,
        help=f"reasoning effort (default {DEFAULT_EFFORT})",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=DEFAULT_MAX_ROUNDS,
        help="full replays the agent may run (default %(default)s)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help="agent turns before the session stops (default %(default)s)",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=DEFAULT_MAX_BUDGET_USD,
        help="stop the session at this estimated API spend; 0 disables the cap (default %(default)s)",
    )
    parser.add_argument(
        "--fallback-model", default=None, help="model to use if the primary one is unavailable"
    )
    parser.add_argument(
        "--permission-mode",
        default=DEFAULT_PERMISSION_MODE,
        choices=PERMISSION_MODES,
        help="acceptEdits (default): file edits in the component and an allowlist of shell commands; "
        "bypassPermissions: every tool call runs (the guard hooks still apply)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="do not echo the session to the terminal (the log is still written)",
    )


def _twin_argument(parser, required=True):
    parser.add_argument(
        "--twin",
        "--file",
        dest="twin",
        required=required,
        help="twin task folder (or its config.json)",
    )


def _parse_floats(values):
    result = []
    for value in values or []:
        result.extend(float(v) for v in value.replace(",", " ").split())
    return result


def _parse_vectors(values, size):
    vectors = []
    for value in values or []:
        parts = [float(v) for v in value.replace(",", " ").split()]
        if len(parts) != size:
            raise argparse.ArgumentTypeError(f"expected {size} numbers, got {value!r}")
        vectors.append(parts)
    return vectors


def _subparser(commands, name, **options):
    return commands.add_parser(name, allow_abbrev=False, **options)


def make_parser():
    parser = _Parser(
        prog="python -m digital_twin.autobuild",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build = _subparser(
        commands, "build", help="build a twin from a recording with the selected coding agent"
    )
    build.add_argument("--recording", required=True, help="raw YAM episode folder")
    build.add_argument(
        "--output", default=None, help="task folder to write (default tasks/<task>/<episode-id>)"
    )
    build.add_argument(
        "--template", default=None, help="accepted task folder the agent should start from"
    )
    build.add_argument("--notes", default=None, help="free-text notes passed to the agent")
    build.add_argument(
        "--recordings-root",
        default=None,
        help="folder holding the paper recordings as <task>/<episode-id> (default: the recording's grandparent)",
    )
    build.add_argument(
        "--no-link", action="store_true", help="do not link the recording into data/recordings"
    )
    build.add_argument(
        "--overwrite",
        action="store_true",
        help="build again into a folder that already holds a twin (previous records are archived)",
    )
    _session_arguments(build)
    build.set_defaults(func="build")

    improve = _subparser(
        commands,
        "improve",
        help="revise an existing twin from review feedback, or continue a stopped session",
    )
    _twin_argument(improve)
    improve.add_argument(
        "--instruction", default=None, help='review feedback, e.g. "The box is too large"'
    )
    improve.add_argument(
        "--from-monitor",
        action="store_true",
        help="use the feedback saved from the monitor for the latest run as the instruction",
    )
    improve.add_argument(
        "--continue",
        dest="continue_",
        action="store_true",
        help="resume the twin's session where it stopped (budget, turns, interruption)",
    )
    improve.add_argument(
        "--fresh",
        action="store_true",
        help="start a new session instead of resuming the previous one",
    )
    _session_arguments(improve)
    improve.set_defaults(func="improve")

    rerun = _subparser(commands, "rerun", help="replay an existing twin once more (no agent)")
    _twin_argument(rerun)
    rerun.add_argument("--runs", default=None, help="where to write the run (default runs/)")
    rerun.set_defaults(func="rerun")

    serve = _subparser(commands, "serve", help="host the review monitor of a twin or run folder")
    serve.add_argument(
        "--twin",
        "--file",
        "--run",
        dest="twin",
        required=True,
        help="twin task folder, its config.json, or a run folder",
    )
    serve.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func="serve")

    status = _subparser(commands, "status", help="print the build record of a twin")
    _twin_argument(status)
    status.set_defaults(func="status")

    doctor = _subparser(
        commands, "doctor", help="check rendering, the SDK, credentials and recordings"
    )
    doctor.set_defaults(func="doctor")

    inspect = _subparser(
        commands, "inspect-recording", help="summarize a recording and extract camera frames"
    )
    inspect.add_argument("episode", help="raw YAM episode folder")
    inspect.add_argument(
        "--output", required=True, help="folder for summary.json, frames and contact sheets"
    )
    inspect.add_argument(
        "--times",
        nargs="*",
        default=None,
        help="times in seconds (default: start, end, gripper events, uniform samples)",
    )
    inspect.add_argument("--no-frames", action="store_true", help="write summary.json only")
    inspect.set_defaults(func="inspect")

    preview = _subparser(
        commands, "preview", help="render the initial scene against the first reference frames"
    )
    preview.add_argument("--config", required=True, help="task config.json")
    preview.add_argument("--output", required=True, help="folder for the images and preview.json")
    preview.set_defaults(func="preview")

    locate = _subparser(
        commands,
        "locate",
        help="convert table-plane pixels to world x,y and world points to pixels",
    )
    locate.add_argument("--config", required=True, help="task config.json")
    locate.add_argument(
        "--camera", default="top_camera", help="scene camera name (default top_camera)"
    )
    locate.add_argument(
        "--z",
        type=float,
        default=0.746,
        help="plane height for pixel conversion (default: table top 0.746 m)",
    )
    locate.add_argument(
        "--pixels",
        nargs="*",
        default=None,
        help='pixels "u,v" to convert to world coordinates on the plane',
    )
    locate.add_argument(
        "--points", nargs="*", default=None, help='world points "x,y,z" to project to pixels'
    )
    locate.add_argument(
        "--no-bodies", action="store_true", help="skip projecting the tracked bodies"
    )
    locate.add_argument("--output", default=None, help="write the result JSON here too")
    locate.set_defaults(func="locate")

    replay = _subparser(commands, "replay", help="one headless replay of a task configuration")
    replay.add_argument("--config", required=True, help="task config.json")
    replay.add_argument(
        "--runs", default=None, help="where to write the run (default: the config's output_dir)"
    )
    replay.add_argument("--renderer", choices=("cycles", "blender", "mujoco"))
    replay.add_argument("--blender")
    replay.add_argument("--device", choices=("auto", "gpu", "cpu"))
    replay.set_defaults(func="replay")

    compare = _subparser(
        commands,
        "compare",
        help="render saved states of a round at given times against the reference",
    )
    compare.add_argument("round", help="round folder, e.g. runs/<id>/round_001")
    compare.add_argument("--times", nargs="+", required=True, help="times in seconds")
    compare.add_argument("--output", required=True, help="folder for the images and compare.json")
    compare.set_defaults(func="compare")

    review = _subparser(commands, "review", help="digest of a finished run")
    review.add_argument("run", help="run folder")
    review.add_argument(
        "--round", type=int, default=None, help="round number (default: last completed)"
    )
    review.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    review.set_defaults(func="review")

    ground = _subparser(
        commands, "ground", help="segment the tracked objects in the real videos (cached masks)"
    )
    ground.add_argument("--config", required=True, help="task config.json")
    ground.add_argument(
        "--output", default=None, help="mask folder (default <twin>/build/work/grounding)"
    )
    ground.add_argument(
        "--views", nargs="*", default=None, help="views to segment (default: main bottom)"
    )
    ground.add_argument(
        "--first-frame-only", action="store_true", help="segment the first frame only (previews)"
    )
    ground.add_argument("--force", action="store_true", help="segment again even if cached")
    ground.add_argument(
        "--reference", action="store_true", help="also segment the robot arms (static reference)"
    )
    ground.set_defaults(func="ground")

    score = _subparser(
        commands,
        "score",
        help="alignment scorecard: --config scores the initial scene, --run a finished replay",
    )
    score.add_argument("--config", default=None, help="task config.json (static scorecard)")
    score.add_argument("--run", default=None, help="run folder (dynamic scorecard)")
    score.add_argument("--round", type=int, default=None, help="round number (default: last)")
    score.add_argument("--twin", default=None, help="twin folder when it cannot be inferred")
    score.add_argument("--label", default=None, help="label of this iteration in the curve")
    score.add_argument("--kind", default=None, help="iteration kind recorded in the curve")
    score.add_argument(
        "--no-record", action="store_true", help="do not append the result to the curve"
    )
    score.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    score.set_defaults(func="score")

    curve = _subparser(commands, "curve", help="print and plot the alignment curve of a twin")
    _twin_argument(curve)
    curve.add_argument("--json", action="store_true", help="print the history as JSON")
    curve.set_defaults(func="curve")

    fit = _subparser(
        commands,
        "fit-layout",
        help="fit the initial object poses to the real first frame (numeric, no agent)",
    )
    fit.add_argument("--config", required=True, help="task config.json")
    fit.add_argument(
        "--layout", default=None, help="layout.json to update (default <twin>/layout.json)"
    )
    fit.add_argument(
        "--output",
        default=None,
        help="where to write the fitted layout (default <twin>/build/work/fit/layout_fitted.json)",
    )
    fit.add_argument("--write", action="store_true", help="also update the twin's layout.json")
    fit.add_argument(
        "--views", nargs="*", default=None, help="views to fit against (default: main)"
    )
    fit.add_argument("--objects", nargs="*", default=None, help="objects to fit (default: all)")
    fit.add_argument(
        "--allow-flip",
        action="store_true",
        help="let the fit turn an object by more than 45 degrees (e.g. a box seen end for end)",
    )
    fit.set_defaults(func="fit-layout")

    divergence = _subparser(
        commands,
        "divergence",
        help="where a replay first departs from the video, with the simulated context",
    )
    divergence.add_argument("run", help="run folder")
    divergence.add_argument("--twin", default=None, help="twin folder when it cannot be inferred")
    divergence.add_argument("--round", type=int, default=None, help="round number (default: last)")
    divergence.add_argument(
        "--threshold-mm", type=float, default=None, help="position error that counts as divergence"
    )
    divergence.set_defaults(func="divergence")

    window = _subparser(
        commands,
        "window",
        help="re-simulate a window of a round from its saved state with knob changes",
    )
    window.add_argument("round", help="round folder, e.g. runs/<id>/round_001")
    window.add_argument("--twin", default=None, help="twin folder when it cannot be inferred")
    window.add_argument("--start", type=float, required=True, help="window start (s)")
    window.add_argument("--duration", type=float, default=5.0, help="window length (s)")
    window.add_argument(
        "--set",
        dest="knobs",
        nargs="*",
        default=None,
        help="knob values, e.g. sleeve_table_friction=0.4 paper_fold_height_m=0.02 geom_friction:sleeve_bottom=0.3",
    )
    window.add_argument("--output", default=None, help="folder for window.json and renders")
    window.add_argument("--render", action="store_true", help="save comparison frames")
    window.set_defaults(func="window")

    search = _subparser(
        commands, "search", help="bounded search of one knob on a window's displacement error"
    )
    search.add_argument("round", help="round folder")
    search.add_argument("--twin", default=None, help="twin folder when it cannot be inferred")
    search.add_argument("--knob", required=True, help="knob name (see `window --help`)")
    search.add_argument("--bounds", nargs=2, type=float, default=None, help="lower upper")
    search.add_argument("--start", type=float, required=True, help="window start (s)")
    search.add_argument("--duration", type=float, default=5.0, help="window length (s)")
    search.add_argument("--objects", nargs="*", default=None, help="objects in the objective")
    search.add_argument("--points", type=int, default=7, help="samples per refinement round")
    search.add_argument("--rounds", type=int, default=2, help="refinement rounds")
    search.add_argument("--output", default=None, help="folder for search.json")
    search.set_defaults(func="search")

    oracle = _subparser(
        commands,
        "oracle-replay",
        help="diagnostic replay driven by the recorded observed joints instead of the commands",
    )
    _twin_argument(oracle)
    oracle.set_defaults(func="oracle-replay")

    calibrate = _subparser(
        commands,
        "calibrate-thresholds",
        help="measure the scorecard on accepted twins and write the thresholds file",
    )
    calibrate.add_argument(
        "twins", nargs="*", help="accepted twin folders (default: locally accepted builds)"
    )
    calibrate.add_argument(
        "--replay", action="store_true", help="replay twins that have no finished run"
    )
    calibrate.add_argument("--output", default=None, help="thresholds file to write")
    calibrate.set_defaults(func="calibrate-thresholds")

    run = _subparser(
        commands,
        "run",
        help="dispatch on flags: --recording builds, --instruction/--continue/--from-monitor improve, "
        "--rerun replays, --status prints, --curve prints the alignment curve, --doctor checks",
    )
    run.set_defaults(func="run")
    return parser


def _has_flag(argv, flag):
    return any(argument == flag or argument.startswith(flag + "=") for argument in argv)


def _switch(argv, flag):
    """Whether a dispatch switch is present; a value (--flag=x) is a usage error."""
    if any(argument.startswith(flag + "=") for argument in argv):
        raise ValueError(f"{flag} takes no value")
    return flag in argv


class _Parser(argparse.ArgumentParser):
    """argparse with the component's usage exit code (4) instead of 2."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def dispatch(argv):
    """Map build_digital_twin.sh's flat flags onto a subcommand."""
    argv = list(argv)
    if _switch(argv, "--doctor"):
        return ["doctor"]
    if _has_flag(argv, "--recording"):
        return ["build", *argv]
    if _switch(argv, "--rerun"):
        return ["rerun", *[a for a in argv if a != "--rerun"]]
    if _switch(argv, "--status"):
        return ["status", *[a for a in argv if a != "--status"]]
    if _switch(argv, "--curve"):
        return ["curve", *[a for a in argv if a != "--curve"]]
    if _has_flag(argv, "--instruction") or any(
        _switch(argv, flag) for flag in ("--continue", "--from-monitor")
    ):
        return ["improve", *argv]
    if _has_flag(argv, "--twin") or _has_flag(argv, "--file"):
        return ["improve", *argv, "--continue"]
    return ["build", *argv]


def _execute(args, parser):
    if args.func in {"build", "improve", "rerun", "status"}:
        from . import orchestrate

        return getattr(orchestrate, args.func)(args)
    if args.func == "serve":
        from .serve import serve

        serve(args.twin, host=args.host, port=args.port)
        return 0
    if args.func == "doctor":
        from .doctor import run_doctor

        return run_doctor()
    if args.func == "inspect":
        from .recordings import inspect

        times = _parse_floats(args.times) if args.times else None
        summary = inspect(args.episode, args.output, times_s=times, frames=not args.no_frames)
        print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=1))
        if "frames" in summary:
            for camera, entry in summary["frames"].items():
                print(f"{camera}: {len(entry['frames'])} frames, sheet {entry.get('sheet')}")
        print(f"summary: {Path(args.output) / 'summary.json'}")
        return 0
    if args.func == "preview":
        from .preview import preview_initial

        print(json.dumps(preview_initial(args.config, args.output), indent=1))
        _score_preview_hook(args.config)
        return 0
    if args.func == "locate":
        from .cameras import locate

        result = locate(
            args.config,
            args.camera,
            args.z,
            pixels=_parse_vectors(args.pixels, 2),
            points=_parse_vectors(args.points, 3),
            bodies=not args.no_bodies,
            output=args.output,
        )
        print(json.dumps(result, indent=1))
        return 0
    if args.func == "replay":
        from .headless import run_headless, stderr_progress

        result = run_headless(
            args.config,
            runs_dir=args.runs,
            progress=stderr_progress,
            renderer=args.renderer,
            blender=args.blender,
            device=args.device,
        )
        if result["completed"]:
            _score_run_hook(result["run_directory"], args.config)
        print(json.dumps(result))
        return 0 if result["completed"] else 1
    if args.func == "compare":
        from .preview import compare_saved

        print(
            json.dumps(compare_saved(args.round, _parse_floats(args.times), args.output), indent=1)
        )
        return 0
    if args.func == "review":
        from .review import digest, render_markdown

        info = digest(args.run, args.round)
        print(json.dumps(info, indent=1) if args.json else render_markdown(info))
        return 0
    if args.func in {"ground", "score", "curve", "fit-layout", "divergence", "window", "search",
                     "oracle-replay", "calibrate-thresholds"}:  # fmt: skip
        from ..grounding import cli

        return cli.execute(args)
    parser.error(f"unknown command {args.func}")
    return EXIT_USAGE


def _score_preview_hook(config):
    """Static alignment score after a preview (best effort, prints a summary line)."""
    from ..grounding import cli

    cli.after_preview(config)


def _score_run_hook(run_directory, config):
    """Dynamic alignment score after a completed replay (best effort)."""
    from ..grounding import cli

    cli.after_replay(run_directory, config)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = make_parser()
    try:
        if argv and argv[0] in ("run", "build", "improve", "rerun"):
            from ..workflow.cli import main as workflow

            kind, flags = argv[0], argv[1:]
            if kind == "run" and ({"--status", "--curve"} & set(flags)):
                argv = dispatch(flags)
            else:
                if kind == "rerun":
                    flags.append("--rerun")
                if "--rerun" in flags or kind != "run":
                    flags.append("--build-only")
                return workflow(flags)
        args = parser.parse_args(argv)
        return _execute(args, parser)
    except USER_ERRORS as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
