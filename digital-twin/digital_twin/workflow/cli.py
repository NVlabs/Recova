# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One command for the Recova twin, recovery sweep and local video gallery."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import mujoco
from pydantic import ValidationError

from ..autobuild.defaults import EFFORT_LEVELS, EXIT_USAGE, PERMISSION_MODES
from ..autobuild.providers import PROVIDERS, check_driver, select
from ..autobuild.twin import resolve_twin
from ..gallery.render import PRESETS, Settings, check_tools
from ..gallery.server import live_url, serve, stop_server
from ..storage import read_json
from .options import Options
from .pipeline import execute


def parser():
    p = argparse.ArgumentParser(
        prog="digital-twin run",
        description=__doc__,
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
        epilog="The default is a 2× Cycles gallery, published on localhost as results arrive.",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--recording", help="YAM episode folder or hf://datasets/OWNER/REPO/path/TASK/EPISODE"
    )
    src.add_argument("--twin", "--file", help="existing task directory or config.json")
    build = p.add_argument_group("Twin")
    build.add_argument("--output", help="new task folder, default tasks/TASK/EPISODE")
    build.add_argument("--template", help="reference twin for the builder")
    build.add_argument("--notes", help="task notes for the builder")
    build.add_argument("--recordings-root", help="directory holding companion recordings")
    build.add_argument("--no-link", action="store_true", help="leave the local recording in place")
    build.add_argument(
        "--overwrite", action="store_true", help="rebuild an existing task and archive its records"
    )
    build.add_argument("--max-rounds", type=int, help="maximum builder replays (4)")
    build.add_argument("--instruction", help="revise an existing twin using this feedback")
    build.add_argument("--from-monitor", action="store_true", help="revise from monitor feedback")
    build.add_argument(
        "--continue", action="store_true", dest="continue_", help="continue a stopped build"
    )
    build.add_argument("--fresh", action="store_true", help="fresh conversation when revising")
    build.add_argument("--rerun", action="store_true", help="repeat the original diagnostic replay")
    build.add_argument("--runs", help="output directory for --rerun")
    build.add_argument(
        "--build-only", action="store_true", help="render the twin and skip recovery"
    )
    agent = p.add_argument_group("Coding agent for both stages")
    agent.add_argument(
        "--provider", choices=PROVIDERS, help="OpenAI via Codex, Claude SDK, or a command"
    )
    agent.add_argument("--model", help="model identifier, e.g. gpt-6.3-astra or claude-sonnet-5-5")
    agent.add_argument(
        "--agent-command", help="trusted argv string for a custom CLI. Optional {model} field"
    )
    agent.add_argument("--effort", choices=EFFORT_LEVELS, help="reasoning effort (max)")
    agent.add_argument(
        "--max-budget-usd", type=float, help="Claude spend cap per session (0 disables)"
    )
    agent.add_argument("--max-turns", type=int, help="Claude turns per session")
    agent.add_argument("--fallback-model", help="Claude fallback model")
    agent.add_argument("--permission-mode", choices=PERMISSION_MODES, help="Claude permission mode")
    agent.add_argument("--quiet", action="store_true", help="keep agent output in the session log")
    agent.add_argument(
        "--no-agent", action="store_true", help="existing twin, only saved and built-in controllers"
    )
    sweep = p.add_argument_group("Failure discovery and recovery")
    sweep.add_argument("--levels", help="group perturbations in mm:degrees (5:2,10:4,20:6,40:10)")
    sweep.add_argument("--per-level", type=int, help="layouts per group level (6)")
    sweep.add_argument("--object-trials", type=int, help="nudges per object (3)")
    sweep.add_argument("--seed", type=int, help="layout seed (0)")
    sweep.add_argument("--settle", type=float, help="seconds to settle nudged layouts (4)")
    sweep.add_argument(
        "--workers", type=int, help="parallel physics workers (at most 12 by default)"
    )
    sweep.add_argument(
        "--force", action="store_true", help="archive earlier trials and start a new sweep"
    )
    sweep.add_argument(
        "--recovery-rounds", type=int, help="controller evaluation rounds per stage (8)"
    )
    sweep.add_argument("--solve-rounds", type=int, help="maximum solving sessions (1)")
    sweep.add_argument("--modes-limit", type=int, help="unresolved modes per solving session (8)")
    sweep.add_argument("--try-limit", type=int, help="suggested solver tries per mode (20)")
    sweep.add_argument(
        "--continue-recovery", action="store_true", help="continue the recovery stage"
    )
    render = p.add_argument_group("Video delivery")
    render.add_argument(
        "--renderer",
        choices=("cycles", "blender", "mujoco"),
        help="defaults to render.engine in config.json (cycles)",
    )
    render.add_argument("--blender", help="Blender executable, also settable via BLENDER_BIN")
    render.add_argument("--device", choices=("auto", "gpu", "cpu"), help="Cycles device (auto)")
    render.add_argument(
        "--quality", choices=list(PRESETS), help="draft, standard (default) or high"
    )
    render.add_argument("--width", type=int, help="even film width in pixels")
    render.add_argument(
        "--fps", type=int, help="samples per physical second, independent of physics"
    )
    render.add_argument("--samples", type=int, help="maximum Cycles samples per pixel")
    render.add_argument("--speed", type=int, choices=(1, 2, 3, 4), help="playback multiplier (2)")
    render.add_argument(
        "--views", help="all (default), film, or e.g. top,left. Film always included."
    )
    render.add_argument(
        "--no-previews",
        action="store_false",
        dest="previews",
        help="render the final resolution immediately",
    )
    render.add_argument(
        "--examples-per-mode", type=int, help="successful pairs per mode (1, 0 shows all)"
    )
    site = p.add_argument_group("Local gallery")
    site.add_argument("--port", type=int, help="loopback port (8768 or a free port, 0 for any)")
    site.add_argument(
        "--no-serve", action="store_false", dest="serve", help="write offline HTML only"
    )
    site.add_argument("--title", help="short gallery title (default from task folder)")
    site.add_argument(
        "--report-only",
        "--report",
        action="store_true",
        help="render a saved twin and its verified examples without solving",
    )
    utility = site.add_mutually_exclusive_group()
    utility.add_argument("--serve-only", action="store_true", help="reopen a saved gallery")
    utility.add_argument("--stop", action="store_true", help="stop this twin's gallery server")
    utility.add_argument("--status", action="store_true", help="show the saved workflow result")
    utility.add_argument(
        "--doctor", action="store_true", help="check dependencies without starting an agent"
    )
    return p


def _run(args):
    if args.get("doctor"):
        provider, model = select(
            args.get("provider", "auto"), args.get("model"), args.get("agent_command")
        )
        engine = "mujoco" if args.get("renderer") == "mujoco" else "cycles"
        binary, version = check_tools(Settings(engine=engine, blender=args.get("blender")))
        print(
            f"Physics  MuJoCo {mujoco.__version__}\nVideo    {engine} · {version} · {binary or 'in process'}"
        )
        if not args.get("no_agent"):
            check_driver(provider, args.get("agent_command"))
            print(f"Agent    {provider} · {model} (local driver check only)")
        return 0
    if any(args.get(k) for k in ("serve_only", "stop", "status")):
        if not args.get("twin"):
            raise ValueError("Supply --twin for this operation")
        twin = resolve_twin(args["twin"])
        root = twin.build_dir / "gallery"
        if args.get("serve_only"):
            print(serve(root, args.get("port")))
        elif args.get("stop"):
            print("Stopped" if stop_server(root) else "No active gallery server")
        else:
            saved = twin.build_dir / "workflow.json"
            status = read_json(saved) if saved.is_file() else {}
            if (root / "gallery.json").is_file():
                current = read_json(root / "gallery.json")
                status.update(
                    state=current["state"],
                    message=current["message"],
                    url=live_url(root),
                    views=[v["name"] for v in current["twin"]],
                    skills=len(current["skills"]),
                    examples=len(current["recovery"]),
                )
            if not status:
                raise FileNotFoundError("No workflow has been started for this twin")
            print(json.dumps(status, indent=2))
        return 0
    return execute(Options(**args)).exit_code


def main(argv=None):
    try:
        return _run(vars(parser().parse_args(argv)))
    except KeyboardInterrupt:
        print("Interrupted. Finished videos and trials are kept.", file=sys.stderr)
        return 130
    except ValidationError as error:
        for problem in error.errors(include_input=False, include_url=False):
            print("error:", ".".join(map(str, problem["loc"])), problem["msg"], file=sys.stderr)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
    return EXIT_USAGE
