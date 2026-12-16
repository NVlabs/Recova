# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build, replay and review a digital twin from a task configuration.

    python -m digital_twin run --recording /path/to/task/episode --provider openai
    python -m digital_twin --config "$TWIN/config.json"
    python -m digital_twin --config "$TWIN/config.json" --headless
    python -m digital_twin --resume runs/<run-id>

A new run inspects the inputs, runs the configured initial round(s) and serves
the monitor on http://127.0.0.1:8765. `--headless` runs the initial round(s)
and exits instead of serving (the run can be served later with --resume).
`--resume` reopens a saved run without replaying it. Runs in `api_refinement`
mode call the configured agent; supply its key with --prompt-key or the
environment variable named in the config.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

import uvicorn

from .config import load_config
from .monitor.server import create_app
from .runner import Runner

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def main():
    if sys.argv[1:2] == ["run"]:
        from .workflow.cli import main as workflow

        return workflow(sys.argv[2:])
    parser = argparse.ArgumentParser(
        prog="python -m digital_twin",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path, help="task configuration (starts a new run)")
    group.add_argument(
        "--resume",
        type=Path,
        help="open a saved run and accept feedback without repeating its initial rounds",
    )
    parser.add_argument(
        "--continue-initial",
        action="store_true",
        help="with --resume, complete only unfinished initial rounds; failed attempts and usage are kept",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="with --config, run the initial round(s) and exit without serving the monitor",
    )
    parser.add_argument("--renderer", choices=("cycles", "blender", "mujoco"))
    parser.add_argument("--blender", help="path to the Blender executable")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--prompt-key",
        action="store_true",
        help="read the agent API key without echoing it; it is never written to disk",
    )
    args = parser.parse_args()
    if args.continue_initial and not args.resume:
        parser.error("--continue-initial requires --resume")
    if args.headless and not args.config:
        parser.error("--headless requires --config")
    if args.host not in LOCAL_HOSTS:
        parser.error("This monitor is local only. Use an SSH tunnel for remote access.")

    key = getpass.getpass("Agent API key (not saved): ") if args.prompt_key else None
    from .autobuild.headless import configure_video, run_headless, stderr_progress

    video = dict(renderer=args.renderer, blender=args.blender, device=args.device)
    if args.headless:
        result = run_headless(args.config, progress=stderr_progress, api_key=key, **video)
        print(json.dumps(result), flush=True)
        sys.exit(0 if result["completed"] else 1)
    config = load_config(args.config) if args.config else None
    if config:
        configure_video(config, **video)
    runner = Runner(config, resume=args.resume, api_key=key)
    print("Run directory:", runner.directory, flush=True)
    print(f"Monitor: http://{args.host}:{args.port}", flush=True)
    app = create_app(
        runner,
        auto_start=not args.resume or args.continue_initial,
        continue_initial=args.continue_initial,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    sys.exit(main())
