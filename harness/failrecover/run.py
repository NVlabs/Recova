# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the fail-recover harness on one station, simulated or real.

Policy rollouts with VLM monitoring, learned recovery-policy attempts, human
takeover through the leader arms, and Success / Recover / Expand recording.

Simulation (the default, --robot sim) needs nothing but this package:

    python -m failrecover --task-name mahjong_draw --no-vlm

starts a simulated station with a toy task-policy server and a scripted
operator who performs every human takeover; open http://localhost:8890. With
a VLM API key exported (see --vlm-api-key-env) drop --no-vlm and the monitor
runs on the synthetic frames. --policy-server points the simulated robot at
a real policy server instead of the toy one.

A real robot is a backend (--robot package.module:ClassName) that implements
the interface in robot.py; see REAL_ROBOT.md. Pass its settings with repeated
--robot-option key=value flags. Episodes land in
<data-root>/<UTC datetime>/{success,recover,expand}/<episode>/ in the raw YAM
episode format.

--intervention-alert opens the UI as a full-screen colour alert (solid green
while the policy runs or the harness idles, solid red when a human must act;
Enter drops to the normal console, Esc leaves the mode). --open-browser
launches a browser covering the whole monitor, so together the monitor itself
becomes the green/red light.

--start-rollout-after N presses Start N seconds after the harness is ready
(needs --task-name; a new task also needs --instruction).

--no-leader-arm runs policy-only, without the leader-arm device: reverse-sync
takeover and human demonstrations are unavailable, and an intervention that a
learned recovery policy cannot handle homes the robot, discards the round and
stops continuous rollout.
"""

from __future__ import annotations

import argparse
import datetime
import getpass
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from . import monitor
from .bag import SessionBag
from .robot import load_backend
from .session import FailRecoverSession
from .stack import StackError, build_stack
from .task_meta import DEFAULT_META_DIR, LABELS, valid_task_name
from .web import server as web_server

TASK_TEMPLATES = Path(__file__).with_name("tasks")

# --open-browser: (executable, flags) in order of preference. Each gets its own
# profile directory so a NEW browser process starts: a URL handed to an
# already-running instance opens as a plain tab and drops these flags.
BROWSERS = [
    (exe, ["--new-window", "--start-fullscreen"])  # F11 toggles back
    for exe in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
]
BROWSERS.append(("firefox", ["--new-instance", "--kiosk"]))  # Alt+F4 closes
BROWSER_PROFILES = Path.home() / ".cache" / "failrecover_ui_browser"


def launch_browser(host: str, port: int):
    """Open the UI covering the whole monitor (see BROWSERS); fall back to the
    default browser in a window, where a click or F on the alert screen
    enters full screen."""
    url = f"http://{'127.0.0.1' if host in ('', '0.0.0.0') else host}:{port}"
    for exe, flags in BROWSERS:
        path = shutil.which(exe)
        if not path:
            continue
        try:
            profile = BROWSER_PROFILES / exe
            profile.mkdir(parents=True, exist_ok=True)
            if exe == "firefox":
                profile_flag = ["--profile", str(profile)]
            else:
                profile_flag = [f"--user-data-dir={profile}"]
            cmd = [path, *flags, *profile_flag, url]
            subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
            )
        except OSError as e:
            # Found but could not launch (unwritable ~/.cache, fork failure,
            # bad exec): try the next candidate, never take the harness down.
            print(f"could not launch {exe} ({type(e).__name__}: {e}) — trying the next browser")
            continue
        print(f"browser launched: {' '.join(cmd)}")
        return
    print(
        "no usable Chrome/Chromium/Firefox — opening the default browser in "
        "a window (click the alert screen or press F for full screen)"
    )
    try:
        webbrowser.open(url)
    except Exception as e:
        print(f"could not open a browser ({type(e).__name__}: {e}) — open {url} manually")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument(
        "--host", default="127.0.0.1", help="UI bind address (keep loopback on the robot PC)"
    )
    ap.add_argument(
        "--policy-server",
        default=None,
        help="task-policy server URL, e.g. http://localhost:8000 (the simulated "
        "station starts a toy server when this is not given)",
    )
    ap.add_argument(
        "--recover-timeout",
        type=float,
        default=20.0,
        help="HTTP timeout for recovery-policy queries (short on purpose: a "
        "hung remote server would otherwise freeze the control loop for the "
        "default 120 s)",
    )
    ap.add_argument(
        "--recover-policy-server",
        default="",
        help="policy server for LEARNED recovery skills (e.g. "
        "http://localhost:8001, served like the main one); empty = "
        "interventions always go to the human",
    )
    ap.add_argument(
        "--recover-max-steps",
        type=int,
        default=1500,
        help="timebox for one recovery-policy attempt (~50 s at 30 Hz); past "
        "it the robot homes and the recovery is handed to a human, saved as "
        "a normal Recover demonstration",
    )
    ap.add_argument(
        "--consec-limit",
        type=int,
        default=2,
        help="consecutive interventions per task before the next round is "
        "handed to a human demonstration (expand)",
    )
    ap.add_argument(
        "--meta-dir", type=Path, help="writable task metadata directory (default: data/tasks)"
    )
    ap.add_argument(
        "--resume",
        type=Path,
        default=None,
        metavar="SESSION_DIR",
        help="continue an existing session dir: new episodes append to its "
        "success/recover/expand buckets, the UI counters resume from what "
        "is on disk, and the task meta keeps accumulating under the same "
        "session entry. A fresh replay bag is written next to the old one "
        "(bag-<UTC time>/).",
    )
    ap.add_argument("--task-name", default="", help="pre-fill the task name in the UI")
    ap.add_argument("--instruction", default="", help="pre-fill the task instruction in the UI")
    ap.add_argument(
        "--start-rollout-after",
        type=float,
        default=None,
        metavar="SECS",
        help="press Start automatically this many seconds after the harness "
        "is ready (the UI counts down; Start begins sooner, Stop rollout "
        "cancels). Uses --task-name (required) and --instruction (required "
        "for a task without a meta file); the rollout begins from whatever "
        "pose the arms are in",
    )
    ap.add_argument(
        "--tile-goal",
        type=int,
        default=8,
        help="hand-row tile target for the tile-count task: once the VLM "
        "counts this many tiles after an episode, the long run is done; the "
        "rollout loop stops and the alert screen turns green (default 8)",
    )
    ap.add_argument(
        "--tile-count-task",
        default="mahjong_draw",
        help="task name that gets the after-each-episode hand-row tile count "
        "and the green/yellow/red alert (green = long run done, yellow = "
        "working/idle, red = human needed); other tasks keep the plain "
        "green/red alert (default mahjong_draw)",
    )
    ap.add_argument(
        "--execute-horizon", type=int, default=30, help="steps executed per policy query (<=30)"
    )
    ap.add_argument(
        "--async-chunking", action="store_true", help="prefetch the next chunk while executing"
    )
    ap.add_argument("--policy-latency-steps", type=int, default=4)
    ap.add_argument("--no-low-pass-filter", action="store_true")
    ap.add_argument("--control-freq", type=float, default=30.0)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=5400,
        help="rollout step cap per episode (5400 = 3 min at 30 Hz)",
    )
    ap.add_argument(
        "--check-every",
        type=int,
        default=300,
        help="default intervention-check cadence (control steps); completion "
        "defaults to 2x this. Both are editable live in the UI",
    )
    ap.add_argument(
        "--keep-rolling",
        action="store_true",
        help="start with the completion-check hold OFF too. Defaults: hold on "
        "completion, keep rolling on intervention, hold on restoration; each "
        "check has its own live UI toggle.",
    )
    ap.add_argument(
        "--completion-every",
        type=int,
        default=None,
        help="override the completion-check cadence (default 2x the intervention gap)",
    )
    ap.add_argument(
        "--intervention-every",
        type=int,
        default=None,
        help="override the intervention-check cadence (these checks run in "
        "the background while the policy rolls)",
    )
    ap.add_argument(
        "--intervention-stride",
        type=int,
        default=30,
        help="steps between the history frames the intervention check sees "
        "(30 = a 2 s window at 30 Hz with the default 3 frames); live-editable "
        "in the UI as window seconds + frame count",
    )
    ap.add_argument(
        "--vlm-endpoint",
        default=os.environ.get("FAILRECOVER_VLM_ENDPOINT", monitor.DEFAULT_ENDPOINT),
        help="OpenAI-compatible Chat Completions URL (env FAILRECOVER_VLM_ENDPOINT)",
    )
    ap.add_argument(
        "--vlm-model",
        default=os.environ.get("FAILRECOVER_VLM_MODEL", monitor.DEFAULT_MODEL),
        help="VLM model id (env FAILRECOVER_VLM_MODEL). OpenAI/GPT ids switch "
        "the request to that dialect (max_completion_tokens, no temperature)",
    )
    ap.add_argument(
        "--vlm-api-key-env",
        default=os.environ.get("FAILRECOVER_VLM_API_KEY_ENV", monitor.DEFAULT_API_KEY_ENV),
        help="name of the environment variable holding the VLM API key "
        "(env FAILRECOVER_VLM_API_KEY_ENV)",
    )
    ap.add_argument("--vlm-image-width", type=int, default=None)
    ap.add_argument(
        "--vlm-composite-width",
        type=int,
        default=None,
        help="width of 2x2 composite tiles after tiling (composite layout "
        "only; default: --vlm-image-width)",
    )
    ap.add_argument(
        "--vlm-effort",
        default=None,
        choices=("low", "medium", "high"),
        help="cap the VLM's reasoning effort (faster, less accurate verdicts; "
        "default: full thinking)",
    )
    ap.add_argument(
        "--vlm-layout",
        default=None,
        choices=monitor.LAYOUTS,
        help="VLM request image layout; default composite (one 2x2 tile per "
        "moment), interleaved = the original timestep-major request. Also "
        "settable live from the UI.",
    )
    ap.add_argument(
        "--no-vlm",
        action="store_true",
        help="start with VLM status checking switched off (toggle it on in "
        "the UI; without an API key it stays unavailable)",
    )
    ap.add_argument(
        "--proximity-deg",
        type=float,
        default=6.0,
        help="leader/follower proximity that completes reverse sync",
    )
    ap.add_argument(
        "--sync-hold-secs",
        type=float,
        default=2.0,
        help="how long the sync button must be held before the release toggles the takeover on/off",
    )
    ap.add_argument(
        "--no-leader-arm",
        "--no-leader-arms",
        dest="no_leader_arm",
        action="store_true",
        help="do not connect to leader-arm services; disables reverse-sync "
        "takeover and human demo recording",
    )
    ap.add_argument(
        "--operator",
        default=getpass.getuser(),
        help="operator name stored in each episode's metadata (default: the login name)",
    )
    ap.add_argument("--data-root", type=Path, default=Path("data") / "failrecover")
    ap.add_argument(
        "--no-bag",
        action="store_true",
        help="skip the replay bag (events + downsampled videos)",
    )
    ap.add_argument("--bag-fps", type=float, default=5.0)
    ap.add_argument(
        "--bag-width",
        type=int,
        default=0,
        help="bag video width; 0 = the cameras' native resolution (default), "
        "e.g. 320 downsizes for smaller bags",
    )
    ap.add_argument(
        "--bag-segment-secs",
        type=float,
        default=60.0,
        help="bag video segment length; completed segments are finalized while "
        "running, so a killed harness loses at most this much footage",
    )
    ap.add_argument(
        "--robot",
        default="sim",
        help="robot backend: 'sim' (the simulated station, default) or "
        "'package.module:ClassName' implementing failrecover.robot.RobotBackend "
        "(see REAL_ROBOT.md)",
    )
    ap.add_argument(
        "--robot-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="backend option, repeatable (sim: pace=0, leader_arms=false, operator=false)",
    )
    ap.add_argument(
        "--open-browser",
        action="store_true",
        help="launch a browser on the UI covering the whole monitor: "
        "Chrome/Chromium --start-fullscreen (F11 toggles back), else Firefox "
        "--kiosk (Alt+F4 closes), else the default browser in a window (click "
        "the alert screen or press F for full screen). Runs in its own browser "
        "profile so an already-open browser cannot swallow the flags",
    )
    ap.add_argument(
        "--intervention-alert",
        action="store_true",
        help="start the UI as a full-screen alert: solid green while the "
        "policy runs or the harness idles, solid red when a human has to "
        "act. Enter drops to the normal console for that intervention (green "
        "again once it is over), Esc leaves the mode; the Display toggle in "
        "the console turns it back on",
    )
    return ap, ap.parse_args(argv)


def parse_robot_options(pairs) -> dict:
    """KEY=VALUE pairs -> kwargs; values that are valid JSON are decoded."""
    options = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--robot-option expects KEY=VALUE, got {pair!r}")
        try:
            options[key.strip()] = json.loads(value)
        except ValueError:
            options[key.strip()] = value
    return options


def default_task_dir() -> Path:
    """Start with the bundled tasks. Keep learned skills and session history local."""
    directory = DEFAULT_META_DIR
    directory.mkdir(parents=True, exist_ok=True)
    for template in TASK_TEMPLATES.glob("*.json"):
        try:
            with (directory / template.name).open("xb") as dest:
                dest.write(template.read_bytes())
        except FileExistsError:
            continue
    return directory


def main(argv=None):
    ap, args = parse_args(argv)

    # The UI endpoint enforces [10, max_steps] on live edits; the CLI must not
    # be a bypass (a gap < 1 would hold the robot every control step).
    # `is None` (not `or`): an explicit 0 should error, not fall back.
    intervention_every = (
        args.intervention_every if args.intervention_every is not None else args.check_every
    )
    completion_every = (
        args.completion_every if args.completion_every is not None else 2 * intervention_every
    )
    for name, val in (
        ("--completion-every", completion_every),
        ("--check-every/--intervention-every", intervention_every),
    ):
        if not 10 <= val <= args.max_steps:
            ap.error(f"{name} must be in [10, {args.max_steps}], got {val}")

    if args.tile_goal < 1:
        ap.error(f"--tile-goal must be >= 1, got {args.tile_goal}")

    if args.meta_dir is None:
        args.meta_dir = default_task_dir()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Timed Start: validate its inputs now, not 30 s in with the arms live.
    if args.start_rollout_after is not None:
        if not math.isfinite(args.start_rollout_after) or args.start_rollout_after < 0:
            ap.error(
                "--start-rollout-after must be a finite number of seconds >= 0, "
                f"got {args.start_rollout_after!r}"
            )
        if not valid_task_name(args.task_name):
            ap.error(
                "--start-rollout-after needs --task-name (letters/digits/_/-), "
                f"got {args.task_name!r}"
            )
        if (
            not (args.meta_dir / f"{args.task_name}.json").is_file()
            and not args.instruction.strip()
        ):
            ap.error(
                f"--start-rollout-after: task '{args.task_name}' has no meta file in "
                f"{args.meta_dir} — pass --instruction to create it"
            )

    try:
        backend = load_backend(args.robot, **parse_robot_options(args.robot_option))
    except ValueError as e:
        ap.error(str(e))

    # VLM monitor (fail fast on a missing key, before touching hardware). It is
    # built whenever a key exists, even with --no-vlm, so the UI toggle can
    # switch monitoring back on mid-session; it is idle while off.
    api_key = monitor.load_api_key(args.vlm_api_key_env)
    if not api_key and not args.no_vlm:
        sys.exit(
            f"{args.vlm_api_key_env} is not set (the VLM monitor needs it). "
            "Export it, or pass --no-vlm to start without monitoring."
        )
    checker = None
    if api_key:
        kw = {
            "control_hz": args.control_freq,
            "model": args.vlm_model,
            "endpoint": args.vlm_endpoint,
        }
        if args.vlm_image_width:
            kw["image_width"] = args.vlm_image_width
        if args.vlm_composite_width:
            kw["composite_width"] = args.vlm_composite_width
        if args.vlm_effort:
            kw["reasoning_effort"] = args.vlm_effort
        if args.vlm_layout:
            kw["layout"] = args.vlm_layout
        checker = monitor.VLMMonitor(api_key, **kw)

    # Recordings: <data-root>/<UTC datetime>/{success,recover,expand}/
    if args.resume:
        session_dir = args.resume.resolve()
        if not session_dir.is_dir():
            ap.error(f"--resume: {session_dir} is not a directory")
        if not any((session_dir / label).is_dir() for label in LABELS):
            ap.error(
                f"--resume: {session_dir} has no success/recover/expand buckets — "
                "not a fail-recover session dir"
            )
    else:
        stamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%d-%H-%M-%S")
        session_dir = args.data_root / stamp
    for label in LABELS:
        (session_dir / label).mkdir(parents=True, exist_ok=True)
    if args.resume:
        found = {
            label: sum(1 for p in (session_dir / label).iterdir() if p.is_dir()) for label in LABELS
        }
        print(
            f"RESUMING {session_dir} — existing episodes: "
            + ", ".join(f"{label} {n}" for label, n in found.items())
        )
    else:
        print(f"recording to {session_dir}")

    print(f"robot backend: {backend.describe()}")
    try:
        stack = build_stack(
            backend,
            session_dir=session_dir,
            operator=args.operator,
            control_freq=args.control_freq,
            policy_server=args.policy_server,
            instruction=args.instruction,
            execute_horizon=args.execute_horizon,
            async_chunking=args.async_chunking,
            policy_latency_steps=args.policy_latency_steps,
            low_pass=not args.no_low_pass_filter,
            leader_arms=not args.no_leader_arm,
            proximity_deg=args.proximity_deg,
            sync_hold_secs=args.sync_hold_secs,
            recover_policy_server=args.recover_policy_server,
            recover_timeout=args.recover_timeout,
        )
    except StackError as e:
        sys.exit(str(e))

    # Session bag: dialog + VLM exchanges + four-camera video, recorded only
    # while a round is active.
    session_bag = None
    if not args.no_bag:
        bag_dir = session_dir / "bag"
        if bag_dir.exists():  # resumed (or re-launched) session: a fresh bag
            stamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%H%M%S")
            bag_dir = session_dir / ("bag-" + stamp)
        session_bag = SessionBag(
            bag_dir,
            video_width=args.bag_width,
            video_fps=args.bag_fps,
            segment_secs=args.bag_segment_secs,
        )
        print(
            f"replay bag at {bag_dir} — replay later with: "
            f"python -m failrecover.replay.viewer --bag {bag_dir}"
        )

    session = FailRecoverSession(
        env=stack.env,
        base_env=stack.base_env,
        recorder=stack.recorder,
        policy=stack.policy,
        pausable=stack.pausable,
        checker=checker,
        session_dir=session_dir,
        meta_dir=args.meta_dir,
        completion_every=completion_every,
        intervention_every=intervention_every,
        max_steps=args.max_steps,
        vlm_enabled=not args.no_vlm,
        intervention_stride=args.intervention_stride,
        bag=session_bag,
        recover_policy=stack.recover_policy,
        recover_max_steps=args.recover_max_steps,
        consec_limit=args.consec_limit,
        control_hz=args.control_freq,
        task_prefill=args.task_name,
        instruction_prefill=args.instruction,
        tile_goal=args.tile_goal,
        tile_count_task=args.tile_count_task,
        hold_checks={
            "completion": not args.keep_rolling,
            "intervention": False,
            "restoration": True,
        },
    )
    if session_bag is not None:
        session_bag.start_video(
            lambda: {name: cam.get_image() for name, cam in stack.base_env.cameras.items()},
            active=session.bag_active,
            held=session.bag_hold,
        )
    stack.backend.on_session(session)
    session.log_event(
        "harness ready — stage the arms with Ready pose / Home, "
        "type the task name (a known name loads its meta file) "
        "and press Start (the rollout begins from the pose the "
        "arms are in)"
    )
    if args.no_leader_arm:
        session.log_event(
            "leader arms are OFF (--no-leader-arm): reverse-sync takeover "
            "and human demos are unavailable; an unhandled intervention "
            "homes the robot and stops rollout",
            "alert",
        )
    if args.no_vlm:
        session.log_event(
            "VLM status checking is OFF (--no-vlm): no automatic "
            "finish/intervene detection"
            + (
                " — switch it on with the VLM monitor toggle"
                if checker
                else ", and no API key to turn it on"
            ),
            "alert",
        )
    if args.start_rollout_after is not None:
        session.schedule_start(
            args.start_rollout_after, task_name=args.task_name, instruction=args.instruction
        )
    try:
        web_server.serve(
            session,
            host=args.host,
            port=args.port,
            intervention_alert=args.intervention_alert,
            on_ready=launch_browser if args.open_browser else None,
        )
    finally:
        if session_bag is not None:
            session_bag.close()
        stack.close()


if __name__ == "__main__":
    main()
