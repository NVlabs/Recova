<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Fail-recover harness

The rollout loop of Recova (paper Sec. 3.3, Alg. 1, App. A–C). A task policy drives a bimanual station at 30 Hz, a VLM monitor checks progress, a learned recovery policy attempts the recoveries it knows, and a human takes over through the leader arms when needed. Every round is saved as Success, Recover or Expand data for the next DAgger round. One harness process runs per station; one operator supervises several stations through their status displays.

This release runs the harness on a **simulated station**. The robot behind the loop is a small backend interface ([`failrecover/robot.py`](failrecover/robot.py)): the simulation implements it, and [`REAL_ROBOT.md`](REAL_ROBOT.md) explains how to implement it for a real robot. Nothing else changes between the two.

```
harness/
├── failrecover/
│   ├── session.py        # Alg. 1: the 30 Hz control loop and the round state machine
│   ├── monitor.py        # VLM monitor: requirement, completion, intervention and restoration queries (App. B)
│   ├── stack.py          # Episode recorder, speed limiter, action chunking, low-pass filter, human takeover
│   ├── robot.py          # The robot interface: RobotEnv, TeleopDevice, RobotBackend
│   ├── sim.py            # The simulated station: robot, leader arms, toy policy server, scripted operator
│   ├── policy_client.py  # HTTP client of the task and recovery policy servers
│   ├── task_meta.py      # Per-task instruction, completion requirement and the learned-skill registry
│   ├── bag.py, replay/   # Session log (events, VLM exchanges, video) and its replay viewer
│   ├── web/              # Operator UI: controls and the green/red status display (App. C.1)
│   └── run.py            # Command line
├── tasks/                # Task meta files: mahjong_draw and its recovery task
├── tests/
└── REAL_ROBOT.md         # Running the harness on a real robot
```

## 🔧 Installation

```bash
cd harness
uv venv && uv pip install -e ".[test]"   # or: pip install -e ".[test]"
```

The harness depends on NumPy, OpenCV and Requests only. The policy servers it talks to (openpi π0.5 in the paper) are not part of this release.

## 🚀 Run in simulation

```bash
python -m failrecover --task-name mahjong_draw --no-vlm
```

This starts the simulated station, a toy task-policy server and the operator UI at http://localhost:8890. Press **Start**: the harness rolls out the toy policy and keeps starting new rounds until **Stop rollout**. Press **Intervene** for the three-way menu (adjust the scene, expand demo, recover demo); a scripted operator performs every human takeover on the simulated leader arms, so each path of Alg. 1 can be watched end to end. Episodes land under `data/failrecover/<session>/` in the raw YAM format and the session log can be replayed afterwards (below).

- **With the VLM monitor.** Export the API key (default `GEMINI_API_KEY`) and drop `--no-vlm`: the requirement, completion, intervention and restoration queries run on the synthetic frames. The frames are cartoons, so this exercises prompts, layouts and latencies rather than judgement.
- **With real policies.** `--policy-server http://host:8000` points the simulated robot at a real task-policy server; `--recover-policy-server` adds the recovery policy. The simulation is a stand-in for the hardware, not a physics model: the arms follow their targets with a lag and the scene never changes.
- **Simulation options** (`--robot-option key=value`): `pace=0` runs as fast as possible, `operator=false` leaves the takeovers to code that drives the leader arms (as the tests do), `leader_arms=false` or `--no-leader-arm` runs policy-only.

## 🤖 Run on a real robot

A real station is a backend: a `RobotEnv` (observations, joint targets, cameras), an optional `TeleopDevice` (leader arms with buttons) and a `RobotBackend` that builds them, selected with `--robot package.module:ClassName` and configured with `--robot-option key=value`. [`REAL_ROBOT.md`](REAL_ROBOT.md) lists the contract, the bring-up steps and the safety notes.

```bash
export GEMINI_API_KEY=...
python -m failrecover --robot my_station.backend:Backend --robot-option host=robot-pc \
    --policy-server http://localhost:8000 --recover-policy-server http://localhost:8001 \
    --task-name mahjong_draw --intervention-alert --open-browser
```

## ⚙️ Settings

Defaults match Alg. 1: completion check every N_c = 600 steps with the robot held, intervention check every N_i = 300 steps in the background, T_max = 5400 steps per attempt, T_rec = 1500 steps per recovery attempt, c_max = 2. The intervention query sees the initial composite, the two most recent snapshots (one second apart), the round's last three verdicts and the known recovery instructions. Each image is a 448×336 composite of the four cameras (`--vlm-layout composite`, the default). Verdicts are tagged with their round and submission step, stale ones are dropped, and a completion query still in flight takes precedence over an intervention verdict (App. A).

VLM: `--vlm-endpoint` (any OpenAI-compatible Chat Completions URL; default Google's Gemini endpoint), `--vlm-model` (default `gemini-3.8-flash`, as in the paper), `--vlm-api-key-env` (default `GEMINI_API_KEY`); each also reads an environment variable (`FAILRECOVER_VLM_ENDPOINT`, `FAILRECOVER_VLM_MODEL`, `FAILRECOVER_VLM_API_KEY_ENV`). Model ids that start with `openai/` or `gpt-` switch the request to the OpenAI dialect. The key is never written to disk.

Other flags: `--no-vlm` starts with monitoring off; `--vlm-layout` switches the image layout; `--keep-rolling` does not hold the robot during completion checks; `--resume SESSION_DIR` appends to an existing session; `--start-rollout-after N` starts automatically after N seconds; `--no-leader-arm` runs policy-only; `--meta-dir` and `--data-root` set the task meta and recording locations. The UI's dropdowns and fields change most check settings live. `python -m failrecover --help` lists everything.

### Task meta files

`tasks/<task_name>.json` caches the task instruction, the completion requirement (written once by M_req when empty) and behavior notes for the monitor. It also holds `learned_recover_skills`, the registry K_ρ: the recovery instructions the recovery policy was trained on; edit it by hand after fine-tuning. The harness appends per-session trajectory counts and the recovery instructions it collected; together with the registry these form the instruction set K offered to the intervention query. The release ships the mahjong drawing task (`mahjong_draw.json`) and its recovery task (`mahjong_recover.json`); a new task name creates its meta file on first Start.

### Policy server protocol

```
POST /act    {"top_cam", "left_cam", "right_cam", ["bottom_cam"], "state",
              "instruction", "session_id"}  ->  {"actions": (H, 14) list}
POST /reset  {"session_id"}                 (optional)
GET  /health                                (preflight)
```

Arrays use the json_numpy format `{"__numpy__": base64, "dtype", "shape"}`. `state` and the actions are 14-D absolute joint targets: [left j0–j5, left gripper, right j0–j5, right gripper]. Instructions are sent lowercased, without trailing punctuation. The client executes the first `--execute-horizon` steps of each chunk; `--async-chunking` prefetches the next chunk while the current one executes.

## 💾 Data layout

```
<data-root>/<UTC YYYY-MM-DD-HH-MM-SS>/
  success/<episode>/   policy rollouts that completed the task (S_k)
  recover/<episode>/   human recovery segments, annotated with the recovery instruction (R_k)
  expand/<episode>/    human task demonstrations (E_k)
  bag/                 session log: events.jsonl, vlm/<query>/, video/<cam>_<seg>.mp4
```

Episodes use the raw YAM format the digital twins are built from: per-step arrays, four camera videos with one frame per step, `action-source.json` (policy / human / hold / recover_policy per step) and `metadata.json`. The harness adds a `failrecover` block: label, task, requirement, recovery instruction, scene_intact, consecutive count and all of the round's verdicts. The metadata also stores the operator name (`--operator`, default: the login name) and whatever the backend reports about the robot and cameras; scrub serials and host names before publishing data.

Replay a session log, or browse every session under a data root:

```bash
python -m failrecover.replay.viewer --bag data/failrecover/<session>/bag
python -m failrecover.replay.browse --data-root data/failrecover
```

## 🧪 Tests

```bash
python -m pytest tests          # a few minutes, entirely in simulation
```

`tests/test_session_sim.py` runs the full round machine on the simulated station: success, recover, retry and demo rounds, recovery-policy attempts, background checks, the intervene menu, timed start, the web UI, the session log and its replay, and resuming a session. The other tests cover the monitor's golden prompts and layouts, the task metas, the session bag, the replay viewer and browser (the player logic runs under node if it is installed), the web API, the policy client and leaderless operation.

## 📌 Scope

- **Autonomous recoveries are not saved.** When a recovery-policy attempt passes the restoration check, the harness counts it (UI, task meta, session log) but does not save its trajectory as an episode. Alg. 1 adds such attempts to A_k; this code does not produce A_k.
- **The simulation is a stand-in for the hardware.** It exercises the control loop, the recording and the takeover machinery; it does not simulate the task, so VLM verdicts on its frames carry no meaning.
- **Task metas.** Only the mahjong drawing task and its recovery task have meta files here.
