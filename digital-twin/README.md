<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Digital twins and recovery skills

This component covers two parts of the paper: building a MuJoCo digital twin of a real YAM workstation from one recorded demonstration (Sec. 3.2), and the 24 recovery skills a coding agent developed inside the four twins (App. D). A twin is a MuJoCo scene in which replaying the recording's unmodified actions reproduces what the cameras saw; the skills are code-as-policy programs that run in the accepted twins.

```
digital-twin/
├── digital_twin/
│   ├── builders/                          # One builder per task family: recording + evidence → task folder
│   ├── scene/, replay/, analysis/, monitor/   # Scene assembly, replay, diagnostics, the review monitor
│   ├── autobuild/                         # The Claude Code session that builds and revises a twin
│   ├── grounding/                         # Sim-vs-real alignment: real-object masks, scorecards, the alignment curve
│   └── skills/                            # Task policies, the recovery skills and their frozen evaluations
├── tasks/                                 # One folder per twin: scene, assets, config.json and the evidence behind every estimate
├── scenes/                                # The accepted scenes the skills run in: pencil_box, rings, mahjong_draw, mahjong_discard
├── data/                                  # Source recordings go here (not included)
├── build_digital_twin.sh, serve_digital_twin.sh
├── tests/
└── ASSETS.md                              # Provenance and license status of every bundled mesh and texture
```

## 🔧 Installation

Requires [`uv`](https://docs.astral.sh/uv/) (or a virtual environment and `pip install -e '.[test]'`) and a GPU or software EGL for headless rendering.

The optional grounding backend can download SAM 2.1 and Grounding DINO from Hugging Face on first use. See the [model licenses](../third_party_dependency.LICENSE).

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
cd digital-twin
uv sync --extra test                                       # twins, replays and the recovery skills
uv sync --extra test --extra autobuild                     # + Claude Code sessions that build twins
uv sync --extra test --extra autobuild --extra grounding   # + SAM 2 for the sim-vs-real metrics (several GB)
export MUJOCO_GL=egl                                       # osmesa and glfw also work
```

The package pins `mujoco==3.13.0` and `numpy==2.2.6`; saved replays and skill evaluations reproduce bit for bit only with these versions. `./build_digital_twin.sh --doctor` checks rendering, the Agent SDK, credentials, recordings and the segmentation backend.

## 🧩 Recovery skills

The skills need no robot and no recordings; they run in the scenes in `scenes/`:

```bash
python -m digital_twin.skills.evaluate rings_recoveries --output runs/rings_recoveries --workers 4 --check
python -m digital_twin.skills.render runs/rings_recoveries --workers 4     # videos and runs/rings_recoveries/index.html
```

### What a skill is

Each skill is a code-as-policy program in `digital_twin/skills/<family>/recoveries.py`. It **detects** its failure from simulator state (body poses, contacts, contact forces, IK reachability), **recovers** by commanding only the twin's 14 position actuators (six joints and one gripper per arm), and **finishes the task**. The skills use no images, no learned perception and no demonstration data, and after the reset nothing writes object poses or applies forces: a recovery always continues the physics episode in which the failure happened. All families share one motion layer (`skills/core.py`: damped-least-squares IK, Cartesian and joint-space moves, the episode record), and each family also provides the task policy its skills recover.

| Family | Paper task | Scene | Task policy |
|---|---|---|---|
| `pencil_box` | Pack the Pencil Box | `scenes/pencil_box` | The left arm picks the Apple Pencil and seats it in the tray recess. |
| `rings` | Stack the Rings | `scenes/rings` | The right arm inserts the green ring over the peg onto the blue ring. |
| `mahjong` (draw) | Draw a Tile | `scenes/mahjong_draw` | Pick the exposed wall tile, lay it flat, pivot it upright, add it to the hand. |
| `mahjong` (discard) | Discard a Tile | `scenes/mahjong_discard` | Discard the third hand tile face up, then close the gap in the hand. |

### The skills

**Code** is the identifier used in events and in each episode's `result.json`.

<details>
<summary><b>Pack the Pencil Box</b> (7 skills)</summary>

| Paper name | Code | Failure | Recovery |
|---|---|---|---|
| Re-grasp a missed pencil | `reacquire_pickup` | The pencil is not held after the lift. | Open the gripper, re-observe the pencil and pick it again. |
| Nudge a misplaced pencil in | `funnel_rim` | The released pencil is not seated in the tray. | Brush an overhanging end toward the cavity, then straddle both rims with open jaws and close them slowly so the pencil settles. The pencil is never lifted. |
| Rebalance an off-center grasp | `grasp_rebalance` | The held pencil is off-centre or tilted in the fingers. | Lower the pencil onto clear table space, release it, regrasp it at its centre and place it. |
| Withdraw a blocking sleeve | `clear_sleeve` | The sleeve covers the line along which the pencil is placed. | The left hand braces the tray while the right hand pulls the sleeve clear; then pick and place the pencil. |
| Bring an unreachable tray in | `relocate_tray` | The tray is out of the left arm's reach. | The right arm lifts the tray into the shared workspace; the left arm then picks and places the pencil. |
| Tilt the tray to free a jammed pencil | `rock_tray` | The pencil is caught on the rounded end of the tray. | Lift the tray and pitch it toward the caught end so the pencil slides in, then level it and set it down. |
| *(not in the paper)* | `relay_pen` | The pencil is out of the left arm's reach but within the right arm's. | The right arm moves the pencil onto shared table space; the left arm picks and places it. |

</details>

<details>
<summary><b>Stack the Rings</b> (6 skills)</summary>

| Paper name | Code | Failure | Recovery |
|---|---|---|---|
| Re-grasp a missed ring | `reacquire_ring` | The ring is not held after the lift. | Open the gripper, back off, re-observe the ring, regrasp, and insert with a guarded descent. |
| Realign a ring on the peg rim | `recenter_ring` | The ring presses on the peg rim instead of threading. | Lift clear of the rim, check the ring is unloaded, and retry the guarded insertion from re-observed poses. |
| Move the idle arm clear | `yield_workspace` | The idle arm is in the approach corridor. | Move the idle arm out of the corridor in joint space, check the ring is still held, then insert. |
| Level a ring stuck on the tip | `level_released_ring` | The released ring sits tilted on the peg tip. | Press the tilted ring with spaced fingers in small steps until it threads, then back off so it slides down. |
| Retrieve with the other arm | `relay_unreachable_ring` | The ring is out of the right arm's reach but within the left arm's. | The left arm carries the ring around the peg to shared table space; the right arm picks and inserts it. |
| Move a blocking ring aside | `clear_neighbor_ring` | Another ring blocks the grasp of the target ring. | Grasp the blocking ring from another direction and set it aside, then pick and insert the target ring. |

</details>

<details>
<summary><b>Draw a Tile</b> (6 skills)</summary>

| Paper name | Code | Failure | Recovery |
|---|---|---|---|
| Lower a missed wall grasp | `lower_wall_regrasp` | The grasp closed above the tile and lifted nothing. | Open the gripper, home, and regrasp at the right height. |
| Undo a wrong wall pick | `restore_wrong_wall_pick` | A neighbouring wall tile was lifted instead of the target. | Put it back at its original pose, then draw the right tile. |
| Retrieve a dropped wall tile | `retrieve_table_spill` | The tile was dropped mid-carry. | Pick the spilled tile, lay it flat at the staging spot, then continue. |
| Complete a failed stand-up | `complete_supported_pivot` | The tile fell back flat during the pivot. | Repeat the full table-supported pivot. |
| Correct a rotated insertion | `regrasp_and_square` | The tile was inserted rotated and away from the row end. | Regrasp the tile along its current yaw and re-place it square at the row end. |
| Close the final row gap | `slide_end_to_contact` | A gap remains between the new tile and the hand. | Grip the end tile and slide it into contact with the hand, with servo corrections. |

</details>

<details>
<summary><b>Discard a Tile</b> (6 skills)</summary>

| Paper name | Code | Failure | Recovery |
|---|---|---|---|
| Lower a missed grasp | `lower_regrasp` | The grasp closed above the tile and lifted nothing. | Open the gripper, home, and regrasp at the right height. |
| Return the wrong tile | `return_wrong_tile` | The hand's end tile was lifted instead of the target. | Put it back beside its neighbour, then discard the right tile. |
| Retrieve an early release | `retrieve_early_release` | The discard was dropped mid-carry. | Stand the spilled tile up, regrasp it and discard it. |
| Finish an incomplete tip | `lever_top_edge` | The discard is still standing after the tip stroke. | Repeat the full tip stroke. |
| Rebuild a split hand row | `repack_two_tiles` | The hand row has a gap after the slide. | Re-place the two end tiles against the rest of the hand. |
| Restore a toppled neighbor | `restore_toppled_neighbor` | A neighbouring hand tile was knocked onto its back. | Stand it up, put it back in the row, and compact the row if needed. |

</details>

### Evaluations

`python -m digital_twin.skills.evaluate <suite>` runs one of seven frozen suites: `pencil_box_task`, `pencil_box_recoveries`, `pencil_box_more_recoveries`, `rings_task`, `rings_recoveries`, `mahjong_draw` and `mahjong_discard`. Each is a small set of seeded episodes in which a skill's failure occurs and the skill has to recover and finish the task; the counts are controlled tests of the skills, not success rates. `--check` compares every episode's states and controls with the SHA-256 digests of the original evaluation (`skills/frozen_digests.json`); with the pinned versions, all 126 frozen episodes reproduce bit for bit. `--count N`, `--seed-offset K` and `--modes` run fresh trials. `skills.render` renders the saved states (no physics) into one video per episode, a clip per recovery and a gallery.

## 📼 Data

Recordings are raw YAM episode folders, one per demonstration, and are not included. Place or link the eight paper recordings as `data/recordings/<task>/<episode-id>/`; [`data/README.md`](data/README.md) lists them and the episode format: `T x 7` commanded joints and gripper per arm, the measured joints and gripper opening, timestamps, `metadata.json` and the four camera videos at one frame per sample.

## 🧱 Build a twin from a recording

A twin is accepted when the scene (objects, poses, contacts, cameras, gripper model) makes the unmodified demonstration play out like the real one; the recorded actions and their timing are never changed. The four paper twins were built this way, with a coding agent writing the builders under human review:

1. **Inspect the recording**: task phases, objects, hardware revision, camera calibration, controller settings.
2. **Write or adapt a builder** (`digital_twin/builders/`). It turns the recording and explicit evidence (`reconstruction.json`, `layout.json`) into a task folder: `station.xml` with its assets and a `config.json` that maps every recorded action column onto an actuator. Later twins start from an accepted one as a template and change only what the new recording requires.
3. **Replay once and review** in the monitor.
4. **Revise with evidence** and replay again; the reasoning behind every revision stays in the evidence files.
5. **Accept**: the accepted round's compiled model becomes the scene the skills run in (`scenes/`).

```bash
python -m digital_twin --config tasks/rings/insert_green/config.json              # replay once, then serve the monitor
python -m digital_twin --config tasks/rings/insert_green/config.json --headless   # replay and exit
python -m digital_twin --resume runs/<run-id>                                     # reopen a run, no replay
python -m digital_twin.replay.saved runs/<run-id>/round_001 --output /tmp/check   # replay a round again
```

The monitor (http://127.0.0.1:8765, loopback only) shows the replay next to the reference video, keyframe comparisons for every camera, a 3D view of any saved state and the physics diagnostics (contact forces, penetration, grasp traces, joint tracking). Each run lands in `runs/<run-id>/` with the configuration snapshot, hashed inputs and one `round_NNN/` folder per replay: the compiled model, `replay.mp4`, `states.npz`, the evaluation and diagnostics, keyframe comparisons and `summary.md`.

A task configuration is strict JSON (`digital_twin/config.py` defines every field): the MJCF scene and robot profile, gripper and solver settings, added objects and bounded parameters, camera calibration, how each recorded action column drives an actuator, the reference videos and the render settings. A recorded command outside an actuator's range aborts the replay rather than being clipped. [`tasks/README.md`](tasks/README.md) lists the twins, what each measured and estimated, and how to rebuild them. An optional `api_refinement` mode lets an LLM propose bounded parameter edits between replays (`tasks/synthetic` is a self-contained example); it was not used for the paper twins.

## 🤖 Build a twin with a Claude Code session

`build_digital_twin.sh` runs the loop above as one command. It starts a Claude Code session through the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/python) with the twin-builder playbook (`digital_twin/autobuild/PLAYBOOK.md`) and records everything the session did next to the twin it built.

```bash
./build_digital_twin.sh --doctor                                                      # check the environment once
./build_digital_twin.sh --recording /path/to/assemble_pen/<episode-id>                # build
./serve_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --port 8765            # review monitor
./build_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --instruction "The box is too large"
./build_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --continue             # resume a stopped session
./build_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --rerun                # replay again, no agent
./build_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --status               # session, report, history
```

The session inspects the recording, picks a family and a template twin, estimates the initial layout from the first frames, builds the task folder with the matching builder, previews the initial scene against the first frames until they line up, replays, reviews every phase against the four videos and revises with evidence until the replay budget is spent. Credentials come from the Claude Code login on the machine or `ANTHROPIC_API_KEY`; the recording is symlinked into `data/recordings/<task>/<episode-id>`.

| Option | Default | Meaning |
|---|---|---|
| `--output <folder>` | `tasks/<task>/<episode-id>` | Where the twin is written. |
| `--template <folder>` | chosen by the agent | Accepted twin to start from, e.g. `tasks/pencil_box/assemble_pen`. |
| `--model <id>`, `--effort low\|medium\|high\|xhigh\|max` | `claude-sonnet-5-5`, `max` | The session's model and reasoning effort. |
| `--max-rounds N`, `--max-turns N`, `--max-budget-usd X` | 4, 600, 150 | Full replays, agent turns and estimated spend before the session stops; a stopped session resumes with `--continue`. |
| `--notes "..."` | | Free text for the agent: what the task is, what matters. |
| `--overwrite` | | Build again into a folder that already holds a twin; the previous records are archived under `build/previous/`. |
| `--permission-mode` | `acceptEdits` | Auto-approve edits inside the component and an allowlist of shell commands; `bypassPermissions` runs every tool call. |

A build leaves the twin in `tasks/<task>/<episode-id>/`: the builder outputs (`config.json`, `layout.json`, `station.xml`, `assets/`, the evidence files) plus `build/REPORT.md` (what was built, the evidence, a phase-by-phase comparison, open issues), `report.json`, `session.json` (model, effort, cost, turns, verification problems), `history.jsonl`, `alignment/` (next section) and a gitignored `work/` folder with the transcript, inspection frames and previews. Guard rails keep an unattended session in its lane: it cannot write into recordings, `runs/`, `scenes/`, the skills, other twins or the harness code, and after the session the recording hashes and the protected files are verified; problems are listed in `build/session.json`. Exit code 0 means the report is `accepted` or `needs_review` and verification passed, 2 a failed, unverified or stopped session, 3 a session failure and 4 a usage error. The validation build of `assemble_pen/20260919T225734798480-da43d0cd` with Sonnet 5.5 at effort `high` took 11 minutes, 88 turns and $1.67 at list price.

The helpers the session uses are plain commands (`python -m digital_twin.autobuild <command> --help`): `inspect-recording`, `preview`, `locate`, `replay`, `review`, `compare`, and the alignment tools below.

## 📏 Sim-vs-real alignment

Every preview and replay of a build is scored against the real videos, so the review rests on numbers rather than on the agent's eye. Three groups, one primary metric each:

| Group | Primary metric | How |
|---|---|---|
| Static: initial scene vs the real first frame | object position error (mm); also yaw error and silhouette IoU | real vs rendered masks in the top camera, unprojected onto the table plane through the calibrated scene camera |
| Dynamic: replay vs the real video | per-phase object displacement error (mm); also end-pose error and timing lag | how far each object moved between gripper events in the video and in the simulation |
| Robot: recorded joints vs simulation | end-effector error (mm); also gripper and contact timing | forward kinematics of the recorded joint observations vs the simulated grasp site; needs no vision |

Real-object masks come from SAM 2.1 (`facebook/sam2.1-hiera-large` through `transformers`, the `grounding` extra), prompted by the twin's own rendered silhouettes on the first frame and propagated through the video (about 3 min for a 60 s recording on an RTX 3090 Ti); lost tracks are re-detected with Grounding DINO. Masks are cached under `<twin>/build/work/grounding/`. Frames in which an object is mostly hidden or cut by an arm are left out or marked partial. Without the `grounding` extra, builds still run and score the robot group only.

Inside the loop the agent uses the numbers at every step:

```bash
python -m digital_twin.autobuild fit-layout --config <twin>/config.json --write   # fit object x, y and yaw to the real first frame
python -m digital_twin.autobuild score --run runs/<run-id> --twin <twin>          # the scorecard of a replay
python -m digital_twin.autobuild divergence runs/<run-id>                         # the first phase where replay and video part
python -m digital_twin.autobuild window runs/<run-id>/round_001 --start 12 --duration 5 --set sleeve_table_friction=0.4
python -m digital_twin.autobuild oracle-replay --twin <twin>                      # diagnostic replay of the observed joints
./build_digital_twin.sh --twin <twin> --curve                                     # the alignment curve of the build
```

`fit-layout` fits the initial poses numerically, `divergence` localises the first interval in which the real and simulated object displacements differ, `window` and `search` re-simulate a few seconds from a saved state with a changed knob (friction, mass, paper compliance) before a full replay is spent, and `oracle-replay` drives the recorded observed joints instead of the commands to separate scene errors from arm tracking. Every scored iteration appends to `<twin>/build/alignment/history.jsonl`; `curve` draws `alignment_curve.png`, and when a session finishes the curve is appended to `build/REPORT.md`. A finished example is [`tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/build/REPORT.md`](tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/build/REPORT.md).

## 🧪 Tests

```bash
python -m pytest tests/builder tests/skills                       # a few minutes
RECOVA_SLOW_TESTS=1 python -m pytest tests/skills                 # adds full skill runs and bitwise reproductions
```

Without recordings in `data/recordings/`, the tests that need them are skipped.

## 📌 Scope

- Each twin is an estimate from one recording. Object geometry, masses, friction, initial poses, camera extrinsics and the effective gripper model were chosen during review so that the unmodified actions reproduce the observed outcome; a twin that reproduces one demonstration is not a validated model of the real station.
- The agent estimates; it does not measure. Accept a twin only after looking at the monitor and the scorecard.
- The skills are simulation programs. Running them on a real robot would need state estimation, which is not part of this code.
