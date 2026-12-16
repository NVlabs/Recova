<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Failure discovery and recovery

[Digital twins](../README.md) · [Workflow and API](../WORKFLOW.md) · [Skill catalog](skills.md)

Recova starts with a replay of the original demonstration. It changes the
initial layout, runs the same commands and saves the first failed grasp in
each trial. A recovery must use the robot to reach the original goal while
preserving earlier placements.

## Start with an existing twin

Use the [component environment](../README.md#installation) from `Recova/digital-twin`.
Set `TWIN` to the task folder containing `config.json`. Keep the recording accessible.

```bash
./run_digital_twin.sh --twin "$TWIN" --provider openai --model gpt-6.3-astra
```

Use `--no-agent` to run only the built-in and saved controllers. A new
agent session can target unresolved modes from the previous sweep.
The [provider guide](../WORKFLOW.md#choosing-the-input-and-model) covers
Claude, OpenAI and custom commands.

| Command | Effect |
| --- | --- |
| `./run_digital_twin.sh --twin "$TWIN" --status` | Show the live URL, workflow status and gallery counts. |
| `./recover_digital_twin.sh --twin "$TWIN" --status` | Inspect failure modes and case counts. |
| `./run_digital_twin.sh --twin "$TWIN" --continue-recovery` | Continue an interrupted recovery session. |
| `./run_digital_twin.sh --twin "$TWIN" --report-only --examples-per-mode 0` | Rebuild the gallery with every verified example. |
| `./run_digital_twin.sh --twin "$TWIN" --force` | Archive the old sweep and run a fresh plan with the saved controllers. |

`recover_digital_twin.sh` also runs this workflow. Its `--continue` flag
resumes recovery. Its `--max-rounds` option sets the recovery round limit.

## What happens in a sweep

1. **Replay the original layout.** The simulator uses the recorded command
   and observation times. Each grasp defines a phase with an arm, an object,
   a goal and a tolerance.
2. **Perturb the layout.** Translate and rotate the group of objects, then
   test shifts of individual objects in separate trials. Let them settle.
   Save the state of the first missed goal in each trial.
3. **Group failures.** A case records one failure. A mode groups similar cases
   for the same object, such as `missed_grasp:teal_plate` or `dropped:wooden_spoon`.
   A suffix such as `@shifted` records where the object ended up.
4. **Retry a missed grasp.** When the robot has yet to carry the object,
   the built-in controller can replay the grasp relative to the new pose.
   The trial continues from a successful recovery, which can expose a later failure.
5. **Develop controllers.** The selected model follows the
   [solver playbook](../digital_twin/autorecover/RECOVERY_PLAYBOOK.md)
   and tests solutions for the remaining modes.
6. **Verify and publish.** Recova reruns the controllers on failed trials.
   The gallery groups successful examples by skill. Each has an instruction,
   a failure clip and a recovery clip. Unsolved cases stay in the run records.

## Sweep settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--levels` | `5:2,10:4,20:6,40:10` | Maximum displacement in mm and yaw change in degrees |
| `--per-level` | 6 | Group layouts at each level |
| `--object-trials` | 3 | Individual shifts per grasped object |
| `--seed` | 0 | Layout plan seed |
| `--settle` | 4 | Settling time in seconds |
| `--workers` | Up to 12 | Concurrent simulations |
| `--recovery-rounds` | 8 | Controller evaluation rounds per stage |
| `--solve-rounds` | 1 | Maximum number of solving sessions |
| `--modes-limit` | 8 | Maximum unresolved modes per solving session |
| `--try-limit` | 20 | Suggested test budget per mode |
| `--examples-per-mode` | 1 | Pairs per successful controller and mode. Zero includes every saved success. |

The solver prioritizes unresolved modes up to the configured limit.
A controller may handle multiple cases. Only verified solutions appear
in the report.

## Files to keep

Inside `TWIN/recovery/`, preserve the scene and trial states for replay and
report generation.

| Path | Contents |
| --- | --- |
| `task.json` | Phases, goals and tolerances |
| `plan.json` | Layouts in the sweep |
| `failures.json` | Modes, cases and controller outcomes |
| `solutions/` | Python controllers |
| `trials/tNNN/` | Trial results, state logs and failure snapshots |
| `scene/` | Compiled model and original controls |
| `session.json`, `report.json`, `history.jsonl` | Solver records when available |
| `work/` | Local logs, scratch files and archived sweeps |

## Write and test a controller

Create a Python module in `TWIN/recovery/solutions/`. A controller can match
one `MODE` or several `MODES`, including shell patterns. Use a short title
and an instruction that names the action and the object.

```python
MODE = "missed_grasp:teal_plate"
SOURCE = "agent"
TITLE = "Recover a missed plate grasp"
INSTRUCTION = "Regrasp the teal plate"
DESCRIPTION = "Repeat the grasp at the plate's current pose."


def recover(env, case):
    env.retry_phase(case.phase)
```

The environment starts from the failed state. Use motion commands such as
`move`, `hold` and `retry_phase` and inspect the scene with `observe` and `site`.
Recova rejects solutions that write simulator state directly. After the
controller returns, it checks release, position, orientation, support and
earlier placements before continuing the demonstration.

Choose a case and solution from your own run.

```bash
python -m digital_twin.autorecover modes --twin "$TWIN"
python -m digital_twin.autorecover cases --twin "$TWIN" --mode missed_grasp:teal_plate
python -m digital_twin.autorecover show --twin "$TWIN" --case t014_p3 --output runs/show
python -m digital_twin.autorecover try --twin "$TWIN" --solution "$TWIN/recovery/solutions/plate.py" --output runs/try
python -m digital_twin.autorecover recover --twin "$TWIN"
python -m digital_twin.autorecover report --twin "$TWIN"
```

`prepare`, `sweep` and `solve` also run individually. Each layout is a single
test of that twin and its configured tolerances. Controllers use simulated
object poses. Transferring a skill to hardware requires state estimation
and independent validation.
