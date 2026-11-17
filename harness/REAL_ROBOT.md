<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Running the harness on a real robot

The harness never talks to hardware directly. It drives a *backend*: three small classes, defined in [`failrecover/robot.py`](failrecover/robot.py), that describe a bimanual station in the terms the control loop needs. The simulated station in [`failrecover/sim.py`](failrecover/sim.py) is a complete backend and the reference for the contract. A real station provides the same three classes in a package of its own and is selected on the command line; everything above the backend is shared between simulation and the real robot:

```
                  session.py   Alg. 1: rollout, VLM checks, recovery attempts, takeover, Success/Recover/Expand
                  stack.py     episode recorder, speed limiter, action chunking, low-pass filter, takeover state machine
                  ------------------------------------------------------------------------------------------
backend           RobotEnv     observations, absolute joint targets, cameras          (required)
(yours)           TeleopDevice leader arms with buttons, for human takeover           (optional)
                  RobotBackend builds the two from --robot-option key=value           (required)
```

How the arms are controlled, how the cameras are read, how the leader arms are servoed and released, and how the buttons are wired are decisions of each implementation. This page lists what the harness expects and leaves the rest open.

## What a backend provides

### RobotEnv: the robot

One object for the whole station: two 6-DoF arms with grippers and four cameras. Every method runs on the harness's control thread and returns when done.

| Member | Meaning |
|---|---|
| `control_freq` | Control rate in Hz (the paper ran at 30). `step()` paces the loop at this rate. |
| `get_observation()` | A fresh observation without commanding anything. |
| `step(action)` | Command absolute joint and gripper targets, wait for the next control tick, return the observation taken after the command. |
| `reset(initial_state=None)` | Move both arms slowly (about two seconds) to the given joint/gripper pose, or to the home pose with open grippers, and return the observation once there. The harness calls it to home the robot between rounds and for the Home and Ready buttons. |
| `cameras` | `{"top", "bottom", "left", "right"}` cameras, each with `get_image()` returning the latest RGB frame; the UI and the session log read them while no round is active. `info()` is stored in episode metadata. |
| `joint_low`, `joint_high` | Per-joint position bounds. Policy outputs are clipped to them before execution. |
| `max_joint_speed`, `max_gripper_speed` | Per-step speed limits the harness enforces on every commanded target. Set them to what the robot can follow safely. |
| `metadata()` | Robot description written into every episode's `metadata.json` (robot model, firmware, camera serials, ...). |
| `close()` | Release the hardware. |

The observation and action layout is fixed:

| Key | Shape | Meaning |
|---|---|---|
| `left_joint_pos`, `right_joint_pos` | (6,) float32 | joint angles, rad (observation) or absolute targets (action) |
| `left_gripper_pos`, `right_gripper_pos` | (1,) float32 | normalized opening in [0, 1], 1 = open |
| `{top,bottom,left,right}_camera_image` | (H, W, 3) uint8 | RGB frames (640 x 480 on the YAM stations) |
| `source` (action only) | str | who produced the action: `policy`, `human`, `hold`, `recover_policy`; set by the harness, stored by the recorder |

The 14-D state vector sent to the policy servers and written into the recorded data is `[left j0..j5, left gripper, right j0..j5, right gripper]`.

### TeleopDevice: the leader arms

Human takeover needs a device the operator moves. The harness expects a pair of leader arms with three buttons, reported by role rather than by hardware position:

| Member | Meaning |
|---|---|
| `read()` | The leaders' pose as a 14-D state vector and the buttons `{"sync": bool, "pause": bool, "discard": bool}`. Called every control step; it must not block. |
| `servo_to(pose)` | Drive the leader arms toward a 14-D pose: reverse sync, called every control step until the leaders are within the proximity threshold of the robot. |
| `release()` | Stop servoing: the leaders go limp (gravity compensation) so the operator can move them. |

The gesture is the same on every station: hold the sync button for two seconds and release it to take over (the robot holds still, the leaders move to its pose, then the robot follows the leaders), and again to hand control back. The pause button opens the intervene menu, the discard button discards the round. A station without leader arms returns `None` from `make_teleop()` and runs policy-only: no reverse-sync takeover, no human demonstrations, and an intervention that the recovery policy cannot handle homes the robot and discards the round.

### RobotBackend: the wiring

```python
from failrecover.robot import RobotBackend

class Backend(RobotBackend):
    name = "my-station"

    def __init__(self, host="localhost", **options):
        super().__init__(host=host, **options)
        self.host = host

    def make_env(self, control_freq):
        return MyRobotEnv(self.host, control_freq)      # a RobotEnv

    def make_teleop(self):
        return MyLeaderArms(self.host)                   # a TeleopDevice, or None
```

`--robot my_package.station:Backend` selects it; repeated `--robot-option key=value` flags become constructor keyword arguments (values that are valid JSON are decoded). Optional hooks: `policy_server(requested)` to choose or start a policy server, `on_session(session)` once the session exists, `describe()` for the start-up banner, `close()`.

## Policy servers

The task policy and the recovery policy are each served by a process of their own, speaking the protocol in [`failrecover/policy_client.py`](failrecover/policy_client.py): `POST /act` with the three or four camera images, the 14-D state and the instruction returns a chunk of 14-D absolute joint targets; `GET /health` is the preflight. The harness executes the first `--execute-horizon` steps of each chunk, optionally prefetching the next chunk (`--async-chunking`), and low-pass filters the targets. The servers are not part of this release.

## Bringing a station up

1. **Implement the backend** in your own package and run its environment alone: observations have the keys and shapes above, `step()` holds the control rate, `reset()` moves slowly to the home pose.
2. **Policy-only first.** With the task-policy server running:

   ```bash
   python -m failrecover --robot my_package.station:Backend --robot-option host=robot-pc \
       --policy-server http://localhost:8000 --task-name mahjong_draw --no-vlm --no-leader-arm
   ```

   Use Home and Ready in the UI, press Start, press Stop. Check the saved episode under `data/failrecover/<session>/success/` (the raw YAM episode format, one frame per step in each video).
3. **Add the leader arms.** Drop `--no-leader-arm`; the harness probes `read()` once at start-up and refuses to start if the device does not answer. Rehearse the gesture: take over during a rollout (an Expand demonstration), hand back, and watch the recording land in `expand/`.
4. **Add the monitor.** Export the VLM API key and drop `--no-vlm`. The completion and intervention checks now run at their cadences; tune `--check-every`, the hold toggles and the history window from the UI.
5. **Add the recovery policy** with `--recover-policy-server` and list the instructions it was trained on under `learned_recover_skills` in the task meta file, so interventions it knows are tried by the policy before a human is asked.
6. **Several stations:** one harness process per station, each with its own `--port` and `--data-root`; one operator supervises them through the full-screen alert (`--intervention-alert --open-browser`).

## Safety

- The harness clips policy targets to `joint_low`/`joint_high` and limits their per-step change to `max_joint_speed` and `max_gripper_speed`; choose conservative values and keep the robot's own limits and emergency stop in place underneath.
- While a VLM query holds the robot, the last target is re-sent every step; `reset()` is the only motion the harness commands on its own, so make it slow and collision-free from any pose the policy may reach.
- Human actions bypass the low-pass filter but not the speed limiter.
- Episodes record the operator name (`--operator`) and whatever `metadata()` and `cameras[*].info()` return; scrub serials and host names before publishing data.
