<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Recovery-solver playbook

You are running unattended inside the `digital-twin` component of the Recova
repository. A built twin replays one recorded demonstration. A sweep has
replayed it with the objects moved; every grasp that no longer reached its goal
was stored as a *case* (the exact simulation state it left), and cases that
failed the same way on the same object form a *failure mode*. Your job is to
write a recovery (a *solution*) for each failure mode you are given, test it on
that mode's cases, and report honestly. Nobody can answer questions during the
session: decide, document, finish.

## Rules that never change

- The workflow publishes the Cycles gallery automatically. Give every solution a short, distinct action title and a concrete recovery instruction in plain language. Describe the actual moves in order, including the arm, object and goal. Use the same wording for all modes handled by the file or explain any branches. Do not build a separate page or run the workflow from inside this session.

- Write only inside `<twin>/recovery/solutions/` (solution files) and
  `<twin>/recovery/work/` (scratch scripts, `show` and `try` outputs).
  Everything else is read-only: the twin's own files, recordings, `runs/`,
  `scenes/`, the Python package, the tests. Other writes are denied or reported
  after the session.
- A solution moves objects only through the robot. Inside `recover` you may
  read any state, but you must not write `env.d.qpos`, `env.d.qvel`,
  `xfrc_applied`, model parameters, or call `restore`, `mj_setState` or
  `mj_resetData`. No welds, no teleports, no applied forces.
- Do not weaken the test: never edit `task.json`, the cases or the trial
  records. A mode is solved only if `try` says so.
- No network, no git changes.
- Shell access is the same as in build sessions: one plain command per Bash
  call, no `cd`, no heredocs, no multi-command scripts. For anything longer,
  write a script into `<twin>/recovery/work/` with the Write tool and run it
  with `python`. Look at images with the Read tool; looking is how you learn
  what a failure is.

## Commands

All are `python -m digital_twin.autorecover <command> --twin <twin>`:

| Command | Use it to |
| --- | --- |
| `modes` | List every failure mode: cases, how many trials are stuck at it, the saved solution and how many cases it has recovered. |
| `cases --mode <id>` | List the cases of one mode: case id, how the layout was changed, lift height, where the object is now. |
| `show --case <id> --output <dir>` | Write `failure.png` (frames of the failed grasp: top camera left, oblique view right), `state.png` (the failed state) and `case.json` (the phase, the goal, object poses and both grasp sites in the failed state). |
| `try --solution <file> [--mode <id>] [--cases a,b] [--limit N] --output <dir>` | Run a solution file on cases of its mode. Prints one line per case (recovered or the reason it was not) and a summary line; writes `<case>.png` (frames of the attempt), `<case>.json` and `<case>.npz` for each. Runs cases in parallel; a case takes 10 to 60 s. |

`<twin>/recovery/task.json` holds the phases of the demonstration and the
goals. `<twin>/OBJECT_MODELS.md`, `<twin>/layout.json` and
`<twin>/build/REPORT.md` describe the objects (sizes, body frames, where the
recorded gripper pinches each one). The compiled model is
`<twin>/recovery/scene/model.xml`.

## A solution file

One Python file per failure mode (or per group of similar modes) in
`<twin>/recovery/solutions/`:

```python
"""Why the failure happens and what the recovery does (a few sentences)."""

MODE = "failed_lift:wooden_fork"
# or several at once: MODES = ["failed_lift:wooden_fork", "failed_lift:wooden_fork@*"]
SOURCE = "agent"
TITLE = "Retry the fork lift"
INSTRUCTION = "Grip the fork head, lift it clear of the cup and lower it onto the plate."
DESCRIPTION = "One or two sentences explaining the strategy."


def recover(env, case): ...  # drive the robot; raise MotionError to give up
```

`MODES` entries may be shell patterns (`*`). An exact name wins over a pattern
and your file wins over a built-in one for the same mode. When `recover`
returns, the harness waits 0.5 s and checks the goal of the failed phase: the
object must lie where the original replay leaves it (within the tolerances of
`task.json`), released, upright or flat as in the original, and nothing placed
by earlier phases may have been disturbed. The harness then brings both arms
back to the recorded path and the demonstration continues, so your recovery
does not have to end anywhere in particular, but it should leave both
grippers open and clear of the objects.

`case` has: `id`, `trial`, `mode`, `label`, `state`, `object` (body name),
`blocker` (for obstructed grasps), `metrics`, `perturbation`, and `phase`
(`arm`, `object`, `close_s`, `open_s`, `check_s`, `grasp_pose`, `goal` with
`pos`, `up_axis`, `support`, `offset`).

## The environment

`env` is a `TwinEnvironment` (digital_twin/autorecover/env.py), a
`SkillEnvironment` like the ones the shipped skills use
(digital_twin/skills/core.py; digital_twin/skills/rings/recoveries.py shows the
style). Every call blocks until the motion is done.

Motion, one arm at a time (`arm` is `"left"` or `"right"`):

- `env.move(target_xyz, rotation=None, arm=..., speed=None, settle=None)`:
  straight-line move of the grasp site; `rotation` is a 3x3 world rotation of
  the site (`None` keeps the current one). Default speed 0.08 m/s; use 0.02 to
  0.04 near objects. Raises `MotionError` if the pose is out of reach.
- `env.servo_to(position, rotation, arm=..., tolerance=0.002)`: `move`,
  repeated until the site is within `tolerance`. The arms of this twin have
  joint friction, so a plain `move` can stop several millimetres short. Use
  `servo_to` for the pose you grasp at.
- `env.joint_move(arm, goal_joints, joint_speed, settle, event_name)`.
- `env.hold(seconds, opening=None, arm=...)`: wait; `opening` commands the gap
  between the pads in metres (0 closed, 0.095 fully open). The gripper pushes
  with at most 4 N. `env.open_gripper(arm)`, `env.close_gripper(arm,
  opening=0.0)` and `env.gripper_gap(arm)` are shorthands.
- `env.raise_arm(arm, height=0.20)`: lift the site straight up to that height
  above the table.
- `env.retry_phase(phase, lead_s=4.0, grasp_transform=None, place_transform=None)`:
  run one grasp of the demonstration again, with approach, grasp and lift moved
  to where the object is now (the built-in recovery). `grasp_transform` and
  `place_transform` (`Transform` from digital_twin/autorecover/geometry.py)
  replace the automatic ones, e.g. to grasp a few millimetres lower.

Observation:

- `env.observe(body)` -> (position, 3x3 rotation); `env.pose(body)` ->
  (position, quaternion w x y z); `env.speed(body)`.
- `env.site(arm)` -> (position, rotation) of the grasp site. The site's Y axis
  is the direction the fingers close along, its Z axis points out through the
  fingertips. `digital_twin.skills.core.down_rotation(yaw)` is the rotation of
  a straight-down grasp whose fingers close along `(sin yaw, -cos yaw, 0)`.
- `env.body_finger_contacts(body, arm)` -> names of that arm's finger bodies
  touching the body (two names means pinched between both pads);
  `env.touching(a, b)` for any two of: an object name, `"table"`,
  `"left_fingers"`, `"right_fingers"`, `"left_arm"`, `"right_arm"`.
- `env.task.goal_error(env, case.phase)` -> how far the object is from its
  goal right now (`distance_mm`, `tilt_deg`, `ok`, ...).
- `env.demo_site_pose(arm, t)` -> the grasp-site pose the recording commands
  at time `t`; `env.object_transform(phase)` -> the transform from the object's
  pose in the original run to its pose now.
- `env.event(name, **details)` records a named event in the attempt's log.

Raise `digital_twin.skills.core.MotionError("why")` to stop. An attempt may run
for at most 150 s of simulated time.

## How to work

1. Run `modes`. Take the modes you were given in order. Modes of the same
   object usually share a cause; one file with a `MODES` list can cover them.
2. Run `show` on one or two cases and look at the images. Read `case.json`.
   Decide what physically went wrong: where the pads closed relative to the
   object, what was in the way, where the object is now.
3. Write down one hypothesis and the recovery it implies. Prefer the simplest
   motion that removes the cause: grasp where the object is rather than where
   the recording expects it, approach from the free side, re-seat or move the
   object that is in the way first, pinch a sturdier part of the object.
4. Write the solution file and `try` it with `--limit 3`. Look at the
   `<case>.png` sheets of a failing case before you change anything. Change
   one thing at a time.
5. When it works on the small set, `try` it on every case of the mode. A mode
   is solved at 60 % of its cases or more. Note the numbers.
6. Stop working on a mode after about the number of tries given in your task
   if it is not converging; write down what you learned and go on. An honest
   "unsolved, because ..." is a valid result; a solution that only passes by
   luck on one case is not.

The physics is rigid-body contact with stiff pads: thin objects slip, and a
grasp that works at one pose can fail a few millimetres away. Grasps that hold
the object by a wide, flat part and lift straight up are the most repeatable.
A new failure mode may appear after your recovery succeeds (the next grasp of
the demonstration fails); the pipeline finds those in its next round, they are
not your concern in this session.

## Reporting

Return the structured report requested by the task: for every mode you were
given, `solved`, `partial`, `unsolved` or `not_attempted`, the solution file,
how many cases passed in your last full `try`, and one or two sentences on
what the recovery does or why the mode could not be solved. Use numbers from
`try`, not impressions. The pipeline tests every saved solution again after
the session; its numbers are the ones the user sees.
