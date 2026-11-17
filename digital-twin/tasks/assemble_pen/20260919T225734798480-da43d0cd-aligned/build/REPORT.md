# Digital twin: assemble_pen / 20260919T225734798480-da43d0cd (aligned build)

**Status: needs_review.** The twin reproduces the first half of the recording (both arms' approach, the right gripper holding the
sleeve, the left gripper pinching the paper pull tab and drawing the tray out of its sleeve, the left finger touching the pencil at
21 s) with end-effector errors of 8-10 mm RMS, no MuJoCo warnings and 1.7 mm maximum penetration. It does **not** reproduce
the second half: the pencil is never picked up, never placed in the tray and the box is never closed. Details and numbers below.

## What was built

| Item | Value |
| --- | --- |
| Recording | `data/recordings/assemble_pen/20260919T225734798480-da43d0cd` (62.7 s, 1883 samples, YAM Ultra, identical hardware to the template) |
| Template / builder | `tasks/pencil_box/assemble_pen` with `python -m digital_twin.builders.pencil_replay`, plus a new additive layout option `arm_servo` (package change, see below) |
| Task folder | `tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned` (`config.json`, `station.xml`, `layout.json`, `scene_evidence.json`) |
| Reported run | `runs/20261101T202256.13558_e96b15` (replay 3 of 4 allowed; the fourth was not spent, see "Why no fourth replay") |
| Other runs | replay 1 `runs/20261101T193924.62575_55db85`, replay 2 `runs/20261101T200346.17539_e25951`, diagnostic oracle `runs/20261101T192420.93597_86c3a4` |

Rebuild: `python -m digital_twin.builders.pencil_replay --episode data/recordings/assemble_pen/20260919T225734798480-da43d0cd --template tasks/pencil_box/assemble_pen --output tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned --layout tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/layout.json`
(the folder on disk is exactly the configuration of replay 3). Scratch files, fits, scans and helper scripts are in `build/work/`.

### Recording phases (gripper events from `inspect-recording`, frames of all four cameras)

| Time (s) | What the cameras show |
| --- | --- |
| 0 - 5.4 | Both arms leave their rest pose. The pencil lies left of centre; the sleeve (with the tray inside) lies square to the table edge. |
| 5.4 (right close) - 24.0 (right open) | Right gripper reaches the right end of the sleeve (at the sleeve by about 7.8 s) and holds it; observed opening 0.037 from 7 s. |
| 12.0 (left close) - 21.8 (left open) | Left gripper closes on the paper pull tab (observed opening 0.036 from 16.5 s), the arm moves 173 mm along +y (17.5 -> 21.0 s) and draws the tray out; the tab tip moves from u=297 px to about 215 px by 25 s, about 140 mm. |
| 21 - 24 | The pencil's flat end is dragged about 40 mm while its tip stays within 3 mm: the pencil turns about 15 deg about the tip (top frames 21.0, 22.4, 23.0 s: 30, 17 and 15 deg to the image horizontal; the flat end stays at the edge of the left gripper, where a black camera-cable loop hangs). |
| 31.9 (left close) - 42.3 (left open) | Left gripper picks the pencil (observed opening stops at 0.125 on the pencil), carries it to the tray recess and releases it at 42.3 s. |
| 45.9 / 46.3 - 57.5 / 58.0 | Right gripper re-holds the sleeve, left gripper pushes the tray back in; both release. |
| 58 - 62.7 | Arms retreat; a closed box lies at the centre of the table. |

## Rounds

| Round | Change (one hypothesis each) | Outcome |
| --- | --- | --- |
| Preview 1 | Poses of the earlier build of this recording as prior | static position error 6.0 mm (sleeve), 5.0 mm (pencil) |
| Fit + preview 2 | `fit-layout --write` (SAM 2 first-frame masks), rebuild | static position 0.1 mm (sleeve, tray group) and 0.5 mm (pencil); yaw 2.0 / -2.3 deg; IoU 0.51 / 0.82; size ratio 1.07 / 1.16 (systematic, see limits) |
| Oracle (diagnostic) | Observed joints as commands, `runs/20261101T192420.93597_86c3a4` | Tray drawn out 164 mm, pencil nudged 16 mm, pickup fails: the arm can make the tab pinch; it cannot, in this model, make the pencil pickup |
| Replay 1 | Fitted layout, everything else inherited | Pinch fails (both fingers touch the tab for 0.3 s), tray moves 8 mm. Left/right end-effector RMS 12.2 / 13.1 mm. Cause found: the real arm sticks, the simulated one does not (below) |
| Replay 2 | `arm_servo`: friction 1.5/2.0/2.5/0.4/0.19/0.04 Nm on both arms and gravity compensation x1.05 | Pinch and pull work (tray 162 mm out); the left finger rides 8 mm above the pencil, no nudge. EE RMS 9.5 / 10.7 mm |
| **Replay 3 (reported)** | `arm_servo`: per-arm friction (left 1.5/3.0/3.0/0.4/0.19/0.04, right 1.5/1.5/2.5/0.3/0.4/0.04 Nm), gravity compensation unchanged | Pinch and pull work (tray 169 mm out), left finger nudges the pencil 20 mm. EE RMS 8.0 / 9.9 mm. Pencil pickup, placement and closing fail |

Replay 1 -> 3 is the attribution of the arm model: with the recorded commands, the same layout and contacts, only the joint friction
turns "tab missed" into "tab pinched and tray out". The curve section appended at the end by the harness lists every iteration;
**iteration 3 there ("replay", 61 mm) is the diagnostic oracle run**, labelled "replay" because I scored it with `score --run`; it is
not a replay of the twin and must not be read as one. Real iterations: 4 (replay 1), 5 (replay 2), 6 (replay 3).

## Evidence for every estimate introduced or changed

All estimates come from this one recording (and, for the arm model, a cross-check on the second assemble_pen recording
`20260919T230634188063-068ea0e8`); none is a measurement.

**Initial poses** (`layout.json`, `evidence`). Prior from the earlier build of this recording (40 px grid of the top camera), then
`fit-layout` against SAM 2 masks of the real first frame (top camera): pencil -3.2/-3.8 mm, +1.3 deg; sleeve and tray (touching, moved as
one) -5.9/+1.3 mm, -0.9 deg. After rebuild: centroid error 0.5 mm (pencil) and 0.1 mm (sleeve), yaw error 2.0 and -2.3 deg. z values and
quaternion convention from the accepted layout. Packaging dimensions, masses, contacts, cameras, base registration, grippers: inherited
from `tasks/pencil_box/assemble_pen` unchanged.

**Arm joint friction** (`layout.json`, `arm_servo`; `config.json`, `assumptions`, last entry). The real YAM joints stick:
- left joint 3 reads exactly 94.50 deg for 92 samples (9.6-12.6 s) while its command wanders between 94.30 and 95.58 deg; left joint 2 reads
  exactly 147.00 deg for 79 samples (40.8-43.4 s) with the command up to 2.3 deg away (`build/work/stick_runs.py`).
- At the recorded gains (kp 80/80/80/40/10/10 Nm/rad, identical in the model) the largest error a joint holds while its observation does not
  change is a lower bound of its static friction (`stick_bounds.py`, this recording / the other one): left joint 1 1.5/2.3 Nm, joint 2 3.4/3.6,
  joint 3 3.3/3.9; right joint 1 1.8/1.0, joint 2 1.5/2.3, joint 3 2.1/3.5; joints 4-6 never stick.
- Arm-only physics (table contact on, task objects off, commands exactly as recorded) against forward kinematics of the observed joints, during the
  intervals where the commanded gripper is closed (plus 0.5 s) (`arm_fit_contact.py`): left grasp-site error 12.7 mm RMS without friction, 7.0 mm at
  the least-squares optimum (left 1.25/2.5/2.5/0.5/0.115/0 Nm); right arm 17.5 -> 14.8 mm (8.7 mm on this recording alone). Shared friction values fitted
  on one recording and tested on the other (`arm_fit.py`, contact-free runs, both arms) lower the error from 18.8 to 15.3-15.5 mm (test on the other
  recording) and from 13.8 to 10.4 mm (test on this one).
- The fit objective is **flat** between 2.5 and 3.4 Nm on left joints 2-3 (within 0.3 mm RMS). The video decides inside that range:
  with 3.0 Nm a 0-25 s physics window of replay 1's initial state pinches the tab and nudges the pencil, with 2.5 Nm the fingertips close at the tab's
  foot (grasp-site height 747.4 mm against 748.4 mm; fold foot at 748.2 mm) and the tray does not move. **The pinch is a knife edge of about
  1 mm in fingertip height**, not a robust margin: changing left joints 4-6 from 0.4/0.19/0.04 to 0.35/0.14/0.02 Nm also loses it (`pinch_scan2.py`).
  Replay 2 and replay 3 reproduced their window predictions.
- Gravity compensation: the recording metadata gives the real controller's factor 1.1 on joints 2-3 (`robot_info.<side>.gravity_comp_factor`
  = 1.0, 1.1, 1.1, 1.2, 1.0, 1.0). With friction in the model the data prefer 1.0: closed-interval fit of the left arm 7.0 mm at 1.0 against 8.2 mm at 1.05; all-sample scan of this recording
  (table contact on) left arm 8.1 / 9.5 / 11.9 mm at 1.0 / 1.05 / 1.1. The factor is therefore not used in the reported run. Replay 2 used 1.05 and is kept as evidence.
- Not modelled: the 0.1 s command smoothing (`ema_tau_s` in the metadata) and the servo-loop latency; the observed joints lag the commands by
  0.13-0.2 s, about 0.05 s more than the simulated arm.

**Package change (additive, backward compatible).** `digital_twin/builders/pencil_replay.py`: optional `arm_servo` layout block
(`joint_friction_nm` as one list of six or `{left, right}`, optional `gravity_comp_factor`, required `evidence`); it only writes `frictionloss`
on the twelve arm joints and `gravcomp` on links 2-6 and the wrist camera mounts of `station.xml`, refuses a template that already has them,
and is absent from existing layouts (shipped twins rebuild identically). New tests: `tests/builder/test_pencil_arm_servo.py` (4 tests).
`python -m pytest tests/builder`: 110 passed, 3 skipped, **1 failed**: `test_task_files_carry_no_local_paths` fails on
`build/alignment/20261101T193924.62575_55db85/divergence/compare.json`, a file the harness's own `divergence` command wrote with absolute
`/mnt/...` paths into this twin's `build/alignment` (a record I may not edit). It is not related to the builder change; either the tool should
write relative paths or the test should skip `build/alignment`.

## Replay 3 against the recording, phase by phase

Scorecard (`build/alignment/20261101T202256.13558_e96b15/scorecard.md`): static position 1.1 mm; end-effector RMS 8.0 mm (left, max 22.7 mm at 44.5 s)
and 9.9 mm (right, max 22.7 mm at 62.8 s); joint tracking RMSE at most 1.0 deg (right joint 5); gripper opening RMSE 0.08 / 0.07;
max penetration 1.7 mm (paper fold against a left fingertip, 18.65 s); no warnings.

| Phase | Recording | Simulation (replay 3) | Match |
| --- | --- | --- | --- |
| 0-5.4 s approach | arms move to the sleeve and the tab | EE error 10.5 mm (left) / 10.7 mm (right) RMS in this phase; no object moves | match |
| Right hold, 5.4-24.0 s | gripper at the sleeve end by 7.8 s, holds to 24.0 s | right finger touches the sleeve 8.7-23.4 s (max 1.3 N), sleeve moves 3 mm | match (first contact 0.9 s after the real arrival) |
| Left pinch on the tab | closed on the tab from 16.3 s | both fingers on the tab 15.83-21.5 s (peak 2.7 / 3.3 N); replay 1 held it for 0.3 s | match |
| Tray pull, 17.5-21.0 s | arm +173 mm; tray extension about 140 mm at 25 s | tray 20 mm out at 18.6 s, 100 mm at 19.7 s, 160 mm at 20.75 s; 169 mm out from 22 s | match in timing; about 25 +/- 10 mm too far out |
| Pencil nudge, 21-24 s | flat end +40 mm (turns 13 deg about a fixed tip), then 15 deg more by the pickup | pencil translates +19 mm in y, -5 mm in x, +1.3 deg; tip moves 18 mm | partial |
| Pencil pickup, 31.9-33 s | pencil between the fingers, held (opening stops at 0.125) | fingers close completely (0.5 mm each) beside the pencil, which lies 27 mm outside the finger gap; it is pushed 11 mm, never lifted | **no match** |
| Placement, 42.3 s | pencil released in the tray recess | the empty left gripper pushes the tray 19 mm and the sleeve 8 mm in x at 42-43 s | **no match** |
| Closing, 45.9-58 s | right re-holds the sleeve, left pushes the tray in; sleeve ends about 45 mm towards the left arm, closed box | arms follow the recorded paths (EE error 8-14 mm) but nothing is held: the right fingers pass 14-22 mm beside the sleeve (displaced 8 mm in x at 42 s), the tray stays 140 mm out | **no match** |
| End, 62.7 s | closed box at the centre, no pencil outside | tray 140 mm out of the sleeve, pencil 29 mm from its start (x 401, y 143 mm) lying beside the tray, arms retracted like the real ones | **no match** |

Readings of the dynamic scorecard: the per-phase displacement errors of the **sleeve** for 24-58 s (39, 14, 57, 23 mm) and the pencil's
for 42-46 s (46 mm) are inflated by SAM masks that merge the sleeve with the tray and the gripper (coverage 65 % / 34 %, thin pencil); the real
sleeve's clean right edge, when it is visible, stays at u=429 px until 41 s, is at 439-441 px at 42-50 s, 424 px at 52-54 s and 403-404 px at 56-62 s (about 45 mm
towards the left arm at the end at 1.73 mm/px; the simulated sleeve ends 14 mm from its start). The headline "phase displacement 57 mm" (best of the real replays: replay 1 62, replay 2
63, replay 3 57) is that merged-mask artefact and is not a measure of how far off the tab or tray are.

## Why the second half fails (diagnosis)

1. The arm is not the cause. With the observed joints as commands (oracle) the pencil is also only translated (+16 mm, +5 deg, tip 12 mm) and not
   picked up. With the arm model, the left grasp site at the pickup is within 3 mm of forward kinematics of the observed joints (replay 2:
   +2.0 / -2.9 / +0.7 mm at 31.9 s).
2. The real pencil turns about its fixed tip while its flat end follows the left gripper (frames 21.0, 22.4, 23.0 s; a camera-cable loop of the gripper hangs
   there, my hypothesis for what drags it) and is about 20 deg further turned at the pickup (left wrist camera at 31.93 s: pencil between the fingers, tip at the same image position as in the
   simulation, direction 19 deg apart). The simulated finger pushes it as a whole (every friction, mass and pad-friction variant tried in windows gave a
   translation: `pencil_window.py`, `pinch_scan2.py padfric`). The model has no cable and no way to hold the nib; a cable/compliant-drag model of the gripper
   or a nib support would be needed.
3. Everything after the missed pickup follows from it (empty gripper, tray left out, box never closed).

## Why no fourth replay

Every remaining candidate was either not traceable to evidence or failed its window test: gravity-compensation factors (1.0-1.15) trade the
pinch against the nudge; pencil/table/pad friction, pencil mass and paper-fold height (10-30 mm) did not turn the nudge into a rotation about the tip or
shorten the pull; the pencil's nib clearance (0.5 mm above the table in the model) cannot pin it with 19 g of weight. The remaining fixes need model
structure the builder does not offer (cable, compliant fixture, command-smoothing filter with an initialised actuator state). I kept replay 3 as the result
rather than tune blindly.

## Limits and what to look at in the monitor

- Frames 16.0-21.8 s (top and left wrist): pinch and pull (good). 21-24 s: pencil nudge (translation instead of the real rotation). 31.9-33 s (left
  wrist): the pencil lies outside the closed fingers. 42-43 s: the empty left gripper pushes the tray. Last frame: tray out, closed box in the video.
- Pinch and nudge depend on about 1 mm of fingertip height; different friction values flip them (window scans). Treat replay 3 as one consistent sample of that
  sensitive behaviour, not as a calibrated arm.
- Joint 2 friction is poorly determined by tracking error (0.6-2.6 Nm change the RMS by under 0.5 mm); 3.0 Nm on the left arm is chosen from the stick-run bounds
  (3.4-3.6 Nm) and the video; the right arm's values are weaker (its other recording has a 2-6 deg joint-5 offset that no friction removes).
- Static scorecard flags that remain: sleeve size ratio 1.16 and pencil IoU 0.51 / size ratio 1.07. The accepted template twin shows the same (its SAM mask area is
  1.18 x the simulated sleeve), so this is a systematic mask/render difference or a model size estimate, not a pose error; the thin pencil's SAM mask is twice its simulated area.
- Visual only: the wrist cameras' white D405 housings float away from the wrists in the simulation (inherited mesh, no bracket).
- Harness notes: (a) `Sam2Segmenter.track` (grounding/sam2_backend.py, 2026-11-01 11:14) rebinds its `labels` argument and raises `TypeError: unhashable type: 'list'`
  on the first tracked frame, so full-video grounding failed; I produced the cached masks (top and front views, complete) with a runtime-patched copy of the same
  algorithm, `build/work/ground_full.py`, without editing the package. (b) The first session of this build ended with `CLIJSONDecodeError ... 1048576 bytes` after two
  large PNG reads in one message; images are viewed one at a time as small JPEGs since (`build/work/tojpg.py`).
- Pre-replay hypothesis tests were re-simulations of replay 1's saved initial state for the first 24-25 s with edited model attributes (`pinch_scan.py`, `pinch_scan2.py`,
  `model_window.py`, `pencil_window.py`; they use `grounding.window.resimulate`), not extra full replays; nothing was run past 25 s from t=0.
- Next steps: model the gripper's camera cable or a compliant drag on the pencil end; a stick-slip model with direction-dependent breakaway (Stribeck/backlash) fitted on more
  assemble_pen recordings; the 0.1 s command filter with an initialised actuator state (needs a change in `scene/model.py:initialize`); decide on the paper-tab slip that
  shortens the real pull by about 25 mm.

<!-- alignment-curve:start -->
## Alignment curve (computed by the harness)

Sim-vs-real metrics recorded after every preview, fit and replay of this build (README.md, Sim-vs-real alignment). The numbers come from the scorecard, not from the agent.

| # | kind | label | static position mm | phase displacement mm | EE RMS mm | flags |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | preview | preview_01 | 6.0 | n/a | n/a | apple_pencil: IoU 0.50; apple_pencil: size ratio 1.08 (+3) |
| 2 | preview | preview_02 | 0.5 | n/a | n/a | apple_pencil: IoU 0.51; apple_pencil: size ratio 1.07 (+1) |
| 3 | oracle | oracle (observed joints): 20261101T192420.93597_86c3a4 | 1.1 | 61 | 9.3 | apple_pencil: IoU 0.51; apple_pencil: size ratio 1.07 (+10) |
| 4 | replay | runs/20261101T193924.62575_55db85 | 1.1 | 62 | 13.1 | apple_pencil: IoU 0.51; apple_pencil: size ratio 1.07 (+10) |
| 5 | replay | runs/20261101T200346.17539_e25951 | 1.1 | 63 | 10.7 | apple_pencil: IoU 0.51; apple_pencil: size ratio 1.07 (+10) |
| 6 | replay | runs/20261101T202256.13558_e96b15 | 1.1 | 57 | 9.9 | apple_pencil: IoU 0.51; apple_pencil: size ratio 1.07 (+10) |

Best replay by phase displacement error: iteration 6 (runs/20261101T202256.13558_e96b15), 57 mm.
Thresholds: static position 5.0 mm, phase displacement 10.0 mm, end-effector RMS 20.0 mm.

![alignment curve](alignment_curve.png)

Curve image: `tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/build/alignment/alignment_curve.png`; history: `tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/build/alignment/history.jsonl`.
<!-- alignment-curve:end -->
