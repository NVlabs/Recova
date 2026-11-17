# Digital twin: assemble_pen / 20260919T225734798480-da43d0cd

**Status: needs_review.** A complete, warning-free replay exists, and the initial scene matches the first frames.
The simulated left gripper does **not** pinch the paper pull tab of the tray, so the tray is never pulled out of its sleeve and
nothing after about 13 s resembles the recording. This is a limit of the inherited arm/contact model, not of the initial layout (details below).

## What was built

| Item | Value |
| --- | --- |
| Recording | `data/recordings/assemble_pen/20260919T225734798480-da43d0cd` (62.7 s, 1883 samples, same YAM Ultra hardware as the template) |
| Template / builder | `tasks/pencil_box/assemble_pen` with `python -m digital_twin.builders.pencil_replay` (no package code changed) |
| Task folder | `tasks/assemble_pen/20260919T225734798480-da43d0cd` (`config.json`, `station.xml`, `layout.json`, `scene_evidence.json`) |
| Replay | `runs/20261029T233012.59943_828f3a` (round 1; 1 of the 2 allowed full replays used) |

Scratch files (inspection frames, previews, comparison crops, helper scripts) are in `build/work/`.

### Recording phases (from `inspect-recording` and the top/wrist frames)
| Time (s) | What the cameras show |
| --- | --- |
| 0 – 5.4 | Right arm moves to the sleeve; left arm moves to the pull tab at the left end of the sleeve. |
| 5.4 (right close) | Right gripper pinches the right end of the sleeve and holds it until 24.0 s (open). Sleeve stays on the table. |
| 12.0 (left close) | Left gripper pinches the paper pull tab (gripper command 0.3 at 12 s, 0.02 from 16 s) and pulls the tray out of the sleeve to the left (tray visibly extended from about 19 s; fully out by about 28 s). Left open at 21.8 s. |
| 31.9 – 42.3 | Left gripper closed again on the tray end (second manipulation of the tray / pencil recess). |
| 46.3 – 57.5 (left), 45.9 – 58.0 (right) | Both arms hold the tray and sleeve; the pencil ends up inside the closed box. |
| 60 – 62.7 | Arms retreat; closed box at the centre of the table, no pencil visible outside it. |

## Rounds

| Round | Change | Outcome |
| --- | --- | --- |
| Build 0 (preview only) | Layout = accepted assemble_pen poses | Sleeve about 9 deg too tilted and about 17 cm too near the robots, pencil about 12 cm off: this recording starts with the objects elsewhere. |
| Build 1 (preview only) | Poses re-estimated from the first top frame (see evidence) | Top-view blend: sleeve, tray and pencil outlines coincide within about 2-3 px (3-5 mm). |
| Replay 1 | Layout of build 1, everything else inherited | Complete replay, 0 MuJoCo warnings, max penetration 0.60 mm, joint tracking RMSE at most 1.44 deg. The tab is not held, tray not pulled out (see below). |

The second replay was **not** spent: I found no change that is traceable to evidence (see "Why no second round").

## Evidence for the estimates introduced

All poses are estimates from one recording, not measurements.

- **Pencil** (`apple_pencil`): from the top-camera first frame, flat end at pixel (182, 227) and tip at (259, 282). Converted to the table plane z = 0.746 m with `locate`
  (calibration reprojection RMS 0.5 px): world (0.469, 0.189) to (0.371, 0.054). Length 166 mm agrees with the Apple Pencil Pro specification.
  Centre (0.420, 0.122, 0.74985), yaw -126.2 deg (local +x towards the tip, as in the accepted layout), z from the accepted layout.
- **Sleeve** (`pencil_sleeve`): outline centre at pixel (365, 233) gives world (0.464, -0.127). The long edge is tilted about 2 deg in the image (right end higher), giving yaw -88 deg
  (accepted twin: -77.6 deg). The end with the tray step / pull tab is at image left, as in the accepted layout. z = 0.7461.
- **Tray** (`pencil_tray`): same yaw as the sleeve, 2 mm offset along the sleeve axis and z = 0.74765, as in the accepted layout.
- Sleeve and tray dimensions, masses, paper tab (26 x 14 mm fold, 5 mm off centre), friction, cameras, controllers and robot base registration are inherited unchanged
  from the accepted twin; they are reconstructed estimates from another recording of the same task.

## Replay versus recording, phase by phase

| Phase | Recording | Simulation (round 1) | Match |
| --- | --- | --- | --- |
| Initial scene (0 s) | Pencil left of centre, sleeve on the centre line | Same within 2-3 px in the top view. Wrist-camera blends show the inherited table-edge/ghost offset (also present in the accepted twin's own preview); arm wrist orientation differs slightly from the first frame | match (top), partial (wrist) |
| Right grasp of the sleeve, 5.4 – 24.0 s | Pinches the right end of the sleeve; sleeve stays | Right finger / sleeve contact 7.66 – 23.35 s (max 6.4 N); sleeve moves only 8 mm in total | match |
| Left approach to the tab, 0 – 12 s | Gripper beside the tab at the left sleeve end | Arm path matches the top view; at 12.5 s the simulated fingertips are about 8 px (about 12 mm) short of the tab compared with the video | partial |
| Tab pinch and pull, 12 – 22 s | Tab pinched, tray slides out about 100+ mm to the left | Finger contact with the tab 13.2 – 17.3 s (max 1.5 N, tab lifted 2.7 mm); the gripper reaches opening 0.0 without holding the tab and withdraws at 18 – 22 s; tray stays in the sleeve (tray moved 8 mm in the whole run) | **no match** |
| Pencil / tray reseating, 22 – 58 s | Tray out, pencil placed, box closed | Nothing to reseat: left fingers touch the pencil 19.97 – 55.6 s (peak lift 0.6 mm, max 11 N) and nudge it 26 mm; the pencil is never lifted or inserted | **no match** |
| End (62.7 s) | Closed box at centre, no pencil outside | Sleeve (with tray inside) 8 mm from its start, pencil lying 26 mm from its start outside the box | **no match** |

Diagnostics: no MuJoCo warnings; maximum penetration 0.597 mm (tray tab fold against a left fingertip at 15.9 s); joint tracking RMSE worst left_joint2 1.44 deg (max 4.0 deg), left_joint3 1.44 deg, right_joint3 1.28 deg; gripper opening RMSE 0.08 (left), 0.07 (right).

## Why the tab is missed (diagnosis)

- At 16 s (left gripper closing) the simulated grasp site is 10 mm short of the tab in world x, aligned in y and at the tab foot height (z = 0.747 m, tab base 0.7487 m, fold 14 mm tall). The two fingertips close around only the lowest millimetres of the paper and slip off.
- The simulation follows the recorded **commands** (sim minus command < 1.5 deg), but the real arm's recorded **observed joints** differ from the commands by 1 – 2 deg
  (`left-joint_pos.npy` against `action-left-pos.npy`). Forward kinematics of the observed joints (build/work/kin.py) put the real grasp site 13 – 14 mm *higher* than the commanded one at 14 – 16 s,
  i.e. mid-height on the tab instead of at its foot, with differences of up to 18 mm in other phases (e.g. -18 mm in z at 44 s). The sign changes with pose, so it is not a constant base-height or base-position offset and cannot be fixed by a registration shift without being wrong elsewhere.
- Replay rules forbid changing the recorded actions, and I found no evidence-backed change of object geometry or contact settings that would compensate. Fitting an arm servo-compliance model to the observed-minus-commanded joints would be the next step; it needs more than one recording and more than this session's replay budget.

## Why no second round

Candidates considered and rejected: (a) shifting the sleeve/tray about 10 mm towards the left arm: contradicts the first-frame overlay (3-5 mm accuracy) and the sleeve end positions at 12.5 s already agree with the video;
(b) moving the left arm base (+z / +x): the pose-dependent sign of the observation/command differences shows it is not a constant registration error, and `pencil_replay` deliberately refuses a base-registration override;
(c) a taller paper fold: the fingers would still close at the tab foot. None is traceable to evidence, so I kept the single replay as the result rather than tune blindly.

## Limits and what to look at in the monitor

- Everything after about 13 s of the replay is unreliable: watch the left gripper at 12 – 22 s (it closes beside the tab, the tray does not slide out) and the end state (pencil outside the box).
- The right-arm sleeve hold (5 – 24 s) and the first 12 s of both arms are consistent with the video.
- Object sizes, masses, friction and the tab model are inherited estimates from another recording; pose estimates are accurate to a few millimetres at best.
- Wrist-camera initial views are offset from the real ones as in the accepted twin (inherited camera extrinsics).
- Useful follow-up: a servo-compliance (gravity sag / backlash) model fitted from observed-versus-commanded joints on both assemble_pen recordings, then a replay with the same layout.

---

## Revision 2026-10-29: paper fold raised to 30 mm (review feedback)

**Feedback:** the left gripper closes about 10 mm short of the pull tab and never pulls the tray out; try a 30 mm paper fold via `packaging_revision`, replay once and say whether the tray comes out.

**Change (one hypothesis):** `layout.json` gained `packaging_revision` {`paper_fold_height_m` 0.030, `sleeve_table_sliding_friction` 0.65, evidence}; the folder was rebuilt with `pencil_replay` (no package code changed). Fold width, mass per height and base position are unchanged; the fold stays a single rigid plate (no bending sections), as requested. Friction 0.65 is the value the inherited contact already used (max of worktop 0.65 and sleeve bottom 0.22), chosen so that only the fold height changes; the revision's explicit sleeve/table contact pair also sets solref/solimp, a small side effect. `preview` (build/work/preview2) shows the initial scene unchanged (outlines still within 2-3 px; only the tab is taller). Initial poses were not touched. 30 mm is a test value, not a measured paper height.

**Replay:** `runs/20261029T234254.21757_ad1d20` (the only replay of this revision; the earlier run `runs/20261029T233012.59943_828f3a` is kept for comparison).

| Quantity | Before (14 mm fold) | After (30 mm fold) |
| --- | --- | --- |
| MuJoCo warnings | none | none |
| Max penetration | 0.597 mm | 0.459 mm |
| Left finger / pull-tab contact | 13.2 - 17.3 s, peak 3.4 N | 13.2 - 43 s (listed span), peak 2.0 N; the tab is lifted at most 2.3 mm |
| Grasp site minus tab at closing (16 s) | (-10, 0, +0.8) mm | (-10.5, -0.3, -0.3) mm |
| Tray displacement over the run | 8.0 mm | 8.2 mm (tray centre y -0.125 to -0.126 m; unchanged from 17 s on) |
| Sleeve / pencil displacement | 8.2 mm / 25.6 mm | 8.8 mm / 25.5 mm |
| Pencil peak lift | 0.6 mm | 0.7 mm |

**Outcome: the tray does not come out; the feedback is not addressed.** The side-by-side frames at 16, 22 and 28 s (build/work/m_r2.png) look like the first replay: the left gripper closes beside the sleeve end, withdraws at about 18-22 s, and the tray stays inside the sleeve, whereas in the video it is visibly extended from about 19 s and fully out by about 28 s.

**Why it did not help:** the fingertips close at z = 0.7474 m, 1.4 mm below the tab foot (0.7487 m), and 10 mm short of the tab in world x. A taller fold adds paper above the foot, but the pinch happens at the foot, so the same millimetres of paper are caught and they slip out as before. The fold height is not the limiting quantity. The cause diagnosed in the first report is unchanged: the real arm's observed joints put the real grasp site 13-14 mm higher than commanded at 14-16 s (mid-tab), while the simulation follows the commands exactly. A 30 mm fold also has no support in the videos.

**What would be needed:** a model of the real arm's command-to-position difference (servo compliance / sag / backlash fitted from `*-joint_pos.npy` against `action-*-pos.npy`, which changes sign with pose), or an evidence-based per-arm calibration; neither fits the single replay available here. Recorded actions were not modified. Resolution of the feedback: **unresolved within the current model**; the 30 mm variant is kept in this folder as the latest build but is not an improvement, and status stays `needs_review`.

---

## Review notes (2026-10-29, housekeeping, no replay)

Max contact penetration as printed by `autobuild review` for each run:

| Run | Paper fold | Max contact penetration |
| --- | --- | --- |
| `runs/20261029T233012.59943_828f3a` | 14 mm (inherited) | 0.597 mm (tray_tab_fold / left_tip_right_collision_006 at 15.88 s) |
| `runs/20261029T234254.21757_ad1d20` | 30 mm | 0.459 mm (tray_tab_fold / left_tip_right_collision_006 at 15.86 s) |

Status unchanged: `needs_review`.
