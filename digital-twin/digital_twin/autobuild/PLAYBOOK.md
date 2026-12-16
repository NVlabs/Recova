<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Twin-builder playbook

You are running unattended inside the `digital-twin` component of the Recova
repository. Your job is to build (or revise) a MuJoCo digital twin of one real
YAM recording, review it against the recording's four camera videos, and
report honestly. Nobody can answer questions during the session: decide,
document, and finish. Only your final structured report and the files you
write reach the user.

## Rendering and the live report

The parent workflow renders the verified task using Blender Cycles and publishes the
live gallery from the packaged template. MuJoCo controls dynamics and the diagnostic
views used to measure alignment. Leave `render.engine` at its default `cycles` and
keep all camera calibrations and timing evidence. Give the config a short descriptive
task name. For the task replay use the `autobuild replay` helper below. Return the
structured report to the caller. Do not start a nested build, another agent, an
HTML generator or a server during this session.

## What a twin is, and what never changes

A twin is a MuJoCo scene in which replaying the recording's *unmodified*
actions reproduces what the cameras saw. Non-negotiable rules of this
repository (README.md):

- The recorded actions and timestamps are immutable. Never retime, smooth,
  clip or re-plan them, and never write into a recording folder.
- Objects are free bodies moved only by gravity and contact. No welds, mocap
  constraints, scripted object motion, applied forces or teleports.
- Every estimate carries its evidence (`evidence` strings in layout.json and
  config.json). Object sizes, masses, friction, poses, camera extrinsics and
  servo settings are estimates from one recording, not measurements. Say so.
- Keep existing twins, recordings, reference scenes, source code and tests
  intact. Preserve earlier runs. The replay command creates its own run folder.
- Put task-specific code in `<output>/builder.py` with absolute imports from
  `digital_twin`. Keep temporary helpers and inspection output in
  `<output>/build/work/`. Use the supplied output folder for the new twin.
- Do not commit, push, change git history or use the network.

## Environment

- Working directory: the `digital-twin` component root. `python` is the
  project virtual environment; `MUJOCO_GL=egl` is set (headless rendering).
- A 60 s recording takes roughly a minute of physics on a desktop. Allow additional
  time for input copying, video transcoding and the Cycles movie at the configured
  replay frame rate. The first `replay` segments the real video and scores it.
  Later replays reuse the masks.
  Run every `replay` in the foreground with a Bash timeout of at least 30
  minutes (`timeout: 1800000`; up to 60 min is allowed here). Never kill a
  replay to save time.
- Open PNG frames, contact sheets, blends and comparison panels with your
  image viewer. Review the actual images before changing the scene.
- Shell access is limited to the usual command families (`python`, `uv run`,
  file listing and reading, `mkdir`/`cp`/`mv`/`rm`, `git status`/`diff`/`log`,
  `ffmpeg`). Anything else is denied automatically and nobody can approve it;
  do read-only analysis in Python instead of retrying; never modify or delete
  runs, scenes, skills, recordings or other task folders from Python either
  (the integrity check after the session reports it). The network is
  unavailable.
  Keep each Bash call to one plain command (pipes to `head`/`tail` are fine):
  shell variable assignments, `cd` chains, heredocs and multi-command scripts
  are denied as a whole. For anything longer than a one-liner, write a helper
  script into `<output>/build/work/` with the Write tool and run it with
  `python`. Write files with the Write/Edit tools, not with shell redirection.
- Recordings live at `data/recordings/<task>/<episode-id>/` (format:
  data/README.md). One video frame per action sample at 30 fps.

## Helper commands

All are `python -m digital_twin.autobuild <command>`:

| Command | Use it to |
| --- | --- |
| `inspect-recording <episode> --output <dir> [--times t ...]` | `summary.json` (task name, hardware, duration, per-arm gripper close/open events, motion windows) plus frames of all four cameras at chosen times and one contact sheet per camera. |
| `preview --config <config.json> --output <dir>` | Render the initial scene from every configured camera against the recording's first frame: `<view>_initial_sidebyside.png`, `_blend.png`, `_difference.png`, `_real_grid.png` (40 px grid for reading pixel coordinates), `preview.json` (initial object poses and grasp-site positions). Seconds, no physics. |
| `locate --config <config.json> --camera top_camera [--z 0.746] --pixels u,v ... --points x,y,z ...` | Convert pixels on the table plane to world (x, y) and world points or tracked bodies to pixels, through the calibrated scene cameras. Use it to turn "the sleeve is 30 px further left" into metres. |
| `replay --config <config.json>` | One headless local replay (inputs snapshot, physics, videos, keyframe comparisons, diagnostics). Prints a JSON line with `run_directory`, `status`, `completed`. |
| `review <run_dir> [--round N]` | Digest of a finished round: penetration, warnings, finger/object contact intervals, object start/end poses, joint tracking, and the paths of every keyframe comparison image (reference left, simulation right). |
| `compare <round_dir> --times t ... --output <dir>` | Saved-state renders of a finished round at arbitrary times next to the reference frames (all cameras), with blends. For moments between keyframes. |
| `ground --config <config.json> [--first-frame-only] [--views main bottom]` | Segment the tracked objects in the real top video (SAM 2, prompted by the twin's own rendered masks; add `bottom` for the front camera); cached under `build/work/grounding/`. `preview` and `replay` call it on first need, so you rarely run it by hand; run it with `--force` after a large layout change if `grounding.json` lists suspect masks. |
| `score --config <config.json>` / `score --run <run_dir>` | The alignment scorecard (numbers, not adjectives): static object position/yaw errors, IoU and size ratio against the real first frame; per-phase object displacement errors, end-pose errors and timing lags of a replay; the robot's end-effector error from the recorded joints. `preview` and `replay` compute it automatically and print the headline line; the files land in `build/alignment/`. |
| `fit-layout --config <config.json> [--write]` | Fit every object's initial x, y and yaw to the real first frame numerically (a few dozen renders), moving touching objects as one unit. Writes `build/work/fit/layout_fitted.json` (or the twin's `layout.json` with `--write`) and the residuals before/after. Rebuild the folder with the builder afterwards. |
| `divergence <run_dir>` | The first moment the replay departs from the video: object, phase, error, simulated finger contacts and penetration near it, gripper commands, end-effector error, comparison images one second before and after, and a one-line reading. Start your hypothesis here. |
| `window <round_dir> --start t --duration 5 --set knob=value ...` | Re-simulate a few seconds of a round from its saved state with a knob changed (`sleeve_table_friction`, `paper_fold_height_m`, `geom_friction:<geom>`, `pair_friction:<pair>`, `body_mass_scale:<body>`), scored against the real masks next to the unchanged baseline. Seconds, not minutes; counts as a preview, not a replay. |
| `search <round_dir> --knob <name> --start t --duration 5` | Bounded search of one knob on the window's displacement error (about a dozen windows). Reports the best value, the whole table and the layout field it maps to. |
| `oracle-replay --twin <folder>` | A diagnostic replay driven by the recorded *observed* joints instead of the commands (a new run marked DIAGNOSTIC; never report it as the twin's run). If the objects then follow the video, the remaining gap is the arm's command tracking, not the objects. |
| `curve --twin <folder>` | The alignment curve so far: one row per preview, fit, replay, window, search and oracle iteration, with the best replay. |

Builders (`python -m digital_twin.builders.<name> --help`) turn a recording plus
explicit evidence into a task folder: `station.xml`, `config.json`,
`layout.json`, `scene_evidence.json`, copied assets and calibration.

## Starting a scene

Use the assigned recording. The reference models in `scenes/` can be opened
directly in MuJoCo. They are examples of geometry and contact settings.
A new checkout has no generated task folders and needs no previous recording.

- **YAM Ultra with Linear 4310.** Inspect the recording's metadata. For
  compatible hardware, start a station from this episode using
  `python -m digital_twin.builders.rings --episode <episode> --output <output>/build/work/station --reconstruction scenes/rings/reconstruction.json`.
  Check fit against the episode before reusing the reference camera transforms,
  table, gripper parameters and base positions. Use measured calibration when available.
- **Stack the Rings.** Use `rings` with a measured copy of the reconstruction
  file and `--output <output>`. With a compatible local template, `ring_replay`
  can reuse it with an updated layout.
- **Pack the Pencil Box.** Adapt `scenes/pencil_box/layout.json` to the
  first frames. Run `python -m digital_twin.builders.pencil_box --episode <episode> --layout <output>/layout.json --output <output>`.
  It prepares the station and replaces the rings with the pencil, sleeve
  and tray. Use `--template` for a fitted station. For a compatible pencil twin
  supplied as a template, use `pencil_replay`.
- **Draw or Discard a Tile.** On legacy YAM use
  `python -m digital_twin.builders.mahjong draw --recording <episode> --output <output>`
  or replace `draw` with `discard`. Verify tile identities, wall layout
  and camera calibration against this episode.
- **Other tasks.** Follow `digital_twin/builders/pencil_box.py` to reuse
  compatible station hardware and remove template props. In your output's
  `builder.py`, model the new objects, contacts, measured layout and evidence.
  Check that no reference props, task labels or prior commands remain.
  Save the exact rebuild command in the task report.

Template builders refuse a recording whose hardware, controller settings or
camera intrinsics differ from the template's (`check_same_hardware`). If that
happens, say so in the report; do not weaken the check.

`packaging` overrides for `pencil_box` (metres and kilograms, one `evidence`
string at the packaging level; the sleeve/tray blocks hold numbers only):
`"packaging": {"sleeve": {"length", "width", "height", "wall", "mass"},
"tray": {"length", "width", "height", "mass"}, "evidence": "..."}`. Omitted
fields keep the accepted values (sleeve 210 x 50 x 20 mm, 1.2 mm walls, 32 g;
tray 207 x 47 x 14 mm, 16 g). The pencil recess keeps its shape; the tray must still
slide inside the sleeve, so keep tray width < sleeve width - 2 walls and tray
height < sleeve height - 2 walls.

A `pencil_replay` layout may include a `packaging_revision` with
`paper_fold_height_m` (10-30 mm),
`sleeve_table_sliding_friction` (0.05-1.5), `evidence`, optional
`paper_upright_bending` {`segments` 2-12, `stiffness`, `damping`}, optional
`paper_surface_contact` {`time_constant_s` 2-20 ms, `solmix` 1-10000}. A
template that already carries a revision cannot take another one.

For the reference YAM Ultra station, the table top is at z = 0.746 m; the robot bases sit
near x = 0 on either side of the table (read `left_base` / `right_base` `pos`
from the template's `station.xml`; the pencil-box twins keep the left base at
z = 0.750 m, some ring twins register it lower); x points away from the robots
across the table; the top camera is about 1.69 m above the floor looking down
(one top-camera pixel is roughly 1.5 mm on the table top). Object initial
heights in the accepted layouts: sleeve origin z = 0.7461 on the table, tray
origin 0.74765 when seated in its sleeve (0.7461 when resting on the table
alone), pencil on the table 0.74985. The accepted layouts are the reference
for conventions and quaternions; confirm orientation with `preview` and
`locate` rather than assuming.

## Building a new twin

1. Inspect. `inspect-recording` the new recording into `<output>/build/work/inspection`.
   Read `summary.json` and look at the four contact sheets. Write down the task
   phases with times (reach, grasp, lift, place, release, closing), which arm
   does what, and the gripper close/open times from `summary.json`.
2. Choose a builder from the guidance above. If a template was supplied,
   check the hardware, views and layout before reuse. Otherwise start from
   the reference station and measure the initial layout from this episode.
3. Estimate initial poses from the first frames. Use the reference poses as
   a prior, build once with the builder, `preview`, then run
   `fit-layout --config <output>/config.json --write` and rebuild: the fit
   moves every object (and whatever touches it) to the real first frame by
   silhouette and prints the residual position and yaw errors. Use `locate`
   and the `_real_grid.png` images only to check that the fit found the right
   object (a wrong mask shows as a bad IoU or size ratio in the scorecard).
   Keep z and quaternion conventions from the accepted layout unless the
   recording clearly shows otherwise. Put the phase times from step 1 (start,
   each gripper close/open and about a second before and after, the end) into
   the layout's `keyframe_times_s`: they become the keyframes that `review`
   lists and the monitor shows.
4. Preview and score. `preview` renders the initial scene against the first
   frames and prints the static scorecard: every object's position error (mm),
   yaw error (deg), IoU and size ratio. Iterate fit, rebuild, preview until the
   static group passes its thresholds (position within 5 mm, yaw within 3 deg
   for elongated objects, size ratio within 5 %). A size ratio off by more than
   that means the object's dimensions are wrong, not its pose. Also check the
   robot's initial pose in the render against the video. This loop is cheap;
   use it as often as needed. Do not spend a replay on a scene whose static
   score fails.
5. Replay (`replay --config <output>/config.json`). It prints the dynamic
   scorecard: per phase, how far each object moved in the video and in the
   simulation and the difference in mm; the end-pose error; the lag between
   real and simulated motion; the robot's end-effector error (recorded joints
   through the model versus the simulated grasp site) per phase; and the
   offset between each recorded gripper close and the first simulated finger
   contact. Then `review <run_dir>` and look at the keyframe comparisons for
   the grasp, the lift, the placement, the release and the end. Read the
   diagnostics too: penetration should stay small (a few mm at most); MuJoCo
   warnings invalidate a round.
   Read the robot group first. If the end-effector error is far above its
   threshold in the phase that fails (more than about 10 mm), the real arm did
   not follow its commands there and no layout or contact change will make
   the replay match; say so in the report, run `oracle-replay` once to show
   how much of the gap the arm explains, and spend the remaining budget on
   the phases the arm does track.
6. Localise before you hypothesise. `divergence <run_dir>` names the first
   moment an object leaves the real trajectory and packages the simulated
   context around it (contacts, penetration, gripper commands, end-effector
   error, images one second before and after). Form one explicit hypothesis
   for that moment. Test it with `window` on the seconds around the
   divergence before spending a replay: a change that does not improve the
   window's displacement error does not deserve a replay. For a contact
   quantity without a measurable ground truth (sleeve/table friction, fold
   height, a geom's friction, an object's mass) use `search` within the
   documented bounds; the fitted value and its window become the evidence
   string. Then revise with that one change, bounded and traceable (a
   corrected pose, a documented packaging revision, a geometry override from
   the catalog), rebuild, `preview`, replay, review again. Keep the inherited
   camera, controller and contact settings unless the evidence is about them.
7. Keep the best round, not the last one. Every replay is a row of the
   alignment curve (`curve --twin <output>`); a round counts as an improvement
   only when the targeted phase improves without another phase regressing.
   Stop when the twin reproduces the recording phase by phase (the dynamic
   scorecard passes: objects grasped, moved, placed and released at the right
   times; final state within threshold; no warnings; small penetration), or
   when the replay budget is used up. Each full replay counts against the
   budget stated in your task; previews, fits, windows, searches and the
   oracle replay do not. Report the run with the best scorecard as
   `run_directory` and say which iteration it was.

For a compatible local template outside the output folder, use a command like

```bash
python -m digital_twin.builders.pencil_replay --episode <episode> --template <template> --output <output> --layout <output>/layout.json
```

Write the layout file first (`<output>/layout.json`); the builder validates it
and rewrites the folder. Keep `<output>/build/` (session records) untouched
except for `build/work/` and `build/REPORT.md`.

## Improving an existing twin

An improvement session gives you a twin folder, its last report, and review
feedback such as "The box is too large" or "the pencil is released too early".
Treat the feedback as qualitative evidence from someone who watched the
monitor. Read the twin's alignment curve first (`curve --twin <folder>`) and
the scorecard of its latest run (`score --run <run_dir>`); `divergence` tells
you where the replay departs from the video. Translate the feedback into a
bounded change (which parameter, by how much, why), test it with `window` or
`search` and check it with `preview` where it affects the initial scene,
replay, review, and report what changed and whether the feedback is
addressed, partially addressed, or cannot be addressed within the model (say
what would be needed). Never claim a
request is addressed without a replay that shows it. Keep the previous run
folders; a new replay always makes a new run directory.

## Reporting

Write `<output>/build/REPORT.md` (Markdown) before you finish:

- what was built: recording, template, builder, task folder, run directory
  (`runs/<run-id>`), rounds with the change and outcome of each;
- the evidence for every estimate you introduced or changed;
- how the replay compares with the recording, phase by phase, including what
  does not match, with the scorecard's numbers (position and displacement
  errors in mm, lags in s, end-effector error in mm) rather than adjectives;
  the harness appends the alignment curve to the report itself;
- limits and open issues, and what the reviewer should look at in the monitor.

Then return the structured report requested by the task (the same facts in
JSON). Paths in the report are relative to the component root
(`tasks/...`, `runs/...`). Statuses:

- `accepted`: the replay reproduces the recording phase by phase with no
  warnings and no open issue that changes the outcome;
- `needs_review`: a complete replay exists but something does not match, or
  an estimate is uncertain enough that a person should look before use;
- `failed`: no complete replay of a built configuration exists.

Be concrete and honest. Numbers from diagnostics beat adjectives; "the pencil
is released at 38.2 s in simulation versus 39.8 s in the recording" is a
useful sentence, "looks good" is not.
