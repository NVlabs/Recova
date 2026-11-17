<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Twin tasks

Each folder is one digital twin: the builder outputs for one real recording
(scene model, assets, `config.json`) plus the evidence the builder used. A
twin is checked by replaying the recorded actions once in MuJoCo and comparing
the result with the recording's four camera views in the monitor
(`python -m digital_twin --config tasks/<task>/config.json`; see
[README.md](../README.md)). All recordings are human
teleoperation on bimanual YAM stations and are not part of this repository
(see [data/README.md](../data/README.md)).

| Task | Recording (`data/recordings/...`) | Builder | Template | Content |
| --- | --- | --- | --- | --- |
| `rings/insert_green` | `insert_circle_green/20260919T015403324436-d892565f` (732 samples, 24.4 s) | `rings` | none | Insert the green ring on the peg. Accepted ring twin (`scenes/rings`). |
| `rings/push` | `push_circle/20260919T053152690821-5dcc2290` (375, 12.5 s) | `ring_replay` | `rings/insert_green` | Push down the orange ring stuck tilted on the peg tip. |
| `rings/take` | `take_circle/20260919T054409872680-13c32842` (1023, 34.1 s) | `ring_replay` | `rings/insert_green` | Take the orange ring off the peg and set it on the table. |
| `pencil_box/assemble_pen` | `assemble_pen/20260919T230634188063-068ea0e8` (1692, 56.4 s) | `pencil_box` | `rings/take` | Pull out the tray, place the pencil, close the box. Accepted pencil-box twin (`scenes/pencil_box`). |
| `pencil_box/reinsert_pen` | `reinsert_pen/20260920T050746052644-6d5f32ed` (1164, 38.8 s) | `pencil_replay` | `pencil_box/assemble_pen` | Regrasp the pencil, reseat it, close the box. |
| `pencil_box/reinsert_box` | `reinsert_box/20260920T055511029667-b1f16059` (1406, 46.8 s) | `box_replay` | `pencil_box/reinsert_pen` | Push a detached tray back into its sleeve. |
| `mahjong/draw` | `mahjong_draw/20260831T004152106739` (1308, 43.7 s) | `mahjong` | `mahjong/station` | Draw the exposed wall tile, stand it up, add it to the hand. |
| `mahjong/discard` | `mahjong_discard/20260911T001515216149` (1491, 49.9 s) | `mahjong` | `mahjong/station` | Discard the third hand tile and close the gap. |
| `synthetic` | generated | `synthetic` | none | Pusher-and-block fixture for tests and the API refinement mode. |

The ring and pencil-box twins share one YAM Ultra workstation: each template
builder copies the accepted scene and changes only object initial poses (and
the explicit revisions in `layout.json`). They refuse a recording whose
hardware, controller settings or camera intrinsics differ from the template's.

## Measured and estimated

Taken from the recordings: robot model and i2rt revision, joint PD gains and
limits, gripper controller settings, camera intrinsics, the recorded actions,
timestamps and initial joint state, and (for the mahjong twins) tile
identities, counts and hand order seen in the videos. The Apple Pencil Pro's
dimensions and mass are the manufacturer's.

Everything else is an estimate from one recording, chosen during review so
that the replay of the recorded actions matches the videos:

- object dimensions, masses, friction and initial poses (rings, peg, packaging,
  tiles), read from the first camera frames;
- camera extrinsics (calibration priors refined against the images; the mahjong
  recordings carry no calibration), wrist camera mounts and the table height;
- robot base registration (`base_registration` in the ring and pencil layouts);
- effective gripper servo stiffness, damping and force cap (the real gripper
  runs in torque mode), contact time constants and paper compliance.

The reasoning behind each estimate is stored next to it as `evidence` text
(`reconstruction.json`, `layout.json`, `config.json`, `scene_evidence.json`).
The pencil-box `OBJECT_MODELS.md` files describe the packaging models.

## Rebuilding

With the recordings in `data/recordings/`, rebuild the tasks in template order
(each command overwrites its own folder):

```bash
python -m digital_twin.builders.rings --episode data/recordings/insert_circle_green/20260919T015403324436-d892565f \
    --output tasks/rings/insert_green --reconstruction tasks/rings/insert_green/reconstruction.json
python -m digital_twin.builders.ring_replay --episode data/recordings/push_circle/20260919T053152690821-5dcc2290 \
    --template tasks/rings/insert_green --output tasks/rings/push --layout tasks/rings/push/layout.json
python -m digital_twin.builders.ring_replay --episode data/recordings/take_circle/20260919T054409872680-13c32842 \
    --template tasks/rings/insert_green --output tasks/rings/take --layout tasks/rings/take/layout.json
python -m digital_twin.builders.pencil_box --episode data/recordings/assemble_pen/20260919T230634188063-068ea0e8 \
    --template tasks/rings/take --output tasks/pencil_box/assemble_pen --layout tasks/pencil_box/assemble_pen/layout.json
python -m digital_twin.builders.pencil_replay --episode data/recordings/reinsert_pen/20260920T050746052644-6d5f32ed \
    --template tasks/pencil_box/assemble_pen --output tasks/pencil_box/reinsert_pen --layout tasks/pencil_box/reinsert_pen/layout.json
python -m digital_twin.builders.box_replay --episode data/recordings/reinsert_box/20260920T055511029667-b1f16059 \
    --template tasks/pencil_box/reinsert_pen --output tasks/pencil_box/reinsert_box --layout tasks/pencil_box/reinsert_box/layout.json
python -m digital_twin.builders.mahjong draw
python -m digital_twin.builders.mahjong discard
python -m digital_twin.builders.synthetic --output tasks/synthetic
```

The ring and pencil-box builders reproduce the shipped `station.xml` files
exactly; `tests/builder/test_shipped_tasks.py` checks this when the
recordings are present. The mahjong builder writes the built twin into
`tasks/mahjong/<task>/scene/` (not tracked by git) and must run before that
task's `config.json` can be replayed.

## Relation to `scenes/`

`scenes/` holds the scenes the recovery skills were developed and evaluated
in. `scenes/rings` and `scenes/pencil_box` are the compiled models of the
accepted `rings/insert_green` and `pencil_box/assemble_pen` replays; replaying
those configurations reproduces them exactly. `scenes/mahjong_*` are the
evaluated contact revisions of the mahjong twins; the builder's output differs
from them only in the gripper's color (matched to the arm afterwards for
presentation) and, for draw, a 0.19 mrad wider `left_joint2` control range
that admits one recorded command.
