<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Source recordings

The twins are built from eight human teleoperation recordings. They are not
stored in this repository. Place each episode folder at

```
data/recordings/<task>/<episode-id>/
```

with these names (the task configurations refer to them by relative path):

| Folder | Used by |
| --- | --- |
| `insert_circle_green/20260919T015403324436-d892565f` | `tasks/rings/insert_green` |
| `push_circle/20260919T053152690821-5dcc2290` | `tasks/rings/push` |
| `take_circle/20260919T054409872680-13c32842` | `tasks/rings/take` |
| `assemble_pen/20260919T230634188063-068ea0e8` | `tasks/pencil_box/assemble_pen` |
| `reinsert_pen/20260920T050746052644-6d5f32ed` | `tasks/pencil_box/reinsert_pen` |
| `reinsert_box/20260920T055511029667-b1f16059` | `tasks/pencil_box/reinsert_box` |
| `mahjong_draw/20260831T004152106739` | `tasks/mahjong/draw` |
| `mahjong_discard/20260911T001515216149` | `tasks/mahjong/discard` |

The recovery skills and their evaluations do not need recordings; they run in
the accepted scenes in `scenes/`.

## Episode format

One folder per episode, with one sample per control step (about 30 Hz):

| File | Content |
| --- | --- |
| `action-left-pos.npy`, `action-right-pos.npy` | `T x 7` commanded targets: six joint angles (rad) and normalized gripper opening (0 closed, 1 open) |
| `timestamp.npy` | `T` sample times (s) |
| `left-joint_pos.npy`, `right-joint_pos.npy` | `T x 6` measured joint angles (rad) |
| `left-gripper_pos.npy`, `right-gripper_pos.npy` | `T x 1` measured normalized opening |
| `action-source.json` | `T` labels of who produced each action (`human`, `policy`, `hold`) |
| `{top,bottom,left,right}_camera-images-rgb.mp4` | 640 x 480, one frame per sample |
| `metadata.json` | task name and camera info; the YAM Ultra recordings also give the robot (`arm_type`, `gripper_type`, `i2rt_revision`, `robot_info` gains and limits), the gripper controller (`config.gripper`) and camera intrinsics (`camera_info.*.intrinsic_data`), which the ring and pencil-box builders read |

Other files written by the recorder (`raw_gello.npy`, `steps.jsonl`, ...)
are not read.

## Before publishing recordings

The recorder's `metadata.json` also stores the host name, the operator's user
name, camera serial numbers (`camera_info.*.device_id`,
`config.cameras.*.serial`) and, for harness sessions, a local session path
(`failrecover.session_dir`). None of these are used by the twins; remove or
replace them before sharing the data. The mahjong builder records a hash of
every recording file in `scene_evidence.json`, so scrubbed recordings will show
different hashes there; this does not change the built scenes.
