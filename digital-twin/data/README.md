<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# YAM recordings

Pass one episode folder to `--recording`. The workflow links external
recordings into `data/recordings/` and keeps the original files intact.
Git ignores those links, the recordings and local calibration results.

## Episode format

Use a common length `T` for the following arrays and videos.

| File | Contents |
| --- | --- |
| `timestamp.npy` | Strictly increasing sample times in seconds |
| `action-{left,right}-pos.npy` | One `T × 7` array per arm with six joint targets in radians and a normalized gripper target |
| `{left,right}-joint_pos.npy` | Measured joint angles, `T × 6` per arm |
| `{left,right}-gripper_pos.npy` | Measured opening, `T × 1` per arm, from 0 closed to 1 open |
| `{top,bottom,left,right}_camera-images-rgb.mp4` | One RGB frame per action sample for each view |
| `metadata.json` | Task name and camera information. YAM Ultra also needs the hardware revision, gains, limits, gripper settings and camera intrinsics. |
| `action-source.json` | Optional label per sample identifying the action source |

For a manual link, use `data/recordings/<task>/<episode>`.

## Before publishing recordings

The recorder's `metadata.json` also stores the host name, the operator's user
name, camera serial numbers (`camera_info.*.device_id`,
`config.cameras.*.serial`) and, for harness sessions, a local session path
(`failrecover.session_dir`). None of these are used by the twins; remove or
replace them before sharing the data. The mahjong builder records a hash of
every recording file in `scene_evidence.json`, so scrubbed recordings will show
different hashes there; this does not change the built scenes.
