# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a task folder from a recording and measured scene parameters.

Use rings with scenes/rings/reconstruction.json to initialize a YAM Ultra
station. For packaging, pencil_box replaces the ring objects using
scenes/pencil_box/layout.json. ring_replay and pencil_replay can reuse
a compatible local station. mahjong uses the legacy YAM station for
draw and discard. Builders write models, config and evidence before replay.

Run `python -m digital_twin.builders.<name> --help` for arguments.
"""
