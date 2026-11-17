# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recova's fail-recover harness for bimanual YAM stations, simulated or real.

Runs the rollout loop of the paper (Alg. 1): a task policy drives the robot,
a VLM monitor checks completion and the need for intervention, learned
recovery skills are tried by a recovery policy, and a human takes over through
the leader arms when needed. Every round is routed into Success, Recover or
Expand data. The robot behind it is a backend (robot.py): the simulated
station of sim.py ships with the harness; a real one implements the same
interface (REAL_ROBOT.md).
"""
