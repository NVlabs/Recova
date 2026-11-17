# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local web monitor for reviewing replays and submitting feedback."""

from .server import create_app

__all__ = ["create_app"]
