# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Formatting helpers for writing MJCF attributes."""


def format_vector(values):
    """Space-separated MJCF vector attribute with 12 significant digits."""
    return " ".join(format(float(x), ".12g") for x in values)
