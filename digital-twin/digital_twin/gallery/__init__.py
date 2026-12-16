# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local, self-contained video gallery for verified Recova results."""

from .report import Gallery, render_html, write_gallery

__all__ = ["Gallery", "render_html", "write_gallery"]
