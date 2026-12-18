# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a local YAM recording or one specific Hugging Face dataset folder."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from ..autobuild import RECORDINGS_DIR
from ..autobuild.recordings import check_episode


def recording_path(value):
    uri = str(value)
    if not uri.startswith("hf://"):
        return check_episode(value)
    prefix = "hf://datasets/"
    parts = uri.removeprefix(prefix).rstrip("/").split("/")
    if (
        not uri.startswith(prefix)
        or len(parts) < 4
        or any(not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", item) for item in parts)
    ):
        raise ValueError("Expected hf://datasets/OWNER/REPO/path/TASK/EPISODE")
    repo, source = "/".join(parts[:2]), "/".join(parts[2:])
    dest = RECORDINGS_DIR / parts[-2] / parts[-1]
    if dest.exists():
        # A local episode is authoritative. Never overwrite existing recordings.
        print(f"[recording] using local {dest}", flush=True)
        return check_episode(dest)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ValueError(
            "For HF recordings install the hf extra with uv sync --inexact --extra hf"
        ) from error
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        try:
            snapshot_download(
                repo_id=repo, repo_type="dataset", allow_patterns=[source + "/*"], local_dir=temp
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not download {repo}/{source}. Check the path and the local HF login or HF_TOKEN."
            ) from error
        complete = check_episode(Path(temp) / source)
        complete.rename(dest)
    return dest.resolve()
