# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small file helpers shared by every stage: atomic JSON, hashing and safe paths.

Credentials are never written by any of these helpers; run configurations are
saved without API keys.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def now():
    """Current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    """Write JSON atomically (temporary file + rename), creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hashed_name(path):
    """File name prefixed with the first 12 hex digits of its content hash.

    Bundled assets use these names so different files never collide. A name
    that already carries its own prefix is kept, so re-bundling is idempotent.
    """
    path = Path(path)
    prefix = sha256(path)[:12] + "_"
    return path.name if path.name.startswith(prefix) else prefix + path.name


def safe_file(root, relative):
    """Resolve `relative` inside `root`; refuse paths that escape it or are not files."""
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise FileNotFoundError(relative)
    return candidate


def relative_path(path, start):
    """`path` relative to the directory `start`, without resolving symlinks.

    Builders store recording and template locations relative to the task folder
    they write, so a task directory stays valid when the repository moves.
    """
    return os.path.relpath(os.path.abspath(path), os.path.abspath(start))
