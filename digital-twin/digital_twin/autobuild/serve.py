# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host the review monitor of a built twin on a local port."""

from __future__ import annotations

import uvicorn

from ..monitor.server import create_app
from ..runner import Runner
from .twin import RUNNING_STATUSES, from_root, is_run_dir, relative_to_root, resolve_twin, run_state

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def resolve_run(target):
    """A finished run folder from a run path, a twin folder or a twin config."""
    path = from_root(target)
    if is_run_dir(path):
        state = run_state(path) or {}
        if state.get("status") in RUNNING_STATUSES:
            raise RuntimeError(
                f"{relative_to_root(path)} is still replaying; wait for it to finish "
                "(serving it now would mark it as interrupted)"
            )
        return path
    twin = resolve_twin(path)
    run = twin.latest_run()
    if run is None:
        raise FileNotFoundError(
            f"{relative_to_root(twin.folder)} has no finished replay yet; run "
            f"./build_digital_twin.sh --twin {relative_to_root(twin.folder)} --rerun first"
        )
    return run


def serve(target, host="127.0.0.1", port=8765):
    if host not in LOCAL_HOSTS:
        raise ValueError("The monitor is local only; use an SSH tunnel for remote access")
    run = resolve_run(target)
    runner = Runner(None, resume=run)
    print(f"Run directory: {run}", flush=True)
    print(f"Monitor: http://{host}:{port}", flush=True)
    app = create_app(runner, auto_start=False)
    uvicorn.run(app, host=host, port=port, log_level="warning")
