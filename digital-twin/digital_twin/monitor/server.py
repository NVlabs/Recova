# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local review monitor: run state, round artifacts, feedback and an orbit view.

The FastAPI app serves the static page in ./static and a small JSON API. It
binds to loopback only (see __main__); feedback must be same-origin JSON.
"""

from __future__ import annotations

import io
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import mujoco
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from ..config import Strict
from ..scene.render import png_bytes, render_image
from ..storage import read_json, safe_file

STATIC = Path(__file__).parent / "static"
ROUND_JSON_FILES = (
    "proposal", "assessment", "evaluation", "changes", "parameters", "usage", "error",
    "replay_result", "video_comparison", "additional_views", "experiments", "feedback_resolution",
)  # fmt: skip
ORBIT_IMAGE_SIZE = (640, 480)


class Feedback(Strict):
    text: str = Field(min_length=1, max_length=12000)
    request_id: str = Field(min_length=8, max_length=100)
    base_round: int | None = Field(default=None, ge=1)
    robot_profile: Literal["as_supplied", "yam_linear_4310", "yam_ultra_linear_4310"] | None = None


def create_app(runner, auto_start=False, continue_initial=False):
    """Monitor app for `runner`; optionally start its initial rounds on startup."""

    @asynccontextmanager
    async def lifespan(app):
        if auto_start:
            runner.start(continue_initial=continue_initial)
        yield

    app = FastAPI(title="Digital Twin Monitor", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return Response("Cross-origin feedback is not allowed", status_code=403)
            if not request.headers.get("content-type", "").startswith("application/json"):
                return Response("Use application/json", status_code=415)
        return await call_next(request)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state():
        return runner.snapshot()

    @app.get("/api/inspection")
    def inspection():
        config = runner.config
        return {
            "inputs": runner.inspection,
            "observations": runner.observations,
            "render": config.render.model_dump(),
            "video": config.video.model_dump(exclude={"path"}) if config.video else None,
            "views": {
                name: {
                    "camera": view.camera,
                    "evidence": view.evidence,
                    "playback": f"inputs/views/{name}/playback.mp4",
                }
                for name, view in config.views.items()
            },
        }

    @app.get("/api/rounds/{number}")
    def round_details(number: int):
        directory = runner.directory / f"round_{number:03d}"
        if not directory.is_dir():
            raise HTTPException(404, "Unknown revision")
        result = {}
        for name in ROUND_JSON_FILES:
            path = directory / (name + ".json")
            if path.is_file():
                result[name] = read_json(path)
        summary = directory / "summary.md"
        result["summary"] = (
            summary.read_text()
            if summary.is_file()
            else "This round is still running, or ended with an error."
        )
        result["files"] = [
            str(p.relative_to(directory)) for p in sorted(directory.rglob("*")) if p.is_file()
        ]
        return result

    @app.post("/api/feedback", status_code=202)
    def feedback(body: Feedback):
        if not body.text.strip():
            raise HTTPException(422, "Feedback cannot be blank")
        try:
            if runner.config.execution_mode == "local_replay":
                return runner.save_review_feedback(
                    body.text.strip(), body.request_id, body.base_round, body.robot_profile
                )
            number = runner.feedback(
                body.text.strip(), body.request_id, body.base_round, body.robot_profile
            )
            return {"round": number}
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from None
        except ValueError as error:
            raise HTTPException(400, str(error)) from None

    @app.get("/files/{relative:path}")
    def files(relative: str):
        try:
            path = safe_file(runner.directory, relative)
        except FileNotFoundError:
            raise HTTPException(404, "Artifact not found") from None
        if path.name.endswith(".tmp"):
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/api/rounds/{number}/download")
    def download(number: int):
        directory = runner.directory / f"round_{number:03d}"
        entry = next((r for r in runner.snapshot()["rounds"] if r["number"] == number), None)
        if not entry:
            raise HTTPException(404)
        if entry["status"] == "running":
            raise HTTPException(409, "Wait for the round to finish before downloading")
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in directory.rglob("*"):
                if path.is_file():
                    archive.write(path, str(path.relative_to(directory)))
        content.seek(0)
        return StreamingResponse(
            content,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="round_{number:03d}.zip"'},
        )

    @app.get("/api/rounds/{number}/view")
    def view(
        number: int,
        frame: int = -1,
        azimuth: float = 125,
        elevation: float = -28,
        distance: float = 1.2,
        x: float = 0,
        y: float = 0,
        z: float = 0.1,
    ):
        """PNG of a saved replay state (default: the last) from an orbit camera."""
        finite = all(np.isfinite(v) for v in [azimuth, elevation, distance, x, y, z])
        if not finite or not 0.03 <= distance <= 30 or not -89 <= elevation <= 89:
            raise HTTPException(422, "Invalid camera")
        directory = runner.directory / f"round_{number:03d}"
        try:
            model_path = safe_file(directory, "model.xml")
            states_path = safe_file(directory, "states.npz")
        except FileNotFoundError:
            raise HTTPException(404, "Replay states are not available yet") from None
        with np.load(states_path, allow_pickle=False) as states:
            last = len(states["times"]) - 1
            index = last if frame < 0 else min(frame, last)
            model = mujoco.MjModel.from_xml_path(str(model_path))
            data = mujoco.MjData(model)
            data.qpos[:] = states["qpos"][index]
            data.qvel[:] = states["qvel"][index]
            data.time = states["times"][index]
        mujoco.mj_forward(model, data)
        orbit = {
            "azimuth": azimuth,
            "elevation": elevation,
            "distance": distance,
            "lookat": [x, y, z],
        }
        width, height = ORBIT_IMAGE_SIZE
        pixels = render_image(model, data, runner.config.render, orbit, width=width, height=height)
        return Response(
            png_bytes(pixels), media_type="image/png", headers={"Cache-Control": "no-store"}
        )

    return app
