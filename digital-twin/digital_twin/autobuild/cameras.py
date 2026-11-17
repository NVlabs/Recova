# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pixel <-> world conversions through the compiled scene cameras.

Instead of re-deriving MuJoCo's camera conventions, each camera's 3x4
projection matrix is fitted once from a small emissive marker rendered at a
grid of known world positions (direct linear transform). After that,
projecting any world point and converting a pixel on a known plane back to
world coordinates are plain linear algebra, exact for the renderer's pinhole
cameras up to marker-detection noise (well under one pixel).
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..config import load_config
from ..replay.inputs import inspect_actions
from ..scene.model import build_scene, bundle_model, initialize
from ..scene.render import render_image
from ..storage import write_json

MARKER = "autobuild_marker"
MARKER_RADIUS_M = 0.004
MIN_MARKER_PIXELS = 3
MIN_CALIBRATION_POINTS = 8
GRID_X = (0.08, 0.28, 0.48, 0.68)
GRID_Y = (-0.36, -0.12, 0.12, 0.36)
GRID_Z = (0.76, 0.92, 1.08)
MAX_RESIDUAL_PX = 1.5


def add_marker(scene_xml, destination=None):
    """Compile `scene_xml` with an emissive magenta mocap marker added; return the model.

    The marked copy is written next to the scene, or into `destination` (with a
    link to the scene's `assets` folder) when the scene folder must stay untouched,
    e.g. a finished run.
    """
    scene_xml = Path(scene_xml)
    root = ET.parse(scene_xml).getroot()
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", name=MARKER, rgba="1 0 1 1", emission="1", specular="0")
    body = ET.SubElement(root.find("worldbody"), "body", name=MARKER, mocap="true", pos="0 0 -5")
    ET.SubElement(
        body, "geom", name=MARKER, type="sphere", size=str(MARKER_RADIUS_M), material=MARKER,
        contype="0", conaffinity="0", density="0",
    )  # fmt: skip
    if destination is None:
        marked = scene_xml.with_name("model_marker.xml")
    else:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        assets = scene_xml.parent / "assets"
        link = destination / "assets"
        if assets.is_dir() and not link.exists():
            link.symlink_to(assets.resolve(), target_is_directory=True)
        marked = destination / "model_marker.xml"
    ET.ElementTree(root).write(marked, encoding="unicode")
    return mujoco.MjModel.from_xml_path(str(marked))


def find_marker(image):
    """Pixel centre (u, v) of the magenta marker in a rendered frame, or None."""
    rgb = image.astype(int)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mask = (r > 150) & (b > 150) & (g < 90) & (r - g > 90) & (b - g > 90)
    if mask.sum() < MIN_MARKER_PIXELS:
        return None
    rows, cols = np.nonzero(mask)
    return [float(cols.mean()), float(rows.mean())]


def fit_projection(world, pixels):
    """3x4 projection matrix from world points (N x 3) to pixels (N x 2), by DLT."""
    rows = []
    for (x, y, z), (u, v) in zip(world, pixels, strict=True):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        rows.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    P = vt[-1].reshape(3, 4)
    P = P / np.linalg.norm(P[2, :3])
    # Points seen by the camera must have positive depth; fix the overall sign.
    depths = np.column_stack([world, np.ones(len(world))]) @ P[2]
    if np.median(depths) < 0:
        P = -P
    return P


def project(P, points):
    """Pixels (N x 2) of world points (N x 3) through projection matrix `P`."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ P.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def unproject(P, pixel, z):
    """World (x, y) at height `z` whose projection is `pixel`."""
    u, v = pixel
    a = np.array([P[0, :2] - u * P[2, :2], P[1, :2] - v * P[2, :2]])
    b = -np.array([P[0, 2] * z + P[0, 3] - u * (P[2, 2] * z + P[2, 3]),
                   P[1, 2] * z + P[1, 3] - v * (P[2, 2] * z + P[2, 3])])  # fmt: skip
    try:
        x, y = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        raise ValueError(f"pixel {pixel} does not meet the plane z={z} (horizon)") from None
    depth = float(P[2] @ [x, y, z, 1.0])
    if depth <= 0:
        raise ValueError(f"pixel {pixel} meets the plane z={z} behind the camera")
    return [float(x), float(y), float(z)]


class SceneCameras:
    """Calibrated projection for the cameras of one compiled scene folder."""

    def __init__(self, scene_xml, data, render, destination=None):
        self.model = add_marker(scene_xml, destination)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = data.qpos
        self.render = render
        self.marker = self.model.body(MARKER).mocapid[0]
        mujoco.mj_forward(self.model, self.data)
        self.calibrations = {}

    def _render_marker(self, camera, point):
        self.data.mocap_pos[self.marker] = np.asarray(point, dtype=float)
        mujoco.mj_forward(self.model, self.data)
        image = render_image(
            self.model, self.data, self.render.model_copy(update={"camera": camera})
        )
        self.data.mocap_pos[self.marker] = [0, 0, -5]
        return find_marker(image)

    def _scene_grid(self, camera):
        """A 4 x 4 x 3 grid over the bounding box of the scene's geometry (for scenes that
        are not the YAM workstation the default workstation grid was written for)."""
        model = self.model
        marker_geom = model.geom(MARKER).id
        centers = self.data.geom_xpos[: model.ngeom]
        radii = model.geom_rbound[: model.ngeom]
        keep = (radii > 0) & (radii < 2.0)
        keep[marker_geom] = False
        if not keep.any():
            return []
        low = (centers[keep] - radii[keep, None]).min(axis=0)
        high = (centers[keep] + radii[keep, None]).max(axis=0)
        span = np.maximum(high - low, 0.1)
        xs = low[0] + span[0] * np.array([0.15, 0.4, 0.6, 0.85])
        ys = low[1] + span[1] * np.array([0.15, 0.4, 0.6, 0.85])
        ceiling = high[2] + 0.6 * max(span[0], span[1])
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if camera_id >= 0:
            ceiling = min(ceiling, float(self.data.cam_xpos[camera_id][2]) - 0.25)
        zs = high[2] + (max(ceiling - high[2], 0.05)) * np.array([0.1, 0.45, 0.8])
        return [[float(x), float(y), float(z)] for z in zs for x in xs for y in ys]

    def calibrate(self, camera):
        """Fit and cache the projection matrix of `camera`; return (P, residual px, points)."""
        if camera in self.calibrations:
            return self.calibrations[camera]
        workstation = [[x, y, z] for z in GRID_Z for x in GRID_X for y in GRID_Y]
        world, pixels = [], []
        for grid in (workstation, self._scene_grid(camera)):
            world, pixels = [], []
            for point in grid:
                pixel = self._render_marker(camera, point)
                if pixel is not None:
                    world.append(point)
                    pixels.append(pixel)
            if len(world) >= MIN_CALIBRATION_POINTS:
                break
        if len(world) < MIN_CALIBRATION_POINTS:
            raise ValueError(
                f"Only {len(world)} calibration markers are visible in {camera}; "
                "the camera does not see enough of the workspace to calibrate"
            )
        P = fit_projection(world, pixels)
        residual = float(np.sqrt(np.mean(np.sum((project(P, world) - pixels) ** 2, axis=1))))
        if residual > MAX_RESIDUAL_PX:
            raise ValueError(
                f"Camera {camera} calibration residual {residual:.2f} px; not a pinhole view"
            )
        self.calibrations[camera] = (P, residual, len(world))
        return self.calibrations[camera]

    def project(self, camera, point):
        P, _, _ = self.calibrate(camera)
        pixel = project(P, [point])[0]
        return [round(float(pixel[0]), 1), round(float(pixel[1]), 1)]

    def unproject(self, camera, pixel, z):
        P, _, _ = self.calibrate(camera)
        return [round(v, 4) for v in unproject(P, pixel, z)]


def locate(config_path, camera, z, pixels=(), points=(), bodies=True, output=None):
    """Convert plane pixels to world (x, y), and world points/bodies to pixels."""
    config = load_config(config_path)
    with tempfile.TemporaryDirectory(prefix="twin-locate-") as temporary:
        temporary = Path(temporary)
        inputs = temporary / "inputs"
        inspection = inspect_actions(config, inputs)
        bundle_model(config.scene.model, inputs / "base_scene")
        values = {p.name: p.initial for p in config.scene.parameters}
        model = build_scene(inputs / "base_scene", config, values, temporary / "scene")
        data, _ = initialize(model, config, inspection)
        cameras = SceneCameras(temporary / "scene" / "model.xml", data, config.render)
        P, residual, used = cameras.calibrate(camera)
        width, height = config.render.width, config.render.height
        result = {
            "camera": camera,
            "image_size": [width, height],
            "plane_z": z,
            "calibration": {"markers_used": used, "reprojection_rms_px": round(residual, 3)},
            "pixels": [
                {"pixel": [u, v], "world": cameras.unproject(camera, (u, v), z)} for u, v in pixels
            ],
            "points": [
                {"world": list(point), "pixel": cameras.project(camera, point)} for point in points
            ],
            "bodies": {},
        }
        if bodies:
            for name in config.scene.tracked_bodies:
                position = data.body(name).xpos.tolist()
                result["bodies"][name] = {
                    "world": [round(p, 4) for p in position],
                    "pixel": cameras.project(camera, position),
                }
        result["note"] = (
            "Pixels are image coordinates (u right, v down) of the rendered camera at image_size; "
            "the recording's frames use the same intrinsics. Pixel outside the image means the point is out of view."
        )
    if output:
        write_json(output, result)
    return result
