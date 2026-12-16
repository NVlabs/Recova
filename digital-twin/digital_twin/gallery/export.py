# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample saved MuJoCo states without advancing physics. Blender reads only arrays and JSON."""

from __future__ import annotations

import json
import math
from itertools import pairwise

import mujoco as mj
import numpy as np


def sample(model, times, qpos, fps):
    times = np.asarray(times, dtype=float)
    qpos = np.asarray(qpos, dtype=float)
    if (
        times.ndim != 1
        or len(times) < 2
        or np.any(np.diff(times) <= 0)
        or qpos.shape != (len(times), model.nq)
        or not np.isfinite(times).all()
        or not np.isfinite(qpos).all()
    ):
        raise ValueError("Expected ordered finite simulation times and matching qpos")
    count = max(1, round((times[-1] - times[0]) * fps))
    grid = times[0] + np.arange(count) / fps
    positions = np.empty((count, model.nq))
    delta = np.empty(model.nv)
    for k, t in enumerate(grid):
        i = np.searchsorted(times, t, side="right") - 1
        positions[k] = qpos[i]
        if i + 1 < len(times) and t > times[i] + 1e-10:
            mj.mj_differentiatePos(model, delta, times[i + 1] - times[i], qpos[i], qpos[i + 1])
            mj.mj_integratePos(model, positions[k], delta, t - times[i])
    return grid, positions


def _geometry(model, bodies, arrays):
    output = []
    for i in range(model.ngeom):
        # The Recova station assigns its collision-only proxy hulls to group 3.
        if model.geom_group[i] == 3:
            continue
        mat_id = int(model.geom_matid[i])
        rgba = model.geom_rgba[i]
        material = ""
        if mat_id >= 0:
            material = model.material(mat_id).name
            if np.array_equal(rgba, [0.5, 0.5, 0.5, 1.0]):
                rgba = model.mat_rgba[mat_id]
        if rgba[3] <= 0:
            continue
        g = model.geom(i)
        kind = mj.mjtGeom(model.geom_type[i]).name.removeprefix("mjGEOM_").lower()
        geo = dict(
            name=g.name or f"part_{i}",
            kind=kind,
            body=bodies[model.geom_bodyid[i]],
            material=material,
            rgba=rgba.tolist(),
            pos=g.pos.tolist(),
            quat=g.quat.tolist(),
            size=g.size.tolist(),
        )
        if kind == "mesh":
            mesh = int(model.geom_dataid[i])
            key = f"mesh_{mesh}"
            geo["mesh"] = key
            a, b = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            arrays[key + "_v"] = model.mesh_vert[a : a + model.mesh_vertnum[mesh]]
            arrays[key + "_f"] = model.mesh_face[b : b + model.mesh_facenum[mesh]]
        elif kind not in ("plane", "box", "sphere", "ellipsoid", "cylinder", "capsule"):
            raise ValueError(f"Unsupported Cycles geometry {kind} ({geo['name']})")
        output.append(geo)
    return output


def _camera(model, name, size):
    i = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name)
    if i < 0:
        raise ValueError(f"Camera {name!r} absent from the compiled model")
    w, h = model.cam_resolution[i]
    if min(w, h) <= 1 and size is not None:
        w, h = size
    size = model.cam_sensorsize[i]
    fx, fy, dx, dy = model.cam_intrinsic[i]
    if min(size) > 0 and min(fx, fy) > 0:
        focal = float(fx / size[0])
        shift = [float(dx / size[0]), float(-dy / size[0])]
    else:
        focal = 0.5 * h / w / math.tan(math.radians(model.cam_fovy[i]) / 2)
        shift = [0, 0]
    return i, dict(name=name, focal=focal, shift=shift)


def _shots(model, names, poses, tips, fps, focus, boundary):
    """Compose wide shots and alternate close views centered on the active object.

    The camera is the only generated motion. Project the sampled work area into
    each shot's camera frame to keep even long transfers visible.
    """
    free = [
        int(model.jnt_bodyid[i])
        for i in range(model.njnt)
        if model.jnt_type[i] == mj.mjtJoint.mjJNT_FREE
    ]
    if focus in names:
        selected = [names.index(focus)]
    else:
        selected = free or list(range(1, model.nbody))
    if not selected:
        selected = [0]
    # The model stores each geom's local bounding box. Measure in body
    # coordinates first, then transform its corners for the complete shot.
    signs = 2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1
    bounds = []
    mat = np.empty(9)
    for b in selected:
        corners = []
        for g in np.flatnonzero((model.geom_bodyid == b) & (model.geom_group != 3)):
            mj.mju_quat2Mat(mat, model.geom_quat[g])
            box = model.geom_aabb[g]
            local = box[:3] + signs * box[3:]
            corners.extend(model.geom_pos[g] + local @ mat.reshape(3, 3).T)
        source = np.array(corners) if corners and b else signs * 0.06
        bounds.append(np.where(signs < 0, source.min(axis=0), source.max(axis=0)))
    is_yam = tips.shape[1] > 0
    min_width = 0.48 if is_yam else 0.20
    n = len(poses)
    cuts = {0, n}
    if boundary is not None:
        cuts.add(boundary)
    for start, end in pairwise(sorted(cuts)):
        parts = max(1, round((end - start) / (fps * 5.2)))
        cuts.update(np.linspace(start, end, parts + 1, dtype=int).tolist())
    shots = []
    for j, (start, end) in enumerate(pairwise(sorted(cuts))):
        all_xyz = poses[start:end, selected, :3]
        wide = focus is None and (j == 0 or end == n or j % 4 == 0)
        if wide:
            idx = list(range(len(selected)))
        else:
            motion = np.linalg.norm(np.ptp(all_xyz, axis=0), axis=1)
            if is_yam:
                dist = np.linalg.norm(all_xyz[:, :, None] - tips[start:end, None], axis=-1)
                motion += 0.09 * np.exp(-dist.min(axis=(0, 2)) / 0.085)
            idx = [int(motion.argmax())]
        samples = []
        for k in idx:
            for row in poses[start:end, selected[k]]:
                mj.mju_quat2Mat(mat, row[3:])
                samples.extend(row[:3] + bounds[k] @ mat.reshape(3, 3).T)
        points = np.array(samples)
        low, high = points.min(0), points.max(0)
        tool = tips[start:end].reshape(-1, 3)
        if len(tool):
            near = tool[np.all((tool > low - 0.09) & (tool < high + 0.13), axis=1)]
            if len(near):
                points = np.concatenate((points, near - 0.018, near + 0.03))
        center = (points.min(0) + points.max(0)) / 2
        center[2] += 0.022 if is_yam else 0.007
        direction = np.array((0.87, [-0.38, 0.48, -0.46, 0.29][j % 4], 1.18 if wide else 1.05))
        direction /= np.linalg.norm(direction)
        side = np.cross(direction, [0, 0, 1])
        side /= np.linalg.norm(side)
        up = np.cross(side, direction)
        dx, dy, depth = ((points - center) @ v for v in (side, up, direction))
        width = max(min_width, 2.25 * max(abs(dx).max(), abs(dy).max() * 16 / 9))
        if wide and is_yam:
            width = max(width, 0.96)
        lens = 40 if wide else 49
        distance = lens * width / 36 + depth.max() * 0.62
        shots.append(
            dict(
                start=start,
                end=end,
                target=center.tolist(),
                lens=lens,
                origin=(center + direction * distance).tolist(),
                travel=0.055 * width,
            )
        )
    return shots


def _orbit(model, data, config, count):
    """Map the free MuJoCo calibration view to Blender without creating a GL renderer."""
    from ..scene.render import camera_for

    scene = mj.MjvScene(model, maxgeom=1)
    mj.mjv_updateCamera(model, data, camera_for(model, config), scene)
    view = mj.mjv_averageCamera(*scene.camera)
    rotation = np.column_stack((np.cross(view.forward, view.up), view.up, -view.forward))
    pose = np.empty(7)
    pose[:3] = view.pos
    mj.mju_mat2Quat(pose[3:], np.ascontiguousarray(rotation, dtype=float).ravel())
    focal = 0.5 * config.height / config.width * view.frustum_near / view.frustum_top
    return dict(name="orbit", focal=focal, shift=[0, 0]), np.tile(pose, (count, 1))


def export(
    path,
    model,
    grid,
    positions,
    fps,
    *,
    camera=None,
    focus=None,
    boundary=None,
    size=None,
    orbit=None,
):
    bodies = [model.body(i).name or f"body_{i}" for i in range(model.nbody)]
    if len(set(bodies)) != len(bodies):
        bodies = [f"{i}_{name}" for i, name in enumerate(bodies)]
    arrays = {}
    meta = dict(bodies=bodies, fps=fps, geoms=_geometry(model, bodies, arrays))
    data = mj.MjData(model)
    poses = np.empty((len(grid), model.nbody, 7))
    sites = [i for i in range(model.nsite) if model.site(i).name.endswith("_grasp_site")]
    tips = np.empty((len(grid), len(sites), 3))
    if camera:
        camera_id, meta["camera"] = _camera(model, camera, size)
        arrays["camera_poses"] = np.empty((len(grid), 7))
    for j, row in enumerate(positions):
        data.qpos[:] = row
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_camlight(model, data)
        poses[j, :, :3] = data.xpos
        poses[j, :, 3:] = data.xquat
        if sites:
            for k, site in enumerate(sites):
                body = model.site_bodyid[site]
                tips[j, k] = data.xpos[body] + data.xmat[body].reshape(3, 3) @ model.site_pos[site]
        if camera:
            out = arrays["camera_poses"][j]
            out[:3] = data.cam_xpos[camera_id]
            mj.mju_mat2Quat(out[3:], data.cam_xmat[camera_id])
    if not np.isfinite(poses).all():
        raise ValueError("Non-finite body transform")
    if not camera and orbit is not None:
        meta["camera"], arrays["camera_poses"] = _orbit(model, data, orbit, len(grid))
    elif not camera:
        meta["shots"] = _shots(model, bodies, poses, tips, fps, focus, boundary)
    np.savez_compressed(path, description=json.dumps(meta), poses=poses, times=grid, **arrays)
