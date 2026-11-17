# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulation-side quantities for alignment: object masks, visibility and poses.

Masks are rendered with MuJoCo's segmentation renderer from the twin's own
cameras, so they are exact. Two masks exist per object and frame: the visible
mask (what the camera sees, robot included) and the full mask (robot hidden),
whose ratio is the object's visible fraction.
"""

from __future__ import annotations

import copy

import mujoco
import numpy as np

HIDDEN_GROUP = 5  # geom groups 3-5 are not drawn by default
TRANSPARENT_ALPHA = 0.01


def body_subtree(model, body_id):
    """Ids of `body_id` and every body below it."""
    members = {body_id}
    changed = True
    while changed:
        changed = False
        for child in range(1, model.nbody):
            if child not in members and int(model.body_parentid[child]) in members:
                members.add(child)
                changed = True
    return members


def quaternion_yaw(quat):
    """Yaw (rotation about world z) of a wxyz quaternion, in radians."""
    w, x, y, z = (float(v) for v in quat)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def yaw_quaternion(yaw):
    """wxyz quaternion of a rotation by `yaw` radians about z."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quaternion_multiply(a, b):
    """wxyz product a * b."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


class SimScene:
    """Segmentation masks and poses of the tracked objects of one compiled model.

    The model is copied: transparent geoms are moved to a hidden group so they
    never occlude anything in the masks, and the robot is hidden temporarily
    while the full masks are rendered.
    """

    def __init__(self, model, tracked_bodies, width, height):
        self.model = copy.copy(model)
        self.width, self.height = int(width), int(height)
        self.tracked = list(tracked_bodies)
        self.body_ids = {name: int(self.model.body(name).id) for name in self.tracked}
        self.subtrees = {name: body_subtree(self.model, bid) for name, bid in self.body_ids.items()}
        transparent = self.model.geom_rgba[:, 3] < TRANSPARENT_ALPHA
        self.model.geom_group[transparent] = HIDDEN_GROUP
        object_bodies = set().union(*self.subtrees.values()) if self.subtrees else set()
        self.object_geoms = {
            name: np.array(
                [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in tree],
                dtype=int,
            )
            for name, tree in self.subtrees.items()
        }
        self.robot_geoms = np.array(
            [
                g
                for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) != 0
                and int(self.model.geom_bodyid[g]) not in object_bodies
            ],
            dtype=int,
        )
        self._renderer = None
        self._visible_groups = self.model.geom_group.copy()

    # ------------------------------------------------------------ rendering

    def renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            self._renderer.enable_segmentation_rendering()
        return self._renderer

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def segmentation(self, data, camera):
        """Geom id per pixel (-1 where nothing is drawn) from `camera`."""
        renderer = self.renderer()
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        ids = image[:, :, 0].astype(int)
        ids[image[:, :, 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
        return ids

    def masks(self, data, camera, with_full=True, names=None):
        """{object: {"visible": mask, "full": mask, "visible_fraction": f}} for one state.

        `full` hides the robot (not the other objects: an object inside another
        one is hidden in reality too). Objects whose full mask is empty get a
        visible fraction of 0.
        """
        names = list(names) if names is not None else self.tracked
        seen = self.segmentation(data, camera)
        result = {}
        for name in names:
            geoms = self.object_geoms[name]
            result[name] = {"visible": np.isin(seen, geoms)}
        self.last_robot_mask = np.isin(seen, self.robot_geoms)
        if with_full:
            groups = self.model.geom_group.copy()
            self.model.geom_group[self.robot_geoms] = HIDDEN_GROUP
            try:
                unoccluded = self.segmentation(data, camera)
            finally:
                self.model.geom_group[:] = groups
            for name in names:
                full = np.isin(unoccluded, self.object_geoms[name])
                area = int(full.sum())
                visible = int(result[name]["visible"].sum())
                result[name]["full"] = full
                result[name]["visible_fraction"] = visible / area if area else 0.0
                # Alone: everything else hidden, so an object inside another one (a tray in
                # its sleeve) reports how much of its own silhouette the camera can see.
                self.model.geom_group[:] = HIDDEN_GROUP
                self.model.geom_group[self.object_geoms[name]] = groups[self.object_geoms[name]]
                try:
                    alone = int(
                        np.isin(self.segmentation(data, camera), self.object_geoms[name]).sum()
                    )
                finally:
                    self.model.geom_group[:] = groups
                result[name]["alone_area_px"] = alone
                result[name]["exposed_fraction"] = visible / alone if alone else 0.0
        return result

    def robot_mask(self, data, camera, side=None):
        """Pixels of the robot (or of one arm: bodies whose name starts with `side`)."""
        seen = self.segmentation(data, camera)
        geoms = self.robot_geoms
        if side:
            geoms = np.array(
                [
                    g
                    for g in geoms
                    if (
                        mujoco.mj_id2name(
                            self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g])
                        )
                        or ""
                    ).startswith(side)
                ],
                dtype=int,
            )
        return np.isin(seen, geoms)

    # ---------------------------------------------------------------- poses

    def poses(self, data, names=None):
        names = list(names) if names is not None else self.tracked
        return {
            name: {
                "position": data.body(name).xpos.copy(),
                "quaternion": data.body(name).xquat.copy(),
                "yaw_rad": quaternion_yaw(data.body(name).xquat),
            }
            for name in names
        }

    def free_joint_address(self, name):
        """qpos address of the free joint of body `name`, or None when it has none."""
        body_id = self.body_ids[name]
        for joint in range(self.model.njnt):
            if int(self.model.jnt_bodyid[joint]) == body_id and int(
                self.model.jnt_type[joint]
            ) == int(mujoco.mjtJoint.mjJNT_FREE):
                return int(self.model.jnt_qposadr[joint])
        return None

    def set_pose(self, data, name, position=None, quaternion=None):
        """Move a free object in `data` (no physics step); returns False when it is not free."""
        address = self.free_joint_address(name)
        if address is None:
            return False
        if position is not None:
            data.qpos[address : address + 3] = position
        if quaternion is not None:
            data.qpos[address + 3 : address + 7] = quaternion
        return True


def state_at(model, states, index):
    """MjData of `model` set to saved frame `index` of a states.npz mapping."""
    data = mujoco.MjData(model)
    data.qpos[:] = states["qpos"][index]
    data.qvel[:] = states["qvel"][index]
    data.time = float(states["times"][index])
    mujoco.mj_forward(model, data)
    return data
