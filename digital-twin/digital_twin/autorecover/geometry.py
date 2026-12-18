# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rigid-transform helpers (MuJoCo quaternion order: w, x, y, z).

Everything here is plain NumPy so the perturbation and retargeting maths can be
tested without a simulator.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "quat_normalize",
    "quat_mul",
    "quat_conj",
    "quat_from_axis_angle",
    "quat_from_yaw",
    "quat_to_matrix",
    "matrix_to_quat",
    "quat_angle",
    "rotate",
    "yaw_of",
    "Transform",
    "relative_transform",
    "swing_between",
    "slerp",
]


def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle) < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0])
    half = 0.5 * angle
    return np.concatenate([[math.cos(half)], math.sin(half) * axis / n])


def quat_from_yaw(yaw):
    """Rotation by `yaw` radians about the world z axis."""
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])


def quat_to_matrix(q):
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(m):
    m = np.asarray(m, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return quat_normalize(q)


def quat_angle(a, b):
    """Smallest rotation angle (radians) that takes orientation `a` to `b`."""
    dot = abs(float(np.dot(quat_normalize(a), quat_normalize(b))))
    return 2.0 * math.acos(min(1.0, dot))


def rotate(q, v):
    """Rotate vector(s) `v` (..., 3) by quaternion `q`."""
    return np.asarray(v, dtype=float) @ quat_to_matrix(q).T


def yaw_of(q):
    """Heading of the rotated x axis about world z, in radians."""
    x_axis = quat_to_matrix(q)[:, 0]
    return math.atan2(x_axis[1], x_axis[0])


def slerp(a, b, t):
    """Spherical interpolation from quaternion `a` (t = 0) to `b` (t = 1)."""
    a = quat_normalize(a)
    b = quat_normalize(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        return quat_normalize(a + t * (b - a))
    theta = math.acos(min(1.0, dot))
    return (math.sin((1 - t) * theta) * a + math.sin(t * theta) * b) / math.sin(theta)


def swing_between(u, v):
    """Shortest rotation (quaternion) that takes unit vector `u` onto unit vector `v`."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -1.0 + 1e-12:
        # Half turn about any axis perpendicular to u.
        helper = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        return quat_from_axis_angle(np.cross(u, helper), math.pi)
    return quat_from_axis_angle(np.cross(u, v), math.acos(dot))


class Transform:
    """A rigid transform x -> R x + t, stored as (quaternion, translation)."""

    __slots__ = ("quat", "pos")

    def __init__(self, quat=(1.0, 0.0, 0.0, 0.0), pos=(0.0, 0.0, 0.0)):
        self.quat = quat_normalize(quat)
        self.pos = np.asarray(pos, dtype=float).copy()

    @classmethod
    def identity(cls):
        return cls()

    @classmethod
    def from_pose(cls, pos, quat):
        return cls(quat, pos)

    @classmethod
    def about_point(cls, quat, pivot, shift=(0.0, 0.0, 0.0)):
        """Rotate about `pivot` by `quat`, then translate by `shift`."""
        pivot = np.asarray(pivot, dtype=float)
        return cls(quat, pivot - rotate(quat, pivot) + np.asarray(shift, dtype=float))

    def inverse(self):
        inv = quat_conj(self.quat)
        return Transform(inv, -rotate(inv, self.pos))

    def __matmul__(self, other):
        """Composition: (self @ other)(x) = self(other(x))."""
        return Transform(quat_mul(self.quat, other.quat), rotate(self.quat, other.pos) + self.pos)

    def apply(self, points):
        return rotate(self.quat, points) + self.pos

    def apply_pose(self, pos, quat):
        return self.apply(pos), quat_normalize(quat_mul(self.quat, quat))

    def angle(self):
        """Rotation angle of the transform in radians."""
        return quat_angle((1.0, 0.0, 0.0, 0.0), self.quat)

    def distance(self):
        return float(np.linalg.norm(self.pos))

    def scaled(self, weight, pivot=(0.0, 0.0, 0.0)):
        """The fraction `weight` (0..1) of this transform, as seen from `pivot`.

        Rotation is interpolated on the sphere and the motion of `pivot` linearly, so
        blending a correction in or out moves the pivot point along a straight line.
        """
        weight = float(min(1.0, max(0.0, weight)))
        pivot = np.asarray(pivot, dtype=float)
        quat = slerp((1.0, 0.0, 0.0, 0.0), self.quat, weight)
        moved = pivot + weight * (self.apply(pivot) - pivot)
        return Transform(quat, moved - rotate(quat, pivot))

    def as_dict(self):
        return {"quat": [float(v) for v in self.quat], "pos": [float(v) for v in self.pos]}

    def __repr__(self):
        return f"Transform(angle={math.degrees(self.angle()):.2f} deg, shift={self.pos.round(4)})"


def relative_transform(pos_from, quat_from, pos_to, quat_to, symmetry_axis=None):
    """World-frame transform that carries the pose `from` onto the pose `to`.

    With `symmetry_axis` (a unit vector in the body frame about which the body is
    rotationally symmetric, e.g. a plate's normal) the spin about that axis is
    dropped: only the swing of the axis and the motion of the origin are kept.
    """
    if symmetry_axis is None:
        rotation = quat_mul(quat_normalize(quat_to), quat_conj(quat_normalize(quat_from)))
    else:
        axis_from = rotate(quat_from, symmetry_axis)
        axis_to = rotate(quat_to, symmetry_axis)
        rotation = swing_between(axis_from, axis_to)
    pos_from = np.asarray(pos_from, dtype=float)
    pos_to = np.asarray(pos_to, dtype=float)
    return Transform(rotation, pos_to - rotate(rotation, pos_from))
