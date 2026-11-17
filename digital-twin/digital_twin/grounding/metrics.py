# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure functions behind the alignment scorecard: mask statistics, pixel-to-plane
offsets, time-series summaries, lags and motion onsets."""

from __future__ import annotations

import numpy as np

from ..autobuild.cameras import unproject


def mask_stats(mask):
    """Area, centroid, principal axis and extent of a boolean mask (None when empty)."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    u, v = cols.astype(float), rows.astype(float)
    cu, cv = float(u.mean()), float(v.mean())
    du, dv = u - cu, v - cv
    cov = np.array([[np.mean(du * du), np.mean(du * dv)], [np.mean(du * dv), np.mean(dv * dv)]])
    values, vectors = np.linalg.eigh(cov)
    major = vectors[:, int(np.argmax(values))]
    angle = float(np.degrees(np.arctan2(major[1], major[0]))) % 180.0
    minor = max(float(values.min()), 1e-9)
    return {
        "area_px": int(len(rows)),
        "centroid_px": [cu, cv],
        "axis_deg": angle,  # image-plane angle of the major axis, u towards v (down), 0-180
        "elongation": float(np.sqrt(max(float(values.max()), 1e-9) / minor)),
        "bbox_px": [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1],
        "extent_px": [int(cols.max() - cols.min() + 1), int(rows.max() - rows.min() + 1)],
    }


def iou(a, b):
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum()) / union if union else 0.0


def axis_difference_deg(a_deg, b_deg):
    """Signed difference of two axis angles modulo 180 degrees, in (-90, 90]."""
    diff = (float(a_deg) - float(b_deg) + 90.0) % 180.0 - 90.0
    return 90.0 if diff == -90.0 else diff


def plane_offset(P, pixel_a, pixel_b, z):
    """World offset (a - b) in metres of two pixels unprojected onto the plane at height z."""
    a = np.asarray(unproject(P, pixel_a, z))
    b = np.asarray(unproject(P, pixel_b, z))
    return (a - b)[:2]


def size_ratio(stats_a, stats_b):
    """Ratio of mask extents (a / b), geometric mean over the two image axes."""
    ea, eb = np.asarray(stats_a["extent_px"], float), np.asarray(stats_b["extent_px"], float)
    return float(np.sqrt(np.prod(np.maximum(ea, 1) / np.maximum(eb, 1))))


def summarize(values):
    """Median, mean, max and count of a sequence (NaNs ignored); None when empty."""
    array = np.asarray([v for v in values if v is not None], dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    return {
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "max": float(array.max()),
        "count": int(array.size),
    }


def cross_correlation_lag(real, sim, dt, max_lag_s):
    """Lag (s) by which `sim` trails `real` (positive: the simulation is late).

    Both signals are displacement series sampled uniformly at `dt`. Their speed
    profiles (first differences) are cross-correlated with zero padding within
    ±max_lag_s, which is well conditioned for ramps where the raw displacement
    is not. None when either signal never moves.
    """
    real = np.diff(np.asarray(real, float))
    sim = np.diff(np.asarray(sim, float))
    n = min(len(real), len(sim))
    if n < 3:
        return None
    real, sim = real[:n], sim[:n]
    norm = np.linalg.norm(real) * np.linalg.norm(sim)
    if norm == 0:
        return None
    max_lag = min(int(round(max_lag_s / dt)), n - 3)
    best, best_lag = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = real[: n - lag], sim[lag:]
        else:
            a, b = real[-lag:], sim[: n + lag]
        if len(a) < 3:
            continue
        score = float(a @ b / norm)
        if score > best + 1e-12:
            best, best_lag = score, lag
    return float(best_lag * dt)


def motion_onset(times, displacement, threshold):
    """First time the displacement from the start exceeds `threshold`; None if never."""
    moving = np.flatnonzero(np.asarray(displacement, float) > threshold)
    return float(times[moving[0]]) if len(moving) else None


def motion_stop(times, displacement, threshold):
    """Last time the displacement still differed from its final value by more than `threshold`."""
    displacement = np.asarray(displacement, float)
    if displacement.size == 0:
        return None
    moving = np.flatnonzero(np.abs(displacement - displacement[-1]) > threshold)
    return float(times[moving[-1]]) if len(moving) else None


def phase_slice(times, start, end):
    """Boolean selector of samples with start <= t < end (the last phase includes its end)."""
    times = np.asarray(times, float)
    return (times >= start - 1e-9) & (times < end - 1e-9) | (
        np.isclose(times, end) & np.isclose(end, times.max())
    )
