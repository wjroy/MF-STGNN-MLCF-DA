"""Daily-increment scales and seven-day input replicas."""

from __future__ import annotations

from operator import index

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray


_HISTORY_DAYS = 7
_MAD_NORMAL_FACTOR = 1.4826


def _daily_increments(displacements_mm: ArrayLike, name: str) -> NDArray[np.float64]:
    displacements = np.asarray(displacements_mm, dtype=np.float64)
    if (displacements.ndim != 2 or len(displacements) < 2 or displacements.shape[1] == 0
            or not np.isfinite(displacements).all()):
        raise ValueError(f"{name} must contain finite [days >= 2, nodes >= 1] values")
    return np.diff(displacements, axis=0)


def _scaled_mad(values: NDArray[np.float64]) -> NDArray[np.float64]:
    centers = np.median(values, axis=0)
    return _MAD_NORMAL_FACTOR * np.median(np.abs(values - centers), axis=0)


def estimate_perturbation_scales(training_displacements_mm: ArrayLike) -> NDArray[np.float64]:
    """Estimate per-node scales in mm after seven-day median detrending of training increments."""
    increments = _daily_increments(training_displacements_mm, "training_displacements_mm")
    radius = _HISTORY_DAYS // 2
    padded = np.pad(increments, ((radius, radius), (0, 0)), mode="edge")
    local_windows = sliding_window_view(padded, _HISTORY_DAYS, axis=0)
    residuals = increments - np.median(local_windows, axis=-1)
    return _scaled_mad(residuals)


def perturb_history(history_mm: ArrayLike, scales_mm: ArrayLike, *, seed: int,
                    replicas: int = 300) -> NDArray[np.float64]:
    """Perturb six daily increments and return cumulative histories [replicas, 7, nodes] in mm."""
    history = np.asarray(history_mm, dtype=np.float64)
    scales = np.asarray(scales_mm, dtype=np.float64)
    if (history.ndim != 2 or len(history) != _HISTORY_DAYS or history.shape[1] == 0
            or not np.isfinite(history).all()):
        raise ValueError("history_mm must contain finite [7, nodes >= 1] values")
    if scales.shape != (history.shape[1],) or not np.all(np.isfinite(scales) & (scales >= 0.0)):
        raise ValueError("scales_mm must contain one finite nonnegative value per node")
    if isinstance(seed, (bool, np.bool_)) or index(seed) < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(replicas, (bool, np.bool_)) or index(replicas) < 1:
        raise ValueError("replicas must be a positive integer")

    increments = np.diff(history, axis=0)
    rng = np.random.default_rng(index(seed))
    noise = rng.normal(0.0, scales, size=(index(replicas), *increments.shape))
    windows = np.empty((index(replicas), *history.shape), dtype=np.float64)
    windows[:, 0, :] = history[0]
    windows[:, 1:, :] = history[0] + np.cumsum(increments + noise, axis=1)
    return windows
