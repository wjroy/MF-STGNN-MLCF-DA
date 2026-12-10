"""Node event clouds and grade memberships for one forecast target day."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray


_MIN_ENTROPY_MM = 1e-6
_NODE_SEED_STRIDE = 10_007
_DEFAULT_HYPER_ENTROPY = 0.10


@dataclass(frozen=True)
class StandardClouds:
    """Grade parameters [grades, 3] in (Ex, En, He) order and severity [grades]."""

    parameters: NDArray[np.float64]
    severity: NDArray[np.float64]


@dataclass(frozen=True)
class NodeAssessment:
    """Event clouds [nodes, 3] and certainty and membership arrays [nodes, grades]."""

    event_clouds: NDArray[np.float64]
    wall_standard: StandardClouds
    ground_standard: StandardClouds
    certainties: NDArray[np.float64]
    memberships: NDArray[np.float64]


def estimate_event_clouds(samples_mm: ArrayLike) -> NDArray[np.float64]:
    """Estimate (Ex, En, He) per node from [replicas, nodes] displacements in mm."""
    samples = np.asarray(samples_mm, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] < 2 or samples.shape[1] == 0:
        raise ValueError("samples_mm must have shape [replicas >= 2, nodes >= 1]")
    if not np.isfinite(samples).all():
        raise ValueError("samples_mm must contain finite displacements")

    series = np.ascontiguousarray(samples.T)
    ex = series.mean(axis=1)
    en = np.sqrt(np.pi / 2.0) * np.abs(series - ex[:, None]).mean(axis=1)
    variance = series.var(axis=1, ddof=1)
    he = np.sqrt(np.maximum(variance - en**2, 0.0))
    return np.column_stack((ex, en, he))


def build_standard_clouds(boundaries_mm: ArrayLike, *,
                          alpha_he: float = _DEFAULT_HYPER_ENTROPY) -> StandardClouds:
    """Construct standard clouds and normalized grade severity for one response group."""
    boundaries = np.asarray(boundaries_mm, dtype=np.float64)
    if (boundaries.ndim != 1 or boundaries.size < 3 or not np.isfinite(boundaries).all()
            or np.any(boundaries[1:] <= boundaries[:-1])):
        raise ValueError("boundaries_mm must contain at least three finite, strictly increasing edges")
    if not np.isfinite(alpha_he) or alpha_he < 0:
        raise ValueError("alpha_he must be finite and nonnegative")

    left, right = boundaries[:-1], boundaries[1:]
    ex = (left + right) / 2.0
    en = (right - left) / 3.0
    he = alpha_he * en
    severity = (ex - ex[0]) / (ex[-1] - ex[0])
    return StandardClouds(np.column_stack((ex, en, he)), severity)


def _match_cloud(event_cloud: NDArray[np.float64], standard: StandardClouds, q: int,
                 rng: np.random.Generator) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ex, en, he = event_cloud
    en = max(en, _MIN_ENTROPY_MM)
    if he > 0:
        sampled_en = np.maximum(np.abs(rng.normal(en, he, size=q)), _MIN_ENTROPY_MM)
    else:
        sampled_en = en
    drops = rng.normal(ex, sampled_en, size=q)

    ex_std, en_std, he_std = standard.parameters.T[:, :, None]
    sampled_std_en = rng.normal(en_std, he_std, size=(len(ex_std), q))
    sampled_std_en = np.maximum(np.abs(sampled_std_en), _MIN_ENTROPY_MM)
    log_certainty = -((drops - ex_std) ** 2) / (2.0 * sampled_std_en**2)
    mean_certainty = np.exp(log_certainty).mean(axis=1)
    total = mean_certainty.sum()
    if total >= np.finfo(np.float64).tiny:
        return mean_certainty, mean_certainty / total

    shift = log_certainty.max()
    if not np.isfinite(shift):
        raise ValueError("cloud certainties cannot be represented for these displacement magnitudes")
    relative = np.exp(log_certainty - shift).mean(axis=1)
    return mean_certainty, relative / relative.sum()


def assess_nodes(samples_mm: ArrayLike, *, n_wall: int, wall_boundaries_mm: ArrayLike,
                 ground_boundaries_mm: ArrayLike, seed: int, q: int = 3000,
                 alpha_he: float = _DEFAULT_HYPER_ENTROPY) -> NodeAssessment:
    """Compute grade memberships for the wall nodes followed by the ground nodes."""
    event_clouds = estimate_event_clouds(samples_mm)
    if isinstance(n_wall, (bool, np.bool_)) or not 0 < index(n_wall) < len(event_clouds):
        raise ValueError("both the wall and ground groups must contain at least one node")
    if isinstance(q, (bool, np.bool_)) or index(q) < 1:
        raise ValueError("q must be a positive integer")
    if isinstance(seed, (bool, np.bool_)) or index(seed) < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed, q = index(seed), index(q)

    wall = build_standard_clouds(wall_boundaries_mm, alpha_he=alpha_he)
    ground = build_standard_clouds(ground_boundaries_mm, alpha_he=alpha_he)
    if len(wall.parameters) != len(ground.parameters):
        raise ValueError("wall and ground boundaries must define the same number of grades")

    certainties = np.empty((len(event_clouds), len(wall.parameters)), dtype=np.float64)
    memberships = np.empty_like(certainties)
    for node, event_cloud in enumerate(event_clouds):
        standard = wall if node < n_wall else ground
        rng = np.random.default_rng(seed + node * _NODE_SEED_STRIDE)
        certainties[node], memberships[node] = _match_cloud(event_cloud, standard, q, rng)
    return NodeAssessment(event_clouds, wall, ground, certainties, memberships)
