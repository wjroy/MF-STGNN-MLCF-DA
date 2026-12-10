"""Response-group cloud aggregation and two-dimensional profile grading."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .node_assessment import NodeAssessment
from .node_weighting import NodeWeights


_MIN_ENTROPY_MM = 1e-8
_WALL_GRADE_SEED_STRIDE = 101
_GROUND_GRADE_SEED_STRIDE = 1009


@dataclass(frozen=True)
class ProfileAssessment:
    """Aggregated clouds in mm and grade-matching results for one target day."""

    wall_cloud: NDArray[np.float64]
    ground_cloud: NDArray[np.float64]
    cell_certainties: NDArray[np.float64]
    grade_certainties: NDArray[np.float64]
    memberships: NDArray[np.float64]
    dominant_grade: int


def _cloud_parameters(values: ArrayLike) -> NDArray[np.float64]:
    parameters = np.asarray(values, dtype=np.float64)
    if (parameters.ndim != 2 or parameters.shape[1] != 3 or not np.isfinite(parameters).all()
            or np.any(parameters[:, 1:] < 0.0)):
        raise ValueError("clouds must contain finite (Ex, En, He) rows with nonnegative En and He")
    return parameters


def _aggregate_cloud(clouds: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    if (len(clouds) == 0 or weights.shape != (len(clouds),) or np.any(weights < 0.0)
            or not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("each response group must provide one normalized weight per node")

    weighted_entropy = weights * clouds[:, 1]
    entropy = weighted_entropy.sum()
    shape_weights = weighted_entropy / entropy if entropy > 0.0 else weights
    return np.array([shape_weights @ clouds[:, 0], entropy, shape_weights @ clouds[:, 2]])


def _sample_entropy(cloud: NDArray[np.float64], q2: int,
                    rng: np.random.Generator) -> NDArray[np.float64] | float:
    entropy = max(float(cloud[1]), _MIN_ENTROPY_MM)
    if cloud[2] == 0.0:
        return entropy
    draws = rng.normal(entropy, cloud[2], size=q2)
    return np.maximum(np.abs(draws), _MIN_ENTROPY_MM)


def _log_cell_means(wall: NDArray[np.float64], ground: NDArray[np.float64],
                    wall_standard: NDArray[np.float64], ground_standard: NDArray[np.float64],
                    seed: int, q2: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    wall_entropy = _sample_entropy(wall, q2, rng)
    ground_entropy = _sample_entropy(ground, q2, rng)
    wall_drops = rng.normal(wall[0], wall_entropy, size=q2)
    ground_drops = rng.normal(ground[0], ground_entropy, size=q2)

    log_means = np.empty((len(wall_standard), len(ground_standard)), dtype=np.float64)
    for a, wall_cloud in enumerate(wall_standard):
        for b, ground_cloud in enumerate(ground_standard):
            cell_seed = seed + (a + 1) * _WALL_GRADE_SEED_STRIDE + (b + 1) * _GROUND_GRADE_SEED_STRIDE
            cell_rng = np.random.default_rng(cell_seed)
            wall_scale = _sample_entropy(wall_cloud, q2, cell_rng)
            ground_scale = _sample_entropy(ground_cloud, q2, cell_rng)
            with np.errstate(over="ignore"):
                wall_distance = (wall_drops - wall_cloud[0]) / wall_scale
                ground_distance = (ground_drops - ground_cloud[0]) / ground_scale
                log_matches = -0.5 * (wall_distance**2 + ground_distance**2)
            peak = log_matches.max()
            if np.isfinite(peak):
                log_means[a, b] = peak + np.log(np.exp(log_matches - peak).mean())
            else:
                log_means[a, b] = peak
    return log_means


def assess_profile(assessment: NodeAssessment, weights: NodeWeights, *, grade_matrix: ArrayLike,
                   seed: int, q2: int = 5000) -> ProfileAssessment:
    """Grade the profile. Matrix rows are wall grades and columns are ground grades."""
    if isinstance(seed, (bool, np.bool_)) or index(seed) < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(q2, (bool, np.bool_)) or index(q2) < 1:
        raise ValueError("q2 must be a positive integer")

    clouds = _cloud_parameters(assessment.event_clouds)
    wall_standard = _cloud_parameters(assessment.wall_standard.parameters)
    ground_standard = _cloud_parameters(assessment.ground_standard.parameters)
    grades = len(wall_standard)
    if grades < 2 or len(ground_standard) != grades:
        raise ValueError("wall and ground standard clouds must define the same number of grades, at least two")
    matrix = np.asarray(grade_matrix)
    if (matrix.shape != (grades, grades) or matrix.dtype.kind not in "iu"
            or np.any(matrix < 1) or np.any(matrix > grades)):
        raise ValueError("grade_matrix must be a [grades, grades] array of integer grades from 1 to grades")
    cell_grades = matrix.ravel().astype(np.intp, copy=False) - 1
    counts = np.bincount(cell_grades, minlength=grades)
    if np.any(counts == 0):
        raise ValueError("grade_matrix must assign at least one cell to each profile grade")

    wall_weights = np.asarray(weights.wall.node_weights, dtype=np.float64)
    ground_weights = np.asarray(weights.ground.node_weights, dtype=np.float64)
    n_wall = wall_weights.size
    wall = _aggregate_cloud(clouds[:n_wall], wall_weights)
    ground = _aggregate_cloud(clouds[n_wall:], ground_weights)

    log_means = _log_cell_means(wall, ground, wall_standard, ground_standard, index(seed), index(q2))
    peak = log_means.max()
    if not np.isfinite(peak):
        raise ValueError("profile certainties cannot be represented for these displacement magnitudes")
    cell_certainties = np.exp(log_means)
    grade_certainties = np.bincount(cell_grades, weights=cell_certainties.ravel()) / counts
    relative = np.exp(log_means.ravel() - peak)
    relative_grades = np.bincount(cell_grades, weights=relative) / counts
    memberships = relative_grades / relative_grades.sum()
    return ProfileAssessment(
        wall_cloud=wall, ground_cloud=ground, cell_certainties=cell_certainties,
        grade_certainties=grade_certainties, memberships=memberships,
        dominant_grade=int(memberships.argmax()) + 1,
    )
