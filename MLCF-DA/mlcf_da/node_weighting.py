"""Two-stage grade-aware weighting for wall and ground nodes."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import NDArray

from .node_assessment import NodeAssessment


_GRADE_OFFSET = 1.0
_ENTROPY_EPSILON = 1e-12


@dataclass(frozen=True)
class GroupWeights:
    """Grade distributions, grade weights, and node weights for one response group."""

    grade_node_distribution: NDArray[np.float64]
    grade_discrimination: NDArray[np.float64]
    grade_weights: NDArray[np.float64]
    weighted_severity: NDArray[np.float64]
    membership_entropy: NDArray[np.float64]
    information_intensity: NDArray[np.float64]
    node_weights: NDArray[np.float64]


@dataclass(frozen=True)
class NodeWeights:
    """Independent wall-deflection and ground-settlement weights."""

    wall: GroupWeights
    ground: GroupWeights


def _normalize_or_uniform(values: NDArray[np.float64]) -> NDArray[np.float64]:
    total = values.sum()
    if total == 0.0:
        return np.full_like(values, 1.0 / len(values))
    return values / total


def _weight_group(gamma: NDArray[np.float64], severity: NDArray[np.float64]) -> GroupWeights:
    if severity.shape != (gamma.shape[1],) or not np.all((severity >= 0.0) & (severity <= 1.0)):
        raise ValueError("each group must provide one normalized severity per membership grade")

    shifted = gamma + _GRADE_OFFSET
    totals = shifted.sum(axis=0)
    distribution = shifted / totals
    discrimination = (gamma - gamma[0]).std(axis=0, ddof=0) / totals
    grade_weights = _normalize_or_uniform(discrimination)

    weighted_severity = gamma @ (grade_weights * severity)
    entropy = -(gamma * np.log(gamma + _ENTROPY_EPSILON)).sum(axis=1) / np.log(gamma.shape[1])
    entropy = np.clip(entropy, 0.0, 1.0)
    information = 1.0 - entropy

    node_weights = _normalize_or_uniform(information * weighted_severity)
    return GroupWeights(
        grade_node_distribution=distribution,
        grade_discrimination=discrimination,
        grade_weights=grade_weights,
        weighted_severity=weighted_severity,
        membership_entropy=entropy,
        information_intensity=information,
        node_weights=node_weights,
    )


def weight_nodes(assessment: NodeAssessment, *, n_wall: int) -> NodeWeights:
    """Compute node weights within the wall and ground groups."""
    gamma = np.asarray(assessment.memberships, dtype=np.float64)
    if gamma.ndim != 2 or gamma.shape[1] < 2:
        raise ValueError("memberships must have shape [nodes, grades >= 2]")
    if isinstance(n_wall, (bool, np.bool_)) or not 0 < index(n_wall) < len(gamma):
        raise ValueError("both the wall and ground groups must contain at least one node")
    if (not np.all((gamma >= 0.0) & (gamma <= 1.0))
            or not np.allclose(gamma.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("memberships must be finite, within [0, 1], and sum to one per node")

    wall_severity = np.asarray(assessment.wall_standard.severity, dtype=np.float64)
    ground_severity = np.asarray(assessment.ground_standard.severity, dtype=np.float64)
    return NodeWeights(
        wall=_weight_group(gamma[:n_wall], wall_severity),
        ground=_weight_group(gamma[n_wall:], ground_severity),
    )
