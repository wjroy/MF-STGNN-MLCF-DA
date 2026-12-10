"""Link perturbation-based direct forecasts to the cloud assessment."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .node_assessment import NodeAssessment, assess_nodes
from .node_weighting import NodeWeights, weight_nodes
from .perturbation import _HISTORY_DAYS, perturb_history
from .profile_assessment import ProfileAssessment, assess_profile

if TYPE_CHECKING:
    from mf_stgnn import MFSTGNN
    from torch import Tensor


@dataclass(frozen=True)
class ForecastAssessment:
    """Target-day forecasts in mm and their node- and profile-level assessments."""

    samples_mm: NDArray[np.float64]
    nodes: NodeAssessment
    weights: NodeWeights
    profile: ProfileAssessment


def assess_forecast(
    model: MFSTGNN, history_mm: ArrayLike, scales_mm: ArrayLike, *,
    train_mean_mm: ArrayLike, train_std_mm: ArrayLike,
    coordinates: Tensor, n_wall: int, physical_matrix: Tensor,
    semantic_nodes: Tensor, valid_mask: Tensor,
    wall_boundaries_mm: ArrayLike, ground_boundaries_mm: ArrayLike,
    grade_matrix: ArrayLike, seed: int, replicas: int = 300, batch_size: int = 32,
    q: int = 3000, q2: int = 5000, alpha_he: float = 0.10,
) -> ForecastAssessment:
    """Assess a one-day MF-STGNN using a shared, unnormalized physical matrix."""
    import torch

    config = model.forecast_config
    if config.horizon_days != 1 or config.window_length != _HISTORY_DAYS:
        raise ValueError("model must be a direct one-day forecaster using a seven-day window")
    if any(module.training for module in model.modules()):
        raise ValueError("call model.eval() before assessment")
    if isinstance(batch_size, (bool, np.bool_)) or index(batch_size) < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(replicas, (bool, np.bool_)) or index(replicas) < 2:
        raise ValueError("assessment requires at least two replicas")

    histories = perturb_history(history_mm, scales_mm, seed=seed, replicas=replicas)
    n_nodes = histories.shape[-1]
    if isinstance(n_wall, (bool, np.bool_)):
        raise ValueError("n_wall must be an integer with both wall and ground nodes present")
    try:
        n_wall = index(n_wall)
    except TypeError:
        raise ValueError("n_wall must be an integer with both wall and ground nodes present") from None
    if not 0 < n_wall < n_nodes:
        raise ValueError("both the wall and ground groups must contain at least one node")
    mean = np.asarray(train_mean_mm, dtype=np.float64)
    std = np.asarray(train_std_mm, dtype=np.float64)
    if (mean.shape != (n_nodes,) or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.all(np.isfinite(std) & (std > 0.0))):
        raise ValueError("training normalization requires a finite mean and positive standard deviation per node")

    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    coordinates = torch.as_tensor(coordinates, device=device, dtype=dtype)
    physical_matrix = torch.as_tensor(physical_matrix, device=device, dtype=dtype)
    units = torch.as_tensor(semantic_nodes, device=device)
    mask = torch.as_tensor(valid_mask, device=device)
    if units.ndim != 2 or units.size(0) != 5 or not units.is_floating_point():
        raise ValueError("semantic_nodes must contain the five floating-point embeddings for the origin day")
    if mask.shape != (5,) or mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a boolean vector of length five")

    normalized = (histories - mean) / std
    inputs = torch.as_tensor(normalized.transpose(0, 2, 1), device=device, dtype=dtype)
    with torch.inference_mode():
        batches = [
            model(batch, coordinates, n_wall, physical_matrix,
                  units.expand(len(batch), -1, -1), mask.expand(len(batch), -1))
            for batch in inputs.split(index(batch_size))
        ]
        forecast = torch.cat(batches, dim=0)
        if forecast.shape != (len(histories), n_nodes, 1) or not torch.isfinite(forecast).all():
            raise ValueError("model must return finite [replicas, nodes, 1] forecasts")
        samples_mm = forecast[..., 0].to(device="cpu", dtype=torch.float64).numpy() * std + mean

    nodes = assess_nodes(samples_mm, n_wall=n_wall, wall_boundaries_mm=wall_boundaries_mm,
                         ground_boundaries_mm=ground_boundaries_mm, seed=seed, q=q, alpha_he=alpha_he)
    weights = weight_nodes(nodes, n_wall=n_wall)
    profile = assess_profile(nodes, weights, grade_matrix=grade_matrix, seed=seed, q2=q2)
    return ForecastAssessment(samples_mm=samples_mm, nodes=nodes, weights=weights, profile=profile)
