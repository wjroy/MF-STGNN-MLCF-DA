"""Chronological forecast samples from daily displacement measurements in mm."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .config import ForecastConfig


@dataclass(frozen=True)
class ForecastWindows:
    """One partition in target-day order; row indices refer to the full daily series."""

    history_mm: Tensor
    target_mm: Tensor
    observed_mask: Tensor
    origin_rows: Tensor
    target_rows: Tensor


@dataclass(frozen=True)
class PreparedForecastData:
    """Three partitions in mm and their shared per-node training normalization."""

    train: ForecastWindows
    validation: ForecastWindows
    test: ForecastWindows
    train_mean_mm: Tensor
    train_std_mm: Tensor


def _fill_histories(values: Tensor, observed: Tensor, history_rows: Tensor) -> Tensor:
    """Interpolate bracketed gaps and carry the latest reading to the origin."""
    num_days, num_nodes = values.shape
    days = torch.arange(num_days, device=values.device)[:, None]
    previous = torch.where(observed, days, -1).cummax(dim=0).values
    following = torch.where(observed, days, num_days).flip([0]).cummin(dim=0).values.flip([0])
    left = previous[history_rows]
    if (left < 0).any():
        window, step, node = (left < 0).nonzero(as_tuple=False)[0].tolist()
        day = history_rows[window, step].item()
        raise ValueError(f"node {node} has no observation on or before day {day} "
                         "to fill its displacement history")
    right = following[history_rows]
    origin = history_rows[:, -1, None, None]
    right = torch.where(right <= origin, right, left)
    nodes = torch.arange(num_nodes, device=values.device)
    left_mm = values[left, nodes]
    right_mm = values[right, nodes]
    fraction = (history_rows[:, :, None] - left).to(values.dtype) / (right - left).clamp_min(1)
    filled = torch.where(right > left, torch.lerp(left_mm, right_mm, fraction), left_mm)
    return filled.transpose(1, 2).contiguous()


def _training_normalization(values: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    """Per-node mean and population standard deviation of measured training days."""
    count = observed.sum(dim=0)
    if (count == 0).any():
        raise ValueError("each node needs a measurement in the training period")
    measured = values.to(torch.float64).masked_fill(~observed, 0)
    mean = measured.sum(dim=0) / count
    centered = (measured - mean).masked_fill(~observed, 0)
    std = (centered.square().sum(dim=0) / count).sqrt()
    return mean.to(values.dtype), torch.where(std > 0, std, torch.ones_like(std)).to(values.dtype)


def prepare_forecast_data(displacements_mm: Tensor, observed_mask: Tensor, *,
                          config: ForecastConfig = ForecastConfig()) -> PreparedForecastData:
    """Build seven-day histories, then split samples by target date in a 5:2:3 ratio.

    Supply consecutive daily rows [days, nodes] and a boolean mask of measured
    values. Targets retain this mask, including dates without observations.
    The training period extends through the last training target, inclusive.
    """
    if (not isinstance(displacements_mm, Tensor) or displacements_mm.ndim != 2
            or not displacements_mm.is_floating_point() or displacements_mm.size(1) == 0):
        raise ValueError("displacements_mm must be floating point with shape [days, nodes]")
    if (not isinstance(observed_mask, Tensor) or observed_mask.shape != displacements_mm.shape
            or observed_mask.dtype != torch.bool):
        raise ValueError("observed_mask must be boolean with shape [days, nodes]")
    values = displacements_mm
    if values.element_size() < 4:
        values = values.float()
    observed = observed_mask.to(values.device)
    if not torch.isfinite(values[observed]).all():
        raise ValueError("measured displacements must be finite")

    history_rows, target_rows = config.window_indices(len(values), device=values.device)
    count = len(target_rows)
    train_end, validation_end = count // 2, 7 * count // 10
    if not 0 < train_end < validation_end < count:
        raise ValueError("supply enough consecutive days for three nonempty forecast partitions")

    history_mm = _fill_histories(values, observed, history_rows)
    origin_rows = history_rows[:, -1]
    target_mask = observed[target_rows]
    target_mm = values[target_rows].masked_fill(~target_mask, float("nan"))
    training_days = int(target_rows[train_end - 1].item()) + 1
    mean, std = _training_normalization(values[:training_days], observed[:training_days])

    def partition(start: int, stop: int) -> ForecastWindows:
        return ForecastWindows(history_mm[start:stop], target_mm[start:stop],
                               target_mask[start:stop], origin_rows[start:stop], target_rows[start:stop])

    return PreparedForecastData(partition(0, train_end), partition(train_end, validation_end),
                                partition(validation_end, count), mean, std)
