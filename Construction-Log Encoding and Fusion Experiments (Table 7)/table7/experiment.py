"""Training, validation and next-day deformation forecast errors."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor, nn

from mf_stgnn import prepare_forecast_data
from mf_stgnn.config import INPUT_WINDOW
from mf_stgnn.windows import ForecastWindows

from .settings import TrainingSettings


@dataclass(frozen=True)
class ResponseNormalization:
    """Per-node training offset and scale in mm, shared by histories and targets."""

    offset: Tensor
    scale: Tensor


@dataclass(frozen=True)
class ForecastSplit:
    """Windows [days, nodes, 7] in mm and measured targets [days, nodes].

    Target days without measurements remain in the partition. Construction units
    [days, 5, features] and their masks [days, 5] refer to the final input day.
    Optional origin_rows and target_rows retain indices into the full sequence.
    """

    history_mm: Tensor
    target_mm: Tensor
    observed_mask: Tensor
    units: Optional[Tensor] = None
    valid_mask: Optional[Tensor] = None
    origin_rows: Optional[Tensor] = None
    target_rows: Optional[Tensor] = None

    def __post_init__(self) -> None:
        history = self.history_mm
        if not isinstance(history, Tensor) or history.ndim != 3 or history.size(-1) != INPUT_WINDOW:
            raise ValueError("history_mm must have shape [days, nodes, 7]")

    @classmethod
    def from_days(cls, displacements_mm: Tensor, observed_mask: Tensor,
                  units: Optional[Tensor] = None,
                  valid_mask: Optional[Tensor] = None, *, partition: str) -> "ForecastSplit":
        """Select one partition after preparing the complete chronological sequence.

        partition is "train", "validation" or "test". Daily construction features
        also cover the complete sequence and are selected by global origin rows.
        """
        if partition not in ("train", "validation", "test"):
            raise ValueError("partition must be 'train', 'validation', or 'test'")
        prepared = prepare_forecast_data(displacements_mm, observed_mask)
        _validate_daily_units(units, valid_mask, displacements_mm.size(0))
        return _from_prepared_split(cls, getattr(prepared, partition), units, valid_mask)


@dataclass(frozen=True)
class ExperimentData:
    """Prepared partitions and a shared monitoring profile.

    Coordinates [nodes, 2] are already normalized. Wall boundaries
    [wall_nodes, 2], ground distances [ground_nodes], and wall depth are
    in metres. Node order is wall segments followed by ground points.
    """

    train: ForecastSplit
    validation: ForecastSplit
    test: ForecastSplit
    coordinates: Tensor
    n_wall: int
    wall_bounds_m: Tensor
    ground_distances_m: Tensor
    wall_depth_m: float
    normalization: ResponseNormalization

    @classmethod
    def from_days(cls, displacements_mm: Tensor, observed_mask: Tensor,
                  coordinates: Tensor, n_wall: int, wall_bounds_m: Tensor,
                  ground_distances_m: Tensor, wall_depth_m: float, *,
                  units: Optional[Tensor] = None,
                  valid_mask: Optional[Tensor] = None) -> "ExperimentData":
        """Prepare next-day windows and their target-date 5:2:3 partitions once.

        Inputs cover the complete chronological daily sequence. Each history is
        filled using measurements available by its own origin. Response offsets
        and scales use training-period measurements only and apply to every split.
        Construction features are indexed on the corresponding global origin day.
        """
        prepared = prepare_forecast_data(displacements_mm, observed_mask)
        _validate_daily_units(units, valid_mask, displacements_mm.size(0))
        partitions = tuple(_from_prepared_split(ForecastSplit, split, units, valid_mask)
                           for split in (prepared.train, prepared.validation, prepared.test))
        data = cls(*partitions, coordinates, n_wall, wall_bounds_m,
                   ground_distances_m, wall_depth_m,
                   ResponseNormalization(prepared.train_mean_mm, prepared.train_std_mm))
        _validate_data(data)
        return data


@dataclass(frozen=True)
class ErrorMetrics:
    """Daily RMSE and MAE averaged over dates with observations in the group."""

    rmse_mm: float
    mae_mm: float
    scored_dates: int
    observed_targets: int


@dataclass(frozen=True)
class EvaluationResult:
    """Normalized MSE and daily errors in the original response units."""

    normalized_mse: float
    overall: ErrorMetrics
    wall: ErrorMetrics
    ground: ErrorMetrics


@dataclass(frozen=True)
class ExperimentResult:
    """Selected model, training epochs, validation MSE and test errors."""

    model: nn.Module
    best_epoch: int
    epochs_completed: int
    validation_mse: float
    test: EvaluationResult


def _finite_float(name: str, value: Tensor, shape: tuple) -> None:
    if not isinstance(value, Tensor) or value.shape != shape or not value.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor of shape {shape}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_daily_units(units: Optional[Tensor], valid_mask: Optional[Tensor],
                          n_days: int) -> None:
    if (units is None) != (valid_mask is None):
        raise ValueError("supply daily units and valid_mask together, or omit both")
    if units is not None:
        if not isinstance(units, Tensor) or units.ndim != 3 or units.size(2) == 0:
            raise ValueError("daily units must have shape [days, 5, feature_dim]")
        _finite_float("daily units", units, (n_days, 5, units.size(2)))
        if units.requires_grad:
            raise ValueError("daily units must be detached features from a frozen encoder")
        if (not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool
                or valid_mask.shape != (n_days, 5)):
            raise ValueError("daily valid_mask must be boolean with shape [days, 5]")


def _from_prepared_split(cls, prepared: ForecastWindows, units: Optional[Tensor],
                         valid_mask: Optional[Tensor]) -> ForecastSplit:
    origin_rows = prepared.origin_rows
    split = cls(
        prepared.history_mm, prepared.target_mm, prepared.observed_mask,
        units[origin_rows.to(units.device)] if units is not None else None,
        valid_mask[origin_rows.to(valid_mask.device)] if valid_mask is not None else None,
        origin_rows, prepared.target_rows,
    )
    _validate_split(split, prepared.history_mm.size(1))
    return split


def _validate_split(split: ForecastSplit, n_nodes: int) -> None:
    history = split.history_mm
    if not isinstance(history, Tensor) or history.ndim != 3 or history.size(0) == 0:
        raise ValueError("history_mm must have nonempty shape [days, nodes, 7]")
    n_days = history.size(0)
    _finite_float("history_mm", history, (n_days, n_nodes, INPUT_WINDOW))
    if (not isinstance(split.target_mm, Tensor) or split.target_mm.shape != (n_days, n_nodes)
            or not split.target_mm.is_floating_point()):
        raise ValueError("target_mm must be floating point with shape [days, nodes]")
    mask = split.observed_mask
    if (not isinstance(mask, Tensor) or mask.dtype != torch.bool
            or mask.shape != (n_days, n_nodes)):
        raise ValueError("observed_mask must be boolean with shape [days, nodes]")
    mask_on_target = mask.to(split.target_mm.device)
    if not bool(torch.isfinite(split.target_mm[mask_on_target]).all()):
        raise ValueError("observed targets must be finite")
    if (split.origin_rows is None) != (split.target_rows is None):
        raise ValueError("supply origin_rows and target_rows together, or omit both")
    if split.origin_rows is not None:
        for name in ("origin_rows", "target_rows"):
            rows = getattr(split, name)
            if (not isinstance(rows, Tensor) or rows.dtype != torch.long
                    or rows.shape != (n_days,) or bool((rows < 0).any())):
                raise ValueError(f"{name} must be nonnegative int64 indices of shape [days]")
        if not bool((split.target_rows.to(split.origin_rows.device)
                     == split.origin_rows + 1).all()):
            raise ValueError("Table 7 target rows must be one day after origin rows")
    if (split.units is None) != (split.valid_mask is None):
        raise ValueError("supply units and valid_mask together, or omit both")
    if split.units is not None:
        if split.units.ndim != 3 or split.units.size(2) == 0:
            raise ValueError("units must have shape [days, 5, feature_dim]")
        _finite_float("units", split.units, (n_days, 5, split.units.size(2)))
        if split.units.requires_grad:
            raise ValueError("units must be detached features from a frozen encoder")
        if (not isinstance(split.valid_mask, Tensor) or split.valid_mask.dtype != torch.bool
                or split.valid_mask.shape != (n_days, 5)):
            raise ValueError("valid_mask must be boolean with shape [days, 5]")


def _validate_data(data: ExperimentData) -> int:
    if not isinstance(data.coordinates, Tensor) or data.coordinates.ndim != 2:
        raise ValueError("coordinates must have shape [nodes, 2]")
    n_nodes = data.coordinates.size(0)
    if type(data.n_wall) is not int or not 0 < data.n_wall < n_nodes:
        raise ValueError("n_wall must be between 1 and nodes - 1")
    _finite_float("coordinates", data.coordinates, (n_nodes, 2))
    _finite_float("wall_bounds_m", data.wall_bounds_m, (data.n_wall, 2))
    _finite_float("ground_distances_m", data.ground_distances_m, (n_nodes - data.n_wall,))
    if not math.isfinite(data.wall_depth_m) or data.wall_depth_m <= 0:
        raise ValueError("wall_depth_m must be finite and positive")
    _finite_float("normalization.offset", data.normalization.offset, (n_nodes,))
    _finite_float("normalization.scale", data.normalization.scale, (n_nodes,))
    if not bool((data.normalization.scale > 0).all()):
        raise ValueError("normalization.scale must be positive for every node")
    for split in (data.train, data.validation, data.test):
        _validate_split(split, n_nodes)
    dimensions = {split.units.size(2) if split.units is not None else None
                  for split in (data.train, data.validation, data.test)}
    if len(dimensions) != 1:
        raise ValueError("all partitions must use the same construction representation")
    return n_nodes


def _context(model: nn.Module, data: ExperimentData) -> tuple:
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    tensors = (data.coordinates, data.wall_bounds_m, data.ground_distances_m,
               data.normalization.offset, data.normalization.scale)
    return tuple(t.detach().to(device=device, dtype=dtype) for t in tensors)


def _batches(split: ForecastSplit, batch_size: int, context: tuple,
             generator: Optional[torch.Generator] = None):
    coordinates, _, _, offset, scale = context
    device, dtype = coordinates.device, coordinates.dtype
    n_days = split.history_mm.size(0)
    order = (torch.randperm(n_days, generator=generator) if generator is not None
             else torch.arange(n_days))
    for start in range(0, n_days, batch_size):
        rows = order[start:start + batch_size]

        def select(value: Tensor, *, boolean: bool = False) -> Tensor:
            selected = value.detach().index_select(0, rows.to(value.device))
            return selected.to(device=device, dtype=torch.bool if boolean else dtype)

        history = (select(split.history_mm) - offset[None, :, None]) / scale[None, :, None]
        mask = select(split.observed_mask, boolean=True)
        target_mm = select(split.target_mm)
        target_mm = torch.where(mask, target_mm, offset[None, :])
        target = (target_mm - offset[None, :]) / scale[None, :]
        units = select(split.units) if split.units is not None else None
        valid = select(split.valid_mask, boolean=True) if split.valid_mask is not None else None
        yield history, target, target_mm, mask, units, valid


def _forward(model: nn.Module, data: ExperimentData, context: tuple, batch: tuple) -> Tensor:
    coordinates, bounds, distances, _, _ = context
    history, _, _, _, units, valid = batch
    physical = model.physical_matrix(bounds, distances, wall_depth_m=data.wall_depth_m)
    prediction = model(history, coordinates, data.n_wall, physical,
                       units=units, valid_mask=valid)
    if prediction.shape == (*history.shape[:2], 1):
        prediction = prediction.squeeze(-1)
    if prediction.shape != history.shape[:2] or not bool(torch.isfinite(prediction).all()):
        raise ValueError("model must return finite normalized predictions [batch, nodes]")
    return prediction


def _daily_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Return one MSE for each date with at least one measured target."""
    squared = (prediction - target).masked_fill(~mask, 0).square()
    count = mask.sum(dim=1)
    scored = count > 0
    return squared.sum(dim=1)[scored] / count[scored]


def _evaluate(model: nn.Module, split: ForecastSplit, data: ExperimentData,
              batch_size: int, context: tuple) -> EvaluationResult:
    was_training = model.training
    model.eval()
    total_mse = 0.0
    scored_dates = 0
    sums = [[0.0, 0.0, 0, 0] for _ in range(3)]
    groups = (slice(None), slice(0, data.n_wall), slice(data.n_wall, None))
    _, _, _, offset, scale = context
    try:
        with torch.no_grad():
            for batch in _batches(split, batch_size, context):
                prediction = _forward(model, data, context, batch)
                _, target, target_mm, mask, _, _ = batch
                daily_mse = _daily_mse(prediction, target, mask)
                total_mse += daily_mse.double().sum().item()
                scored_dates += daily_mse.numel()
                error = (prediction * scale[None, :] + offset[None, :] - target_mm).double()
                for group, summary in zip(groups, sums):
                    observed = mask[:, group]
                    count = observed.sum(dim=1)
                    valid = count > 0
                    difference = error[:, group].masked_fill(~observed, 0)
                    denom = count.clamp_min(1)
                    summary[0] += (difference.square().sum(dim=1) / denom).sqrt()[valid].sum().item()
                    summary[1] += (difference.abs().sum(dim=1) / denom)[valid].sum().item()
                    summary[2] += int(valid.sum().item())
                    summary[3] += int(count.sum().item())
    finally:
        model.train(was_training)

    def metrics(summary: list) -> ErrorMetrics:
        rmse, mae, dates, observations = summary
        return ErrorMetrics(rmse / dates if dates else math.nan,
                            mae / dates if dates else math.nan, dates, observations)

    normalized_mse = total_mse / scored_dates if scored_dates else math.nan
    return EvaluationResult(normalized_mse, *(metrics(s) for s in sums))


def evaluate(model: nn.Module, split: ForecastSplit, data: ExperimentData,
             *, batch_size: int = 32) -> EvaluationResult:
    """Compute normalized MSE and daily errors for observed targets."""
    n_nodes = _validate_data(data)
    _validate_split(split, n_nodes)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    return _evaluate(model, split, data, batch_size, _context(model, data))


def run_experiment(model_factory: Callable[[], nn.Module], data: ExperimentData,
                   settings: TrainingSettings, *, device: str = "cpu") -> ExperimentResult:
    """Seed and train a new model, then test the checkpoint with lowest validation MSE."""
    _validate_data(data)
    for name in ("train", "validation"):
        if not bool(getattr(data, name).observed_mask.any()):
            raise ValueError(f"{name} partition needs at least one measured target for training/selection")
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)
    model = model_factory()
    if not isinstance(model, nn.Module):
        raise TypeError("model_factory must return a torch.nn.Module")
    model = model.to(device)
    for name in ("theta_a", "theta_b"):
        parameter = getattr(model, name, None)
        if not isinstance(parameter, nn.Parameter) or not parameter.requires_grad:
            raise ValueError(f"the model must expose trainable kernel parameter {name}")
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=settings.learning_rate,
        betas=settings.adam_betas, eps=settings.adam_eps, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.cosine_t_max, eta_min=settings.eta_min)
    context = _context(model, data)
    generator = torch.Generator().manual_seed(settings.seed) if settings.shuffle_train else None
    best_mse, best_epoch, stale, best_state = math.inf, 0, 0, None
    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        for batch in _batches(data.train, settings.batch_size, context, generator):
            if not bool(batch[3].any()):
                continue
            optimizer.zero_grad(set_to_none=True)
            prediction = _forward(model, data, context, batch)
            loss = _daily_mse(prediction, batch[1], batch[3]).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("training MSE is non-finite")
            loss.backward()
            optimizer.step()
        validation_mse = _evaluate(model, data.validation, data,
                                   settings.batch_size, context).normalized_mse
        if not math.isfinite(validation_mse):
            raise FloatingPointError("validation MSE is non-finite")
        if validation_mse < best_mse:
            best_mse, best_epoch, stale = validation_mse, epoch, 0
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        else:
            stale += 1
        scheduler.step()
        if stale >= settings.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    test = _evaluate(model, data.test, data, settings.batch_size, context)
    return ExperimentResult(model, best_epoch, epoch, best_mse, test)
