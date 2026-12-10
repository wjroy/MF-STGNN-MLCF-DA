"""MF-STGNN dimensions and forecast lead times."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import torch
from torch import Tensor

INPUT_WINDOW = 7
STATE_DIM = 16
SEMANTIC_DIM = 1152
FORECAST_HORIZONS = (1, 3, 5, 8)


@dataclass(frozen=True)
class ForecastConfig:
    """Inference settings for a direct target-day forecaster."""

    horizon_days: int = 1
    window_length: int = INPUT_WINDOW

    def __post_init__(self) -> None:
        if type(self.horizon_days) is not int or self.horizon_days not in FORECAST_HORIZONS:
            raise ValueError("horizon_days must be 1, 3, 5, or 8")
        if self.window_length != INPUT_WINDOW:
            raise ValueError("all forecast horizons require a 7-day input window")

    def window_indices(self, num_days: int, *, device: torch.device | str | None = None
                       ) -> tuple[Tensor, Tensor]:
        """Return history rows [windows, window_length] and target rows [windows].

        Number the full series of consecutive daily observations from zero.
        Each target row is horizon_days after the last observation in its history.
        """
        n_windows = index(num_days) - self.window_length - self.horizon_days + 1
        starts = torch.arange(max(0, n_windows), dtype=torch.long, device=device)
        history = starts[:, None] + torch.arange(self.window_length, device=device)
        return history, starts + self.window_length - 1 + self.horizon_days
