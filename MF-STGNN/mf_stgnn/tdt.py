"""Node-local trend and residual frequency-band encoding."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import INPUT_WINDOW, STATE_DIM


def causal_decomposition(history: Tensor, trend_kernel: int = 5):
    """Return the causal trend and residual of [batch, nodes, time]."""
    if history.ndim != 3 or history.size(-1) == 0 or not history.is_floating_point():
        raise ValueError("history must be floating point with shape [batch, nodes, time > 0]")
    if trend_kernel < 1:
        raise ValueError("trend_kernel must be positive")
    if not torch.isfinite(history).all():
        raise ValueError("displacement history must be finite")
    padded = F.pad(history, (trend_kernel - 1, 0), mode="replicate")
    trend = F.avg_pool1d(padded, kernel_size=trend_kernel, stride=1)
    return trend, history - trend


def residual_frequency_bands(residual: Tensor, band_masks: Tensor) -> Tensor:
    """Return [batch, nodes, bands, time] using one-sided frequency masks."""
    if residual.ndim != 3 or residual.size(-1) == 0 or not residual.is_floating_point():
        raise ValueError("residual must be floating point with shape [batch, nodes, time > 0]")
    length = residual.size(-1)
    if band_masks.ndim != 2 or band_masks.size(1) != length // 2 + 1:
        raise ValueError("band_masks must have shape [bands, time // 2 + 1]")
    work = residual.float() if residual.element_size() < 4 else residual
    coefficients = torch.fft.rfft(work.contiguous(), dim=-1)
    return torch.fft.irfft(coefficients.unsqueeze(-2) * band_masks, n=length, dim=-1).to(residual.dtype)


class TDT(nn.Module):
    """Map each node's displacement window to a local temporal state."""

    def __init__(self, window_length: int = INPUT_WINDOW, trend_kernel: int = 5,
                 hidden_dim: int = STATE_DIM, dropout: float = 0.1, *,
                 mlp_width: int | None = None):
        super().__init__()
        if window_length != INPUT_WINDOW:
            raise ValueError("TDT requires a 7-day input window")
        if trend_kernel < 1:
            raise ValueError("trend_kernel must be positive")
        if mlp_width is None:
            mlp_width = 2 * hidden_dim
        if type(mlp_width) is not int or mlp_width < 1:
            raise ValueError("mlp_width must be a positive integer")
        self.window_length = window_length
        self.trend_kernel = trend_kernel
        highest_bin = window_length // 2
        bins = torch.arange(highest_bin + 1)
        low = 4 * bins <= highest_bin
        mid = (~low) & (2 * bins <= highest_bin)
        high = 2 * bins > highest_bin
        self.register_buffer("band_masks", torch.stack((low, mid, high)), persistent=False)
        self.trend_mlp = nn.Sequential(
            nn.Linear(window_length, mlp_width), nn.ELU(),
            nn.Dropout(dropout), nn.Linear(mlp_width, hidden_dim),
        )
        self.band_mlp = nn.Sequential(
            nn.Linear(3 * window_length, mlp_width), nn.ELU(),
            nn.Dropout(dropout), nn.Linear(mlp_width, hidden_dim),
        )
        self.fusion = nn.Linear(2 * hidden_dim, hidden_dim)

    def decompose(self, history: Tensor):
        if history.ndim != 3 or history.size(-1) != self.window_length:
            raise ValueError("history must have shape [batch, nodes, 7]")
        trend, residual = causal_decomposition(history, self.trend_kernel)
        return trend, residual_frequency_bands(residual, self.band_masks)

    def forward(self, history: Tensor) -> Tensor:
        trend, bands = self.decompose(history)
        trend_state = self.trend_mlp(trend)
        residual_state = self.band_mlp(bands.flatten(start_dim=-2))
        return self.fusion(torch.cat((trend_state, residual_state), dim=-1))
