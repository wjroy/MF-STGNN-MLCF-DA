"""Direct target-day deformation forecasting for one monitoring profile."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from operator import index

import torch
from torch import Tensor, nn

from .config import FORECAST_HORIZONS, INPUT_WINDOW, SEMANTIC_DIM, ForecastConfig
from .construction_encoder import FrozenGemma3Encoder
from .construction_templates import build_construction_templates
from .cs_gat import CSGAT
from .sp_gcn import SPGCN
from .tdt import TDT


class MFSTGNN(nn.Module):
    """Predict each node on one target day from its history and origin-day semantic units."""

    def __init__(self, window_length: int = INPUT_WINDOW, semantic_dim: int = SEMANTIC_DIM,
                 *, horizon_days: int = 1):
        super().__init__()
        self.forecast_config = ForecastConfig(horizon_days=horizon_days, window_length=window_length)
        self.tdt = TDT(window_length=self.forecast_config.window_length)
        self.sp_gcn = SPGCN()
        self.cs_gat = CSGAT(semantic_dim=semantic_dim)
        self.requires_grad_(False)
        self.eval()

    def load_forecast_checkpoint(self, checkpoint: Mapping[str, object]) -> None:
        """Load a state dictionary labeled with the lead time it was trained for."""
        horizon = checkpoint.get("horizon_days")
        if type(horizon) is not int or horizon not in FORECAST_HORIZONS:
            raise ValueError("checkpoint must specify its training horizon_days")
        if horizon != self.forecast_config.horizon_days:
            raise ValueError(f"checkpoint horizon {horizon} does not match model horizon "
                             f"{self.forecast_config.horizon_days}")
        state = checkpoint.get("state_dict")
        expected = self.state_dict()
        if not isinstance(state, Mapping) or state.keys() != expected.keys():
            raise ValueError("checkpoint state_dict must contain the prediction network weights")
        for name, target in expected.items():
            value = state[name]
            if (not isinstance(value, Tensor) or value.layout != torch.strided
                    or value.shape != target.shape or not value.is_floating_point()
                    or not torch.isfinite(value.to(dtype=target.dtype)).all()):
                raise ValueError(f"invalid checkpoint tensor for {name}")
        self.load_state_dict(state)

    @torch.inference_mode()
    def forward(self, history: Tensor, coordinates: Tensor, n_wall: int,
                physical_matrix: Tensor, semantic_nodes: Tensor, valid_mask: Tensor,
                *, return_aux: bool = False):
        if any(module.training for module in self.modules()):
            raise ValueError("call model.eval() before forecasting")
        local_states = self.tdt(history)
        physical_states = self.sp_gcn(local_states, coordinates, n_wall, physical_matrix)
        return self.cs_gat(local_states, physical_states, semantic_nodes, valid_mask,
                           return_aux=return_aux)

    @torch.inference_mode()
    def forward_from_logs(self, history: Tensor, coordinates: Tensor, n_wall: int,
                          physical_matrix: Tensor, *, records: Sequence[Mapping[str, object]],
                          origin_rows: Sequence[int],
                          level_reference: Mapping[str, Mapping[str, object]],
                          encoder: FrozenGemma3Encoder, return_aux: bool = False):
        """Use each history window's final day to select its five construction units."""
        if any(module.training for module in self.modules()):
            raise ValueError("call model.eval() before forecasting")
        rows = tuple(map(index, origin_rows))
        if not rows or len(rows) != history.size(0) or any(not 0 <= row < len(records) for row in rows):
            raise ValueError("supply one valid construction-log origin row per history window")
        daily_units = build_construction_templates(records[:max(rows) + 1], level_reference=level_reference)
        positions = {row: position for position, row in enumerate(dict.fromkeys(rows))}
        embeddings, valid_mask = encoder.encode([daily_units[row] for row in positions])
        selection = [positions[row] for row in rows]
        return self(history, coordinates, n_wall, physical_matrix,
                    embeddings[selection].to(device=history.device),
                    valid_mask[selection].to(device=history.device),
                    return_aux=return_aux)
