"""One-day Table 7 forecasts from a seven-day displacement history."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from mf_stgnn.config import STATE_DIM
from mf_stgnn.cs_gat import CSGAT, NUM_SEMANTIC_UNITS
from mf_stgnn.sp_gcn import SPGCN, build_fixed_reference_matrix
from mf_stgnn.tdt import TDT

from .settings import CS_GAT_SETTINGS, INITIAL_KERNEL, SP_GCN_SETTINGS, TDT_MLP_WIDTH, TDT_SETTINGS
from .variants import VARIANTS


class ConcatTDT(TDT):
    """Append the five origin-day unit vectors to each temporal MLP input."""

    def __init__(self, unit_dim: int, *, mlp_width: int = TDT_MLP_WIDTH):
        super().__init__(**TDT_SETTINGS, mlp_width=mlp_width)
        self.unit_dim = unit_dim
        extra_features = NUM_SEMANTIC_UNITS * unit_dim
        for branch in (self.trend_mlp, self.band_mlp):
            original = branch[0]
            expanded = nn.Linear(original.in_features + extra_features, original.out_features)
            with torch.no_grad():
                expanded.weight[:, :original.in_features].copy_(original.weight)
                expanded.bias.copy_(original.bias)
            branch[0] = expanded

    def forward(self, history: Tensor, units: Tensor, valid_mask: Tensor) -> Tensor:
        trend, bands = self.decompose(history)
        batch, nodes, _ = trend.shape
        if units.shape != (batch, NUM_SEMANTIC_UNITS, self.unit_dim) or not units.is_floating_point():
            raise ValueError("units must have shape [batch, 5, unit_dim] and a floating dtype")
        if valid_mask.shape != units.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean with shape [batch, 5]")
        if history.device != units.device or history.device != valid_mask.device:
            raise ValueError("history, units and valid_mask must be on the same device")
        flat = units.masked_fill(~valid_mask[..., None], 0).flatten(1).to(trend.dtype)
        if not torch.isfinite(flat).all():
            raise ValueError("valid construction units must have finite features")
        context = flat[:, None, :].expand(-1, nodes, -1)
        trend_state = self.trend_mlp(torch.cat((trend, context), dim=-1))
        band_state = self.band_mlp(torch.cat((bands.flatten(start_dim=-2), context), dim=-1))
        return self.fusion(torch.cat((trend_state, band_state), dim=-1))


class GatedReadout(nn.Module):
    """Fuse the local temporal and SP-GCN states to predict node displacements."""

    def __init__(self):
        super().__init__()
        self.local_proj = nn.Linear(STATE_DIM, STATE_DIM, bias=False)
        self.gate_net = nn.Sequential(
            nn.Linear(2 * STATE_DIM, STATE_DIM), nn.ELU(), nn.Linear(STATE_DIM, STATE_DIM)
        )
        self.output = nn.Linear(STATE_DIM, 1)

    def forward(self, local_states: Tensor, physical_states: Tensor) -> Tensor:
        local = self.local_proj(local_states)
        gate = torch.sigmoid(self.gate_net(torch.cat((local, physical_states), dim=-1)))
        return self.output(gate * local + (1.0 - gate) * physical_states)


class Table7Model(nn.Module):
    """One prediction network with two shared wall–ground kernel parameters."""

    def __init__(self, variant: str):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("variant must be one of A–G")
        self.variant = variant
        self.spec = VARIANTS[variant]
        if self.spec.fusion == "concat":
            self.tdt = ConcatTDT(self.spec.unit_dim, mlp_width=self.spec.tdt_mlp_width)
        else:
            self.tdt = TDT(**TDT_SETTINGS, mlp_width=self.spec.tdt_mlp_width)
        self.sp_gcn = SPGCN(**SP_GCN_SETTINGS)
        if self.spec.fusion == "attention":
            self.cs_gat = CSGAT(semantic_dim=self.spec.unit_dim, **CS_GAT_SETTINGS)
        else:
            self.readout = GatedReadout()
        self.theta_a = nn.Parameter(torch.tensor(INITIAL_KERNEL[0]))
        self.theta_b = nn.Parameter(torch.tensor(INITIAL_KERNEL[1]))

    def physical_matrix(self, wall_bounds_m: Tensor, ground_distances_m: Tensor,
                        wall_depth_m: float) -> Tensor:
        return build_fixed_reference_matrix(
            wall_bounds_m, ground_distances_m, wall_depth_m=wall_depth_m,
            theta_a=self.theta_a, theta_b=self.theta_b,
        )

    def forward(self, history: Tensor, coordinates: Tensor, n_wall: int,
                physical_matrix: Tensor, units: Tensor | None = None,
                valid_mask: Tensor | None = None) -> Tensor:
        if self.spec.fusion == "none":
            if units is not None or valid_mask is not None:
                raise ValueError("variant A takes no construction units or unit mask")
        elif units is None or valid_mask is None:
            raise ValueError("this variant requires construction units and their validity mask")

        if self.spec.fusion == "concat":
            local = self.tdt(history, units, valid_mask)
        else:
            local = self.tdt(history)
        physical = self.sp_gcn(local, coordinates, n_wall, physical_matrix)
        if self.spec.fusion == "attention":
            return self.cs_gat(local, physical, units, valid_mask)
        return self.readout(local, physical)


def build_variant(variant: str) -> Table7Model:
    return Table7Model(variant)
