"""Construction-semantic cross-attention and the gated deformation forecast."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .config import SEMANTIC_DIM, STATE_DIM


NUM_SEMANTIC_UNITS = 5


@torch.no_grad()
def pool_semantic_units(token_states: Tensor, token_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Pool valid token states [batch, 5, tokens, features] for each unit."""
    if token_states.ndim != 4 or token_states.size(1) != NUM_SEMANTIC_UNITS:
        raise ValueError("token_states must have shape [batch, 5, tokens, features]")
    if not token_states.is_floating_point():
        raise TypeError("token_states must be floating point")
    if token_mask.dtype != torch.bool or token_mask.shape != token_states.shape[:-1]:
        raise ValueError("token_mask must be boolean with shape [batch, 5, tokens]")
    counts = token_mask.sum(dim=-1)
    states = token_states.masked_fill(~token_mask.unsqueeze(-1), 0.0)
    sum_dtype = torch.float32 if states.element_size() < 4 else states.dtype
    pooled = states.sum(dim=-2, dtype=sum_dtype) / counts.clamp_min(1).unsqueeze(-1)
    return pooled.to(token_states.dtype), counts > 0


class CSGAT(nn.Module):
    """Attend to five daily units and forecast deformation at each monitoring node.

    local_states and physical_states have shape [batch, nodes, features].
    semantic_nodes [batch, 5, semantic_dim] and valid_mask [batch, 5] are
    shared across monitoring nodes within a sample. True denotes a valid unit.
    The forecast has shape [batch, nodes, 1]. With return_aux=True, also return
    per-node attention, the feature-wise fusion gate and the enhanced states.
    """

    def __init__(self, local_dim: int = STATE_DIM, physical_dim: int = STATE_DIM,
                 semantic_dim: int = SEMANTIC_DIM, hidden_dim: int = 96,
                 temperature: float = 2.5, dropout: float = 0.05, key_dim: int = 128):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = temperature
        self.semantic_norm = nn.LayerNorm(semantic_dim)
        self.query_proj = nn.Linear(physical_dim, key_dim, bias=False)
        self.key_proj = nn.Linear(semantic_dim, key_dim, bias=False)
        self.value_proj = nn.Linear(semantic_dim, hidden_dim, bias=False)
        self.query_norm = nn.LayerNorm(key_dim)
        self.key_norm = nn.LayerNorm(key_dim)
        self.score_proj = nn.Linear(key_dim, 1, bias=False)

        self.adapter = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, physical_dim),
        )
        self.local_proj = nn.Linear(local_dim, physical_dim, bias=False)
        self.gate_net = nn.Sequential(
            nn.Linear(2 * physical_dim, physical_dim), nn.ELU(),
            nn.Linear(physical_dim, physical_dim),
        )
        self.output = nn.Linear(physical_dim, 1)

    def forward(self, local_states: Tensor, physical_states: Tensor,
                semantic_nodes: Tensor, valid_mask: Tensor, *, return_aux: bool = False):
        if (local_states.ndim != 3 or physical_states.ndim != 3
                or local_states.shape[:2] != physical_states.shape[:2]):
            raise ValueError("local_states and physical_states must share [batch, nodes] axes")
        batch = physical_states.size(0)
        if semantic_nodes.shape != (batch, NUM_SEMANTIC_UNITS, self.key_proj.in_features):
            raise ValueError("semantic_nodes must have shape [batch, 5, semantic_dim]")
        if not semantic_nodes.is_floating_point():
            raise TypeError("semantic_nodes must be floating point")
        if valid_mask.shape != (batch, NUM_SEMANTIC_UNITS) or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean with shape [batch, 5]")

        units = semantic_nodes.masked_fill(~valid_mask.unsqueeze(-1), 0.0).to(self.semantic_norm.weight.dtype)
        if not torch.isfinite(units).all():
            raise ValueError("valid semantic units must have finite embeddings")
        units = self.semantic_norm(units)
        queries = self.query_proj(physical_states)
        keys = self.key_proj(units)
        values = self.value_proj(units)

        interactions = self.query_norm(queries).unsqueeze(2) * self.key_norm(keys).unsqueeze(1)
        logits = self.score_proj(interactions).squeeze(-1) / self.temperature
        valid = valid_mask.unsqueeze(1)
        has_units = valid.any(dim=-1, keepdim=True)
        logits = logits.masked_fill(~valid, -torch.inf).masked_fill(~has_units, 0.0)
        attention = torch.softmax(logits, dim=-1).masked_fill(~valid, 0.0)

        semantic_message = attention @ values
        residual = self.adapter(semantic_message).masked_fill(~has_units, 0.0)
        enhanced_states = physical_states + residual

        local = self.local_proj(local_states)
        gate = torch.sigmoid(self.gate_net(torch.cat((local, enhanced_states), dim=-1)))
        fused = gate * local + (1.0 - gate) * enhanced_states
        forecast = self.output(fused)
        if return_aux:
            return forecast, {"attention": attention, "gate": gate, "enhanced_states": enhanced_states}
        return forecast
