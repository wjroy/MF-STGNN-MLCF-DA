"""Spatial–physical graph convolution for a wall and ground monitoring profile.

Nodes are ordered as wall segments followed by ground settlement points.
Matrix entry [i, j] weights a message received by node i from node j.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .config import STATE_DIM


def build_fixed_reference_matrix(
    wall_bounds_m: Tensor, ground_distances_m: Tensor, *, wall_depth_m: float,
    theta_a: Tensor | float, theta_b: Tensor | float,
) -> Tensor:
    """Return the symmetric, unscaled wall–ground matrix for one profile.

    Supply segment bounds [wall nodes, 2], ground distances [ground nodes]
    and the full wall depth in metres.
    """
    if (wall_bounds_m.ndim != 2 or wall_bounds_m.shape[1] != 2
            or wall_bounds_m.size(0) == 0 or not wall_bounds_m.is_floating_point()):
        raise ValueError("wall_bounds_m must be floating point with shape [wall nodes, 2]")
    if ground_distances_m.ndim != 1 or ground_distances_m.numel() == 0:
        raise ValueError("ground_distances_m must contain one distance per ground node")
    if not math.isfinite(wall_depth_m) or wall_depth_m <= 0.0:
        raise ValueError("wall_depth_m must be finite and positive")

    bounds = wall_bounds_m.float() if wall_bounds_m.element_size() < 4 else wall_bounds_m
    distances = ground_distances_m.to(device=bounds.device, dtype=bounds.dtype)
    if (not torch.isfinite(bounds).all() or torch.any(bounds[:, 0] < 0.0)
            or torch.any(bounds[:, 1] <= bounds[:, 0])
            or torch.any(bounds[:, 1] > wall_depth_m)):
        raise ValueError("wall bounds must satisfy 0 <= upper < lower <= wall_depth_m")
    if not torch.isfinite(distances).all() or torch.any(distances <= 0.0):
        raise ValueError("ground distances must be finite and positive")

    a = torch.as_tensor(theta_a, device=bounds.device, dtype=bounds.dtype)
    b = torch.as_tensor(theta_b, device=bounds.device, dtype=bounds.dtype)
    if a.ndim != 0 or b.ndim != 0 or not torch.isfinite(a) or not torch.isfinite(b):
        raise ValueError("theta_a and theta_b must be finite scalars")

    depths = bounds.unsqueeze(-1)
    log_depth_sq = 2 * torch.where(depths > 0, depths, torch.ones_like(depths)).log()
    ground_term = torch.sigmoid(log_depth_sq - (a + 2 * distances.log()))
    reference_term = torch.sigmoid(log_depth_sq - (b + 2 * math.log(wall_depth_m)))
    kernel = (2.0 / math.pi) * (ground_term - reference_term).masked_fill(depths <= 0, 0)
    cross = kernel[:, 1] - kernel[:, 0]
    n_wall, n_ground = cross.shape
    wall_block = torch.cat((cross.new_zeros((n_wall, n_wall)), cross), dim=1)
    ground_block = torch.cat((cross.T, cross.new_zeros((n_ground, n_ground))), dim=1)
    return torch.cat((wall_block, ground_block), dim=0).to(wall_bounds_m.dtype)


def normalize_coordinates(coordinates: Tensor) -> Tensor:
    """Min–max scale each coordinate over the profile. Constant axes map to zero."""
    origin = coordinates.amin(dim=0)
    span = coordinates.amax(dim=0) - origin
    return (coordinates - origin) / torch.where(span > 0, span, torch.ones_like(span))


def scale_edge_matrix(adjacency: Tensor, eps: float = 1e-8) -> Tensor:
    """Scale edge weights by the maximum absolute row sum, floored at eps."""
    if not adjacency.is_floating_point():
        raise TypeError("edge weights must be floating point")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    weights = adjacency.float() if adjacency.element_size() < 4 else adjacency
    scale = weights.abs().sum(dim=1).amax().clamp_min(eps)
    return (weights / scale).to(adjacency.dtype)


class RelativeGraphLayer(nn.Module):
    """Combine projected neighbor differences from the spatial and physical edges."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.spatial_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.physical_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.fusion = nn.Linear(2 * hidden_dim, hidden_dim, bias=False)

    @staticmethod
    def _aggregate(projected: Tensor, weights: Tensor) -> Tensor:
        return weights @ projected - weights.sum(dim=-1, keepdim=True) * projected

    def forward(self, states: Tensor, spatial: Tensor, physical: Tensor) -> Tensor:
        spatial_message = self._aggregate(self.spatial_proj(states), spatial)
        physical_message = self._aggregate(self.physical_proj(states), physical)
        return self.fusion(torch.cat((spatial_message, physical_message), dim=-1))


class SPGCN(nn.Module):
    """Propagate TDT states with spatial weights and a supplied physical matrix.

    Each batch shares normalized coordinates [nodes, 2] and a signed symmetric
    physical matrix [nodes, nodes] before scaling. The first
    n_wall nodes are wall segments, followed by the ground settlement points.
    """

    def __init__(self, input_dim: int = STATE_DIM, hidden_dim: int = STATE_DIM,
                 dropout: float = 0.05, sigma_g: float = 0.3, eps: float = 1e-8):
        super().__init__()
        if not math.isfinite(sigma_g) or sigma_g <= 0:
            raise ValueError("sigma_g must be finite and positive")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.sigma_g = sigma_g
        self.eps = eps
        self.layers = nn.ModuleList([
            RelativeGraphLayer(input_dim, hidden_dim),
            RelativeGraphLayer(hidden_dim, hidden_dim),
        ])
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)
        self.base_projection = nn.Linear(input_dim, hidden_dim, bias=False)

    def _spatial_weights(self, coordinates: Tensor, n_wall: int) -> Tensor:
        blocks = []
        for points in (coordinates[:n_wall], coordinates[n_wall:]):
            distances_sq = (points[:, None] - points[None, :]).square().sum(dim=-1)
            blocks.append(torch.exp(-distances_sq / self.sigma_g ** 2))
        return torch.block_diag(*blocks)

    def forward(self, local_states: Tensor, coordinates: Tensor,
                n_wall: int, physical_matrix: Tensor) -> Tensor:
        if local_states.ndim != 3:
            raise ValueError("local_states must have shape [batch, nodes, input_dim]")
        n_nodes = local_states.size(1)
        if type(n_wall) is not int or not 0 < n_wall < n_nodes:
            raise ValueError("n_wall must be an integer between 1 and nodes - 1")
        if coordinates.shape != (n_nodes, 2) or not coordinates.is_floating_point():
            raise ValueError("coordinates must be floating point with shape [nodes, 2]")
        if physical_matrix.shape != (n_nodes, n_nodes) or not physical_matrix.is_floating_point():
            raise ValueError("physical_matrix must be floating point with shape [nodes, nodes]")
        if coordinates.device != local_states.device or physical_matrix.device != local_states.device:
            raise ValueError("coordinates and physical_matrix must be on the model input device")
        if not ((coordinates >= 0) & (coordinates <= 1)).all():
            raise ValueError("coordinates must be finite and normalized to [0, 1]")
        if not torch.isfinite(physical_matrix).all() or not torch.equal(physical_matrix, physical_matrix.T):
            raise ValueError("physical_matrix must be finite and symmetric before normalization")

        wall = torch.arange(n_nodes, device=coordinates.device) < n_wall
        same_domain = wall[:, None] == wall[None, :]
        if torch.count_nonzero(physical_matrix.masked_select(same_domain)):
            raise ValueError("physical_matrix must contain only wall–ground edges")
        spatial = scale_edge_matrix(self._spatial_weights(coordinates, n_wall), self.eps)
        physical = scale_edge_matrix(physical_matrix, self.eps)
        hidden = self.layers[0](local_states, spatial, physical)
        hidden = self.dropout(self.activation(hidden))
        increment = self.layers[1](hidden, spatial, physical)
        return torch.relu(self.base_projection(local_states) + increment)
