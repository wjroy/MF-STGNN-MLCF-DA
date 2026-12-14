"""Shared model and optimizer settings for variants A–G."""

from dataclasses import dataclass
import math
from types import MappingProxyType

from mf_stgnn.config import INPUT_WINDOW, STATE_DIM


TRAINING_SEEDS = (42, 2026, 3407, 0, 1)
TDT_MLP_WIDTH = 32
TDT_SETTINGS = MappingProxyType(dict(
    window_length=INPUT_WINDOW, trend_kernel=5, hidden_dim=STATE_DIM, dropout=0.10,
))
SP_GCN_SETTINGS = MappingProxyType(dict(
    input_dim=STATE_DIM, hidden_dim=STATE_DIM, dropout=0.05, sigma_g=0.3, eps=1e-8,
))
CS_GAT_SETTINGS = MappingProxyType(dict(
    local_dim=STATE_DIM, physical_dim=STATE_DIM, key_dim=128, hidden_dim=96,
    temperature=2.5, dropout=0.05,
))
INITIAL_KERNEL = (1.0, 0.0)


@dataclass(frozen=True)
class TrainingSettings:
    """Adam and cosine-schedule settings for one training seed."""

    seed: int = TRAINING_SEEDS[0]
    cosine_t_max: int = 2000
    eta_min: float = 0.0
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    shuffle_train: bool = True
    max_epochs: int = 2000
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 20

    def __post_init__(self) -> None:
        for name in ("seed", "cosine_t_max", "max_epochs", "batch_size", "patience"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} must be an integer in its valid positive range")
        if self.max_epochs > 2000:
            raise ValueError("max_epochs must be at most 2000")
        for name in ("eta_min", "learning_rate", "weight_decay", "adam_eps"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate <= 0 or self.adam_eps <= 0 or self.eta_min > self.learning_rate:
            raise ValueError("positive learning_rate/adam_eps and eta_min <= learning_rate required")
        if (len(self.adam_betas) != 2 or any(not math.isfinite(b) or not 0 <= b < 1
                                            for b in self.adam_betas)):
            raise ValueError("adam_betas must contain two finite values in [0, 1)")
        if type(self.shuffle_train) is not bool:
            raise TypeError("shuffle_train must be boolean")
