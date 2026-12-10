"""Construction-log representations and fusion strategies in Table 7."""

from dataclasses import dataclass
from types import MappingProxyType

from .settings import TDT_MLP_WIDTH


@dataclass(frozen=True)
class Variant:
    encoder: str
    unit_dim: int
    fusion: str
    tdt_mlp_width: int = TDT_MLP_WIDTH


VARIANTS = MappingProxyType({
    "A": Variant("None", 0, "none"),
    "B": Variant("Structured", 47, "concat"),
    "C": Variant("Structured", 47, "attention"),
    "D": Variant("Gemma 3 1B-IT", 1152, "concat"),
    "E": Variant("Gemma 3 1B-IT", 1152, "attention"),
    "F": Variant("all-MiniLM-L6-v2", 384, "attention"),
    "G": Variant("Qwen2.5-1.5B-Instruct", 1536, "attention"),
    "H": Variant("Qwen2.5-3B-Instruct", 2048, "attention"),
})
