"""Frozen text encoders for Table 7 variants D--H using local checkpoints.

Encode the five ordered strings from ``build_construction_templates`` separately.
Eq. (10) pools final backbone token states by their masked mean.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from mf_stgnn.construction_encoder import FrozenGemma3Encoder
from mf_stgnn.cs_gat import NUM_SEMANTIC_UNITS, pool_semantic_units

from .variants import VARIANTS


_BACKBONES = {
    "F": ("all-MiniLM-L6-v2", "bert", 6),
    "G": ("Qwen2.5-1.5B-Instruct", "qwen2", 28),
    "H": ("Qwen2.5-3B-Instruct", "qwen2", 36),
}


class _FrozenBackboneEncoder:
    MAX_TOKENS = FrozenGemma3Encoder.MAX_TOKENS

    def __init__(self, variant: str, model_path: Path, *, device: str | torch.device):
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        name, model_type, layers = _BACKBONES[variant]
        self.semantic_dim = VARIANTS[variant].unit_dim
        config = AutoConfig.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        )
        if (config.model_type, config.hidden_size, config.num_hidden_layers) != (
            model_type, self.semantic_dim, layers,
        ):
            raise ValueError(f"variant {variant} requires the {name} checkpoint")
        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        )
        if self._tokenizer.pad_token_id is None:
            if self._tokenizer.eos_token_id is None:
                raise ValueError("checkpoint tokenizer requires a pad or EOS token")
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "right"
        model_kwargs = {"add_pooling_layer": False} if model_type == "bert" else {}
        model, loading_info = AutoModel.from_pretrained(
            model_path, config=config, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=dtype, output_loading_info=True,
            **model_kwargs,
        )
        if loading_info["missing_keys"] or loading_info["mismatched_keys"]:
            raise ValueError(f"{name} checkpoint did not load all backbone weights")
        self._model = model.requires_grad_(False).eval().to(self.device)

    @torch.no_grad()
    def encode(self, daily_units: Sequence[Sequence[str | None]], *,
               batch_days: int = 4) -> tuple[Tensor, Tensor]:
        """Return CPU float16 [days, 5, dim] and boolean [days, 5] tensors.

        ``None`` produces a zero vector for an unavailable unit. Each unit is
        tokenized independently and must fit within 128 tokens, including native
        special tokens.
        """
        if (type(batch_days) is not int or batch_days < 1
                or isinstance(daily_units, (str, bytes)) or not daily_units):
            raise ValueError("supply at least one day and a positive integer batch_days")
        batches, masks = [], []
        for start in range(0, len(daily_units), batch_days):
            rows = daily_units[start:start + batch_days]
            if any(not isinstance(row, Sequence) or isinstance(row, (str, bytes))
                   or len(row) != NUM_SEMANTIC_UNITS for row in rows):
                raise ValueError("each day must have five ordered semantic units")
            units = [unit for row in rows for unit in row]
            if any(unit is not None and (not isinstance(unit, str) or not unit.strip())
                   for unit in units):
                raise ValueError("each semantic unit must be a nonempty string or None")
            present = torch.tensor([unit is not None for unit in units], dtype=torch.bool)
            texts = [unit if unit is not None else "" for unit in units]
            lengths = self._tokenizer(texts, truncation=False, return_length=True)["length"]
            if max(lengths) > self.MAX_TOKENS:
                raise ValueError(f"each complete semantic unit must fit within {self.MAX_TOKENS} tokens")
            tokens = self._tokenizer(
                texts, padding="max_length", max_length=self.MAX_TOKENS,
                truncation=False, return_tensors="pt",
            )
            output = self._model(
                **{key: value.to(self.device) for key, value in tokens.items()},
                use_cache=False, return_dict=True,
            )
            states = output.last_hidden_state.to(device="cpu", dtype=torch.float32)
            states = states.reshape(len(rows), NUM_SEMANTIC_UNITS,
                                    self.MAX_TOKENS, self.semantic_dim)
            token_mask = tokens["attention_mask"].bool() & present.unsqueeze(-1)
            token_mask = token_mask.reshape(len(rows), NUM_SEMANTIC_UNITS, self.MAX_TOKENS)
            embeddings, valid = pool_semantic_units(states, token_mask)
            embeddings = embeddings.to(torch.float16)
            if not torch.isfinite(embeddings).all():
                raise ValueError("backbone returned nonfinite semantic embeddings")
            batches.append(embeddings)
            masks.append(valid)
        return torch.cat(batches), torch.cat(masks)


def make_text_encoder(variant: str, model_path: str | Path, *,
                      device: str | torch.device = "cpu"
                      ) -> FrozenGemma3Encoder | _FrozenBackboneEncoder:
    """Load variant D/E (Gemma), F (MiniLM), G/H (Qwen) from a local directory.

    D and E share the Gemma 3 1B-IT encoder and use different fusion rules.
    """
    if not isinstance(variant, str):
        raise ValueError("variant must be a Table 7 letter A--H")
    variant = variant.strip().upper()
    if variant in {"A", "B", "C"}:
        raise ValueError(f"variant {variant} does not use a text encoder")
    if variant not in {"D", "E", *_BACKBONES}:
        raise ValueError("variant must be a Table 7 letter A--H")
    path = Path(model_path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"local checkpoint directory does not exist: {path}")
    if variant in {"D", "E"}:
        return FrozenGemma3Encoder(path, device=device)
    return _FrozenBackboneEncoder(variant, path, device=device)


__all__ = ["make_text_encoder"]
