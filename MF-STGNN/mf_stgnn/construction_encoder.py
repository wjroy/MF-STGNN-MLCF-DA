"""Frozen Gemma 3 1B-IT encoding of five daily construction units."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from .config import SEMANTIC_DIM
from .cs_gat import NUM_SEMANTIC_UNITS, pool_semantic_units


class FrozenGemma3Encoder:
    """Encode ordered daily units with a caller-provided Gemma 3 1B-IT checkpoint."""

    MAX_TOKENS = 128

    def __init__(self, model_path: str | Path, *, device: str | torch.device = "cpu"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "right"

        model, loading_info = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
            output_loading_info=True,
        )
        if model.config.model_type != "gemma3_text" or model.config.hidden_size != SEMANTIC_DIM:
            raise ValueError("expected the Gemma 3 1B-IT checkpoint with hidden size 1152")
        if loading_info["missing_keys"] or loading_info["mismatched_keys"]:
            raise ValueError("Gemma checkpoint did not load all model weights")
        self._model = model.get_decoder().requires_grad_(False).eval().to(self.device)

    @torch.no_grad()
    def encode(self, daily_units: Sequence[Sequence[str | None]], *,
               batch_days: int = 4) -> tuple[Tensor, Tensor]:
        """Return [days, 5, 1152] embeddings and a [days, 5] boolean mask on CPU.

        Supply units in Table 1 order. Use None for an unavailable unit.
        """
        if batch_days < 1 or not daily_units:
            raise ValueError("supply at least one day and a positive batch_days")
        batches = []
        masks = []
        for start in range(0, len(daily_units), batch_days):
            rows = daily_units[start:start + batch_days]
            if any(isinstance(row, str) or len(row) != NUM_SEMANTIC_UNITS for row in rows):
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
            tokens = self._tokenizer(texts, padding="max_length", max_length=self.MAX_TOKENS,
                                     truncation=False, return_tensors="pt")
            output = self._model(input_ids=tokens["input_ids"].to(self.device),
                                 attention_mask=tokens["attention_mask"].to(self.device),
                                 use_cache=False, return_dict=True)
            states = output.last_hidden_state.to(device="cpu", dtype=torch.float32)
            states = states.reshape(len(rows), NUM_SEMANTIC_UNITS, self.MAX_TOKENS, SEMANTIC_DIM)
            token_mask = tokens["attention_mask"].bool() & present.unsqueeze(-1)
            token_mask = token_mask.reshape(len(rows), NUM_SEMANTIC_UNITS, self.MAX_TOKENS)
            embeddings, valid = pool_semantic_units(states, token_mask)
            embeddings = embeddings.to(torch.float16)
            if not torch.isfinite(embeddings).all():
                raise ValueError("Gemma returned nonfinite semantic embeddings")
            batches.append(embeddings)
            masks.append(valid)
        return torch.cat(batches), torch.cat(masks)
