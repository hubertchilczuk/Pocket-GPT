"""GPT model architecture — transformer blocks, attention, embeddings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Hyperparameters for the GPT model."""

    vocab_size: int = 32_000
    context_length: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.1

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads
