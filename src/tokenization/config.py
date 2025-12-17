"""Configuration for the pocket-GPT byte-level BPE tokenizer.

Design notes
------------
* Special tokens follow modern code-LM conventions (GPT-2 / GPT-NeoX / StarCoder).
* `<|endoftext|>` doubles as BOS/EOS for autoregressive LMs (GPT-2 style).
* FIM (Fill-In-the-Middle) tokens enable code infilling fine-tunes later on
  without re-training the tokenizer — they live at fixed, low IDs.
* `<|repo_name|>` / `<|file_sep|>` reserve room for multi-file/repo-level
  pretraining objectives popularised by StarCoder, CodeLlama, etc.
* `<|mask|>` is reserved for span-corruption / denoising auxiliary objectives.

All special tokens are forced into the vocabulary by the trainer and protected
from being split during BPE merges (HuggingFace handles this via the
`AddedToken` mechanism that `BpeTrainer.special_tokens` triggers internally).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

DEFAULT_VOCAB_SIZE: int = 32_000
DEFAULT_MIN_FREQUENCY: int = 2

# Ordering controls token IDs (the trainer assigns IDs in this order before
# growing the rest of the vocabulary). Keeping <|pad|> at ID 0 makes it
# convenient to default-initialise tensors with `torch.zeros(...).long()` and
# have them mean "padding" without an extra fill step.
DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",          # 0 — padding (never attended to)
    "<|endoftext|>",    # 1 — BOS / EOS for autoregressive LM
    "<|unk|>",          # 2 — reserved; byte-level BPE will never emit this
    "<|fim_prefix|>",   # 3 — Fill-In-the-Middle: prefix span
    "<|fim_middle|>",   # 4 — FIM: middle span (the target during infilling)
    "<|fim_suffix|>",   # 5 — FIM: suffix span
    "<|fim_pad|>",      # 6 — FIM: padding inside an infill packet
    "<|repo_name|>",    # 7 — repo-level pretraining: repository name marker
    "<|file_sep|>",     # 8 — repo-level pretraining: file boundary marker
    "<|mask|>",         # 9 — reserved for span-corruption / MLM-style objectives
)

NormalizationKind = Literal["NFC", "NFKC", "none"]


@dataclass(frozen=True)
class TokenizerConfig:
    """Immutable training configuration for the tokenizer.

    Frozen so it can be hashed (handy when caching benchmark runs by config).
    """

    vocab_size: int = DEFAULT_VOCAB_SIZE
    min_frequency: int = DEFAULT_MIN_FREQUENCY
    special_tokens: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS

    # ByteLevel pre-tokenizer settings. `add_prefix_space=False` matches GPT-2
    # and is the right default for a *code* tokenizer: we do not want a leading
    # space silently inserted into source files on encode.
    add_prefix_space: bool = False

    # Unicode normalization:
    #   - "NFC"  canonical composition (very light; safe for code)
    #   - "NFKC" compatibility composition (collapses e.g. fullwidth digits;
    #            avoid for code unless you know your corpus needs it)
    #   - None   no normalization, closest to pure GPT-2 behaviour
    # We default to NFC because real corpora often contain decomposed forms
    # from copy-pasted text (e.g. "é" as e + combining-acute), and a model
    # should not have to learn that those are the same.
    normalization: NormalizationKind | None = "NFC"

    # The original BPE algorithm uses an end-of-word suffix (e.g. "</w>") to
    # distinguish "low" from "lower". For byte-level BPE on code, spaces ARE
    # tokens (encoded as Ġ), so word boundaries are already explicit — leave
    # this off.
    end_of_word_suffix: str | None = None

    # Display HuggingFace's training progress bar.
    show_progress: bool = True

    # Free-form metadata serialized alongside the tokenizer for provenance.
    description: str = "pocket-GPT byte-level BPE tokenizer (English + code)"

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        d = asdict(self)
        d["special_tokens"] = list(self.special_tokens)
        return d

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TokenizerConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["special_tokens"] = tuple(data["special_tokens"])
        return cls(**data)
