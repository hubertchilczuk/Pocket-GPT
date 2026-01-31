"""Utilities for loading, inspecting, and analysing a trained tokenizer.

The goal here is to give the model developer fast, scriptable answers to the
questions that matter day-to-day:

  * "How efficiently does my tokenizer compress text?"   -> compute_compression
  * "What does each part of the vocab look like?"        -> inspect_vocabulary
  * "Are any tokens dead weight in the embedding matrix?" -> analyze_rare_tokens
  * "Is the byte-level invariant holding?"               -> analyze_unknown_tokens
  * "Are token byte lengths well-distributed?"           -> token_length_histogram

All of these accept *iterables* so they compose with `StreamingTextCorpus`,
keeping memory flat on large corpora.
"""

from __future__ import annotations

import logging
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

_ENCODE_BATCH_SIZE: int = 1024  # encode_batch releases the GIL on the Rust side


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #

def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a tokenizer from a `tokenizer.json` file or a directory containing one."""
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.exists():
        raise FileNotFoundError(f"No tokenizer found at {p}")
    return Tokenizer.from_file(str(p))


def save_tokenizer(tokenizer: Tokenizer, directory: str | Path) -> Path:
    """Persist a tokenizer to `<directory>/tokenizer.json` and return that path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "tokenizer.json"
    tokenizer.save(str(out))
    return out


# --------------------------------------------------------------------------- #
# Compression
# --------------------------------------------------------------------------- #

@dataclass
class CompressionStats:
    """Summary of how aggressively the tokenizer compresses a corpus.

    `chars_per_token` and `bytes_per_token` are the two industry-standard
    metrics. For reference: GPT-2 (50k vocab) hits ~4.0 bytes/token on English
    web text; a 32k vocab byte-level BPE trained on mixed English+code
    typically lands at 3.4–3.8 bytes/token.
    """

    n_documents: int
    n_chars: int
    n_bytes: int
    n_tokens: int

    @property
    def chars_per_token(self) -> float:
        return self.n_chars / max(self.n_tokens, 1)

    @property
    def bytes_per_token(self) -> float:
        return self.n_bytes / max(self.n_tokens, 1)

    @property
    def tokens_per_kb(self) -> float:
        return (self.n_tokens / max(self.n_bytes, 1)) * 1024.0

    def as_dict(self) -> dict:
        return {
            "n_documents": self.n_documents,
            "n_chars": self.n_chars,
            "n_bytes": self.n_bytes,
            "n_tokens": self.n_tokens,
            "chars_per_token": round(self.chars_per_token, 4),
            "bytes_per_token": round(self.bytes_per_token, 4),
            "tokens_per_kb": round(self.tokens_per_kb, 4),
        }


def _batched(it: Iterable[str], n: int) -> Iterator[list[str]]:
    buf: list[str] = []
    for item in it:
        buf.append(item)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def compute_compression(
    tokenizer: Tokenizer,
    records: Iterable[str],
    *,
    batch_size: int = _ENCODE_BATCH_SIZE,
) -> CompressionStats:
    """Compute compression statistics over a stream of records.

    Encodes in batches so the Rust thread pool stays warm. Single-pass and
    constant memory: safe to run on the full eval corpus.
    """
    n_docs = n_chars = n_bytes = n_tokens = 0
    for batch in _batched(records, batch_size):
        n_docs += len(batch)
        for r in batch:
            n_chars += len(r)
            n_bytes += len(r.encode("utf-8", errors="ignore"))
        for enc in tokenizer.encode_batch(batch):
            n_tokens += len(enc.ids)
    return CompressionStats(n_docs, n_chars, n_bytes, n_tokens)


# --------------------------------------------------------------------------- #
# Vocabulary inspection
# --------------------------------------------------------------------------- #

def inspect_vocabulary(
    tokenizer: Tokenizer,
    *,
    top_k: int = 25,
    bottom_k: int = 25,
) -> dict:
    """Return the lowest-ID and highest-ID tokens.

    Low IDs are specials + the 256 ByteLevel base bytes (instructive — they
    show what the alphabet looks like). High IDs are the latest BPE merges,
    which are typically multi-character tokens specific to the training mix
    (good sanity check that the corpus mix is right).
    """
    vocab = tokenizer.get_vocab()
    by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    return {
        "size": len(vocab),
        "first": by_id[:top_k],
        "last": by_id[-bottom_k:],
    }


def token_length_histogram(
    tokenizer: Tokenizer,
    *,
    use_decode: bool = True,
) -> dict[int, int]:
    """Distribution of *byte* lengths of vocabulary entries.

    For byte-level BPE, vocab tokens are sequences of ByteLevel-encoded
    bytes. To get true source-byte lengths, decode each id in isolation —
    that's what `use_decode=True` does. Setting `use_decode=False` returns
    the raw ByteLevel string lengths, which is faster but less interpretable.
    """
    vocab = tokenizer.get_vocab()
    hist: Counter[int] = Counter()
    if use_decode:
        ids = list(vocab.values())
        # decode_batch with one id per element gives per-token byte strings,
        # which is what we want for an honest length distribution.
        decoded = tokenizer.decode_batch(
            [[i] for i in ids], skip_special_tokens=False,
        )
        for s in decoded:
            hist[len(s.encode("utf-8", errors="ignore"))] += 1
    else:
        for tok in vocab:
            hist[len(tok.encode("utf-8", errors="ignore"))] += 1
    return dict(sorted(hist.items()))


# --------------------------------------------------------------------------- #
# Rare / unknown token analysis
# --------------------------------------------------------------------------- #

@dataclass
class RareTokenReport:
    rare_tokens: list[tuple[str, int]]
    unused_ids: list[int]
    coverage: float           # fraction of vocab IDs observed in the sample
    sample_size: int
    rare_threshold: int

    def as_dict(self) -> dict:
        return {
            "rare_threshold": self.rare_threshold,
            "sample_size": self.sample_size,
            "coverage": round(self.coverage, 4),
            "n_unused": len(self.unused_ids),
            "n_rare": len(self.rare_tokens),
            "rare_examples": self.rare_tokens[:25],
            "unused_examples": self.unused_ids[:25],
        }


def analyze_rare_tokens(
    tokenizer: Tokenizer,
    records: Iterable[str],
    *,
    rare_threshold: int = 5,
    top_n: int = 100,
    batch_size: int = _ENCODE_BATCH_SIZE,
) -> RareTokenReport:
    """Identify under-utilised vocabulary entries.

    Rationale: unused vocab entries waste embedding parameters and slow the
    final softmax. If `coverage` is far below 1.0 on a representative eval
    set, your `min_frequency` may have been too low, or your corpus mix is
    skewed away from your downstream use case.
    """
    counts: Counter[int] = Counter()
    sample_size = 0
    for batch in _batched(records, batch_size):
        sample_size += len(batch)
        for enc in tokenizer.encode_batch(batch):
            counts.update(enc.ids)

    vocab = tokenizer.get_vocab()
    id_to_tok = {i: t for t, i in vocab.items()}

    rare: list[tuple[str, int]] = []
    unused: list[int] = []
    for idx, tok in id_to_tok.items():
        c = counts.get(idx, 0)
        if c == 0:
            unused.append(idx)
        elif c <= rare_threshold:
            rare.append((tok, c))
    rare.sort(key=lambda kv: kv[1])
    seen_ids = len(vocab) - len(unused)
    return RareTokenReport(
        rare_tokens=rare[:top_n],
        unused_ids=unused,
        coverage=seen_ids / max(len(vocab), 1),
        sample_size=sample_size,
        rare_threshold=rare_threshold,
    )


def analyze_unknown_tokens(
    tokenizer: Tokenizer,
    records: Iterable[str],
    *,
    unk_token: str = "<|unk|>",
    batch_size: int = _ENCODE_BATCH_SIZE,
) -> dict:
    """Verify that byte-level BPE never emits an UNK in practice.

    For a correctly-built byte-level BPE, the result MUST be `unk_count == 0`
    on any input, because the initial alphabet contains all 256 bytes. A
    nonzero count is a configuration bug — for instance, a non–ByteLevel
    pre-tokenizer was attached, or the BPE was constructed without
    `initial_alphabet=ByteLevel.alphabet()` in the trainer.
    """
    unk = tokenizer.token_to_id(unk_token)
    if unk is None:
        return {"unk_token": unk_token, "unk_id": None,
                "checked_tokens": 0, "unk_count": 0, "unk_fraction": 0.0}

    n_total = n_unk = 0
    for batch in _batched(records, batch_size):
        for enc in tokenizer.encode_batch(batch):
            ids = enc.ids
            n_total += len(ids)
            n_unk += sum(1 for i in ids if i == unk)
    return {
        "unk_token": unk_token,
        "unk_id": unk,
        "checked_tokens": n_total,
        "unk_count": n_unk,
        "unk_fraction": n_unk / max(n_total, 1),
    }


# --------------------------------------------------------------------------- #
# Round-trip / encode-decode
# --------------------------------------------------------------------------- #

@dataclass
class RoundtripResult:
    text: str
    decoded: str
    token_ids: list[int]
    tokens: list[str]
    exact: bool

    def as_dict(self) -> dict:
        return {
            "n_chars": len(self.text),
            "n_tokens": len(self.token_ids),
            "exact": self.exact,
            "decoded": self.decoded,
            "tokens": self.tokens,
        }


def encode_decode_roundtrip(tokenizer: Tokenizer, text: str) -> RoundtripResult:
    """Encode then decode `text` and check whether the result matches exactly.

    With a properly configured byte-level tokenizer (ByteLevel pre-tokenizer
    + ByteLevel decoder, no `clean_up_tokenization_spaces`), this should be
    bit-exact for arbitrary UTF-8 input — which is one of the headline
    advantages of byte-level BPE for code generation.
    """
    enc = tokenizer.encode(text)
    decoded = tokenizer.decode(enc.ids, skip_special_tokens=False)
    return RoundtripResult(
        text=text,
        decoded=decoded,
        token_ids=list(enc.ids),
        tokens=list(enc.tokens),
        exact=(decoded == text),
    )


# --------------------------------------------------------------------------- #
# Pretty printing
# --------------------------------------------------------------------------- #

def format_token_for_display(token: str) -> str:
    """Make ByteLevel-mapped tokens human-readable.

    ByteLevel maps control bytes / spaces to printable characters in the
    Latin-1 Supplement block. The result is technically correct but visually
    confusing. We expose the underlying bytes here for inspection.
    """
    # The HF ByteLevel codec uses `Ġ` for space and `Ċ` for newline; rendering
    # them inline tends to confuse log readers, so we substitute back.
    return (token
            .replace("Ġ", "·")     # middle-dot = space
            .replace("Ċ", "⏎")     # return symbol = newline
            .replace("ĉ", "→"))    # rightwards arrow = tab


# --------------------------------------------------------------------------- #
# Batch helpers
# --------------------------------------------------------------------------- #

def normalize_unicode(text: str, form: str = "NFC") -> str:
    """Apply Unicode normalization before encoding.

    Use the same ``form`` as the tokenizer was trained with
    (see ``TokenizerConfig.normalization``) to guarantee consistent
    tokenization across train/eval/inference. Passing ``form="none"``
    is a no-op, provided for symmetry with the config values.
    """
    if form == "none":
        return text
    return unicodedata.normalize(form, text)


def batch_roundtrip(tokenizer: Tokenizer, texts: list[str]) -> list[RoundtripResult]:
    """Encode-decode round-trip for a batch of texts.

    Convenience wrapper for repeated round-trip checks. Returns results in
    input order; does not short-circuit on the first failure.
    """
    return [encode_decode_roundtrip(tokenizer, t) for t in texts]
