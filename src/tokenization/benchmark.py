"""Benchmarking utilities for the trained tokenizer.

Produces a single `BenchmarkReport` covering:

  * Compression statistics on a held-out / sample corpus.
  * Per-domain compression on a fixed test suite (NL, Python, JSON, YAML,
    SQL, Markdown, StackOverflow Q&A).
  * Encode/decode throughput per domain.
  * Token-byte-length histogram (whole vocabulary).
  * Vocabulary inspection (first/last N tokens).
  * Optional rare-token and unknown-token analyses.

All numbers are reproducible: speed is reported as the median of N repeats,
and the sample sizes are sufficient to dominate the per-batch warmup cost.
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer

from .tokenizer_utils import (
    CompressionStats,
    analyze_rare_tokens,
    analyze_unknown_tokens,
    compute_compression,
    encode_decode_roundtrip,
    inspect_vocabulary,
    token_length_histogram,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Sample suite
# --------------------------------------------------------------------------- #

# Curated samples covering this tokenizer's target distribution. Each was
# hand-picked to expose a specific failure mode if the tokenizer were
# misconfigured:
#   * `english_technical` — vanilla prose; baseline compression check.
#   * `python_code`       — whitespace-sensitive; verifies ByteLevel + no
#                           prefix-space insertion.
#   * `json`              — mostly punctuation; stresses single-char tokens.
#   * `yaml`              — indentation-driven; mirrors Python concerns.
#   * `sql`               — keywords + identifiers + uppercase; checks
#                           case sensitivity is preserved.
#   * `markdown`          — fenced code blocks; mix of NL and code.
#   * `stackoverflow_qa`  — natural-language + inline code; realistic blend.
#   * `unicode_mix`       — non-ASCII; checks the byte-level guarantee.
SAMPLE_TEXTS: dict[str, str] = {
    "english_technical": (
        "Transformers operate on sequences of token embeddings. Each layer "
        "applies multi-head self-attention followed by a position-wise feed-"
        "forward network, with residual connections and layer normalization. "
        "Training proceeds by minimizing cross-entropy over next-token "
        "predictions using mini-batched stochastic gradient descent."
    ),
    "python_code": (
        "def fibonacci(n: int) -> list[int]:\n"
        "    a, b = 0, 1\n"
        "    out: list[int] = []\n"
        "    for _ in range(n):\n"
        "        out.append(a)\n"
        "        a, b = b, a + b\n"
        "    return out\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    print(fibonacci(10))\n"
    ),
    "json": (
        '{"model": "pocket-gpt", "params": {"layers": 12, "heads": 12, '
        '"d_model": 768, "vocab_size": 32000}, "dtype": "bf16", '
        '"optimizer": {"name": "adamw", "lr": 3.0e-4, "betas": [0.9, 0.95]}}'
    ),
    "yaml": (
        "model:\n"
        "  layers: 12\n"
        "  heads: 12\n"
        "  d_model: 768\n"
        "optim:\n"
        "  lr: 3.0e-4\n"
        "  betas: [0.9, 0.95]\n"
        "  weight_decay: 0.1\n"
        "data:\n"
        "  shards: [s3://bucket/shard-0000.jsonl, s3://bucket/shard-0001.jsonl]\n"
    ),
    "sql": (
        "WITH recent AS (\n"
        "  SELECT user_id, event_type, created_at\n"
        "  FROM events\n"
        "  WHERE created_at >= NOW() - INTERVAL '7 days'\n"
        ")\n"
        "SELECT user_id, COUNT(*) AS n_events\n"
        "FROM recent\n"
        "GROUP BY user_id\n"
        "HAVING COUNT(*) > 100\n"
        "ORDER BY n_events DESC\n"
        "LIMIT 50;"
    ),
    "markdown": (
        "# pocket-GPT\n\n"
        "A compact GPT-style language model.\n\n"
        "## Install\n\n"
        "```bash\n"
        "pip install -r requirements.txt\n"
        "```\n\n"
        "## Train\n\n"
        "```python\n"
        "from pocket_gpt import Trainer\n"
        "Trainer.from_config('configs/small.yaml').fit()\n"
        "```\n"
    ),
    "stackoverflow_qa": (
        "Q: Why does `list.append()` mutate in place but `list + [x]` returns a new list?\n\n"
        "A: `append` is defined as an in-place mutation on the list object. "
        "It modifies `self` and returns `None`. The `+` operator, on the other "
        "hand, calls `list.__add__`, whose contract is to construct and return "
        "a new list — neither operand is modified."
    ),
    "unicode_mix": (
        "Heuristic résumé scoring: naïve approach scored o(n²); switched to a "
        "trie-based matcher in 日本語 / 中文 / Ελληνικά corpora — runtime now "
        "≈ O(n log n). Emoji survive too: 🚀✅."
    ),
}


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #

@dataclass
class SpeedResult:
    name: str
    n_documents: int
    n_chars: int
    repeats: int
    encode_ms_median: float
    decode_ms_median: float
    encode_docs_per_s: float
    encode_chars_per_s: float
    decode_docs_per_s: float
    decode_chars_per_s: float


@dataclass
class BenchmarkReport:
    tokenizer_path: str
    vocab_size: int
    compression: dict
    per_sample: dict[str, dict]
    speed: list[SpeedResult]
    token_length_histogram: dict[int, int]
    vocab_inspection: dict
    extras: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "tokenizer_path": self.tokenizer_path,
            "vocab_size": self.vocab_size,
            "compression": self.compression,
            "per_sample": self.per_sample,
            "speed": [s.__dict__ for s in self.speed],
            "token_length_histogram": self.token_length_histogram,
            "vocab_inspection": self.vocab_inspection,
            "extras": self.extras,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #

def _median_ms(times_s: Sequence[float]) -> float:
    return statistics.median(times_s) * 1000.0


def benchmark_speed(
    tokenizer: Tokenizer,
    name: str,
    documents: Sequence[str],
    *,
    repeats: int = 3,
) -> SpeedResult:
    """Median-of-N encode/decode timing on a batch of documents.

    The first run is treated as warm-up implicitly: we always take the median,
    not the minimum, so a single cache-cold trial cannot bias the result.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    docs = list(documents)
    n = len(docs)
    n_chars = sum(len(d) for d in docs)

    enc_times: list[float] = []
    encodings = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        encodings = tokenizer.encode_batch(docs)
        enc_times.append(time.perf_counter() - t0)

    assert encodings is not None
    ids_list = [e.ids for e in encodings]
    dec_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        tokenizer.decode_batch(ids_list)
        dec_times.append(time.perf_counter() - t0)

    enc_s = statistics.median(enc_times)
    dec_s = statistics.median(dec_times)
    return SpeedResult(
        name=name,
        n_documents=n,
        n_chars=n_chars,
        repeats=repeats,
        encode_ms_median=_median_ms(enc_times),
        decode_ms_median=_median_ms(dec_times),
        encode_docs_per_s=n / max(enc_s, 1e-9),
        encode_chars_per_s=n_chars / max(enc_s, 1e-9),
        decode_docs_per_s=n / max(dec_s, 1e-9),
        decode_chars_per_s=n_chars / max(dec_s, 1e-9),
    )


# --------------------------------------------------------------------------- #
# Full report
# --------------------------------------------------------------------------- #

def run_full_benchmark(
    tokenizer: Tokenizer,
    tokenizer_path: str | Path,
    eval_records: Iterable[str] | None = None,
    *,
    speed_replicas: int = 256,
    repeats: int = 3,
    include_rare_token_analysis: bool = True,
) -> BenchmarkReport:
    """Run the full benchmark suite and return a structured report."""
    sample_records = list(SAMPLE_TEXTS.values())
    records_for_compression = list(eval_records) if eval_records is not None else sample_records

    compression: CompressionStats = compute_compression(tokenizer, records_for_compression)

    per_sample: dict[str, dict] = {}
    for name, text in SAMPLE_TEXTS.items():
        rt = encode_decode_roundtrip(tokenizer, text)
        per_sample[name] = {
            "n_chars": len(text),
            "n_bytes": len(text.encode("utf-8")),
            "n_tokens": len(rt.token_ids),
            "chars_per_token": round(len(text) / max(len(rt.token_ids), 1), 4),
            "bytes_per_token": round(
                len(text.encode("utf-8")) / max(len(rt.token_ids), 1), 4,
            ),
            "roundtrip_exact": rt.exact,
        }

    speed_results: list[SpeedResult] = []
    for name, text in SAMPLE_TEXTS.items():
        speed_results.append(
            benchmark_speed(tokenizer, name, [text] * speed_replicas, repeats=repeats)
        )

    extras: dict = {
        "unk_analysis": analyze_unknown_tokens(tokenizer, sample_records),
    }
    if include_rare_token_analysis:
        extras["rare_analysis"] = analyze_rare_tokens(
            tokenizer, sample_records,
        ).as_dict()

    return BenchmarkReport(
        tokenizer_path=str(tokenizer_path),
        vocab_size=tokenizer.get_vocab_size(),
        compression=compression.as_dict(),
        per_sample=per_sample,
        speed=speed_results,
        token_length_histogram=token_length_histogram(tokenizer),
        vocab_inspection=inspect_vocabulary(tokenizer),
        extras=extras,
    )


# --------------------------------------------------------------------------- #
# Pretty printing
# --------------------------------------------------------------------------- #

def print_report(report: BenchmarkReport) -> None:
    """Human-friendly tabular dump of the benchmark report."""
    bar = "=" * 78
    sub = "-" * 78
    print(bar)
    print(f"Tokenizer:   {report.tokenizer_path}")
    print(f"Vocab size:  {report.vocab_size:,}")
    print(sub)

    print("Compression on evaluation records:")
    for k, v in report.compression.items():
        print(f"  {k:<22} {v}")
    print(sub)

    print(f"{'Sample':<22}{'chars':>10}{'bytes':>10}{'tokens':>10}"
          f"{'c/t':>8}{'b/t':>8}{'round':>8}")
    for name, m in report.per_sample.items():
        print(f"{name:<22}{m['n_chars']:>10}{m['n_bytes']:>10}"
              f"{m['n_tokens']:>10}{m['chars_per_token']:>8.2f}"
              f"{m['bytes_per_token']:>8.2f}"
              f"{'OK' if m['roundtrip_exact'] else 'FAIL':>8}")
    print(sub)

    print(f"{'Sample':<22}{'docs/s enc':>14}{'chars/s enc':>16}"
          f"{'docs/s dec':>14}{'chars/s dec':>16}")
    for s in report.speed:
        print(f"{s.name:<22}{s.encode_docs_per_s:>14,.0f}"
              f"{s.encode_chars_per_s:>16,.0f}"
              f"{s.decode_docs_per_s:>14,.0f}"
              f"{s.decode_chars_per_s:>16,.0f}")
    print(sub)

    unk = report.extras.get("unk_analysis", {})
    if unk:
        print(f"UNK fraction: {unk.get('unk_fraction', 0):.6f} "
              f"({unk.get('unk_count', 0)} / {unk.get('checked_tokens', 0)})")
    rare = report.extras.get("rare_analysis", {})
    if rare:
        print(f"Vocab coverage on sample suite: {rare.get('coverage', 0):.2%}"
              f"  | unused: {rare.get('n_unused', 0)}"
              f"  | rare (<= {rare.get('rare_threshold', 0)}): {rare.get('n_rare', 0)}")
    print(bar)
