"""Byte-level BPE tokenizer trainer for pocket-GPT.

Why byte-level BPE for a code-aware model?
------------------------------------------
1. **No OOV, ever.** The ByteLevel pre-tokenizer maps every UTF-8 byte (0-255)
   to a fixed printable character; the trainer is seeded with all 256 of them
   as the initial alphabet. Result: the tokenizer can represent any string —
   English, code, Mandarin, emoji, binary blobs — and `<|unk|>` is unreachable
   by construction. Critical for code models, which constantly see exotic
   identifiers, escape sequences, and embedded data.

2. **Reversible.** With a matching ByteLevel decoder, encode→decode is bit
   exact. Source files round-trip without losing whitespace or punctuation,
   which is what you need for code generation: any whitespace corruption
   breaks Python; any quote loss breaks JSON.

3. **Language- and corpus-neutral.** Word-level / SentencePiece tokenizers
   require choosing language-specific normalisation up front. Byte-level BPE
   does not; merges arise purely from data frequency, so the same pipeline
   handles multilingual text and multiple programming languages uniformly.

Tradeoffs
---------
* Compression on heavy non-ASCII text is slightly worse than for a tokenizer
  with a unicode-aware alphabet (e.g. SentencePiece), because each non-ASCII
  codepoint starts life as 2-4 base tokens before merges absorb them. For a
  primarily English+code corpus this is a non-issue.
* The vocabulary is "ugly" when inspected: tokens like `Ġfunction` or
  `ĠĠĠĠdef` are normal — `Ġ` is the ByteLevel encoding of a space, `ĠĠĠĠ` is
  four spaces (very common in Python source!). `tokenizer_utils.format_token_for_display`
  exists to render these readably.

Why these defaults?
-------------------
* `vocab_size = 32_000`: a strong sweet spot for a "miniature" GPT. Big enough
  that 4-space indentation, common identifiers, and frequent code idioms get
  merged into single tokens (driving up bytes/token); small enough that the
  output embedding matrix and final softmax stay cheap.
* `min_frequency = 2`: prevents one-off typos / hash-strings from polluting
  the merge list, but is permissive enough not to starve rare-but-real tokens
  like obscure stdlib symbols.
* `add_prefix_space = False`: matches GPT-2; avoids silently injecting a
  leading space when encoding code.
* `normalization = "NFC"`: harmonises canonical-equivalent forms (e.g. "é" =
  e + combining-acute) without lossy collapses. Disable with `--normalization none`
  if you need bit-for-bit GPT-2 behaviour.

Usage
-----
    python -m src.tokenization.train_tokenizer \\
        --corpus /data/the-stack /data/wikipedia-en \\
        --output ./artifacts/tokenizer-32k \\
        --vocab-size 32000 --min-frequency 2 \\
        --dedup --benchmark --report ./artifacts/bench.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from tokenizers import (
    Tokenizer,
    decoders,
    normalizers,
    pre_tokenizers,
    processors,
)
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from .benchmark import print_report, run_full_benchmark
from .config import TokenizerConfig
from .dataset_loader import StreamingTextCorpus, deduplicate_lines
from .tokenizer_utils import load_tokenizer, save_tokenizer

logger = logging.getLogger("pocket_gpt.tokenizer")


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #

def build_tokenizer(config: TokenizerConfig) -> tuple[Tokenizer, BpeTrainer]:
    """Construct an untrained byte-level BPE tokenizer plus its trainer.

    Key invariants enforced here:

      * `unk_token=None` on the BPE model — byte-level cannot produce UNKs,
        so reserving a model-level UNK slot would just waste an ID. The
        `<|unk|>` special token added by the trainer is purely symbolic
        (it exists so downstream tools that *assume* an UNK ID don't crash).
      * `initial_alphabet=ByteLevel.alphabet()` — this is the line that
        guarantees the "no OOV" property. Removing it would silently break
        the byte-level invariant on rare bytes.
      * Decoder is `ByteLevel()` with default args, matching the
        pre-tokenizer; this is what makes encode↔decode reversible.
      * Post-processor `ByteLevel(trim_offsets=False)`: keeps offsets
        accurate for downstream NER / span-tagging tasks. Set to True only
        if you specifically want offsets to ignore the leading-space marker.
    """
    bpe = BPE(unk_token=None, fuse_unk=False)
    tokenizer = Tokenizer(bpe)

    if config.normalization == "NFC":
        tokenizer.normalizer = normalizers.NFC()
    elif config.normalization == "NFKC":
        tokenizer.normalizer = normalizers.NFKC()
    # else: leave unset (closest to GPT-2's behaviour).

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=config.add_prefix_space,
        # GPT-2's splitting regex: isolates whitespace runs, contractions,
        # numbers, and letter sequences. Without it, BPE would over-merge
        # across word boundaries and produce a worse vocabulary.
        use_regex=True,
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer_kwargs: dict = dict(
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        special_tokens=list(config.special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=config.show_progress,
    )
    if config.end_of_word_suffix is not None:
        trainer_kwargs["end_of_word_suffix"] = config.end_of_word_suffix
    trainer = BpeTrainer(**trainer_kwargs)
    return tokenizer, trainer


# --------------------------------------------------------------------------- #
# Training entry point
# --------------------------------------------------------------------------- #

def _record_iterator_with_progress(
    corpus: Iterable[str],
    *,
    use_tqdm: bool,
    total: int | None,
    log_every: int = 250_000,
) -> Iterator[str]:
    """Wrap the corpus iterator with progress logging.

    We intentionally avoid tqdm by default: HuggingFace tokenizers already
    prints its own well-tuned progress bar, and stacking a second one
    produces flickering output. The fallback is a periodic INFO log.
    """
    if use_tqdm:
        try:
            from tqdm.auto import tqdm  # type: ignore[import-not-found]
            yield from tqdm(
                corpus, total=total, desc="Streaming corpus",
                unit="rec", unit_scale=True, dynamic_ncols=True,
            )
            return
        except ImportError:
            logger.info("tqdm not installed; falling back to log-based progress.")

    n = 0
    for r in corpus:
        n += 1
        if n % log_every == 0:
            logger.info("Streamed %s records...", f"{n:,}")
        yield r


def train(
    config: TokenizerConfig,
    corpus_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    dedup: bool = False,
    max_records: int | None = None,
    show_iterator_progress: bool = False,
    jsonl_text_field: str = "text",
) -> Path:
    """Train and persist a byte-level BPE tokenizer.

    Returns the path to the saved `tokenizer.json`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Building tokenizer (vocab=%d, min_freq=%d, normalization=%s, add_prefix_space=%s)",
        config.vocab_size,
        config.min_frequency,
        config.normalization,
        config.add_prefix_space,
    )
    tokenizer, trainer = build_tokenizer(config)

    corpus = StreamingTextCorpus(
        corpus_paths,
        max_records=max_records,
        jsonl_text_field=jsonl_text_field,
    )
    n_files = corpus.count_files()
    n_bytes = corpus.count_bytes()
    if n_files == 0:
        raise RuntimeError(
            "No input files found. Check --corpus paths and supported extensions."
        )
    logger.info(
        "Corpus: %d source files, ~%.2f GiB on disk",
        n_files, n_bytes / (1024 ** 3),
    )

    if dedup:
        logger.info("Streaming deduplication enabled.")
        records_iterable: _IterableFromIter | StreamingTextCorpus = _IterableFromIter(
            deduplicate_lines(iter(corpus))
        )
    else:
        records_iterable = corpus

    records = _record_iterator_with_progress(
        records_iterable,
        use_tqdm=show_iterator_progress,
        total=max_records,
    )

    logger.info(
        "Training... (HF tokenizers uses all available CPU cores via Rust thread pool)"
    )
    # `length` is a hint used by HF's progress bar; safe to pass None.
    tokenizer.train_from_iterator(records, trainer=trainer, length=max_records)

    out = save_tokenizer(tokenizer, output_dir)
    config.save(output_dir / "tokenizer_config.json")
    logger.info("Saved tokenizer to %s", out)
    logger.info("Final vocab size: %d", tokenizer.get_vocab_size())
    return out


class _IterableFromIter:
    """Tiny adapter that re-makes a one-shot iterator look iterable.

    `_record_iterator_with_progress` expects something iterable; after we
    apply `deduplicate_lines` we have a generator. Wrapping it lets the
    progress helper treat it uniformly.
    """

    def __init__(self, it: Iterator[str]):
        self._it = it

    def __iter__(self) -> Iterator[str]:
        return self._it


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="train_tokenizer",
        description="Train a byte-level BPE tokenizer for pocket-GPT.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--corpus", nargs="+", required=True,
        help="One or more files or directories. Directories are walked "
             "recursively for files with known text extensions.",
    )
    p.add_argument(
        "--output", "-o", required=True,
        help="Directory to write tokenizer.json and tokenizer_config.json.",
    )
    p.add_argument("--vocab-size", type=int, default=32_000)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument(
        "--jsonl-text-field", default="text",
        help="Field name to extract from JSONL/.json records (default: 'text').",
    )
    p.add_argument(
        "--normalization", choices=["NFC", "NFKC", "none"], default="NFC",
        help="Unicode normalization. 'none' = pure GPT-2 behaviour.",
    )
    p.add_argument(
        "--add-prefix-space", action="store_true",
        help="Insert a leading space when encoding. NOT recommended for code.",
    )
    p.add_argument(
        "--dedup", action="store_true",
        help="Streaming exact-line deduplication (FIFO hash window).",
    )
    p.add_argument(
        "--max-records", type=int, default=None,
        help="Cap the number of records consumed (handy for quick iterations).",
    )
    p.add_argument(
        "--no-progress", action="store_true",
        help="Disable HuggingFace's progress bar.",
    )
    p.add_argument(
        "--show-iterator-progress", action="store_true",
        help="Also show a tqdm bar on the producer side (requires tqdm).",
    )
    p.add_argument(
        "--benchmark", action="store_true",
        help="Run the benchmark suite immediately after training.",
    )
    p.add_argument(
        "--report", type=str, default=None,
        help="Write the benchmark report JSON to this path (implies --benchmark).",
    )
    p.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p.parse_args(argv)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    _configure_logging(args.log_level)

    cfg = TokenizerConfig(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        normalization=None if args.normalization == "none" else args.normalization,
        add_prefix_space=args.add_prefix_space,
        show_progress=not args.no_progress,
    )

    try:
        tok_path = train(
            cfg,
            args.corpus,
            args.output,
            dedup=args.dedup,
            max_records=args.max_records,
            show_iterator_progress=args.show_iterator_progress,
            jsonl_text_field=args.jsonl_text_field,
        )
    except KeyboardInterrupt:
        logger.warning("Interrupted by user; partial state was not saved.")
        return 130
    except Exception:
        logger.exception("Tokenizer training failed.")
        return 1

    if args.benchmark or args.report:
        logger.info("Running benchmark suite...")
        tok = load_tokenizer(tok_path)
        report = run_full_benchmark(tok, tok_path)
        print_report(report)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            report.save(args.report)
            logger.info("Wrote benchmark report to %s", args.report)

    return 0


if __name__ == "__main__":
    sys.exit(main())
