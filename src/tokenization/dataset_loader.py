"""Streaming corpus loader for tokenizer training.

Why streaming?
--------------
HuggingFace's `Tokenizer.train_from_iterator` consumes any Python iterator and
internally batches records onto a Rust-side thread pool. By yielding one record
at a time (rather than materialising the corpus in memory), we keep peak RSS
flat regardless of corpus size — important for the multi-GB regime this
project is designed for.

Why minimal cleaning?
---------------------
This is a *code* tokenizer. Aggressive normalisation (lowercasing, punctuation
stripping, whitespace collapsing) would destroy syntactically meaningful tokens
and is therefore avoided. We only:

  * drop empty / whitespace-only lines (no informational content);
  * drop lines that the codec replaced with U+FFFD (the input was already
    corrupted on disk; including it would teach the model garbage);
  * strip embedded NULs (some web-scraped corpora contain them and they
    confuse downstream tools).

Performance notes
-----------------
* 1 MiB buffered reads minimise syscalls on spinning disks / network mounts.
* `.gz` and `.zst` are decoded on the fly; the bottleneck for HF tokenizers
  is BPE merging on the Rust side, so on-the-fly decode is typically free.
* The iterator is single-producer to avoid GIL contention with the Rust
  worker threads. If your corpus is on slow storage, pre-shard it onto a
  fast local SSD instead of trying to parallelise the producer.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from collections import deque
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".txt", ".md", ".rst",
    ".py", ".js", ".ts", ".java", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".go", ".rs", ".rb", ".sh", ".ps1", ".scala", ".kt",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".sql",
    ".log", ".csv", ".tsv",
})

_WHITESPACE_ONLY = re.compile(r"^\s*$")
_NULL_BYTES = re.compile(r"\x00+")
_REPLACEMENT_CHAR = "�"


# --------------------------------------------------------------------------- #
# Filesystem walk
# --------------------------------------------------------------------------- #

def iter_text_files(
    root: str | Path,
    extensions: Sequence[str] | None = None,
    follow_symlinks: bool = False,
) -> Iterator[Path]:
    """Recursively yield text files under *root* with a known extension.

    Uses `os.walk` (rather than `Path.rglob`) because it is materially faster
    on large trees: a single `readdir` per directory, no per-file `stat`.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Corpus root does not exist: {root}")
    allowed = {e.lower() for e in (extensions or _SUPPORTED_EXTENSIONS)}
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            # Transparently honour .gz / .zst — strip and re-check.
            if ext in (".gz", ".zst"):
                inner_ext = os.path.splitext(fn[: -len(ext)])[1].lower()
                if inner_ext in allowed:
                    yield Path(dirpath) / fn
            elif ext in allowed:
                yield Path(dirpath) / fn


# --------------------------------------------------------------------------- #
# Transparent (de)compression
# --------------------------------------------------------------------------- #

def _open_text(path: Path) -> io.TextIOBase:
    """Open .txt / .gz / .zst transparently as a text stream (UTF-8, replace)."""
    suffix = path.suffix.lower()
    if suffix == ".gz":
        import gzip
        return io.TextIOWrapper(
            gzip.open(path, "rb"),
            encoding="utf-8", errors="replace", newline="",
        )
    if suffix == ".zst":
        try:
            import zstandard as zstd  # type: ignore[import-not-found]
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "Reading .zst files requires the `zstandard` package."
            ) from e
        dctx = zstd.ZstdDecompressor()
        return io.TextIOWrapper(
            dctx.stream_reader(open(path, "rb")),
            encoding="utf-8", errors="replace", newline="",
        )
    return open(
        path, "r",
        encoding="utf-8", errors="replace",
        buffering=1024 * 1024,  # 1 MiB
        newline="",
    )


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #

def clean_line(
    line: str,
    *,
    min_chars: int = 1,
    max_chars: int = 1_000_000,
    drop_replacement_char: bool = True,
) -> str | None:
    """Light per-line filter. Returns None to drop the line.

    The thresholds default to "essentially anything goes" — they exist as
    knobs for corpora that contain pathological lines (e.g. minified JS that
    is megabytes on a single line and that would distort BPE statistics).
    """
    if not line:
        return None
    if _WHITESPACE_ONLY.match(line):
        return None
    line = _NULL_BYTES.sub("", line)
    if drop_replacement_char and _REPLACEMENT_CHAR in line:
        return None
    n = len(line)
    if n < min_chars or n > max_chars:
        return None
    return line.rstrip("\n")


# --------------------------------------------------------------------------- #
# JSONL handling
# --------------------------------------------------------------------------- #

def _iter_jsonl_records(fp: io.TextIOBase, text_field: str) -> Iterator[str]:
    """Yield `text_field` strings from a JSONL stream, tolerating bad lines."""
    for line in fp:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            v = obj.get(text_field)
            if isinstance(v, str) and v:
                yield v


# --------------------------------------------------------------------------- #
# Streaming corpus
# --------------------------------------------------------------------------- #

class StreamingTextCorpus:
    """Iterable yielding text records from a list of paths or directories.

    Built to be the argument of `Tokenizer.train_from_iterator`. Holds no
    state beyond the path list — iteration is lazy and one-shot per `iter()`.
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        jsonl_text_field: str = "text",
        cleaner: Callable[[str], str | None] | None = clean_line,
        max_records: int | None = None,
        chunk_size: int = 1,
        extensions: Sequence[str] | None = None,
    ) -> None:
        if not paths:
            raise ValueError("At least one corpus path is required.")
        self.paths: list[Path] = [Path(p) for p in paths]
        self.jsonl_text_field = jsonl_text_field
        self.cleaner = cleaner
        self.max_records = max_records
        self.chunk_size = max(1, chunk_size)
        self.extensions = extensions

    # ----------------------------------------------------- public iteration
    def __iter__(self) -> Iterator[str]:
        emitted = 0
        for path in self._expand_paths():
            try:
                for record in self._iter_file(path):
                    if self.cleaner is not None:
                        cleaned = self.cleaner(record)
                        if cleaned is None:
                            continue
                        record = cleaned
                    yield record
                    emitted += 1
                    if self.max_records is not None and emitted >= self.max_records:
                        return
            except OSError as exc:
                logger.warning("I/O error on %s: %s — skipping", path, exc)
            except Exception as exc:  # noqa: BLE001
                # We deliberately swallow per-file errors so a single bad file
                # does not abort a multi-hour training run.
                logger.warning("Skipping %s due to error: %s", path, exc)

    # ----------------------------------------------------- helpers
    def _expand_paths(self) -> Iterator[Path]:
        for p in self.paths:
            if p.is_dir():
                yield from iter_text_files(p, extensions=self.extensions)
            elif p.is_file():
                yield p
            else:
                logger.warning("Path does not exist: %s", p)

    def _iter_file(self, path: Path) -> Iterator[str]:
        # Strip a compression suffix to look at the inner extension.
        suffixes = [s.lower() for s in path.suffixes]
        inner = suffixes[-2] if (suffixes and suffixes[-1] in (".gz", ".zst")
                                 and len(suffixes) >= 2) else (suffixes[-1] if suffixes else "")
        with _open_text(path) as fp:
            if inner in (".jsonl", ".json"):
                yield from _iter_jsonl_records(fp, self.jsonl_text_field)
                return
            if self.chunk_size == 1:
                yield from fp
                return
            buf: list[str] = []
            for line in fp:
                buf.append(line)
                if len(buf) >= self.chunk_size:
                    yield "".join(buf)
                    buf.clear()
            if buf:
                yield "".join(buf)

    # ----------------------------------------------------- diagnostics
    def count_bytes(self) -> int:
        """Approximate total on-disk byte size of the corpus (no decompression)."""
        total = 0
        for path in self._expand_paths():
            try:
                total += path.stat().st_size
            except OSError:
                pass
        return total

    def count_files(self) -> int:
        return sum(1 for _ in self._expand_paths())


# --------------------------------------------------------------------------- #
# Streaming dedup
# --------------------------------------------------------------------------- #

def deduplicate_lines(
    records: Iterable[str], *, capacity: int = 5_000_000,
) -> Iterator[str]:
    """Streaming near-duplicate filter using a bounded FIFO hash set.

    Memory is O(`capacity`) hashes (~80 MB at 5M entries). Exact dedup is
    guaranteed within any window of `capacity` consecutive unique records.
    Good enough for tokenizer training, where we only need rough decorrelation
    of the BPE merge statistics.
    """
    seen: set[int] = set()
    order: deque[int] = deque()
    for r in records:
        h = hash(r)
        if h in seen:
            continue
        seen.add(h)
        order.append(h)
        if len(order) > capacity:
            old = order.popleft()
            seen.discard(old)
        yield r
