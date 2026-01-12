"""Benchmark the trained tokenizer(s) against the crawled Wikipedia corpus.

Loads Wikipedia articles from data/wiki-en/ (or a custom path) via
StreamingTextCorpus, runs run_full_benchmark() with them as the eval
corpus, and writes reports to artifacts/.

Usage examples
--------------
  python scripts/bench_tokenizer_wiki.py
  python scripts/bench_tokenizer_wiki.py --tokenizer artifacts/tokenizer-32k
  python scripts/bench_tokenizer_wiki.py --data data/wiki-pl --lang pl
  python scripts/bench_tokenizer_wiki.py --max-articles 500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Resolve the repo root so imports work regardless of cwd.
_REPO = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO))

from src.tokenization.benchmark import (
    BenchmarkReport,
    SpeedResult,
    benchmark_speed,
    print_report,
    run_full_benchmark,
)
from src.tokenization.dataset_loader import StreamingTextCorpus
from src.tokenization.tokenizer_utils import (
    CompressionStats,
    compute_compression,
    encode_decode_roundtrip,
    load_tokenizer,
)


# --------------------------------------------------------------------------- #
# Wikipedia-specific per-article samples
# --------------------------------------------------------------------------- #

def _load_sample_articles(
    data_dir: Path,
    n: int = 5,
    min_chars: int = 300,
) -> list[dict]:
    """Return up to *n* representative articles from the JSONL corpus."""
    articles: list[dict] = []
    for path in sorted(data_dir.glob("wiki_*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get("text", "").strip()
                if len(text) >= min_chars:
                    articles.append(obj)
                if len(articles) >= n:
                    return articles
    return articles


# --------------------------------------------------------------------------- #
# Report extension: Wikipedia-specific section
# --------------------------------------------------------------------------- #

def _wiki_per_article_stats(tokenizer, articles: list[dict]) -> dict[str, dict]:
    """Per-article breakdown mirroring benchmark.py's per_sample format."""
    results: dict[str, dict] = {}
    for art in articles:
        text = art["text"]
        key = art["title"][:40]
        rt = encode_decode_roundtrip(tokenizer, text)
        results[key] = {
            "n_chars": len(text),
            "n_bytes": len(text.encode("utf-8")),
            "n_tokens": len(rt.token_ids),
            "chars_per_token": round(len(text) / max(len(rt.token_ids), 1), 4),
            "bytes_per_token": round(
                len(text.encode("utf-8")) / max(len(rt.token_ids), 1), 4,
            ),
            "roundtrip_exact": rt.exact,
        }
    return results


# --------------------------------------------------------------------------- #
# Pretty print helpers
# --------------------------------------------------------------------------- #

def _print_wiki_section(
    tokenizer_label: str,
    wiki_compression: dict,
    wiki_per_article: dict[str, dict],
    wiki_speed: SpeedResult,
) -> None:
    bar = "=" * 78
    sub = "-" * 78
    print(f"\n{bar}")
    print(f"Wikipedia section  --  {tokenizer_label}")
    print(sub)
    print("Compression on Wikipedia eval corpus:")
    for k, v in wiki_compression.items():
        print(f"  {k:<22} {v}")
    print(sub)
    print(f"{'Article':<42}{'chars':>8}{'tokens':>8}{'c/t':>7}{'b/t':>7}{'round':>7}")
    for title, m in wiki_per_article.items():
        print(f"{title:<42}{m['n_chars']:>8}{m['n_tokens']:>8}"
              f"{m['chars_per_token']:>7.2f}{m['bytes_per_token']:>7.2f}"
              f"{'OK' if m['roundtrip_exact'] else 'FAIL':>7}")
    print(sub)
    print(
        f"Wikipedia speed:  "
        f"encode {wiki_speed.encode_chars_per_s:,.0f} chars/s  |  "
        f"decode {wiki_speed.decode_chars_per_s:,.0f} chars/s  "
        f"(median of {wiki_speed.repeats} runs, {wiki_speed.n_documents} docs)"
    )
    print(bar)


def _print_comparison_table(reports: list[tuple[str, BenchmarkReport]]) -> None:
    """Side-by-side bytes/token across all tokenizers."""
    if len(reports) < 2:
        return
    bar = "=" * 78
    sub = "-" * 78
    print(f"\n{bar}")
    print("Comparison: bytes/token across tokenizers")
    print(sub)
    col = 16
    header = f"{'Sample':<22}" + "".join(f"{lbl[:col]:>{col}}" for lbl, _ in reports)
    print(header)
    # gather all sample names
    all_samples = list(reports[0][1].per_sample.keys())
    for name in all_samples:
        row = f"{name:<22}"
        for _, rep in reports:
            bpt = rep.per_sample.get(name, {}).get("bytes_per_token", 0.0)
            row += f"{bpt:>{col}.3f}"
        print(row)
    print(sub)
    for lbl, rep in reports:
        cpt = rep.compression.get("chars_per_token", 0)
        bpt = rep.compression.get("bytes_per_token", 0)
        print(f"{lbl}: compression corpus: {cpt:.4f} chars/token, {bpt:.4f} bytes/token")
    print(bar)


# --------------------------------------------------------------------------- #
# Main benchmark logic
# --------------------------------------------------------------------------- #

def run_wiki_benchmark(
    tokenizer_path: Path,
    data_dir: Path,
    max_articles: int | None,
    report_path: Path,
) -> tuple[BenchmarkReport, dict]:
    """Run full benchmark + Wikipedia extension for one tokenizer.

    Returns (BenchmarkReport, wiki_extras_dict).
    """
    print(f"\nLoading tokenizer: {tokenizer_path}")
    tokenizer = load_tokenizer(tokenizer_path)

    # Load eval corpus from Wikipedia JSONL files.
    corpus = StreamingTextCorpus(
        [data_dir],
        jsonl_text_field="text",
        max_records=max_articles,
    )
    n_files = corpus.count_files()
    if n_files == 0:
        print(f"ERROR: no JSONL files found in {data_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Wikipedia corpus: {n_files} shard(s) in {data_dir}")

    # Materialise eval records once (they're small enough).
    eval_records = list(corpus)
    print(f"  Loaded {len(eval_records)} articles "
          f"({sum(len(r) for r in eval_records):,} chars)")

    # Standard benchmark with Wikipedia as eval corpus.
    print("Running full benchmark suite...")
    report = run_full_benchmark(
        tokenizer,
        tokenizer_path,
        eval_records=eval_records,
        speed_replicas=min(256, len(eval_records)),
    )

    # --- Wikipedia extension ---
    sample_articles = _load_sample_articles(data_dir, n=8, min_chars=300)
    wiki_per_article = _wiki_per_article_stats(tokenizer, sample_articles)
    wiki_speed = benchmark_speed(
        tokenizer,
        "wikipedia",
        eval_records[:min(256, len(eval_records))],
        repeats=3,
    )
    wiki_compression = compute_compression(tokenizer, eval_records).as_dict()

    wiki_extras = {
        "wiki_corpus": {
            "n_articles": len(eval_records),
            "n_chars": sum(len(r) for r in eval_records),
            "source_dir": str(data_dir),
        },
        "wiki_compression": wiki_compression,
        "wiki_per_article": wiki_per_article,
        "wiki_speed": wiki_speed.__dict__,
    }
    report.extras.update(wiki_extras)

    # Save.
    report.save(report_path)
    print(f"Saved report -> {report_path}")

    return report, wiki_extras


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--tokenizer", "-t",
        nargs="+",
        metavar="DIR",
        help=(
            "One or more tokenizer directories (default: all under artifacts/ "
            "that contain tokenizer.json)"
        ),
    )
    p.add_argument(
        "--data", "-d",
        default=None,
        metavar="DIR",
        help="Wikipedia JSONL directory (default: data/wiki-en)",
    )
    p.add_argument(
        "--max-articles", "-n",
        type=int,
        default=None,
        metavar="N",
        help="Cap the number of articles used for eval (default: all)",
    )
    p.add_argument(
        "--output-dir", "-o",
        default=None,
        metavar="DIR",
        help="Where to write report JSON files (default: artifacts/)",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    data_dir = Path(args.data) if args.data else _REPO / "data" / "wiki-en"
    output_dir = Path(args.output_dir) if args.output_dir else _REPO / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover tokenizers.
    if args.tokenizer:
        tokenizer_paths = [Path(t) for t in args.tokenizer]
    else:
        tokenizer_paths = sorted(
            p.parent for p in (_REPO / "artifacts").glob("*/tokenizer.json")
        )
    if not tokenizer_paths:
        print("No tokenizers found. Pass --tokenizer <dir> or train one first.", file=sys.stderr)
        sys.exit(1)

    print(f"Tokenizers found: {[str(p) for p in tokenizer_paths]}")
    print(f"Wikipedia data:   {data_dir}")

    all_reports: list[tuple[str, BenchmarkReport]] = []
    for tok_path in tokenizer_paths:
        label = tok_path.name
        report_path = output_dir / f"bench-wiki-{label}.json"

        report, wiki_extras = run_wiki_benchmark(
            tok_path,
            data_dir,
            max_articles=args.max_articles,
            report_path=report_path,
        )

        print_report(report)
        _print_wiki_section(
            label,
            wiki_extras["wiki_compression"],
            wiki_extras["wiki_per_article"],
            SpeedResult(**wiki_extras["wiki_speed"]),
        )
        all_reports.append((label, report))

    if len(all_reports) > 1:
        _print_comparison_table(all_reports)


if __name__ == "__main__":
    main()
