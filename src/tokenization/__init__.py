"""pocket-GPT tokenization package.

Public surface:
    TokenizerConfig, DEFAULT_SPECIAL_TOKENS  -- configuration
    StreamingTextCorpus, deduplicate_lines   -- data ingestion
    build_tokenizer, train                   -- training
    load_tokenizer, save_tokenizer           -- I/O
    compute_compression, inspect_vocabulary,
    analyze_rare_tokens, analyze_unknown_tokens,
    encode_decode_roundtrip,
    token_length_histogram                   -- analysis
    run_full_benchmark, print_report,
    BenchmarkReport                          -- benchmarking
"""

from .config import (
    DEFAULT_MIN_FREQUENCY,
    DEFAULT_SPECIAL_TOKENS,
    DEFAULT_VOCAB_SIZE,
    TokenizerConfig,
)
from .dataset_loader import (
    StreamingTextCorpus,
    clean_line,
    deduplicate_lines,
    iter_text_files,
)
from .tokenizer_utils import (
    CompressionStats,
    RareTokenReport,
    RoundtripResult,
    analyze_rare_tokens,
    analyze_unknown_tokens,
    compute_compression,
    encode_decode_roundtrip,
    format_token_for_display,
    inspect_vocabulary,
    load_tokenizer,
    save_tokenizer,
    token_length_histogram,
)
from .benchmark import (
    SAMPLE_TEXTS,
    BenchmarkReport,
    SpeedResult,
    benchmark_speed,
    print_report,
    run_full_benchmark,
)
from .train_tokenizer import build_tokenizer, train

__all__ = [
    # config
    "TokenizerConfig", "DEFAULT_VOCAB_SIZE", "DEFAULT_MIN_FREQUENCY",
    "DEFAULT_SPECIAL_TOKENS",
    # data
    "StreamingTextCorpus", "deduplicate_lines", "iter_text_files", "clean_line",
    # training
    "build_tokenizer", "train",
    # I/O
    "load_tokenizer", "save_tokenizer",
    # analysis
    "CompressionStats", "RareTokenReport", "RoundtripResult",
    "compute_compression", "inspect_vocabulary", "token_length_histogram",
    "analyze_rare_tokens", "analyze_unknown_tokens", "encode_decode_roundtrip",
    "format_token_for_display",
    # benchmark
    "SAMPLE_TEXTS", "BenchmarkReport", "SpeedResult",
    "benchmark_speed", "run_full_benchmark", "print_report",
]
