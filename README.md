# PROJECT STILL IN PROGRESS !
# CURRENTLY TOKENIZER IS 100% READY
# NOT LM TRAINED YET




# pocket-GPT

A compact GPT-style language model built from scratch.

## Table of Contents

- [Project Structure](#project-structure)
- [Setup](#setup)
- [Data Collection](#data-collection)
- [Tokenizer](#tokenizer)
  - [Training](#training)
  - [Benchmarks](#benchmarks)
  - [Python API](#python-api)
- [Scripts Reference](#scripts-reference)

---

## Project Structure

```
pocket-GPT/
├── src/
│   ├── model/              # Model architecture (transformer blocks, attention, embeddings)
│   ├── training/           # Training loop, optimizer, scheduler, checkpointing
│   ├── inference/          # Generation, sampling strategies (greedy, top-k, top-p)
│   ├── tokenization/
│   │   ├── config.py           # TokenizerConfig dataclass
│   │   ├── tokenizer_utils.py  # load/save, compression, roundtrip, histogram
│   │   ├── benchmark.py        # Full benchmark suite + report types
│   │   ├── dataset_loader.py   # StreamingTextCorpus, dedup, file walker
│   │   └── train_tokenizer.py  # CLI: train + benchmark
│   ├── serving/            # API server / inference endpoint
│   └── utils/              # Logging, metrics, helpers
│
├── scripts/
│   ├── crawl_wikipedia.py      # Wikipedia data crawler (configurable size)
│   └── bench_tokenizer_wiki.py # Benchmark tokenizer(s) on crawled Wikipedia data
│
├── configs/                # YAML/JSON config files for model & training runs
├── notebooks/              # Jupyter notebooks for experiments
├── tests/                  # Unit & integration tests
├── docker/                 # Dockerfile and docker-compose
├── benchmarks/             # Speed & quality benchmarks
│
├── artifacts/
│   ├── tokenizer-8k/           # Trained tokenizer (actual vocab: 5,637)
│   ├── tokenizer-32k/          # Trained tokenizer (vocab: 32,000)
│   ├── bench.json              # Benchmark report: tokenizer-8k on fixed sample suite
│   ├── bench-32k.json          # Benchmark report: tokenizer-32k on fixed sample suite
│   ├── bench-wiki-tokenizer-8k.json   # Benchmark report: tokenizer-8k on Wikipedia
│   └── bench-wiki-tokenizer-32k.json  # Benchmark report: tokenizer-32k on Wikipedia
│
└── data/
    ├── wiki-en/                # Wikipedia articles (JSONL, crawled by crawl_wikipedia.py)
    └── arxiv-metadata-oai-snapshot.json
```

---

## Setup

```bash
pip install -r requirements.txt
```

Required packages: `tokenizers` (HuggingFace). Optional: `tqdm` for progress bars, `zstandard` for `.zst` corpus files.

---

## Data Collection

### Wikipedia Crawler

Fetches random Wikipedia articles and writes them as JSONL to `data/wiki-<lang>/`.
Output format is compatible with `StreamingTextCorpus` (field: `text`).

```bash
# Collect 100 MB of English Wikipedia
python scripts/crawl_wikipedia.py --target-size 100MB

# Collect 1 GB with more parallel workers
python scripts/crawl_wikipedia.py --target-size 1GB --workers 8

# Polish Wikipedia, custom output directory
python scripts/crawl_wikipedia.py --target-size 500MB --lang pl --output data/wiki-pl

# Resume an interrupted crawl (skips already-fetched article IDs)
python scripts/crawl_wikipedia.py --target-size 1GB --resume
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--target-size` / `-s` | required | Corpus size: `100MB`, `1GB`, `512MiB`, or raw bytes |
| `--lang` / `-l` | `en` | Wikipedia language code |
| `--workers` / `-w` | `4` | Parallel HTTP workers |
| `--shard-size` | `128` | Max size per output `.jsonl` shard (MB) |
| `--output` / `-o` | `data/wiki-<lang>` | Output directory |
| `--resume` | off | Continue from existing output, skip fetched IDs |

**Output format** — each line of each `.jsonl` file is:

```json
{"id": 12345, "title": "Article Title", "url": "https://en.wikipedia.org/wiki/...", "text": "...", "fetched_at": "2026-05-13T..."}
```

Shards rotate every `--shard-size` MB. Crawl can be interrupted with `Ctrl+C` — the current batch is saved cleanly.

> **Note:** The crawler uses Wikipedia's public API with a 1 req/s rate limit (per API etiquette). Fetches article introductions (`exintro=true`, up to 20 articles per request). Respects `Retry-After` headers on 429 responses.

---

## Tokenizer

Byte-level BPE tokenizer. Key properties:
- **No OOV, ever** — initial alphabet covers all 256 bytes; `<|unk|>` is unreachable by construction.
- **Bit-exact roundtrip** — `encode → decode` is lossless for any UTF-8 input.
- **Code-aware** — `add_prefix_space=False`, GPT-2 splitting regex, NFC normalization by default.
- **FIM-ready** — special tokens `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>` at fixed low IDs for code infilling fine-tunes.

**Special tokens (IDs 0–9):**

| ID | Token | Role |
|---|---|---|
| 0 | `<\|pad\|>` | Padding |
| 1 | `<\|endoftext\|>` | BOS / EOS (autoregressive LM) |
| 2 | `<\|unk\|>` | Reserved; never emitted by byte-level BPE |
| 3 | `<\|fim_prefix\|>` | Fill-In-the-Middle: prefix span |
| 4 | `<\|fim_middle\|>` | FIM: middle (infill target) |
| 5 | `<\|fim_suffix\|>` | FIM: suffix span |
| 6 | `<\|fim_pad\|>` | FIM: padding |
| 7 | `<\|repo_name\|>` | Repo-level pretraining: repository marker |
| 8 | `<\|file_sep\|>` | Repo-level pretraining: file boundary |
| 9 | `<\|mask\|>` | Reserved for span-corruption / MLM objectives |

---

### Training

```bash
# Train a 32k tokenizer on local corpus
python -m src.tokenization.train_tokenizer \
    --corpus data/ \
    --output artifacts/tokenizer-32k \
    --vocab-size 32000 \
    --min-frequency 2 \
    --normalization NFC \
    --benchmark \
    --report artifacts/bench-32k.json

# Train on Wikipedia data, with deduplication
python -m src.tokenization.train_tokenizer \
    --corpus data/wiki-en \
    --output artifacts/tokenizer-wiki \
    --vocab-size 32000 \
    --dedup \
    --benchmark \
    --report artifacts/bench-wiki-train.json

# Quick iteration with capped records
python -m src.tokenization.train_tokenizer \
    --corpus data/ \
    --output artifacts/tokenizer-test \
    --vocab-size 8000 \
    --max-records 100000
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--corpus` | required | Files or directories (walked recursively for `.txt`, `.jsonl`, `.py`, etc.) |
| `--output` | required | Directory for `tokenizer.json` + `tokenizer_config.json` |
| `--vocab-size` | `32000` | Maximum vocabulary size |
| `--min-frequency` | `2` | Minimum BPE merge frequency |
| `--normalization` | `NFC` | Unicode normalization: `NFC`, `NFKC`, or `none` |
| `--add-prefix-space` | off | Insert leading space on encode (not recommended for code) |
| `--dedup` | off | Streaming exact-line deduplication (FIFO hash window, ~80 MB RAM) |
| `--max-records` | none | Cap records consumed (useful for quick iterations) |
| `--benchmark` | off | Run full benchmark suite after training |
| `--report PATH` | none | Save benchmark JSON to this path (implies `--benchmark`) |
| `--no-progress` | off | Disable HuggingFace's training progress bar |
| `--show-iterator-progress` | off | Show tqdm bar on the producer side (requires `tqdm`) |

---

### Benchmarks

#### Running benchmarks

```bash
# Benchmark all tokenizers in artifacts/ against Wikipedia data
python scripts/bench_tokenizer_wiki.py

# Benchmark a specific tokenizer, limit to 500 articles
python scripts/bench_tokenizer_wiki.py \
    --tokenizer artifacts/tokenizer-32k \
    --max-articles 500

# Use a different language / data directory
python scripts/bench_tokenizer_wiki.py \
    --data data/wiki-pl \
    --output-dir artifacts/

# Benchmark run during training (uses fixed SAMPLE_TEXTS suite)
python -m src.tokenization.train_tokenizer \
    --corpus data/ --output artifacts/tokenizer-32k \
    --benchmark --report artifacts/bench-32k.json
```

---

#### Results: tokenizer-32k (vocab 32,000)

**Compression — Wikipedia eval corpus** (6,448 articles, ~3 MB):

| Metric | Value |
|---|---|
| chars / token | **3.44** |
| bytes / token | **3.46** |
| tokens / KB | 295.7 |
| UNK fraction | 0.000000 |

**Compression — fixed sample suite** (8 domain samples):

| Sample | chars | tokens | bytes/token | roundtrip |
|---|---|---|---|---|
| english_technical | 322 | 56 | **5.75** | OK |
| stackoverflow_qa | 330 | 105 | 3.16 | OK |
| markdown | 211 | 87 | 2.43 | OK |
| sql | 242 | 105 | 2.30 | OK |
| yaml | 185 | 91 | 2.03 | OK |
| json | 184 | 89 | 2.07 | OK |
| python_code | 213 | 110 | 1.94 | OK |
| unicode_mix | 169 | 100 | 2.00 | OK |

**Speed** (median of 3 runs, 256 document batches):

| Sample | encode (chars/s) | decode (chars/s) |
|---|---|---|
| english_technical | 12,144,677 | 48,819,661 |
| python_code | 7,691,049 | 16,957,333 |
| json | 7,458,829 | 17,966,282 |
| sql | 8,184,965 | 19,980,649 |
| stackoverflow_qa | 10,148,113 | 26,205,099 |

**Token length distribution** (top buckets by count):

| Token length (bytes) | Count |
|---|---|
| 1 | 128 |
| 2 | 1,424 |
| 3 | 3,371 |
| 4 | 3,893 |
| 5 | 3,610 |
| 6 | 3,493 |
| 7–10 | ~11,321 |
| 11–21 | ~6,902 |

Longest token examples (ID 31975–31999): `elabor`, `Ġnatively`, `adversary`, `Ġelectronically`, `Ġheteroscedastic`, `Ġgyrokinetic`.

---

#### Results: tokenizer-8k (actual vocab 5,637)

**Compression — Wikipedia eval corpus** (6,448 articles, ~3 MB):

| Metric | Value |
|---|---|
| chars / token | **2.52** |
| bytes / token | **2.53** |
| tokens / KB | 404.1 |
| UNK fraction | 0.000000 |

**Compression — fixed sample suite** (8 domain samples):

| Sample | chars | tokens | bytes/token | roundtrip |
|---|---|---|---|---|
| english_technical | 322 | 103 | **3.13** | OK |
| stackoverflow_qa | 330 | 137 | 2.42 | OK |
| markdown | 211 | 115 | 1.83 | OK |
| sql | 242 | 130 | 1.86 | OK |
| yaml | 185 | 116 | 1.59 | OK |
| json | 184 | 121 | 1.52 | OK |
| python_code | 213 | 141 | 1.51 | OK |
| unicode_mix | 169 | 125 | 1.60 | OK |

---

#### Comparison: tokenizer-32k vs tokenizer-8k

| Sample | 32k (bytes/token) | 8k (bytes/token) | delta |
|---|---|---|---|
| english_technical | 5.75 | 3.13 | +2.62 |
| stackoverflow_qa | 3.16 | 2.42 | +0.74 |
| markdown | 2.43 | 1.83 | +0.60 |
| sql | 2.30 | 1.86 | +0.44 |
| yaml | 2.03 | 1.59 | +0.44 |
| json | 2.07 | 1.52 | +0.55 |
| python_code | 1.94 | 1.51 | +0.43 |
| unicode_mix | 2.00 | 1.60 | +0.40 |
| **Wikipedia corpus** | **3.46** | **2.53** | **+0.93** |

32k gives significantly better compression on natural-language text (+84% on English technical prose, +37% on Wikipedia) because the larger vocabulary creates longer multi-byte merges for common English words and phrases. For code-heavy workloads the gap narrows (~30–45%).

> For reference: GPT-2 (50k vocab) reaches ~4.0 bytes/token on English web text. tokenizer-32k at **3.46 bytes/token on Wikipedia** is competitive despite being trained on a mixed English+code corpus.

---

### Python API

```python
from src.tokenization import (
    load_tokenizer,
    encode_decode_roundtrip,
    TokenizerConfig,
    train,
)

# Load a trained tokenizer
tok = load_tokenizer("artifacts/tokenizer-32k")
print(tok.get_vocab_size())   # 32000

# Encode / decode
enc = tok.encode("The mortise and tenon joint")
print(enc.tokens)   # ['The', 'Ġmortise', 'Ġand', 'Ġtenon', 'Ġjoint']
print(enc.ids)      # [235, 3241, 274, ...]

decoded = tok.decode(enc.ids)
assert decoded == "The mortise and tenon joint"   # always exact

# Roundtrip helper (also checks exact match)
result = encode_decode_roundtrip(tok, "Hello world\n")
print(result.tokens)        # ['H', 'ello', 'Ġworld', 'Ċ']
print(result.exact)         # True

# Batch encode
encodings = tok.encode_batch(["first sentence", "second sentence"])
ids_list = [e.ids for e in encodings]

# Compute compression stats over a corpus
from src.tokenization.tokenizer_utils import compute_compression
from src.tokenization.dataset_loader import StreamingTextCorpus

corpus = StreamingTextCorpus(["data/wiki-en"], jsonl_text_field="text")
stats = compute_compression(tok, corpus)
print(f"{stats.bytes_per_token:.2f} bytes/token")

# Train programmatically
config = TokenizerConfig(vocab_size=32000, min_frequency=2, normalization="NFC")
train(config, corpus_paths=["data/wiki-en"], output_dir="artifacts/my-tokenizer")
```

**Interactive REPL:**

```python
python -c "
from src.tokenization import load_tokenizer, encode_decode_roundtrip
tok = load_tokenizer('artifacts/tokenizer-32k')
print('Vocab size:', tok.get_vocab_size())
while True:
    text = input('> ')
    r = encode_decode_roundtrip(tok, text)
    print('tokens:', r.tokens)
    print('ids:   ', r.token_ids)
    print('exact: ', r.exact)
"
```

---

## Scripts Reference

### `scripts/crawl_wikipedia.py`

Crawls random Wikipedia articles via the public API and writes JSONL to `data/`.

```
python scripts/crawl_wikipedia.py --target-size SIZE [options]

Required:
  --target-size, -s SIZE     e.g. 100MB, 1GB, 512MiB

Optional:
  --lang, -l LANG            Wikipedia language code (default: en)
  --workers, -w N            Parallel HTTP workers (default: 4)
  --shard-size MB            Max shard size in MB (default: 128)
  --output, -o DIR           Output directory (default: data/wiki-<lang>)
  --resume                   Continue from existing directory
```

### `scripts/bench_tokenizer_wiki.py`

Benchmarks one or more trained tokenizers against the crawled Wikipedia corpus.
Extends the standard benchmark suite with a Wikipedia-specific section:
compression on real article intros, per-article breakdown, and Wikipedia-specific
encode/decode throughput.

```
python scripts/bench_tokenizer_wiki.py [options]

Optional:
  --tokenizer, -t DIR [DIR ...]   Tokenizer directories (default: all in artifacts/)
  --data, -d DIR                  Wikipedia JSONL directory (default: data/wiki-en)
  --max-articles, -n N            Cap number of eval articles
  --output-dir, -o DIR            Where to write report JSONs (default: artifacts/)
```

Reports are saved as `artifacts/bench-wiki-<tokenizer-name>.json`.

### `src/tokenization/train_tokenizer.py`

Trains a byte-level BPE tokenizer and optionally benchmarks it.

```
python -m src.tokenization.train_tokenizer --corpus PATH [PATH ...] --output DIR [options]
```

See [Tokenizer Training](#training) for the full flag reference.
