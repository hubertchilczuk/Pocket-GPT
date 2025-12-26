"""Wikipedia random-article crawler.

Fetches random Wikipedia articles and writes them as JSONL to data/.
Output format matches StreamingTextCorpus expectations (field: "text").

Usage examples
--------------
  python scripts/crawl_wikipedia.py --target-size 100MB
  python scripts/crawl_wikipedia.py --target-size 1GB --lang pl --workers 8
  python scripts/crawl_wikipedia.py --target-size 500MB --output data/wiki-pl --lang pl
  python scripts/crawl_wikipedia.py --target-size 200MB --resume

Each output file is a .jsonl where every line is:
  {"id": int, "title": str, "url": str, "text": str, "fetched_at": str}
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
from typing import Iterator
from urllib.parse import quote
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

# Wikipedia API etiquette: ≤ 1 req/s per IP for anonymous clients.
# We use a simple token-bucket: each worker acquires before sending.
import threading

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# Wikipedia imposes a limit of 500 random titles per request (100 for anon).
# prop=extracts with exintro=true allows up to 20 pages per batch (exlimit max).
# Without exintro, the API silently lowers exlimit to 1 per batch (full-text limitation).
_RANDOM_BATCH = 20
_API_TIMEOUT = 30          # seconds per HTTP request
_RETRY_ATTEMPTS = 6
_RETRY_BACKOFF = 3.0       # seconds base, doubled on each retry

# Global rate limiter: minimum gap between consecutive HTTP requests.
# Wikipedia's API guidelines recommend ≤ 1 req/s for anonymous access.
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_AT: float = 0.0
_MIN_INTERVAL = 1.05       # seconds between requests (slightly over 1 s to be safe)

_USER_AGENT = (
    "pocket-gpt-crawler/1.0 "
    "(https://github.com/user/pocket-gpt; training data collection; "
    "chilczukhubert@gmail.com)"
)


# --------------------------------------------------------------------------- #
# Size parsing
# --------------------------------------------------------------------------- #

def parse_size(value: str) -> int:
    """Convert a human-readable size string to bytes.

    Accepts: 100MB, 1GB, 512MiB, 2GiB, 1073741824 (raw bytes).
    """
    value = value.strip().upper().replace("IB", "B").replace(" ", "")
    suffixes = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
    for suffix, multiplier in sorted(suffixes.items(), key=lambda x: -len(x[0])):
        if value.endswith(suffix):
            number = value[: -len(suffix)]
            try:
                return int(float(number) * multiplier)
            except ValueError:
                raise argparse.ArgumentTypeError(f"Cannot parse size: {value!r}")
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Cannot parse size: {value!r}")


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024


# --------------------------------------------------------------------------- #
# Wikipedia API helpers
# --------------------------------------------------------------------------- #

_BASE = "https://{lang}.wikipedia.org/w/api.php"


def _throttle() -> None:
    """Block until the global minimum inter-request interval has elapsed."""
    global _LAST_REQUEST_AT
    with _RATE_LOCK:
        now = time.monotonic()
        gap = now - _LAST_REQUEST_AT
        if gap < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - gap)
        _LAST_REQUEST_AT = time.monotonic()


def _get_json(url: str) -> dict:
    req = Request(url, headers={"User-Agent": _USER_AGENT})
    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        _throttle()
        try:
            with urlopen(req, timeout=_API_TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else _RETRY_BACKOFF * (2 ** attempt)
                log.warning("429 Too Many Requests — waiting %.1fs (attempt %d/%d)", wait, attempt, _RETRY_ATTEMPTS)
                time.sleep(wait)
                continue
            if attempt == _RETRY_ATTEMPTS:
                raise
            wait = _RETRY_BACKOFF * (2 ** (attempt - 1))
            log.warning("Request failed (%s), retrying in %.1fs...", exc, wait)
            time.sleep(wait)
        except (URLError, TimeoutError, OSError) as exc:
            if attempt == _RETRY_ATTEMPTS:
                raise
            wait = _RETRY_BACKOFF * (2 ** (attempt - 1))
            log.warning("Request failed (%s), retrying in %.1fs...", exc, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch_random_page_ids(lang: str, n: int = _RANDOM_BATCH) -> list[int]:
    """Return up to *n* random article page IDs."""
    url = (
        f"{_BASE.format(lang=lang)}?action=query&list=random"
        f"&rnnamespace=0&rnlimit={min(n, _RANDOM_BATCH)}&format=json"
    )
    data = _get_json(url)
    return [p["id"] for p in data["query"]["random"]]


def fetch_articles(lang: str, page_ids: list[int]) -> list[dict]:
    """Fetch plain-text intro extracts for a batch of up to 20 page IDs.

    Uses exintro=true so Wikipedia batches up to 20 pages per request.
    Without exintro the API silently lowers exlimit to 1 (whole-article limit).

    Returns a list of dicts with keys: id, title, url, text, fetched_at.
    Articles shorter than 50 characters after stripping are silently dropped.
    """
    if not page_ids:
        return []
    ids_param = "|".join(str(i) for i in page_ids[:_RANDOM_BATCH])
    url = (
        f"{_BASE.format(lang=lang)}?action=query"
        "&prop=extracts&explaintext=true&exintro=true&exlimit=max"
        f"&pageids={ids_param}&format=json"
    )
    data = _get_json(url)
    pages = data.get("query", {}).get("pages", {})
    now = datetime.now(timezone.utc).isoformat()
    results = []
    for page in pages.values():
        pid = page.get("pageid", -1)
        if pid < 0:
            continue
        text = (page.get("extract") or "").strip()
        if len(text) < 50:
            continue
        title = page.get("title", "")
        url_article = f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
        results.append({
            "id": pid,
            "title": title,
            "url": url_article,
            "text": text,
            "fetched_at": now,
        })
    return results


# --------------------------------------------------------------------------- #
# Output file management
# --------------------------------------------------------------------------- #

def _output_path(directory: Path) -> Path:
    """Return a new shard path, e.g. data/wiki-en/wiki_0001.jsonl."""
    directory.mkdir(parents=True, exist_ok=True)
    existing = sorted(directory.glob("wiki_*.jsonl"))
    idx = len(existing) + 1
    return directory / f"wiki_{idx:04d}.jsonl"


def _existing_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.glob("wiki_*.jsonl") if p.is_file())


def _existing_ids(directory: Path) -> set[int]:
    """Collect all page IDs already written (for --resume dedup)."""
    ids: set[int] = set()
    for path in directory.glob("wiki_*.jsonl"):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        if "id" in obj:
                            ids.add(int(obj["id"]))
                    except (json.JSONDecodeError, ValueError):
                        pass
        except OSError:
            pass
    return ids


# --------------------------------------------------------------------------- #
# Crawler
# --------------------------------------------------------------------------- #

class Crawler:
    def __init__(
        self,
        target_bytes: int,
        output_dir: Path,
        lang: str = "en",
        workers: int = 4,
        shard_size_mb: int = 128,
        resume: bool = False,
    ) -> None:
        self.target_bytes = target_bytes
        self.output_dir = output_dir
        self.lang = lang
        self.workers = workers
        self.shard_bytes = shard_size_mb * 1024 * 1024
        self.resume = resume

        self._stop = Event()
        self._lock = Lock()
        self._written_bytes = 0
        self._written_articles = 0
        self._seen_ids: set[int] = set()

        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, *_):
        log.info("Interrupt received — finishing current batch and saving...")
        self._stop.set()

    # ------------------------------------------------------------------ run

    def run(self) -> None:
        output_dir = self.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.resume:
            already = _existing_bytes(output_dir)
            self._seen_ids = _existing_ids(output_dir)
            self._written_bytes = already
            log.info(
                "Resume: found %.1f MB already written (%d unique articles, %d IDs tracked)",
                already / 1024**2, len(self._seen_ids), len(self._seen_ids),
            )
            if already >= self.target_bytes:
                log.info("Target already reached. Nothing to do.")
                return

        log.info(
            "Crawling %s Wikipedia → %s  (target %s, %d workers)",
            self.lang.upper(), output_dir, fmt_bytes(self.target_bytes), self.workers,
        )

        current_file = _output_path(output_dir)
        current_fh = open(current_file, "a", encoding="utf-8")
        current_file_bytes = 0

        last_log = time.monotonic()

        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                while not self._stop.is_set():
                    if self._written_bytes >= self.target_bytes:
                        break

                    # submit `workers` batches of random ID requests in parallel
                    futures = {
                        pool.submit(fetch_random_page_ids, self.lang): i
                        for i in range(self.workers)
                    }
                    id_batches: list[list[int]] = []
                    for fut in as_completed(futures):
                        try:
                            id_batches.append(fut.result())
                        except Exception as exc:
                            log.warning("Failed to fetch random IDs: %s", exc)

                    # de-duplicate before fetching text
                    fresh_ids: list[int] = []
                    with self._lock:
                        for batch in id_batches:
                            for pid in batch:
                                if pid not in self._seen_ids:
                                    self._seen_ids.add(pid)
                                    fresh_ids.append(pid)

                    if not fresh_ids:
                        time.sleep(1)
                        continue

                    # fetch article texts in parallel chunks of _RANDOM_BATCH
                    chunk_size = _RANDOM_BATCH
                    chunks = [
                        fresh_ids[i: i + chunk_size]
                        for i in range(0, len(fresh_ids), chunk_size)
                    ]
                    article_futures = {
                        pool.submit(fetch_articles, self.lang, chunk): chunk
                        for chunk in chunks
                    }
                    for fut in as_completed(article_futures):
                        if self._stop.is_set() or self._written_bytes >= self.target_bytes:
                            break
                        try:
                            articles = fut.result()
                        except Exception as exc:
                            log.warning("Failed to fetch articles: %s", exc)
                            continue

                        for article in articles:
                            line = json.dumps(article, ensure_ascii=False) + "\n"
                            encoded = line.encode("utf-8")
                            line_bytes = len(encoded)

                            current_fh.write(line)
                            current_file_bytes += line_bytes

                            with self._lock:
                                self._written_bytes += line_bytes
                                self._written_articles += 1

                            # rotate shard when it exceeds shard_size_mb
                            if current_file_bytes >= self.shard_bytes:
                                current_fh.close()
                                log.info(
                                    "Shard complete: %s (%.1f MB)",
                                    current_file.name,
                                    current_file_bytes / 1024**2,
                                )
                                current_file = _output_path(output_dir)
                                current_fh = open(current_file, "a", encoding="utf-8")
                                current_file_bytes = 0

                            if self._written_bytes >= self.target_bytes:
                                break

                    # periodic progress log (every 10 s)
                    now = time.monotonic()
                    if now - last_log >= 10:
                        pct = 100 * self._written_bytes / self.target_bytes
                        log.info(
                            "Progress: %s / %s  (%.1f%%)  —  %d articles",
                            fmt_bytes(self._written_bytes),
                            fmt_bytes(self.target_bytes),
                            pct,
                            self._written_articles,
                        )
                        last_log = now

        finally:
            current_fh.flush()
            current_fh.close()

        log.info(
            "Done. Wrote %s across %d articles → %s",
            fmt_bytes(self._written_bytes),
            self._written_articles,
            output_dir,
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--target-size", "-s",
        required=True,
        metavar="SIZE",
        help="Target corpus size, e.g. 100MB, 1GB, 512MiB",
    )
    p.add_argument(
        "--output", "-o",
        metavar="DIR",
        help="Output directory (default: data/wiki-<lang>)",
    )
    p.add_argument(
        "--lang", "-l",
        default="en",
        metavar="LANG",
        help="Wikipedia language code (default: en)",
    )
    p.add_argument(
        "--workers", "-w",
        type=int,
        default=4,
        metavar="N",
        help="Number of parallel HTTP workers (default: 4)",
    )
    p.add_argument(
        "--shard-size",
        type=int,
        default=128,
        metavar="MB",
        help="Max size of each output shard in MB (default: 128)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue from an existing output directory, skipping already-fetched IDs",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    try:
        target_bytes = parse_size(args.target_size)
    except argparse.ArgumentTypeError as exc:
        log.error("%s", exc)
        sys.exit(1)

    repo_root = Path(__file__).parent.parent
    output_dir = Path(args.output) if args.output else repo_root / "data" / f"wiki-{args.lang}"

    crawler = Crawler(
        target_bytes=target_bytes,
        output_dir=output_dir,
        lang=args.lang,
        workers=max(1, args.workers),
        shard_size_mb=args.shard_size,
        resume=args.resume,
    )
    crawler.run()


if __name__ == "__main__":
    main()
