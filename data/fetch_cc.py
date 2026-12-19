"""Oblik data pipeline — stage 1: fetch.

Downloads Common Crawl WET segments filtered to Bangla/English URLs, plus the
public Bengali reference corpora. Everything is CPU-only and free.

Usage:
    python data/fetch_cc.py --lang bn --limit 2000 --out data/raw/
    python data/fetch_cc.py --lang en --limit 5000 --out data/raw/
    python data/fetch_cc.py --corpora          # Bangla Wikipedia + HF news corpora

Notes:
- CC WET is streamed; we never hold a full dump in memory.
- A `manifest.jsonl` line is appended per fetched shard (url, bytes, sha256)
  so provenance.jsonl can be built later from it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import urllib.request
import gzip

CC_INDEX = "https://data.commoncrawl.org/crawl-data/CC-MAIN-2025-32/segments.index"  # example; update to latest
UA = "oblik-data-pipeline/0.1 (research; contact: repo owner)"

BENGALI_URL_RANGES = ("bn/", "bangla")  # CC WET paths are language-tagged in CC-MAIN indexes via URL keys; refine per crawl


def http_get(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_cc_segment(segment_url: str, out_dir: str, lang: str) -> dict:
    """Fetch one WET segment (.wet.gz), keep only lines whose URL key matches lang."""
    os.makedirs(out_dir, exist_ok=True)
    raw = http_get(segment_url)
    text = gzip.decompress(raw).decode("utf-8", errors="replace")
    kept = []
    for block in text.split("\nWARC/URL:"):
        if not block.strip():
            continue
        header, _, body = block.partition("\nWARC/TEXT:")
        url = header.strip()
        if lang == "bn" and not any(k in url.lower() for k in BENGALI_URL_RANGES):
            continue
        kept.append(body.strip())
    out_path = os.path.join(out_dir, f"cc_{lang}_{os.path.basename(segment_url)}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(kept))
    return {
        "source": "common_crawl_wet",
        "url": segment_url,
        "lang": lang,
        "out": out_path,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "documents": len(kept),
    }


def fetch_corpus(name: str, out_dir: str) -> dict:
    """Placeholder registry for public corpora (Bangla Wikipedia dump, HF news
    datasets). Fill URLs at fetch time — datasets move; verify each one's
    license before use and record it in provenance.jsonl."""
    raise NotImplementedError(f"corpus '{name}' URL not set — see fetch_corpus registry TODO")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["bn", "en"], default="bn")
    ap.add_argument("--limit", type=int, default=100, help="max CC segments to fetch")
    ap.add_argument("--out", default="data/raw/")
    ap.add_argument("--corpora", action="store_true", help="fetch registered public corpora instead of CC")
    args = ap.parse_args()

    if args.corpora:
        print("TODO: set corpus URLs in fetch_corpus() registry, then re-run.", file=sys.stderr)
        sys.exit(1)

    # Real CC usage: list segments from the crawl index, take `--limit` of them.
    # The index itself is large; this script is intentionally manual-step friendly:
    # paste segment URLs (or a file of them) via --segments-file.
    ap2 = argparse.ArgumentParser()
    ap2.add_argument("--segments-file", help="file with one CC segment URL per line")
    ap2.add_argument("--segments", nargs="*", help="inline segment URLs")
    args2 = ap.parse_args()

    urls = []
    if args2.segments_file:
        urls = [l.strip() for l in open(args2.segments_file) if l.strip()]
    if args2.segments:
        urls.extend(args2.segments)
    if not urls:
        print("No segments given. Get segment URLs from the CC-MAIN index "
              "(https://commoncrawl.org/the-data/get-started/), write them to a "
              "file, and re-run with --segments-file.", file=sys.stderr)
        sys.exit(1)

    manifest_path = os.path.join(args.out, "manifest.jsonl")
    with open(manifest_path, "a", encoding="utf-8") as man:
        for url in urls[: args.limit]:
            try:
                rec = fetch_cc_segment(url, args.out, args.lang)
                man.write(json.dumps(rec) + "\n")
                print(f"fetched {rec['documents']} docs from {url}")
            except Exception as e:  # network failures should not kill the batch
                print(f"WARN: {url}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()