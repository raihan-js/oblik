"""Oblik data pipeline — stage 1: fetch.

Downloads Common Crawl WET segments (language-targeted via CC's own
WARC-Identified-Content-Language header) plus public Bengali corpora.
Everything is CPU-only and free.

Usage:
    # 1) build a segment URL list from a crawl's wet.paths.gz index:
    python data/fetch_cc.py --list-segments --crawl CC-MAIN-2026-51 \
        --sample 250 --seed 42 --segments-out data/segments/cc51-sample250.txt

    # 2) fetch them (English bulk; ~70MB/segment compressed):
    python data/fetch_cc.py --lang en --segments-file data/segments/cc51-sample250.txt --limit 250

    # 3) Bengali reference corpora (Wikipedia + HF news) — see fetch_corpus():
    python data/fetch_cc.py --corpora

Notes:
- WET parsing verified 2026-12-19 against a real CC-MAIN-2026-51 segment
  (23,542 conversion records, CRLF line endings, warcinfo record first).
- Measured on that segment: 40.3% of docs are English; Bengali = 28 docs
  (0.12%, ~29K tokens; every 'ben'-tagged doc verified to contain Bangla
  script — CC's language tags are reliable). Bengali CANNOT reach the 1.5B
  floor from CC alone — Wikipedia + HF news top-up (spec §5) is mandatory.
- A `manifest.jsonl` line is appended per fetched shard (url, bytes, sha256)
  so provenance.jsonl can be built later from it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import random
import re
import sys
import urllib.request

CC_BASE = "https://data.commoncrawl.org"
# Latest crawl as of 2026-12-19 (verified via index.commoncrawl.org/collinfo.json).
# Check for newer before each fetch: https://index.commoncrawl.org/collinfo.json
DEFAULT_CRAWL = "CC-MAIN-2026-51"
UA = "oblik-data-pipeline/0.1 (research; contact: repo owner)"

# Keep records whose WARC-Identified-Content-Language list intersects this set.
TARGET_LANGS = {"bn": {"ben"}, "en": {"eng"}}


def http_get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def gunzip_bytes(raw: bytes) -> bytes:
    """Multi-member-safe gzip decompression.

    CC-MAIN-2026-51 WET files are gzip streams made of tens of thousands of
    tiny members (~0.6-2.5KB each). gzip.decompress() is O(n^2) on such
    files — it copies the whole remaining buffer per member (measured: >10min
    hang on a 70MB segment, 2026-12-19). GzipFile's reader handles member
    boundaries linearly: 190MB out in 1.9s, output verified against gunzip.
    """
    return gzip.GzipFile(fileobj=io.BytesIO(raw)).read()


def parse_wet(text: str):
    """Yield (url, langs, body) per conversion record in a WET document.

    Real format (verified 2026-12-19): CRLF line endings; first record is
    warcinfo; documents are `WARC-Type: conversion` with WARC-Target-URI and
    WARC-Identified-Content-Language headers (may be comma-joined, e.g.
    "jpn,eng"); body follows the blank line after the headers.
    """
    for part in text.split("WARC/1.0\r\n")[1:]:
        headers, _, body = part.partition("\r\n\r\n")
        if "WARC-Type: conversion" not in headers:
            continue
        m = re.search(r"WARC-Target-URI: (\S+)", headers)
        lm = re.search(r"WARC-Identified-Content-Language: (\S+)", headers)
        url = m.group(1) if m else ""
        langs = lm.group(1).split(",") if lm else []
        yield url, langs, body


def list_segments(crawl: str, out_path: str, sample: int = 0, seed: int = 42) -> None:
    """Download a crawl's wet.paths.gz and write absolute segment URLs."""
    paths_url = f"{CC_BASE}/crawl-data/{crawl}/wet.paths.gz"
    raw = http_get(paths_url)
    paths = [p.strip() for p in gzip.decompress(raw).decode().splitlines() if p.strip()]
    if sample and sample < len(paths):
        paths = random.Random(seed).sample(paths, sample)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{CC_BASE}/{p}" for p in paths) + "\n")
    print(f"wrote {len(paths)} segment URLs -> {out_path} (crawl {crawl})")


def fetch_cc_segment(segment_url: str, out_dir: str, lang: str) -> dict:
    """Fetch one WET segment; keep only records tagged with the target language."""
    os.makedirs(out_dir, exist_ok=True)
    raw = http_get(segment_url)
    text = gunzip_bytes(raw).decode("utf-8", errors="replace")
    want = TARGET_LANGS[lang]
    kept, n_total = [], 0
    for _url, langs, body in parse_wet(text):
        n_total += 1
        if set(langs) & want:
            kept.append(body.strip())
    out_path = os.path.join(out_dir, f"cc_{lang}_{os.path.basename(segment_url)}.txt")
    # atomic write: temp file + rename, so a crash mid-write never leaves a
    # partial shard that a later idempotent re-run would skip as complete.
    tmp_path = out_path + ".part"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(kept))
    os.replace(tmp_path, out_path)
    return {
        "source": "common_crawl_wet",
        "url": segment_url,
        "lang": lang,
        "out": out_path,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "documents": len(kept),
        "total_records": n_total,
    }


def fetch_corpus(name: str, out_dir: str) -> dict:
    """Registry for public corpora (Bangla Wikipedia dump, HF news datasets).

    TODO (next step): set verified URLs here. Measured CC Bengali yield
    (~25K tokens/segment) makes these sources mandatory for the 1.5B floor.
    Verify each dataset's license before use; record it in provenance.jsonl.
    """
    raise NotImplementedError(f"corpus '{name}' URL not set — see fetch_corpus registry TODO")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["bn", "en"], default="bn")
    ap.add_argument("--limit", type=int, default=100, help="max CC segments to fetch")
    ap.add_argument("--out", default="data/raw/")
    ap.add_argument("--corpora", action="store_true", help="fetch registered public corpora instead of CC")
    ap.add_argument("--list-segments", action="store_true",
                    help="download wet.paths.gz, write segment URLs, exit")
    ap.add_argument("--crawl", default=DEFAULT_CRAWL)
    ap.add_argument("--sample", type=int, default=0, help="sample N segments (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--segments-out", default=None)
    ap.add_argument("--segments-file", help="file with one CC segment URL per line")
    ap.add_argument("--segments", nargs="*", help="inline segment URLs")
    args = ap.parse_args()

    if args.list_segments:
        out = args.segments_out or f"data/segments/{args.crawl}-sample{args.sample or 'all'}.txt"
        list_segments(args.crawl, out, args.sample, args.seed)
        return

    if args.corpora:
        print("TODO: set corpus URLs in fetch_corpus() registry, then re-run.", file=sys.stderr)
        sys.exit(1)

    urls = []
    if args.segments_file:
        urls = [l.strip() for l in open(args.segments_file) if l.strip()]
    if args.segments:
        urls.extend(args.segments)
    if not urls:
        print("No segments given. Build one with --list-segments --crawl <CRAWL> "
               "--sample <N> (see module docstring), then re-run with --segments-file.",
              file=sys.stderr)
        sys.exit(1)

    manifest_path = os.path.join(args.out, "manifest.jsonl")
    os.makedirs(args.out, exist_ok=True)
    with open(manifest_path, "a", encoding="utf-8") as man:
        for url in urls[: args.limit]:
            out_path = os.path.join(args.out, f"cc_{args.lang}_{os.path.basename(url)}.txt")
            if os.path.exists(out_path):
                continue  # idempotent re-runs: skip shards already fetched
            try:
                rec = fetch_cc_segment(url, args.out, args.lang)
                man.write(json.dumps(rec) + "\n")
                man.flush()
                print(f"fetched {rec['documents']}/{rec['total_records']} docs "
                      f"({args.lang}) from {url}", flush=True)
            except Exception as e:  # network failures should not kill the batch
                print(f"WARN: {url}: {e}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()