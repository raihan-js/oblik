"""Stage 2b: FineWeb-2 Bengali split -> text shards.

Source: HuggingFaceFW/fineweb-2, config ben_Beng (5 train parquet shards,
~4.8GB parquet each). License: ODC-By (attribution required — recorded in
manifest and to be credited in the release model card). Ungated, anonymous
download. Paper: arXiv:2506.20920.

Why this source: quality-filtered, deduplicated Bengali web text at scale —
the largest permissively-licensed single Bengali corpus found (2026-12-19
source sweep). Supersedes the gated ROOTS indic-bn option.

Two phases:
  fetch   — download parquet shards with HTTP Range resume (crash-safe)
  convert — parquet -> blank-line-separated text shards (same format as
            fetch_cc.py output) via pyarrow

Run:
    python3 data/fetch_fineweb2.py fetch --shards 0
    python3 data/fetch_fineweb2.py convert --shards 0 --out data/raw_fineweb2/text/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

BASE = "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-2/parquet/ben_Beng/train/{i}.parquet"
UA = {"User-Agent": "oblik-data-pipeline/0.1"}


def shard_path(raw_dir: str, i: int) -> str:
    return os.path.join(raw_dir, f"ben_Beng_train_{i}.parquet")


def download(url: str, dest: str, chunk: int = 8 << 20) -> None:
    """Download with Range resume: a partial .part file continues, never restarts."""
    part = dest + ".part"
    pos = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={pos}-"} if pos else {})})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if pos else "wb") as f:
        total = pos
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            f.write(buf)
            total += len(buf)
            el = time.time() - t0
            if total % (64 << 20) < chunk:
                print(f"  {total/1e9:.2f}GB ({total/el/1e6:.1f}MB/s, {el:.0f}s)", flush=True)
    os.replace(part, dest)


def cmd_fetch(args) -> None:
    os.makedirs(args.raw_dir, exist_ok=True)
    for i in args.shards:
        dest = shard_path(args.raw_dir, i)
        if os.path.exists(dest):
            print(f"shard {i}: already downloaded, skip", flush=True)
            continue
        url = BASE.format(i=i)
        print(f"shard {i}: downloading {url}", flush=True)
        download(url, dest)
        print(f"shard {i}: done ({os.path.getsize(dest)/1e9:.2f}GB)", flush=True)


def cmd_convert(args) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("pyarrow is required for conversion: pip install pyarrow (scratch venv only)")

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.jsonl")
    for i in args.shards:
        src = shard_path(args.raw_dir, i)
        if not os.path.exists(src):
            sys.exit(f"missing {src} — run 'fetch' first")
        pf = pq.ParquetFile(src)
        names = pf.schema_arrow.names
        col = "text" if "text" in names else max(
            (c for c in names if str(pf.schema_arrow.field(c).type) in ("string", "large_string")),
            key=lambda c: c, default=None)
        if col is None:
            sys.exit(f"no text column in {names}")
        print(f"shard {i}: columns={names} using '{col}'", flush=True)

        out_name = f"fineweb2_bn_{i:02d}.txt"
        tmp = os.path.join(args.out, out_name + ".part")
        docs = 0
        chars = 0
        with open(tmp, "w", encoding="utf-8") as out:
            for batch in pf.iter_batches(batch_size=4096, columns=[col]):
                rows = batch.column(col).to_pylist()
                texts = [t for t in rows if t and len(t) >= args.min_chars]
                out.write("\n\n".join(texts))
                if texts and not texts[-1].endswith("\n"):
                    out.write("\n")
                docs += len(texts)
                chars += sum(len(t) for t in texts)
                if docs % (1 << 20) < 4096:
                    print(f"  {docs} docs, {chars/1e6:.0f}M chars", flush=True)
        os.replace(tmp, os.path.join(args.out, out_name))
        rec = {
            "source": f"HuggingFaceFW/fineweb-2 ben_Beng train shard {i}",
            "license": "ODC-By",
            "shard": out_name,
            "docs": docs,
            "chars": chars,
        }
        with open(manifest_path, "a", encoding="utf-8") as man:
            man.write(json.dumps(rec) + "\n")
        print(f"shard {i} -> {out_name}: {docs} docs, {chars/1e6:.0f}M chars", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download parquet shards (resumable)")
    f.add_argument("--shards", type=int, nargs="+", default=[0], help="shard indices 0-4")
    f.add_argument("--raw-dir", default="data/raw_fineweb2")
    f.set_defaults(fn=cmd_fetch)

    c = sub.add_parser("convert", help="parquet -> text shards (needs pyarrow)")
    c.add_argument("--shards", type=int, nargs="+", default=[0])
    c.add_argument("--raw-dir", default="data/raw_fineweb2")
    c.add_argument("--out", default="data/raw_fineweb2/text")
    c.add_argument("--min-chars", type=int, default=100)
    c.set_defaults(fn=cmd_convert)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()