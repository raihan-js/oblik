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
        import pyarrow as pa
        import pyarrow.compute as pc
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

        # filter.py reads whole files into memory -> roll output at ~200MB
        SHARD_BYTES = 200 << 20
        out_base = os.path.join(args.out, f"fineweb2_bn_{i:02d}")
        docs = 0
        chars = 0

        state = {"fh": None, "tmp": None, "final": None, "size": 0}

        def close_shard(roll: bool):
            fh, tmp, final, size = state["fh"], state["tmp"], state["final"], state["size"]
            if fh is not None:
                fh.close()
            if tmp and final and size > 0:
                if roll:
                    os.replace(tmp, final)
                    print(f"  -> {os.path.basename(final)} ({docs} docs so far)", flush=True)
                elif os.path.exists(tmp):
                    os.remove(tmp)  # empty tail shard, drop it
            state.update(fh=None, tmp=None, final=None, size=0)

        def open_shard(idx: int):
            tmp = f"{out_base}_{idx:03d}.txt.part"
            state["fh"] = open(tmp, "w", encoding="utf-8")
            state["tmp"] = tmp
            state["final"] = tmp[:-5]
            state["size"] = 0

        part_no = 0
        open_shard(part_no)
        n_bad_rg = 0
        n_bad_docs = 0
        try:
            # row-group iteration with fault tolerance: the 2026-12-19 download
            # of shard 0 had exactly 1 corrupt ZSTD row group out of 2,912
            # (verified by per-group read test); skipping it loses ~0.03% of
            # rows, far cheaper than a 4.8GB re-download.
            for rg in range(pf.metadata.num_row_groups):
                try:
                    tbl = pf.read_row_group(rg, columns=[col])
                except Exception as e:
                    n_bad_rg += 1
                    print(f"  WARN: row group {rg} unreadable ({str(e)[:60]}) — skipping", flush=True)
                    continue
                # fast path: strict decode; 2026-12-19 scan found only 3/2,911,000
                # docs with invalid UTF-8 (source-side, not transfer). Malformed
                # docs are skipped, never replacement-decoded (provenance-clean).
                try:
                    texts_all = tbl.column(col).to_pylist()
                except UnicodeDecodeError:
                    texts_all = []
                    for b in pc.cast(tbl.column(col), pa.binary()).combine_chunks().to_pylist():
                        try:
                            texts_all.append(b.decode("utf-8") if b is not None else None)
                        except UnicodeDecodeError:
                            n_bad_docs += 1
                            texts_all.append(None)
                texts = [t for t in texts_all if t and len(t) >= args.min_chars]
                fh = state["fh"]
                for t in texts:
                    chunk = t + "\n\n"
                    fh.write(chunk)
                    state["size"] += len(chunk.encode("utf-8"))
                docs += len(texts)
                chars += sum(len(t) for t in texts)
                if (rg + 1) % 500 == 0:
                    print(f"  row group {rg+1}/{pf.metadata.num_row_groups}, {docs} docs, {chars/1e6:.0f}M chars", flush=True)
                if state["size"] >= SHARD_BYTES:
                    close_shard(roll=True)
                    part_no += 1
                    open_shard(part_no)
        finally:
            close_shard(roll=True)

        rec = {
            "source": f"HuggingFaceFW/fineweb-2 ben_Beng train shard {i}",
            "license": "ODC-By",
            "docs": docs,
            "chars": chars,
            "row_groups_skipped_corrupt": n_bad_rg,
            "docs_skipped_invalid_utf8": n_bad_docs,
        }
        with open(manifest_path, "a", encoding="utf-8") as man:
            man.write(json.dumps(rec) + "\n")
        print(f"shard {i}: {docs} docs, {chars/1e6:.0f}M chars total", flush=True)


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