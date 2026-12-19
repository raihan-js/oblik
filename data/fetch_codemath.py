"""Stage 2c: OpenWebMath (math slice) -> text shards.

Source: open-web-math/open-web-math (HF). License: ODC-By 1.0 (attribution
required — recorded in manifest, credited in the release model card) +
CommonCrawl ToU. Ungated, anonymous download. Paper: arXiv:2310.06786.

Why this source: 6.3M docs / 14.7B tokens of high-quality mathematical web
text, already filtered (English + math content via MathScore + KenLM
perplexity), boilerplate-reduced, and SimHash-deduped by the authors. It is
the math half of the ~10% code+math slice (spec §5, decision 2026-12-19).

The shard filenames carry content hashes (train-00000-of-00114-<hash>.parquet),
so indices are resolved to filenames via the HF tree API (cached locally).

Two phases (same contract as fetch_fineweb2.py):
    fetch   — download parquet shards with HTTP Range resume (crash-safe)
    convert — parquet -> blank-line-separated text shards via pyarrow

Run:
    python3 data/fetch_codemath.py fetch   --shards 0 1 2 3
    python3 data/fetch_codemath.py convert --shards 0 1 2 3 --out data/raw_openwebmath/text
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

DATASET = "open-web-math/open-web-math"
TREE_API = f"https://huggingface.co/api/datasets/{DATASET}/tree/main/data"
RESOLVE_BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/"
UA = {"User-Agent": "oblik-data-pipeline/0.1"}

_IDX_RE = re.compile(r"train-(\d+)-of-\d+-([0-9a-f]+)\.parquet$")


def _resolve_names(cache_dir: str) -> dict[int, str]:
    """Map shard index -> parquet filename, via the HF tree API (cached)."""
    cache = os.path.join(cache_dir, "shard_names.json")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}
    req = urllib.request.Request(TREE_API, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        tree = json.load(r)
    names: dict[int, str] = {}
    for f in tree:
        if f.get("type") != "file" or not f["path"].endswith(".parquet"):
            continue
        m = _IDX_RE.search(f["path"])
        if m:
            names[int(m.group(1))] = f["path"].split("/")[-1]
    if not names:
        sys.exit("could not resolve any OpenWebMath shard filenames from tree API")
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in sorted(names.items())}, f, indent=1)
    return names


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
    names = _resolve_names(args.raw_dir)
    for i in args.shards:
        if i not in names:
            sys.exit(f"shard {i} not found (have 0..{max(names)})")
        dest = os.path.join(args.raw_dir, f"openwebmath_{i:03d}.parquet")
        if os.path.exists(dest):
            print(f"shard {i}: already downloaded, skip", flush=True)
            continue
        url = RESOLVE_BASE + names[i]
        print(f"shard {i}: downloading {names[i]}", flush=True)
        download(url, dest)
        print(f"shard {i}: done ({os.path.getsize(dest)/1e6:.0f}MB)", flush=True)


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
        src = os.path.join(args.raw_dir, f"openwebmath_{i:03d}.parquet")
        if not os.path.exists(src):
            sys.exit(f"missing {src} — run 'fetch' first")
        pf = pq.ParquetFile(src)
        names = pf.schema_arrow.names
        if "text" not in names:
            sys.exit(f"no 'text' column in {names}")
        col = "text"
        print(f"shard {i}: columns={names} using '{col}'", flush=True)

        # filter.py reads whole files into memory -> roll output at ~200MB
        SHARD_BYTES = 200 << 20
        out_base = os.path.join(args.out, f"openwebmath_{i:03d}")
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
                    os.remove(tmp)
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
            for rg in range(pf.metadata.num_row_groups):
                try:
                    tbl = pf.read_row_group(rg, columns=[col])
                except Exception as e:
                    n_bad_rg += 1
                    print(f"  WARN: row group {rg} unreadable ({str(e)[:60]}) — skipping", flush=True)
                    continue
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
                    # OpenWebMath text preserves HTML paragraph structure
                    # (internal blank lines). filter.py splits docs on blank
                    # lines, which fragments each doc ~16x and drops ~40% of
                    # chars to too_short (measured 2026-12-19: 59.5% char
                    # retention). Collapse internal blank lines -> single
                    # newlines so each source doc stays one unit. 98% of docs
                    # have internal blanks; 94.2% then pass the >3000-char-line
                    # dump gate (only genuine wall-of-text is rejected).
                    t = re.sub(r"\n[ \t]*\n+", "\n", t)
                    chunk = t + "\n\n"
                    fh.write(chunk)
                    state["size"] += len(chunk.encode("utf-8"))
                docs += len(texts)
                chars += sum(len(t) for t in texts)
                if state["size"] >= SHARD_BYTES:
                    close_shard(roll=True)
                    part_no += 1
                    open_shard(part_no)
        finally:
            close_shard(roll=True)

        rec = {
            "source": f"{DATASET} train shard {i}",
            "license": "ODC-By 1.0",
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
    f.add_argument("--shards", type=int, nargs="+", required=True, help="shard indices 0-113")
    f.add_argument("--raw-dir", default="data/raw_openwebmath")
    f.set_defaults(fn=cmd_fetch)

    c = sub.add_parser("convert", help="parquet -> text shards (needs pyarrow)")
    c.add_argument("--shards", type=int, nargs="+", required=True)
    c.add_argument("--raw-dir", default="data/raw_openwebmath")
    c.add_argument("--out", default="data/raw_openwebmath/text")
    c.add_argument("--min-chars", type=int, default=50)
    c.set_defaults(fn=cmd_convert)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()