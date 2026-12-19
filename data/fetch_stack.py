"""Stage 2d: The Stack v1.0 (code slice) -> text shards.

Source: bigcode/the-stack (HF, gated:"auto" — BigCode RAIL one-click
agreement, accepted 2026-12-19 by the project owner). Terms: per-file
original licenses honored, opt-outs honored, attribution recorded in the
release model card. We use the PERMISSIVE subset (spec §5 decision
2026-12-19): the dataset was collected under a safe-license criterion, and
we additionally record the license distribution per shard in the manifest
so the release can be audited.

Layout: data/<lang>/train-XXXXX-of-YYYYY.parquet (flat, ~230MB shards).
Each row is one source file: content + metadata (lang, ext, size, hexsha,
max_{stars,forks,issues}_repo_*, ...).

Token: read from $HF_TOKEN or ~/.cache/huggingface/token (standard
huggingface-cli location). Never hardcoded, never logged.

Two phases (same contract as fetch_codemath.py):
    fetch   — download parquet shards with HTTP Range resume (crash-safe)
    convert — parquet -> blank-line-separated text shards via pyarrow.
              Internal blank lines are collapsed so each source file stays
              ONE training doc (filter.py splits on blank lines; same fix as
              OpenWebMath, measured 2026-12-19).

Run:
    python3 data/fetch_stack.py fetch   --lang python --shards 0-3
    python3 data/fetch_stack.py convert --lang python --shards 0-3 \
        --out data/raw_stack/text
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

DATASET = "bigcode/the-stack"
RESOLVE_BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/"
TREE_API = f"https://huggingface.co/api/datasets/{DATASET}/tree/main/data"
UA = {"User-Agent": "oblik-data-pipeline/0.1"}

# Copyleft / share-alike licenses excluded from the release-bound mix.
# The Stack was collected under a permissive criterion (measured 2026-12-19:
# GPL family = 0.07% of shard 0), but we drop them defensively + record.
COPYLEFT_HINTS = ("gpl", "agpl", "lgpl", "sspl", "eupl", "osl", "mpl")


def _is_copyleft(lics: list[str] | None) -> bool:
    if not lics:
        return True  # no license info -> skip (can't verify terms)
    for l in lics:
        ll = l.lower()
        if any(h in ll for h in COPYLEFT_HINTS):
            return True
    return False


def _token() -> str:
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    p = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            t = f.read().strip()
        if t:
            return t
    sys.exit("no HF token found (set HF_TOKEN or ~/.cache/huggingface/token) — "
             "The Stack is gated; accept the BigCode agreement first")


def _headers() -> dict:
    return {**UA, "Authorization": f"Bearer {_token()}"}


def _parse_shard_specs(specs: list[str]) -> list[int]:
    """'0-3' -> [0,1,2,3]; '7' -> [7]."""
    out: list[int] = []
    for s in specs:
        if "-" in s:
            a, b = s.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(s))
    return sorted(set(out))


def _resolve_names(cache_dir: str, lang: str) -> dict[int, str]:
    """Map shard index -> parquet filename for a language, via tree API (cached)."""
    cache = os.path.join(cache_dir, f"shard_names_{lang}.json")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}
    req = urllib.request.Request(f"{TREE_API}/{lang}", headers=_headers())
    with urllib.request.urlopen(req, timeout=60) as r:
        tree = json.load(r)
    names: dict[int, str] = {}
    for f in tree:
        if f.get("type") != "file" or not f["path"].endswith(".parquet"):
            continue
        m = re.search(r"train-(\d+)-of-\d+(?:-[0-9a-f]+)?\.parquet$", f["path"])
        if m:
            names[int(m.group(1))] = f["path"].split("/")[-1]
    if not names:
        sys.exit(f"could not resolve any {lang} shard filenames from tree API")
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in sorted(names.items())}, f, indent=1)
    return names


def download(url: str, dest: str, chunk: int = 8 << 20) -> None:
    """Download with Range resume + auth: a partial .part file continues."""
    part = dest + ".part"
    pos = os.path.getsize(part) if os.path.exists(part) else 0
    headers = _headers()
    if pos:
        headers["Range"] = f"bytes={pos}-"
    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if pos else "wb") as f:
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
    names = _resolve_names(args.raw_dir, args.lang)
    idxs = _parse_shard_specs(args.shards)
    for i in idxs:
        if i not in names:
            sys.exit(f"shard {i} not found for {args.lang} (have 0..{max(names)})")
        dest = os.path.join(args.raw_dir, f"stack_{args.lang}_{i:05d}.parquet")
        if os.path.exists(dest):
            print(f"{args.lang} shard {i}: already downloaded, skip", flush=True)
            continue
        url = RESOLVE_BASE + args.lang + "/" + names[i]
        print(f"{args.lang} shard {i}: downloading {names[i]}", flush=True)
        download(url, dest)
        print(f"{args.lang} shard {i}: done ({os.path.getsize(dest)/1e6:.0f}MB)", flush=True)


def cmd_convert(args) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("pyarrow is required for conversion: use /tmp/opencode/data-venv")

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, f"manifest_{args.lang}.jsonl")
    for i in _parse_shard_specs(args.shards):
        src = os.path.join(args.raw_dir, f"stack_{args.lang}_{i:05d}.parquet")
        if not os.path.exists(src):
            sys.exit(f"missing {src} — run 'fetch' first")
        pf = pq.ParquetFile(src)
        names = pf.schema_arrow.names
        if "content" not in names:
            sys.exit(f"no 'content' column in {names}")

        # license provenance: aggregate the repo-license field if present
        lic_col = None
        for cand in ("max_stars_repo_licenses", "licenses", "license"):
            if cand in names:
                lic_col = cand
                break
        lic_counts: dict[str, int] = {}

        SHARD_BYTES = 200 << 20
        out_base = os.path.join(args.out, f"stack_{args.lang}_{i:05d}")
        docs = chars = 0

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
        n_bad_rg = n_none = n_short = n_copyleft = n_nolic = 0
        try:
            cols = ["content"] + ([lic_col] if lic_col else [])
            for rg in range(pf.metadata.num_row_groups):
                try:
                    tbl = pf.read_row_group(rg, columns=cols)
                except Exception as e:
                    n_bad_rg += 1
                    print(f"  WARN: row group {rg} unreadable ({str(e)[:60]}) — skipping", flush=True)
                    continue
                contents = tbl.column("content").to_pylist()
                lics = tbl.column(lic_col).to_pylist() if lic_col else [None] * len(contents)
                for lic_list in lics:
                    if lic_list:
                        for lic in lic_list:
                            lic_counts[str(lic)] = lic_counts.get(str(lic), 0) + 1
                fh = state["fh"]
                for t, lic_list in zip(contents, lics):
                    if not t:
                        n_none += 1
                        continue
                    if len(t) < args.min_chars:
                        n_short += 1
                        continue
                    if lic_col:
                        if not lic_list:
                            n_nolic += 1
                            continue
                        if _is_copyleft(lic_list):
                            n_copyleft += 1
                            continue
                    # collapse internal blank lines: one source file = one doc
                    t = re.sub(r"\n[ \t]*\n+", "\n", t)
                    chunk = t + "\n\n"
                    fh.write(chunk)
                    state["size"] += len(chunk.encode("utf-8"))
                    docs += 1
                    chars += len(t)
                if state["size"] >= SHARD_BYTES:
                    close_shard(roll=True)
                    part_no += 1
                    open_shard(part_no)
        finally:
            close_shard(roll=True)

        top_lic = sorted(lic_counts.items(), key=lambda kv: -kv[1])[:10]
        rec = {
            "source": f"{DATASET} {args.lang} train shard {i}",
            "license": "BigCode RAIL (per-file original licenses honored)",
            "docs": docs,
            "chars": chars,
            "row_groups_skipped_corrupt": n_bad_rg,
            "rows_empty_content": n_none,
            "rows_below_min_chars": n_short,
            "rows_copyleft_dropped": n_copyleft,
            "rows_unlicensed_dropped": n_nolic,
            "license_field": lic_col,
            "top_licenses": top_lic,
        }
        with open(manifest_path, "a", encoding="utf-8") as man:
            man.write(json.dumps(rec) + "\n")
        print(f"{args.lang} shard {i}: {docs} docs, {chars/1e6:.0f}M chars, "
              f"dropped copyleft={n_copyleft} unlicensed={n_nolic}, "
              f"top licenses: {top_lic[:3]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download parquet shards (resumable, auth)")
    f.add_argument("--lang", required=True)
    f.add_argument("--shards", nargs="+", required=True, help="indices or ranges, e.g. 0 2 5-8")
    f.add_argument("--raw-dir", default="data/raw_stack")
    f.set_defaults(fn=cmd_fetch)

    c = sub.add_parser("convert", help="parquet -> text shards (needs pyarrow)")
    c.add_argument("--lang", required=True)
    c.add_argument("--shards", nargs="+", required=True)
    c.add_argument("--raw-dir", default="data/raw_stack")
    c.add_argument("--out", default="data/raw_stack/text")
    c.add_argument("--min-chars", type=int, default=200,
                   help="skip source files below this size (matches filter.py's "
                        "200-char gate)")
    c.set_defaults(fn=cmd_convert)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()