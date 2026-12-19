#!/usr/bin/env python3
"""Oblik data pipeline — stage 3b: rebuild per-source labels for dedup output.

dedup.py phase 3 emits data/deduped/all/deduped_*.txt: all surviving docs
packed into rolling 200MB shards in stage1 order, with source labels lost.
The final mix samples per source (spec §5: 40/50/10 + 25% Bengali floor), so
every final doc needs (source, shard, byte-offset, length).

Rather than copying 62GB of text, replay dedup.py's deterministic passes:

  1. phase0 replay — same --in order, sorted(listdir), *.txt-only, split on
     "\n\n", strip, sha256(normalize()) seen-set. This recovers, for every
     stage1 survivor, which source file it came from and its stage1 byte
     offset. VALIDATED per-doc against starts.npy / lengths.npy.
  2. drop.npy (phase-2 output) — stage1 docs killed by MinHash near-dedup.
  3. phase3 replay — the shard-packing arithmetic (roll when the next doc
     would exceed SHARD_BYTES) recovers (shard_id, offset) per survivor.
     VALIDATED against the real deduped_*.txt file sizes + dedup_report.

Writes index.npz {src, shard, off, length} (one row per final surviving doc,
in output order) + index_meta.json. Any validation mismatch aborts loudly —
a silent mislabel would poison the mix ratios downstream.

Usage:
    python3 data/build_index.py \
        --in data/filtered/bn data/filtered/en data/filtered/math data/filtered/code \
        --dedup-dir data/deduped/all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Import the very constants/functions dedup.py ran with — no copy-paste drift.
from dedup import SHARD_BYTES, exact_hash  # noqa: E402


def fatal(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, nargs="+",
                    help="source dirs, SAME ORDER as the dedup run")
    ap.add_argument("--dedup-dir", required=True)
    ap.add_argument("--out", default="",
                    help="default: <dedup-dir>/index.npz")
    args = ap.parse_args()

    dd = args.dedup_dir
    out_npz = args.out or os.path.join(dd, "index.npz")
    meta_path = os.path.join(dd, "index_meta.json")

    with open(os.path.join(dd, "phase0_report.json")) as fh:
        p0 = json.load(fh)
    with open(os.path.join(dd, "dedup_report.json")) as fh:
        ddr = json.load(fh)

    starts = np.load(os.path.join(dd, "starts.npy"), mmap_mode="r")
    lengths = np.load(os.path.join(dd, "lengths.npy"), mmap_mode="r")
    drop = np.load(os.path.join(dd, "drop.npy"), mmap_mode="r")
    n1 = len(starts)
    if len(drop) != n1:
        fatal(f"drop.npy length {len(drop)} != starts.npy length {n1}")
    print(f"dedup artifacts: stage1 docs={n1}", flush=True)

    # ---- pass 1: phase0 replay (recover source labels + validate offsets) --
    t0 = time.time()
    seen: set[bytes] = set()
    rec_src: list[int] = []
    rec_len: list[int] = []
    n_in = n_exact = 0
    first = True
    off = 0  # running stage1 byte offset of the next survivor
    for src_idx, inp in enumerate(args.inp):
        for fn in sorted(os.listdir(inp)):
            if not fn.endswith(".txt"):
                continue
            with open(os.path.join(inp, fn), encoding="utf-8",
                      errors="replace") as fh:
                raw = fh.read()
            for doc in raw.split("\n\n"):
                doc = doc.strip()
                if not doc:
                    continue
                n_in += 1
                h = exact_hash(doc)
                if h in seen:
                    n_exact += 1
                    continue
                seen.add(h)
                blob_len = len(doc.encode("utf-8"))
                i = len(rec_src)
                if not first:
                    off += 2  # stage1 joins survivors with "\n\n"
                # per-doc validation against the real phase0 artifacts
                if off != int(starts[i]) or blob_len != int(lengths[i]):
                    fatal(f"stage1 mismatch at doc {i}: replay off={off} "
                          f"len={blob_len} vs real {int(starts[i])}/"
                          f"{int(lengths[i])} (file {inp}/{fn})")
                rec_src.append(src_idx)
                rec_len.append(blob_len)
                off += blob_len
                first = False
            print(f"  replay: {inp}/{fn} — {n_in} docs, {n_exact} exact dups, "
                  f"{len(rec_src)} survivors ({time.time() - t0:.0f}s)",
                  file=sys.stderr, flush=True)

    if n_in != p0["input_docs"]:
        fatal(f"input docs {n_in} != phase0 report {p0['input_docs']} "
              "(corpus changed since dedup?)")
    if n_exact != p0["exact_dups"]:
        fatal(f"exact dups {n_exact} != phase0 report {p0['exact_dups']}")
    if len(rec_src) != p0["survivors"]:
        fatal(f"survivors {len(rec_src)} != phase0 report {p0['survivors']}")
    print(f"phase0 replay OK: {n_in} in, {n_exact} exact dups, "
          f"{len(rec_src)} survivors — offsets validated per-doc "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---- pass 2: apply drop.npy (near-dup kills) ----------------------------
    near = int((drop == 1).sum())
    if near != ddr["near_dups"]:
        fatal(f"drop.sum() {near} != report near_dups {ddr['near_dups']}")
    final = np.flatnonzero(np.asarray(drop) == 0)
    if len(final) != ddr["output_docs"]:
        fatal(f"final docs {len(final)} != report output_docs "
              f"{ddr['output_docs']}")

    # ---- pass 3: phase3 packing replay (shard + offset per final doc) -------
    len_arr = np.asarray(lengths)
    if int(len_arr.max()) >= 2**32:
        fatal("a doc exceeds uint32 length")
    src_arr = np.array(rec_src, dtype=np.uint8)
    shard_ids = np.empty(len(final), dtype=np.uint32)
    offs = np.empty(len(final), dtype=np.uint32)
    exp_sizes: list[int] = []
    total_bytes = 0
    shard_id = 0
    shard_bytes = 0
    first_in_shard = True
    for j, i in enumerate(final):
        L = int(len_arr[i])
        sep = 0 if first_in_shard else 2
        if shard_bytes + sep + L > SHARD_BYTES:
            exp_sizes.append(shard_bytes)
            shard_id += 1
            shard_bytes = 0
            first_in_shard = True
            sep = 0
        if not first_in_shard:
            shard_bytes += 2
        offs[j] = shard_bytes
        shard_ids[j] = shard_id
        shard_bytes += L
        total_bytes += L
        first_in_shard = False
    exp_sizes.append(shard_bytes)

    if len(exp_sizes) != ddr["output_shards"]:
        fatal(f"replayed shard count {len(exp_sizes)} != report "
              f"{ddr['output_shards']}")
    if total_bytes != ddr["output_bytes"]:
        fatal(f"replayed bytes {total_bytes} != report {ddr['output_bytes']}")
    for k, exp in enumerate(exp_sizes):
        path = os.path.join(dd, f"deduped_{k:05d}.txt")
        actual = os.path.getsize(path)
        if actual != exp:
            fatal(f"shard {k} size mismatch: replayed {exp} != actual {actual}")
    print(f"phase3 replay OK: {len(exp_sizes)} shards, sizes validated, "
          f"{total_bytes} bytes", flush=True)

    # ---- write index + meta --------------------------------------------------
    src_out = src_arr[final]
    np.savez(out_npz, src=src_out, shard=shard_ids, off=offs,
             length=len_arr[final].astype(np.uint32))

    src_names = [os.path.basename(os.path.normpath(p)) for p in args.inp]
    per_source = {}
    for s, name in enumerate(src_names):
        m = src_out == s
        per_source[name] = {"docs": int(m.sum()), "bytes": int(len_arr[final][m].sum())}
    meta = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dedup_dir": dd,
        "source_dirs": list(args.inp),
        "shard_bytes": SHARD_BYTES,
        "per_source": per_source,
        "validations": {
            "phase0_totals_match_report": True,
            "stage1_offsets_lengths_per_doc_match": True,
            "near_dups": near,
            "shard_sizes_match_actual_files": True,
            "output_bytes_match_report": True,
        },
        "totals": {"docs": int(len(final)), "bytes": total_bytes},
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\nindex written: {out_npz}")
    for name, st in per_source.items():
        print(f"  {name:6s} {st['docs']:>10,} docs  {st['bytes'] / 1e9:6.2f} GB")
    print(f"  TOTAL  {len(final):>10,} docs  {total_bytes / 1e9:6.2f} GB")


if __name__ == "__main__":
    main()