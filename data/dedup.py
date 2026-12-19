"""Oblik data pipeline — stage 3: dedup.

Two passes (spec §5):
1. Exact dedup: sha256 of normalized document text (case/whitespace-insensitive).
2. Near dedup: MinHash LSH (128 perms, 8 bands x 16 rows) over 5-word shingles;
   candidate pairs verified at Jaccard >= 0.8 before dropping. Note: an 8x16
   LSH has an effective detection threshold near 0.9 — P(candidate | J) =
   1-(1-J^16)^8 gives ~20% at J=0.8, ~81% at J=0.9, ~99.8% at J=0.95. That
   recall/speed tradeoff is what the spec's parameters buy; the duplicates
   that matter (very high similarity) are caught.

Scale design (rewritten 2026-12-19; v1 loaded every doc into RAM and used
datasketch — both fatal at ~10M docs):
- Phase 0 streams input, sha256 digest set (~1GB at 10M docs), writes surviving
  ORIGINAL text to stage1.txt plus starts.npy/lengths.npy for random access.
- Phase 1 computes MinHash per doc with numpy uint64 permutations
  h(s) = (a*s + b) mod 2^64 over blake2b-8 of each shingle. Odd a => the
  permutation is a bijection on 64-bit space, so distinct shingle hashes stay
  distinct. Multiprocessing over doc-id ranges; results land in a .npy memmap
  (10GB at 10M docs — disk, not RAM).
- Phase 2 bands one band at a time (bucket dict ~2GB peak), skips buckets
  larger than --max-bucket (default 256) as boilerplate-dominated — this caps
  pair work and kills the spam-family O(n^2) blowup. ALL pairs within a
  surviving bucket are checked (v1 only checked adjacent pairs, silently
  missing most duplicates).
- Phase 3 streams stage1 again and emits surviving docs verbatim — original
  case and paragraph structure preserved (v1 emitted the lowercased,
  whitespace-collapsed normalized text as the corpus).

Deterministic: fixed permutation constants derived from blake2b of fixed
strings, little-endian throughout, doc order = input order. Re-running with
identical input yields identical output. Phases are checkpointed via
.phaseN.done markers in --out; delete markers to redo a phase.

Requires numpy — system python3 has it (2.5.5), the scratch venv does not.
Run with system python3.

Usage:
    python3 data/dedup.py --in data/filtered/bn/ --out data/deduped/bn/
    # cross-source (recommended for the final mix): pass every corpus together
    python3 data/dedup.py --in data/filtered/bn data/filtered/en \
        data/filtered/math data/filtered/code --out data/deduped/all/
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np

NUM_PERMS = 128
BANDS = 8
ROWS = NUM_PERMS // BANDS  # 16
SHINGLE_K = 5
JACCARD_THRESHOLD = 0.8
SHARD_BYTES = 200 * 1024 * 1024  # rolled output shards, matches other stages
PHASE_BATCH = 2000  # docs per MinHash work task


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def exact_hash(text: str) -> bytes:
    return hashlib.sha256(normalize(text).encode("utf-8")).digest()


# Fixed odd multipliers / offsets for h(s) = (a*s + b) mod 2^64.
# Derived once from blake2b of fixed strings — stable across runs and machines.
def _perm_constants():
    a, b = [], []
    for i in range(NUM_PERMS):
        ha = int.from_bytes(hashlib.blake2b(f"oblik-dedup-a-{i}".encode(),
                                            digest_size=8).digest(), "little")
        hb = int.from_bytes(hashlib.blake2b(f"oblik-dedup-b-{i}".encode(),
                                            digest_size=8).digest(), "little")
        a.append(ha | 1)  # force odd => bijection mod 2^64
        b.append(hb)
    return (np.array(a, dtype=np.uint64), np.array(b, dtype=np.uint64))


_PERM_A, _PERM_B = _perm_constants()


def shingle_hashes(text: str) -> np.ndarray:
    words = normalize(text).split()
    blake = hashlib.blake2b
    if len(words) < SHINGLE_K:
        h = blake(normalize(text).encode("utf-8"), digest_size=8).digest()
        return np.frombuffer(h, dtype="<u8").copy()
    return np.fromiter(
        (int.from_bytes(blake(" ".join(words[i:i + SHINGLE_K]).encode("utf-8"),
                                 digest_size=8).digest(), "little")
         for i in range(len(words) - SHINGLE_K + 1)),
        dtype=np.uint64, count=len(words) - SHINGLE_K + 1)


def minhash(shs: np.ndarray) -> np.ndarray:
    # uint64 multiply/add wrap mod 2^64 by construction (C unsigned semantics).
    return (_PERM_A[:, None] * shs[None, :] + _PERM_B[:, None]).min(axis=1)


# ---------------------------------------------------------------- phase 0

def phase0_exact(inps: list[str], out: str) -> dict:
    """Stream input dirs, drop exact-duplicate normalized texts.

    Multiple --in dirs are deduped ACROSS sources: the same CC document can
    appear in both the CC-English stream and FineWeb-2 (both CC-derived), and
    OpenWebMath pages overlap the web crawl. Per-source dedup would miss those.
    """
    stage1 = os.path.join(out, "stage1.txt")
    starts_path = os.path.join(out, "starts.npy")
    lengths_path = os.path.join(out, "lengths.npy")
    seen: set[bytes] = set()
    starts, lengths = [], []
    n_in = n_exact = 0
    first = True
    with open(stage1, "wb") as f:
        for inp in inps:
            for fn in sorted(os.listdir(inp)):
                if not fn.endswith(".txt"):
                    continue
                with open(os.path.join(inp, fn), encoding="utf-8", errors="replace") as fh:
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
                    blob = doc.encode("utf-8")
                    if not first:
                        f.write(b"\n\n")
                    f.write(blob)
                    starts.append(f.tell() - len(blob))
                    lengths.append(len(blob))
                    first = False
                print(f"  exact: {inp}/{fn} — {n_in} docs so far, {n_exact} dups",
                      file=sys.stderr)
    np.save(starts_path, np.array(starts, dtype=np.uint64))
    np.save(lengths_path, np.array(lengths, dtype=np.uint64))
    return {"input_docs": n_in, "exact_dups": n_exact, "survivors": n_in - n_exact}


# ---------------------------------------------------------------- phase 1

_WORKER: dict = {}


def _init_worker(stage1: str, starts_path: str, lengths_path: str):
    _WORKER["f"] = open(stage1, "rb")
    _WORKER["starts"] = np.load(starts_path, mmap_mode="r")
    _WORKER["lengths"] = np.load(lengths_path, mmap_mode="r")


def _minhash_range(task):
    start, end = task
    f = _WORKER["f"]
    starts, lengths = _WORKER["starts"], _WORKER["lengths"]
    out = np.empty((end - start, NUM_PERMS), dtype=np.uint64)
    for i in range(start, end):
        f.seek(int(starts[i]))
        doc = f.read(int(lengths[i])).decode("utf-8", errors="replace")
        out[i - start] = minhash(shingle_hashes(doc))
    return start, out


def phase1_minhash(out: str, procs: int) -> None:
    starts_path = os.path.join(out, "starts.npy")
    lengths_path = os.path.join(out, "lengths.npy")
    minima_path = os.path.join(out, "minima.npy")
    n = len(np.load(starts_path, mmap_mode="r"))
    minima = np.lib.format.open_memmap(minima_path, mode="w+",
                                       dtype=np.uint64, shape=(n, NUM_PERMS))
    tasks = [(i, min(i + PHASE_BATCH, n)) for i in range(0, n, PHASE_BATCH)]
    t0 = time.time()
    done = 0
    with Pool(procs, initializer=_init_worker,
              initargs=(os.path.join(out, "stage1.txt"),
                        starts_path, lengths_path)) as pool:
        for start, arr in pool.imap(_minhash_range, tasks, chunksize=4):
            minima[start:start + len(arr)] = arr
            done += 1
            if done % 50 == 0 or done == len(tasks):
                rate = done * PHASE_BATCH / max(time.time() - t0, 1e-9)
                print(f"  minhash: {done}/{len(tasks)} tasks "
                      f"({rate:.0f} docs/s)", file=sys.stderr)
    del minima  # flush memmap


# ---------------------------------------------------------------- phase 2

def phase2_lsh(out: str, max_bucket: int) -> dict:
    minima = np.load(os.path.join(out, "minima.npy"), mmap_mode="r")
    n = minima.shape[0]
    drop = np.zeros(n, dtype=np.uint8)
    stats = {"near_dups": 0, "buckets": 0, "buckets_skipped_oversize": 0,
             "candidate_pairs": 0}
    blake = hashlib.blake2b
    for b in range(BANDS):
        cols = slice(b * ROWS, (b + 1) * ROWS)
        buckets: dict[int, list[int]] = {}
        CH = 1 << 20
        for c0 in range(0, n, CH):
            chunk = np.ascontiguousarray(minima[c0:c0 + CH, cols])
            for i in range(len(chunk)):
                key = int.from_bytes(blake(chunk[i].tobytes(), digest_size=8).digest(),
                                     "little")
                g = buckets.get(key)
                if g is None:
                    buckets[key] = [c0 + i]
                else:
                    g.append(c0 + i)
        n_b = len(buckets)
        stats["buckets"] += n_b
        for group in buckets.values():
            if len(group) < 2:
                continue
            if len(group) > max_bucket:
                stats["buckets_skipped_oversize"] += 1
                continue
            for i, j in itertools.combinations(group, 2):
                if drop[i] or drop[j]:
                    continue
                stats["candidate_pairs"] += 1
                # Jaccard estimate from the 128-perm MinHash agreement
                if np.count_nonzero(minima[i] == minima[j]) >= int(JACCARD_THRESHOLD * NUM_PERMS):
                    drop[j] = 1
                    stats["near_dups"] += 1
        del buckets
        gc.collect()
        print(f"  band {b}: {n_b} buckets, {stats['near_dups']} dups so far",
              file=sys.stderr)
    np.save(os.path.join(out, "drop.npy"), drop)
    return stats


# ---------------------------------------------------------------- phase 3

def phase3_write(out: str) -> dict:
    """Emit surviving docs verbatim (original case/formatting), rolled shards."""
    stage1 = os.path.join(out, "stage1.txt")
    starts = np.load(os.path.join(out, "starts.npy"), mmap_mode="r")
    lengths = np.load(os.path.join(out, "lengths.npy"), mmap_mode="r")
    drop_path = os.path.join(out, "drop.npy")
    drop = np.load(drop_path, mmap_mode="r") if os.path.exists(drop_path) else None
    n = len(starts)
    kept = output_bytes = shard_bytes = 0
    shard_id = 0
    f = None
    first_in_shard = True
    with open(stage1, "rb") as src:
        for i in range(n):
            if drop is not None and drop[i]:
                continue
            blob_len = int(lengths[i])
            sep = 0 if first_in_shard else 2
            if f is None or shard_bytes + sep + blob_len > SHARD_BYTES:
                if f is not None:
                    f.close()
                f = open(os.path.join(out, f"deduped_{shard_id:05d}.txt"), "wb")
                shard_id += 1
                shard_bytes = 0
                first_in_shard = True
                sep = 0
            if not first_in_shard:
                f.write(b"\n\n")
                shard_bytes += 2
            src.seek(int(starts[i]))
            blob = src.read(blob_len)
            f.write(blob)
            shard_bytes += blob_len
            output_bytes += blob_len
            kept += 1
            first_in_shard = False
    if f is not None:
        f.close()
    return {"output_docs": kept, "output_shards": shard_id,
            "output_bytes": output_bytes}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, nargs="+",
                    help="one or more directories of *.filtered.txt (deduped "
                         "across sources — pass all corpora together so CC/"
                         "FineWeb-2/OpenWebMath overlap is caught)")
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--exact-only", action="store_true",
                    help="skip MinHash (fast pass)")
    ap.add_argument("--procs", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--max-bucket", type=int, default=256,
                    help="skip LSH buckets larger than this (boilerplate guard)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    def marker(phase: str) -> str:
        return os.path.join(args.out, f".{phase}.done")

    # Phase 0: exact dedup
    if os.path.exists(marker("phase0")):
        with open(os.path.join(args.out, "phase0_report.json")) as fh:
            stats = json.load(fh)
        print(f"phase0 cached: {stats}")
    else:
        t0 = time.time()
        stats = phase0_exact(args.inp, args.out)
        stats["seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(args.out, "phase0_report.json"), "w") as fh:
            json.dump(stats, fh)
        open(marker("phase0"), "w").close()
        print(f"phase0 exact dedup: {stats}")

    lsh_stats = None
    if not args.exact_only:
        if not os.path.exists(marker("phase1")):
            t0 = time.time()
            phase1_minhash(args.out, args.procs)
            with open(os.path.join(args.out, "phase1_report.json"), "w") as fh:
                json.dump({"seconds": round(time.time() - t0, 1)}, fh)
            open(marker("phase1"), "w").close()
        if not os.path.exists(marker("phase2")):
            t0 = time.time()
            lsh_stats = phase2_lsh(args.out, args.max_bucket)
            with open(os.path.join(args.out, "phase2_report.json"), "w") as fh:
                json.dump({**lsh_stats, "seconds": round(time.time() - t0, 1)}, fh)
            open(marker("phase2"), "w").close()
        else:
            with open(os.path.join(args.out, "phase2_report.json")) as fh:
                lsh_stats = json.load(fh)
        print(f"phase2 near dedup: {lsh_stats}")

    # Phase 3: emit survivors + report
    report = dict(stats)
    if lsh_stats is not None:
        report.update({k: v for k, v in lsh_stats.items() if k != "seconds"})
    t0 = time.time()
    report.update(phase3_write(args.out))
    report["seconds_phase3"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "dedup_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    open(marker("phase3"), "w").close()
    print(f"done: {report['output_docs']} docs -> {args.out} "
          f"({report['output_bytes'] / 1e9:.1f}GB)")


if __name__ == "__main__":
    main()