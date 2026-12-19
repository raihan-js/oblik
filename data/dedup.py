"""Oblik data pipeline — stage 3: dedup.

Two passes (spec §5):
1. Exact dedup: sha256 of normalized document text.
2. Near dedup: MinHash LSH (128 perms, 8 bands x 16 rows) over 5-word shingles.

Usage:
    python data/dedup.py --in data/filtered/bn/ --out data/deduped/bn/
    python data/dedup.py --in data/filtered/en/ --out data/deduped/en/ --exact-only
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys

try:
    import datasketch
except ImportError:
    datasketch = None  # exact-only mode still works without it

NUM_PERMS = 128
BANDS = 8
ROWS = NUM_PERMS // BANDS  # 16


def normalize(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def exact_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def shingles(text: str, k: int = 5) -> set:
    words = normalize(text).split()
    if len(words) < k:
        return {normalize(text)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="directory of *.filtered.txt")
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--exact-only", action="store_true", help="skip MinHash (fast pass)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    docs = []
    for fn in sorted(os.listdir(args.inp)):
        if not fn.endswith(".txt"):
            continue
        with open(os.path.join(args.inp, fn), encoding="utf-8", errors="replace") as f:
            docs.extend(d.strip() for d in f.read().split("\n\n") if d.strip())
    print(f"loaded {len(docs)} docs")

    # Pass 1: exact dedup
    seen = set()
    stage1 = []
    for d in docs:
        h = exact_hash(d)
        if h in seen:
            continue
        seen.add(h)
        stage1.append(d)
    print(f"exact dedup: {len(docs)} -> {len(stage1)}")

    # Pass 2: MinHash LSH near-dedup
    if not args.exact_only:
        if datasketch is None:
            print("WARN: datasketch not installed — skipping near-dedup "
                  "(pip install datasketch for the full pipeline)", file=sys.stderr)
        else:
            buckets = [dict() for _ in range(BANDS)]
            minhashes = []
            for i, d in enumerate(stage1):
                mh = datasketch.MinHash(num_perm=NUM_PERMS)
                for s in shingles(d):
                    mh.update(s.encode("utf-8"))
                minhashes.append(mh)
                for b in range(BANDS):
                    key = tuple(mh.values[b * ROWS:(b + 1) * ROWS])
                    buckets[b].setdefault(key, []).append(i)
            drop = set()
            for b in range(BANDS):
                for group in buckets[b].values():
                    if len(group) < 2:
                        continue
                    for i, j in zip(group, group[1:]):
                        if i in drop or j in drop:
                            continue
                        # candidate pair: verify Jaccard estimate before dropping
                        if minhashes[i].jaccard(minhashes[j]) >= 0.8:
                            drop.add(j)
            stage2 = [d for i, d in enumerate(stage1) if i not in drop]
            print(f"near dedup (J>=0.8): {len(stage1)} -> {len(stage2)}")
    else:
        stage2 = stage1

    out_path = os.path.join(args.out, "deduped.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(stage2))
    print(f"wrote {out_path} ({len(stage2)} docs)")


if __name__ == "__main__":
    main()