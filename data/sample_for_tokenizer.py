#!/usr/bin/env python3
"""Build the stratified text sample used to train the Oblik tokenizer.

File-level uniform sample (seeded) from the filtered corpora at target mix
ratios (40% bn / 50% en / 10% code+math), truncated at "\n\n" doc boundaries.

Uses the PRE-dedup corpora on purpose: cross-source dedup removed only ~2.3%
of docs, which does not change the BPE training distribution, and this keeps
tokenizer training on the critical path while the dedup source index is
rebuilt (data/build_index.py).

Val files are disjoint from train files (separate seed stream + exclusion).

Usage:
    python3 data/sample_for_tokenizer.py --out-dir /tmp/opencode/tok-sample
"""

from __future__ import annotations

import argparse
import os
import random

# Target mix ratios (spec §5). math/code split 5/5 within the 10% slice.
RATIOS = [("bn", 0.40), ("en", 0.50), ("math", 0.05), ("code", 0.05)]


def _read(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def sample_dir(dirpath: str, rng: random.Random, budget: int,
               exclude: set[str]) -> tuple[str, int]:
    """Take shuffled files until `budget` bytes; truncate the last at a doc
    boundary. Returns (text, bytes_used).

    NB: truncation is done at the BYTE level — slicing the decoded str by a
    byte budget over-counts for Bengali (3 bytes/char): a "60MB" budget
    yielded ~165MB of file on 2026-12-20 before this was fixed.
    """
    files = [f for f in sorted(os.listdir(dirpath))
             if f.endswith(".txt") and f not in exclude]
    rng.shuffle(files)
    parts: list[str] = []
    total = 0
    for fn in files:
        if total >= budget:
            break
        size = os.path.getsize(os.path.join(dirpath, fn))
        if total + size <= budget:
            parts.append(_read(os.path.join(dirpath, fn)))
            total += size
        else:
            raw_b = _read(os.path.join(dirpath, fn)).encode("utf-8")
            cut = raw_b.rfind(b"\n\n", 0, budget - total)
            if cut > 0:
                parts.append(raw_b[:cut].decode("utf-8", errors="replace"))
                total = budget
            break
    return "\n\n".join(parts), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="data/filtered")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--train-mb", type=int, default=150,
                    help="keep modest: BpeTrainer on one big string can peak "
                         "at ~50x the text size in RAM (500MB sample OOM-killed "
                         "a 31GB box on 2026-12-20)")
    ap.add_argument("--val-mb", type=int, default=25)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- val first (bn + en only — the TPW gate measures those two),
    #      then exclude val files from the train pool -----------------------
    rng_v = random.Random(args.seed + 1)
    val_budget = args.val_mb * 1_000_000
    used: dict[str, set[str]] = {}
    val_parts: list[str] = []
    val_total = 0
    for name in ("bn", "en"):
        d = os.path.join(args.corpora, name)
        files = [f for f in sorted(os.listdir(d)) if f.endswith(".txt")]
        rng_v.shuffle(files)
        # one file per source, truncated to the remaining val budget
        remain = val_budget - val_total
        if remain <= 0 or not files:
            continue
        raw_b = _read(os.path.join(d, files[0])).encode("utf-8")
        cut = raw_b.rfind(b"\n\n", 0, remain)
        chunk = raw_b[:cut] if cut > 0 else raw_b[:remain]
        val_parts.append(chunk.decode("utf-8", errors="replace"))
        val_total += len(chunk)
        used.setdefault(name, set()).add(files[0])

    # ---- train pool: per-source ratios, excluding val files ----------------
    rng_t = random.Random(args.seed)
    train_budget = args.train_mb * 1_000_000
    parts: list[str] = []
    stats: dict[str, int] = {}
    for name, ratio in RATIOS:
        text, used_b = sample_dir(
            os.path.join(args.corpora, name), rng_t,
            int(train_budget * ratio), used.get(name, set()))
        parts.append(text)
        stats[name] = used_b
        print(f"train sample {name:6s}: {used_b / 1e6:7.1f} MB "
              f"(target {train_budget * ratio / 1e6:.1f} MB)", flush=True)

    train_path = os.path.join(args.out_dir, "train.txt")
    val_path = os.path.join(args.out_dir, "val.txt")
    with open(train_path, "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(parts))
    with open(val_path, "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(val_parts))
    print(f"wrote {train_path} "
          f"({os.path.getsize(train_path) / 1e6:.1f} MB) and {val_path} "
          f"({os.path.getsize(val_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()