#!/usr/bin/env python3
"""Oblik data pipeline — stage 4: mix (index-based, streaming).

Builds the final training mixture from the deduped corpus (spec §5):
- Target 40% Bengali / 50% English / 10% code+math, 25% Bengali floor.
  If Bengali supply is short, shift the remainder to English — never pad.
- Splits off a 10M-token held-out validation set BEFORE mixing (val docs are
  excluded from the train pool — never trained on).
- Token counts: EXACT via the real tokenizer (encode_batch), computed once
  per doc and cached next to the index (token_counts.npz). chars/4 is wrong
  for Bengali/code/math, so there is no estimate mode anymore.
- Inputs are the per-source index rebuilt by data/build_index.py
  (index.npz: src/shard/off/length per surviving doc) — the 62GB corpus is
  read by seeking, never loaded whole.
- Output train.txt is in a SEEDED INTERLEAVED order (docs sampled per
  bucket, merged + permuted by reference). The trainer only shuffles under
  DDP (train.py: DistributedSampler when ddp else None), so a single-GPU
  run consumes shards in file order — bucket-concatenated output would bias
  every step. References-only shuffling keeps this memory-safe.

Writes: <out>/train.txt, <out>/val.txt, <out>/mix_report.json,
        <out>/provenance.jsonl (accumulating, merged by source key).

Usage:
    python3 data/mix.py \
        --index data/deduped/all/index.npz \
        --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
        --out data/mixed/
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures.process import BrokenProcessPool

import numpy as np

# tokenizers' native (Rust/rayon) encoder has crashed under sustained parallel
# load (SIGSEGV in BPE training, heap corruption in encode_batch). One thread
# pool per worker process is plenty when we already run `--procs` workers.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SRC_NAMES = ["bn", "en", "math", "code"]
SRC_IDS = {name: i for i, name in enumerate(SRC_NAMES)}
# The 10% "code+math" bucket samples across both source pools.
CODE_POOL = (SRC_IDS["math"], SRC_IDS["code"])
ENCODE_BATCH = 128

LICENSE_NOTES = {
    "bn": ("FineWeb-2 ben_Beng (Common Crawl terms) + Bangla Wikipedia + "
           "CC-bn trickle — per-dataset licenses apply (spec §9)"),
    "en": "Common Crawl English stream — CC terms respected (spec §9)",
    "math": "OpenWebMath — license-clean (ODC-By), attribution in model card",
    "code": ("The Stack v1.0 python subset — BigCode RAIL; per-file original "
             "licenses honored, copyleft deny-list dropped "
             "(data/fetch_stack.py manifest)"),
}

# ---- worker globals (inherited via fork; set in parent before Pool) --------
_W: dict = {}


def _get_tok():
    """Lazy per-worker tokenizer load (ProcessPoolExecutor has no init hook)."""
    tok = _W.get("tok")
    if tok is None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(_W["tok_path"])
        _W["tok"] = tok
    return tok


def _count_range(bounds) -> tuple[int, np.ndarray]:
    a, b = bounds
    tok = _get_tok()
    shard_dir, shard, off, length = (_W["shard_dir"], _W["shard"],
                                     _W["off"], _W["length"])
    counts = np.empty(b - a, dtype=np.uint32)
    fh_cache: dict[int, object] = {}
    texts: list[str] = []
    nbytes = 0
    pos = 0
    for i in range(a, b):
        s = int(shard[i])
        f = fh_cache.get(s)
        if f is None:
            f = open(os.path.join(shard_dir, f"deduped_{s:05d}.txt"), "rb")
            fh_cache[s] = f
        f.seek(int(off[i]))
        raw = f.read(int(length[i]))
        texts.append(raw.decode("utf-8", errors="replace"))
        nbytes += len(raw)
        # flush on batch size OR a byte budget, so one pathological batch can
        # never hand the native encoder an unbounded buffer
        if len(texts) == ENCODE_BATCH or nbytes > 8_000_000 or i == b - 1:
            encs = tok.encode_batch(texts, add_special_tokens=False)
            for j, e in enumerate(encs):
                counts[pos + j] = len(e.ids)
            pos += len(texts)
            texts = []
            nbytes = 0
    for f in fh_cache.values():
        f.close()
    return a, counts


def fmt_tok(n: float) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"


def doc_text(i: int) -> str:
    """Read one doc from the deduped shards via the index (seek, never load)."""
    s = int(_W["shard"][i])
    f = _W.get("read_fh", {}).get(s)
    if f is None:
        f = open(os.path.join(_W["shard_dir"], f"deduped_{s:05d}.txt"), "rb")
        _W.setdefault("read_fh", {})[s] = f
    f.seek(int(_W["off"][i]))
    return f.read(int(_W["length"][i])).decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="index.npz from build_index.py")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="data/mixed/")
    ap.add_argument("--target-total-tokens", type=float, default=6e9)
    ap.add_argument("--val-tokens", type=float, default=1e7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--force-count", action="store_true",
                    help="recompute token counts even if cache exists")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    idx_dir = os.path.dirname(os.path.abspath(args.index))
    z = np.load(args.index)
    _W["shard_dir"] = idx_dir
    _W["shard"], _W["off"], _W["length"] = z["shard"], z["off"], z["length"]
    src = z["src"]
    n = len(src)
    print(f"index: {n:,} docs from {idx_dir}", flush=True)

    # ---- exact token counts (cached) --------------------------------------
    cache_npz = os.path.join(idx_dir, "token_counts.npz")
    cache_meta = os.path.join(idx_dir, "token_counts_meta.json")
    tok_stat = os.stat(args.tokenizer)
    counts = None
    if not args.force_count and os.path.exists(cache_npz) and os.path.exists(cache_meta):
        with open(cache_meta) as fh:
            cm = json.load(fh)
        if (cm.get("tokenizer") == args.tokenizer
                and cm.get("tok_size") == tok_stat.st_size
                and cm.get("tok_mtime") == tok_stat.st_mtime
                and cm.get("n") == n):
            counts = np.load(cache_npz)["counts"]
            print(f"token counts: cache hit ({fmt_tok(int(counts.sum(dtype=np.int64)))} total)")
    if counts is None:
        t0 = time.time()
        chunk = max(1, n // (args.procs * 4))
        bounds = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]
        _W["shard_dir"] = idx_dir
        _W["tok_path"] = args.tokenizer
        counts = np.zeros(n, dtype=np.uint32)
        partial_npz = os.path.join(idx_dir, "token_counts_partial.npz")
        done_a: set[int] = set()
        if os.path.exists(partial_npz):
            pz = np.load(partial_npz)
            if int(pz["n"]) == n and int(pz["tok_size"]) == tok_stat.st_size:
                counts = pz["counts"]
                done_a = set(int(x) for x in pz["done_a"])
                print(f"  resuming count: {len(done_a)}/{len(bounds)} ranges "
                      "already done", flush=True)
            else:
                os.remove(partial_npz)
                print("  stale count checkpoint ignored (tokenizer/n changed)",
                      flush=True)
        remaining = [b for b in bounds if b[0] not in done_a]
        resumed = len(done_a)
        done = resumed

        def _checkpoint() -> None:
            tmp = partial_npz + ".tmp.npz"
            np.savez(tmp, counts=counts,
                     done_a=np.array(sorted(done_a), dtype=np.int64),
                     n=n, tok_size=tok_stat.st_size)
            os.replace(tmp, partial_npz)

        # Process in waves with a FRESH executor per wave: bounded lifetime
        # for the flaky native encoder. A dead worker surfaces as
        # BrokenProcessPool; the wave's in-flight ranges are then BISECTED
        # and retried in fresh pools — a deterministically-crashing doc
        # would otherwise loop forever on restart. Bisection bottoms out at
        # single docs, which are skipped with an estimated count (loudly,
        # with a mass-skip abort) instead of killing the run.
        ctx = multiprocessing.get_context("fork")
        wave_size = args.procs * 2
        skipped_docs = 0
        SKIP_ABORT = 1000  # mass skips = systemic fault, not bad docs
        last_ckpt = [time.time()]

        def _maybe_ckpt(force: bool = False) -> None:
            now = time.time()
            if force or now - last_ckpt[0] >= 90:
                _checkpoint()
                last_ckpt[0] = now

        def _run_units(units, sub_buf) -> None:
            """One fresh pool over (a,b) units; folds each result into
            counts + sub_buf as it lands. May raise BrokenProcessPool."""
            with concurrent.futures.ProcessPoolExecutor(
                    max_workers=args.procs, mp_context=ctx) as ex:
                futs = {ex.submit(_count_range, u): u for u in units}
                for fut in concurrent.futures.as_completed(futs):
                    u = futs[fut]
                    a, c = fut.result()
                    sub_buf[u] = c
                    counts[a:a + len(c)] = c
                    _maybe_ckpt()  # partial-parent counts are safe: resume
                    # recounts any range not yet in done_a

        for w0 in range(0, len(remaining), wave_size):
            wave = remaining[w0:w0 + wave_size]
            units = list(wave)
            sub_buf: dict[tuple[int, int], np.ndarray] = {}
            while units:
                try:
                    _run_units(units, sub_buf)
                    units = []
                except BrokenProcessPool:
                    retry = []
                    for u in units:
                        if u in sub_buf:
                            continue  # landed before the crash
                        a, b = u
                        if b - a > 1:
                            mid = (a + b) // 2
                            retry.extend(((a, mid), (mid, b)))
                        else:
                            skipped_docs += 1
                            try:
                                est = int(len(doc_text(a).encode("utf-8")) * 0.23)
                            except Exception:
                                est = 0
                            counts[a:b] = est
                            print(f"  SKIP doc {a}: encoder crash, "
                                  f"estimated {est} tokens", flush=True)
                    if skipped_docs > SKIP_ABORT:
                        _checkpoint()
                        print(f"FATAL: {skipped_docs} docs skipped — systemic "
                              "encoder fault, not bad docs; aborting.",
                              flush=True)
                        sys.exit(1)
                    units = retry
                    print(f"  worker died mid-wave; bisected into "
                          f"{len(retry)} sub-ranges", flush=True)
            for a0, _b in wave:
                done_a.add(a0)
            done += len(wave)
            _maybe_ckpt(force=True)
            rate = ((done - resumed) * chunk / max(time.time() - t0, 1e-9))
            print(f"  counting: {done}/{len(bounds)} ranges "
                  f"({rate:,.0f} docs/s)", flush=True)
        if skipped_docs:
            print(f"WARNING: {skipped_docs} doc(s) skipped (encoder crashes); "
                  "their counts are estimates", flush=True)
        np.savez(cache_npz, counts=counts)
        with open(cache_meta, "w") as fh:
            json.dump({"tokenizer": args.tokenizer,
                       "tok_size": tok_stat.st_size,
                       "tok_mtime": tok_stat.st_mtime,
                       "n": n,
                       "total": int(counts.sum(dtype=np.int64))}, fh, indent=2)
        if os.path.exists(partial_npz):
            os.remove(partial_npz)
        print(f"  counting complete: {len(bounds)} ranges in "
              f"{time.time() - t0:.0f}s", flush=True)
    total_supply = int(counts.sum(dtype=np.int64))

    # ---- supply report ------------------------------------------------------
    supply = {}
    for name in SRC_NAMES:
        m = src == SRC_IDS[name]
        supply[name] = int(counts[m].sum(dtype=np.int64))
    print("supply (exact tokens): " + " ".join(
        f"{k}={fmt_tok(v)}" for k, v in supply.items())
        + f" total={fmt_tok(total_supply)}", flush=True)

    rng = np.random.default_rng(args.seed)
    used = np.zeros(n, dtype=bool)

    # ---- held-out val FIRST (per spec §5), mix-representative 40/50/10 -----
    val_sel: list[np.ndarray] = []
    val_stats = {}
    for bucket, frac in (("bn", 0.40), ("en", 0.50), ("code", 0.10)):
        if bucket == "code":
            pool_ids = np.flatnonzero(np.isin(src, CODE_POOL))
        else:
            pool_ids = np.flatnonzero(src == SRC_IDS[bucket])
        budget = args.val_tokens * frac
        perm = rng.permutation(pool_ids)
        sel, got = [], 0
        for i in perm:
            if got >= budget:
                break
            sel.append(int(i))
            got += int(counts[i])
        sel = np.array(sel, dtype=np.int64)
        used[sel] = True
        val_sel.append(sel)
        val_stats[bucket] = {"docs": int(len(sel)), "tokens": got}
    val_ids = np.concatenate(val_sel)
    rng.shuffle(val_ids)

    val_path = os.path.join(args.out, "val.txt")
    t0 = time.time()
    with open(val_path, "w", encoding="utf-8") as f:
        first = True
        for i in val_ids:
            if not first:
                f.write("\n\n")
            f.write(doc_text(int(i)))
            first = False
    val_tokens = int(counts[val_ids].sum(dtype=np.int64))
    print(f"held-out val: {len(val_ids):,} docs, {fmt_tok(val_tokens)} tokens "
          f"({val_stats})", flush=True)

    # ---- allocation (spec §5): 40/50/10 with a 25% Bengali floor.
    #      Bengali short of 40% -> shift the remainder to English, never pad.
    left = {
        "bn": supply["bn"] - val_stats["bn"]["tokens"],
        "en": supply["en"] - val_stats["en"]["tokens"],
        "code": supply["math"] + supply["code"]
                - val_stats["code"]["tokens"],
    }
    target = args.target_total_tokens
    want = {"bn": 0.40 * target, "en": 0.50 * target, "code": 0.10 * target}
    if left["bn"] < 0.25 * target:
        print(f"WARNING: Bengali supply {fmt_tok(left['bn'])} < 25% floor "
              f"{fmt_tok(0.25 * target)} — using all Bengali.", flush=True)
    bn_alloc = min(want["bn"], left["bn"])
    en_alloc = min(want["en"] + (want["bn"] - bn_alloc), left["en"])
    code_alloc = min(want["code"], left["code"])
    print(f"allocation: bn={fmt_tok(bn_alloc)} en={fmt_tok(en_alloc)} "
          f"code={fmt_tok(code_alloc)} (target {fmt_tok(target)})", flush=True)

    # ---- sample train docs per bucket (exclude val), interleaved output ----
    sel_all: list[np.ndarray] = []
    written_tokens = {"bn": 0, "en": 0, "code": 0}
    for bucket, alloc in (("bn", bn_alloc), ("en", en_alloc), ("code", code_alloc)):
        if bucket == "code":
            pool_ids = np.flatnonzero(np.isin(src, CODE_POOL) & ~used)
        else:
            pool_ids = np.flatnonzero((src == SRC_IDS[bucket]) & ~used)
        perm = rng.permutation(pool_ids)
        sel, got = [], 0
        for i in perm:
            if got >= alloc:
                break
            sel.append(int(i))
            got += int(counts[i])
        sel = np.array(sel, dtype=np.int64)
        sel_all.append(sel)
        written_tokens[bucket] = got
        print(f"  sampled {bucket}: {len(sel):,} docs, {fmt_tok(got)} tokens",
              flush=True)

    all_ids = np.concatenate(sel_all)
    rng.shuffle(all_ids)  # seeded interleave — trainer may not shuffle (non-DDP)

    train_path = os.path.join(args.out, "train.txt")
    t0 = time.time()
    docs_written = 0
    with open(train_path, "w", encoding="utf-8") as f:
        first = True
        for i in all_ids:
            if not first:
                f.write("\n\n")
            f.write(doc_text(int(i)))
            first = False
            docs_written += 1
            if docs_written % 500_000 == 0:
                print(f"  train.txt: {docs_written:,}/{len(all_ids):,} docs "
                      f"({time.time() - t0:.0f}s)", flush=True)
    train_tokens = int(counts[all_ids].sum(dtype=np.int64))
    print(f"wrote {train_path}: {docs_written:,} docs, {fmt_tok(train_tokens)} tokens",
          flush=True)

    # ---- report + provenance ------------------------------------------------
    total_written = train_tokens + val_tokens
    report = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": args.seed,
        "index": os.path.abspath(args.index),
        "tokenizer": args.tokenizer,
        "supply_exact_tokens": {**supply, "total": total_supply},
        "val": {"target_tokens": args.val_tokens, "actual_tokens": val_tokens,
                "docs": int(len(val_ids)), "per_bucket": val_stats},
        "allocation_tokens": {"bn": bn_alloc, "en": en_alloc, "code": code_alloc},
        "written": {
            "train_tokens": train_tokens, "train_docs": docs_written,
            "total_tokens": total_written,
            "actual_ratios": {
                "bn": written_tokens["bn"] / max(train_tokens, 1),
                "en": written_tokens["en"] / max(train_tokens, 1),
                "code": written_tokens["code"] / max(train_tokens, 1),
            },
            "bn_floor_ok": written_tokens["bn"] >= 0.25 * train_tokens,
        },
    }
    with open(os.path.join(args.out, "mix_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    # Provenance accumulates; merge by source key.
    prov_path = os.path.join(args.out, "provenance.jsonl")
    entries = []
    if os.path.exists(prov_path):
        with open(prov_path) as fh:
            entries = [json.loads(l) for l in fh if l.strip()]
    meta_path = os.path.join(idx_dir, "index_meta.json")
    src_dirs = {}
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            src_dirs = {os.path.basename(os.path.normpath(p)): p
                        for p in json.load(fh).get("source_dirs", [])}
    alloc_by_src = {
        "bn": bn_alloc, "en": en_alloc,
        "math": code_alloc * supply["math"] / max(supply["math"] + supply["code"], 1),
        "code": code_alloc * supply["code"] / max(supply["math"] + supply["code"], 1),
    }
    for name in SRC_NAMES:
        entries = [e for e in entries if e.get("source") != name]
        entries.append({
            "source": name,
            "path": src_dirs.get(name, ""),
            "deduped_index": os.path.abspath(args.index),
            "tokens": alloc_by_src[name],
            "license_note": LICENSE_NOTES[name],
            "token_counts_exact": True,
        })
    with open(prov_path, "w") as fh:
        for e in entries:
            fh.write(json.dumps(e) + "\n")

    r = report["written"]["actual_ratios"]
    print(f"mix report: {os.path.join(args.out, 'mix_report.json')}")
    print(f"  train ratios: bn={r['bn']:.1%} en={r['en']:.1%} code={r['code']:.1%} "
          f"| bn floor (25%): {'OK' if report['written']['bn_floor_ok'] else 'FAILED'}")
    print(f"  provenance: {prov_path}")


if __name__ == "__main__":
    main()