#!/usr/bin/env python3
"""Oblik data pipeline — stage 5: tokenize text -> uint32 .bin shards.

Output format is what train.py's PackedDataset expects: *.bin files of
uint32 token ids; the trainer packs fixed-length seqs and drops each
shard's tail (< seq_len tokens).

Why not train/train.py --tokenize-only: that helper reads the whole file and
holds one Python list of ids — fine for a 50M-token smoke slice, impossible
for the 6B-token phase-1 mix (~24GB of ints). This streams:

  - reads the input in byte-range chunks (one per worker; procs=1 default)
  - splits each chunk into lines and encode_batch()es them in batches.
    Safe because the Oblik tokenizer uses BertPreTokenizer (whitespace +
    punctuation splits): whitespace produces no tokens, so encoding line
    batches separately yields the same id stream as encoding the whole text
    (except at the <=procs-1 chunk boundaries, where a multibyte char may
    become U+FFFD on both sides — a handful of tokens out of billions).
  - buffers ids and rolls them into .bin shards at --max-shard-tokens.

Usage:
    # phase 0 smoke (single stream, 50M-token cap):
    python3 data/tokenize_stream.py --in data/mixed/train.txt \
        --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
        --out data/tokens/phase0 --max-tokens 50000000 \
        --max-shard-tokens 60000000

    # phase 1 (parallel over the full mix):
    python3 data/tokenize_stream.py --in data/mixed/train.txt \
        --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
        --out data/tokens/train --procs 12
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time

import numpy as np

_READ_BLOCK = 8 << 20  # 8MB raw reads
_LINE_BATCH = 512

_W: dict = {}


def _init_worker(tok_path: str) -> None:
    from tokenizers import Tokenizer
    _W["tok"] = Tokenizer.from_file(tok_path)


def _tokenize_chunk(args) -> tuple[int, list[str], int]:
    """Encode [start, end) of the input file. Returns (worker, shard_files,
    tokens). Shards are named shard_{w:02d}_{k:05d}.bin so any parallel
    ordering still sorts cleanly for PackedDataset.

    Streams: reads _READ_BLOCK blocks and encodes line batches as lines
    complete, so memory stays bounded regardless of input size. (An earlier
    version slurped the whole byte range first — OOM-killed on 2026-12-20
    while tokenizing a 43.7GB input with a 50M-token cap; the cap only
    stopped encoding, the slurp had already eaten the machine.)
    """
    w, start, end, path, out_dir, max_shard, max_tokens = args
    tok = _W["tok"]
    os.makedirs(out_dir, exist_ok=True)
    shards: list[str] = []
    t0 = time.time()

    out_buf: list[np.ndarray] = []
    out_tokens = 0     # tokens currently buffered (reset on each roll)
    produced = 0       # tokens emitted by this worker (never reset)
    shard_k = 0
    pending: list[str] = []

    def roll(force: bool = False) -> None:
        nonlocal out_buf, out_tokens, shard_k
        if not out_buf:
            return
        flat = np.concatenate(out_buf)
        take = flat.size if force or not max_shard else min(flat.size, max_shard)
        part = os.path.join(out_dir, f"shard_{w:02d}_{shard_k:05d}.bin")
        flat[:take].tofile(part)
        shards.append(part)
        shard_k += 1
        rest = flat[take:]
        out_buf[:] = [rest] if rest.size else []
        out_tokens = int(rest.size)

    def flush_lines(batch: list[str]) -> None:
        nonlocal produced, out_tokens
        if not batch:
            return
        encs = tok.encode_batch(batch, add_special_tokens=False)
        for e in encs:
            ids = e.ids
            if not ids:
                continue
            out_buf.append(np.asarray(ids, dtype=np.uint32))
            produced += len(ids)
            out_tokens += len(ids)
        while max_shard and out_tokens >= max_shard:
            roll()

    stopped = False
    carry = b""
    remaining = end - start
    with open(path, "rb") as f:
        f.seek(start)
        while remaining > 0:
            block = f.read(min(_READ_BLOCK, remaining))
            if not block:
                break
            remaining -= len(block)
            block = carry + block
            nl = block.rfind(b"\n")
            if nl < 0:
                carry = block              # no complete line yet; keep bytes
                continue
            carry = block[nl + 1:]         # trailing partial line held over
            for ln in block[:nl].decode("utf-8", errors="replace").split("\n"):
                pending.append(ln)
                if len(pending) >= _LINE_BATCH:
                    flush_lines(pending)
                    pending = []
                    if max_tokens and produced >= max_tokens:
                        stopped = True
                        break
            if stopped:
                break
    if not stopped and carry:
        # Final line of the file (or tail fragment of a parallel chunk
        # boundary) — encode it too.
        pending.append(carry.decode("utf-8", errors="replace"))
        flush_lines(pending)
        pending = []
    if not stopped:
        flush_lines(pending)
    roll(force=True)
    return w, shards, produced


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--max-shard-tokens", type=int, default=512 * 1024 * 1024)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="stop after this many tokens (single-proc only)")
    args = ap.parse_args()
    if args.max_tokens and args.procs > 1:
        raise SystemExit("--max-tokens with --procs>1 is not supported "
                         "(use procs=1 for capped smoke runs)")
    os.makedirs(args.out, exist_ok=True)
    size = os.path.getsize(args.inp)

    t0 = time.time()
    tasks = []
    if args.procs == 1:
        tasks.append((0, 0, size, args.inp, args.out,
                      args.max_shard_tokens, args.max_tokens))
    else:
        for w in range(args.procs):
            start = size * w // args.procs
            end = size * (w + 1) // args.procs
            tasks.append((w, start, end, args.inp, args.out,
                          args.max_shard_tokens, 0))

    total_tokens = 0
    n_shards = 0
    with multiprocessing.Pool(args.procs, initializer=_init_worker,
                              initargs=(args.tokenizer,)) as pool:
        for w, shards, toks in pool.imap_unordered(_tokenize_chunk, tasks):
            total_tokens += toks
            n_shards += len(shards)
            print(f"  worker {w}: {toks:,} tokens -> {len(shards)} shards "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)

    dt = max(time.time() - t0, 1e-9)
    print(f"tokenized {total_tokens:,} tokens into {n_shards} shards in "
          f"{args.out} ({dt / 60:.1f} min, {total_tokens / dt:,.0f} tok/s)")
    if args.max_tokens and total_tokens < args.max_tokens:
        print(f"NOTE: produced {total_tokens:,} < requested cap "
              f"{args.max_tokens:,} (input exhausted)")


if __name__ == "__main__":
    main()