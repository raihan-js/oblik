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

Crash-resume (added 2026-12-21 after a worker died of a general protection
fault mid-run — the machine is reboot-prone; see also the pool deadlock this
replaces): with procs=1 the task runs IN-PROCESS (no multiprocessing.Pool —
a pool worker that dies mid-task deadlocks the parent forever, because the
lost task is never requeued). State is checkpointed to <out>/.progress.json
after every shard roll: bytes_done (line-aligned), tokens_done, shard_k.
Re-run with --resume to continue; a crash loses at most one shard of work.
procs>1 keeps the old pool behavior and does NOT support --resume.

Usage:
    # phase 1 slice (capped, resumable — the launcher retries on crash):
    python3 data/tokenize_stream.py --in data/mixed/train.txt \
        --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
        --out data/tokens/train --procs 1 --max-tokens 750000000 \
        --max-shard-tokens 50000000 --resume

    # full mix (parallel over the whole file, no resume):
    python3 data/tokenize_stream.py --in data/mixed/train.txt \
        --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
        --out data/tokens/train --procs 12
"""

from __future__ import annotations

import argparse
import json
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


def _progress_path(out_dir: str) -> str:
    return os.path.join(out_dir, ".progress.json")


def _write_progress(out_dir: str, bytes_done: int, tokens_done: int,
                    shard_k: int, complete: bool) -> None:
    """Atomically checkpoint resume state (tmp + rename)."""
    st = {"bytes_done": bytes_done, "tokens_done": tokens_done,
          "shard_k": shard_k, "complete": complete}
    p = _progress_path(out_dir)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, p)


def _read_progress(out_dir: str) -> dict | None:
    p = _progress_path(out_dir)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _tokenize_chunk(args) -> tuple[int, list[str], int]:
    """Encode [start, end) of the input file. Returns (worker, shard_files,
    tokens). Shards are named shard_{w:02d}_{k:05d}.bin so any parallel
    ordering still sorts cleanly for PackedDataset.

    Streams: reads _READ_BLOCK blocks and encodes line batches as lines
    complete, so memory stays bounded regardless of input size. (An earlier
    version slurped the whole byte range first — OOM-killed on 2026-12-20
    while tokenizing a 43.7GB input with a 50M-token cap; the cap only
    stopped encoding, the slurp had already eaten the machine.)

    args = (w, start, end, path, out_dir, max_shard, max_tokens, resume)
    where resume is None or a .progress.json dict from a previous attempt
    (tokens_done is the count to treat as already produced; shard_k the
    next shard index to write).
    """
    w, start, end, path, out_dir, max_shard, max_tokens, resume = args
    tok = _W["tok"]
    os.makedirs(out_dir, exist_ok=True)
    shards: list[str] = []
    t0 = time.time()

    tokens_base = resume["tokens_done"] if resume else 0
    shard_k = resume["shard_k"] if resume else 0

    out_buf: list[np.ndarray] = []
    out_tokens = 0       # tokens currently buffered (reset on each roll)
    produced = 0         # tokens encoded by this attempt (never reset)
    rolled_tokens = 0    # tokens written to shards by this attempt
    pending: list[tuple[bytes, int]] = []   # (line bytes, file offset)
    last_off = start     # file offset of the first NOT-yet-processed line

    def roll(force: bool = False) -> None:
        """Write the whole buffer as one shard. Rolls happen at LINE
        boundaries only, so after every roll the buffer is empty and the
        checkpoint (last_off, rolled_tokens) is exactly consistent —
        resume re-encodes from last_off with nothing lost or duplicated.
        Shard size is therefore max_shard + at most one 512-line batch of
        overshoot; train.py's PackedDataset packs per-shard and drops each
        shard's tail, so variable shard sizes are fine."""
        nonlocal out_buf, out_tokens, shard_k, rolled_tokens
        if not out_buf:
            return
        flat = np.concatenate(out_buf)
        part = os.path.join(out_dir, f"shard_{w:02d}_{shard_k:05d}.bin")
        flat.tofile(part)
        shards.append(part)
        shard_k += 1
        rolled_tokens += int(flat.size)
        out_buf[:] = []
        out_tokens = 0
        if not force:
            _write_progress(out_dir, last_off, tokens_base + rolled_tokens,
                            shard_k, complete=False)

    def flush_lines(batch: list[tuple[bytes, int]]) -> None:
        nonlocal produced, out_tokens, last_off
        if not batch:
            return
        lines = [ln.decode("utf-8", errors="replace") for ln, _ in batch]
        encs = tok.encode_batch(lines, add_special_tokens=False)
        for e in encs:
            ids = e.ids
            if not ids:
                continue
            out_buf.append(np.asarray(ids, dtype=np.uint32))
            produced += len(ids)
            out_tokens += len(ids)
        last_off = batch[-1][1] + len(batch[-1][0]) + 1
        while max_shard and out_tokens >= max_shard:
            roll()

    stopped = False
    carry = b""
    remaining = end - start
    read_pos = start       # file offset just past the last byte read
    with open(path, "rb") as f:
        f.seek(start)
        while remaining > 0:
            block = f.read(min(_READ_BLOCK, remaining))
            if not block:
                break
            remaining -= len(block)
            read_pos = f.tell()
            block = carry + block
            nl = block.rfind(b"\n")
            if nl < 0:
                carry = block              # no complete line yet; keep bytes
                continue
            carry = block[nl + 1:]         # trailing partial line held over
            # block = carry_old + bytes_read, so block[:nl] starts at
            # read_pos - len(bytes_read) - len(carry_old) = f.tell() - len(block)
            off = f.tell() - len(block)
            for ln_b in block[:nl].split(b"\n"):
                pending.append((ln_b, off))
                off += len(ln_b) + 1
                if len(pending) >= _LINE_BATCH:
                    flush_lines(pending)
                    pending = []
                    if max_tokens and tokens_base + produced >= max_tokens:
                        stopped = True
                        break
            if stopped:
                break
    if not stopped and carry:
        # Final line of the file (or tail fragment of a parallel chunk
        # boundary) — encode it too.
        pending.append((carry, read_pos - len(carry)))
        flush_lines(pending)
        pending = []
    if not stopped:
        flush_lines(pending)
    roll(force=True)
    _write_progress(out_dir, end, tokens_base + rolled_tokens, shard_k,
                    complete=True)
    return w, shards, tokens_base + rolled_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--max-shard-tokens", type=int, default=512 * 1024 * 1024)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="stop after this many tokens (single-proc only)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/.progress.json if present "
                         "(single-proc only; no-op when already complete)")
    args = ap.parse_args()
    if args.max_tokens and args.procs > 1:
        raise SystemExit("--max-tokens with --procs>1 is not supported "
                         "(use procs=1 for capped smoke runs)")
    if args.resume and args.procs > 1:
        raise SystemExit("--resume is only supported with --procs 1")
    os.makedirs(args.out, exist_ok=True)
    size = os.path.getsize(args.inp)

    resume = _read_progress(args.out) if args.resume else None
    if resume and resume.get("complete"):
        print(f"already complete: {resume['tokens_done']:,} tokens in "
              f"{resume['shard_k']} shards — nothing to do")
        return
    if resume:
        print(f"resuming from byte {resume['bytes_done']:,}, "
              f"{resume['tokens_done']:,} tokens done, "
              f"next shard {resume['shard_k']:05d}")

    t0 = time.time()
    if args.procs == 1:
        # In-process: no Pool, so a worker crash is a loud non-zero exit
        # instead of a silent parent deadlock (2026-12-21 GPF incident).
        start = resume["bytes_done"] if resume else 0
        _init_worker(args.tokenizer)
        w, shards, toks = _tokenize_chunk(
            (0, start, size, args.inp, args.out,
             args.max_shard_tokens, args.max_tokens, resume))
        total_tokens, n_shards = toks, len(shards)
        print(f"  worker {w}: {toks:,} tokens -> {len(shards)} shards "
              f"({time.time() - t0:.0f}s elapsed)", flush=True)
    else:
        tasks = []
        for w in range(args.procs):
            start = size * w // args.procs
            end = size * (w + 1) // args.procs
            tasks.append((w, start, end, args.inp, args.out,
                          args.max_shard_tokens, 0, None))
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