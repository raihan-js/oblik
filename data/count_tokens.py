"""Measure exact token counts with a real tokenizer (replaces chars/4).

Loads a tokenizer.json, samples whole files from filtered corpora, and
reports measured tokens/char, tokens/word, and a full-corpus token
estimate. Used to size the mix (spec §5) — mix.py currently estimates with
chars/4, which overestimates Bengali (2-byte UTF-8 chars) and is wrong for
code/math ratios.

Word convention (spec §4, decision 2026-12-19):
- en/math: EN_WORD regex (numbers count as words) — same as
  tokenizer/train_tokenizer.py.
- bn: Bengali script runs U+0980-U+09FF (plus ASCII digits) count as words.

Sampling is file-level (random.Random(seed).sample) so docs are never split
across the sample boundary. Each file is tokenized whole; throughput is the
Rust tokenizers backend (fast enough for full-corpus runs too).

Usage:
    python3 data/count_tokens.py \
        --tokenizer /tmp/opencode/tok-dryrun/tok64k/tokenizer.json \
        --corpus data/filtered/bn --lang bn --sample-files 60
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import time

from tokenizers import Tokenizer

EN_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
BN_WORD = re.compile(r"[\u0980-\u09FF0-9]+")

CHUNK_BYTES = 16 << 20  # tokenize in slices to bound peak memory


def count_words(text: str, lang: str) -> int:
    if lang == "bn":
        return len(BN_WORD.findall(text))
    return len(EN_WORD.findall(text))


def measure(tok: Tokenizer, path: str, lang: str) -> dict:
    chars = words = tokens = 0
    with open(path, encoding="utf-8") as f:
        buf = ""
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            buf += chunk
            # cut on a blank-line boundary so docs are never split mid-token
            cut = buf.rfind("\n\n")
            if cut == -1:
                continue
            part, buf = buf[:cut], buf[cut + 2:]
            enc = tok.encode(part, add_special_tokens=False)
            tokens += len(enc.ids)
            chars += len(part)
            words += count_words(part, lang)
        if buf.strip():
            enc = tok.encode(buf, add_special_tokens=False)
            tokens += len(enc.ids)
            chars += len(buf)
            words += count_words(buf, lang)
    return {"path": path, "chars": chars, "words": words, "tokens": tokens}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True, help="path to tokenizer.json")
    ap.add_argument("--corpus", required=True, help="directory of filtered *.txt files")
    ap.add_argument("--lang", choices=["bn", "en"], required=True)
    ap.add_argument("--sample-files", type=int, default=0,
                    help="0 = all files; k = random sample of k files")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--pattern", default="*.txt")
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    files = sorted(glob.glob(os.path.join(args.corpus, args.pattern)))
    files = [p for p in files if os.path.isfile(p) and p.endswith(".txt")]
    if not files:
        sys.exit(f"no files matching {args.pattern} in {args.corpus}")
    if args.sample_files and args.sample_files < len(files):
        files = random.Random(args.seed).sample(files, args.sample_files)

    t0 = time.time()
    tot_chars = tot_words = tot_tokens = 0
    for i, p in enumerate(files, 1):
        r = measure(tok, p, args.lang)
        tot_chars += r["chars"]
        tot_words += r["words"]
        tot_tokens += r["tokens"]
        if i % 20 == 0 or i == len(files):
            el = time.time() - t0
            print(f"  [{i}/{len(files)}] {r['chars']/1e6:.0f}M chars, "
                  f"{r['tokens']/1e6:.1f}M tokens ({el:.0f}s)", flush=True)

    corpus_files = sorted(glob.glob(os.path.join(args.corpus, "*.txt")))
    corpus_bytes = sum(os.path.getsize(p) for p in corpus_files)
    sample_bytes = sum(os.path.getsize(p) for p in files)
    frac = sample_bytes / corpus_bytes if corpus_bytes else 1.0

    tpc = tot_tokens / tot_chars if tot_chars else 0
    tpw = tot_tokens / tot_words if tot_words else 0
    est_total = tot_tokens / frac if frac else 0

    print(f"\n=== {args.corpus} ({args.lang}) ===")
    print(f"files: sampled {len(files)}/{len(corpus_files)} "
          f"({sample_bytes/1e9:.2f}GB of {corpus_bytes/1e9:.2f}GB, {100*frac:.1f}%)")
    print(f"measured: {tot_chars/1e6:.0f}M chars, {tot_words/1e6:.1f}M words, "
          f"{tot_tokens/1e6:.1f}M tokens in {time.time()-t0:.0f}s")
    print(f"tokens/char: {tpc:.3f}   tokens/word: {tpw:.3f}")
    print(f"FULL-CORPUS ESTIMATE: ~{est_total/1e9:.2f}B tokens "
          f"(sample x {1/frac:.2f}; assume measured ratio holds)")
    rec = {
        "corpus": args.corpus, "lang": args.lang, "tokenizer": args.tokenizer,
        "files_sampled": len(files), "files_total": len(corpus_files),
        "sample_bytes": sample_bytes, "corpus_bytes": corpus_bytes,
        "chars": tot_chars, "words": tot_words, "tokens": tot_tokens,
        "tokens_per_char": tpc, "tokens_per_word": tpw,
        "full_corpus_est_tokens": est_total,
    }
    out = os.path.join(args.corpus, "token_estimate.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()