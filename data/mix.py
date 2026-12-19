"""Oblik data pipeline — stage 4: mix.

Builds the final training mixture (spec §5):
- Target 40% Bengali / 50% English / 10% code+math
- Floor: 25% Bengali. If Bengali supply is short, shift the remainder to
  English — never pad with low-quality text to hit the ratio.
- Splits off a 10M-token held-out validation set BEFORE mixing (never trained on).
- Writes provenance.jsonl accumulating source/license/token counts.

Token counts:
- With --tokenizer (a tokenizer.json): exact counts via the real tokenizer,
  computed once per doc with encode_batch and cached. This is the correct mode
  for the final mix — chars/4 is wrong for Bengali (multi-byte script) and for
  code/math.
- Without --tokenizer: falls back to a chars/4 estimate (rough; fine only for
  dry-run sizing). Re-run with --tokenizer once the Oblik tokenizer exists.

Usage:
    python data/mix.py --bn data/deduped/bn/deduped.txt \
        --en data/deduped/en/deduped.txt --code data/deduped/code_math.txt \
        --out data/mixed/ --target-total-tokens 6e9 \
        --tokenizer tokenizer/oblik_64k/tokenizer.json
"""

from __future__ import annotations

import argparse
import json
import os
import random

CHARS_PER_TOKEN_EST = 4.0  # fallback only; replaced by --tokenizer counts
ENCODE_BATCH = 5000        # docs per encode_batch call (bounds peak memory)


def read_docs(path: str) -> list[str]:
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [d.strip() for d in f.read().split("\n\n") if d.strip()]


def token_counts(docs: list[str], tok) -> list[int]:
    """Per-doc token counts, parallel to docs.

    tok=None -> chars/4 estimate. Otherwise exact via encode_batch, extracted
    and discarded batch-by-batch so Encoding objects never accumulate.
    """
    if tok is None:
        return [max(1, len(d) // CHARS_PER_TOKEN_EST) for d in docs]
    counts: list[int] = []
    for i in range(0, len(docs), ENCODE_BATCH):
        chunk = docs[i:i + ENCODE_BATCH]
        encs = tok.encode_batch(chunk, add_special_tokens=False)
        counts.extend(len(e.ids) for e in encs)
        del encs
    return counts


def fmt_tok(n: float) -> str:
    return f"{n/1e9:.2f}B" if n >= 1e9 else f"{n/1e6:.1f}M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bn", required=True)
    ap.add_argument("--en", required=True)
    ap.add_argument("--code", default="")
    ap.add_argument("--out", default="data/mixed/")
    ap.add_argument("--target-total-tokens", type=float, default=6e9)
    ap.add_argument("--val-tokens", type=float, default=10e6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer.json for exact counts (recommended)")
    args = ap.parse_args()

    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)
        print(f"token counting: EXACT via {args.tokenizer}")
    else:
        print(f"token counting: ESTIMATE (chars/{CHARS_PER_TOKEN_EST:g}) — "
              f"pass --tokenizer for exact counts")

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    bn_docs, en_docs, code_docs = read_docs(args.bn), read_docs(args.en), read_docs(args.code)
    bn_counts = token_counts(bn_docs, tok)
    en_counts = token_counts(en_docs, tok)
    code_counts = token_counts(code_docs, tok)
    bn_tok, en_tok, code_tok = sum(bn_counts), sum(en_counts), sum(code_counts)
    print(f"supply ({'exact' if tok else 'est'} tokens): "
          f"bn={fmt_tok(bn_tok)} en={fmt_tok(en_tok)} code={fmt_tok(code_tok)}")

    # Held-out validation split first, per doc, before any mixing.
    # Val docs are excluded from the training pool (never trained on — spec §5).
    val_target = args.val_tokens
    val_bn, val_en = [], []
    val_bn_idx, val_en_idx = set(), set()
    bn_budget = val_target * 0.4
    en_budget = val_target * 0.5
    for i, d in enumerate(bn_docs):
        if bn_budget <= 0:
            break
        val_bn.append(d)
        val_bn_idx.add(i)
        bn_budget -= bn_counts[i]
    for i, d in enumerate(en_docs):
        if en_budget <= 0:
            break
        val_en.append(d)
        val_en_idx.add(i)
        en_budget -= en_counts[i]
    with open(os.path.join(args.out, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(val_bn + val_en))
    val_tok = sum(bn_counts[i] for i in val_bn_idx) + sum(en_counts[i] for i in val_en_idx)
    print(f"held-out val: {len(val_bn)} bn + {len(val_en)} en docs (~{val_tok/1e6:.1f}M tokens)")

    # Remaining supply after val split (val docs excluded from train pool).
    bn_left = sum(c for i, c in enumerate(bn_counts) if i not in val_bn_idx)
    en_left = sum(c for i, c in enumerate(en_counts) if i not in val_en_idx)
    total_target = args.target_total_tokens

    # Allocate per spec ratios, applying the 25% Bengali floor.
    want_bn = 0.40 * total_target
    want_en = 0.50 * total_target
    want_code = 0.10 * total_target

    if bn_left < 0.25 * total_target:
        # Bengali floor binds: use all Bengali we have, floor at 25% of total.
        bn_alloc = bn_left
        floor_bn = 0.25 * total_target
        if bn_alloc < floor_bn:
            print(f"WARNING: Bengali supply {fmt_tok(bn_alloc)} < 25% floor "
                  f"{fmt_tok(floor_bn)} — using all Bengali, shifting remainder to English.",
                  flush=True)
        rest = total_target - bn_alloc
        en_alloc = min(en_left, rest - min(want_code, code_tok))
        code_alloc = min(want_code, code_tok, rest - en_alloc)
    else:
        bn_alloc = min(want_bn, bn_left)
        en_alloc = min(want_en, en_left)
        code_alloc = min(want_code, code_tok)

    print(f"allocation ({'exact' if tok else 'est'}): "
          f"bn={fmt_tok(bn_alloc)} en={fmt_tok(en_alloc)} code={fmt_tok(code_alloc)}")

    def sample_to(docs: list[str], counts: list[int], budget: float,
                  exclude_idx: set[int]) -> list[str]:
        """Shuffle (doc,count) pairs and take until budget exhausted,
        excluding held-out val docs."""
        pairs = [(d, c) for i, (d, c) in enumerate(zip(docs, counts))
                 if i not in exclude_idx]
        rng.shuffle(pairs)
        out, used = [], 0.0
        for d, c in pairs:
            if used >= budget:
                break
            out.append(d)
            used += c
        return out

    mix = []
    mix += sample_to(bn_docs, bn_counts, bn_alloc, val_bn_idx)
    mix += sample_to(en_docs, en_counts, en_alloc, val_en_idx)
    mix += sample_to(code_docs, code_counts, code_alloc, set())
    rng.shuffle(mix)

    out_path = os.path.join(args.out, "train.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(mix))

    # Provenance accumulates; merge with existing entries by source key.
    prov_path = os.path.join(args.out, "provenance.jsonl")
    entries = []
    if os.path.exists(prov_path):
        with open(prov_path) as f:
            entries = [json.loads(l) for l in f if l.strip()]
    for src, path, alloc in [("cc+wiki_bn", args.bn, bn_alloc),
                              ("cc_en", args.en, en_alloc),
                              ("code_math", args.code, code_alloc)]:
        if not path:
            continue
        entries = [e for e in entries if e.get("source") != src]
        entries.append({"source": src, "path": path, "tokens": alloc,
                        "license_note": "CC terms / dataset license — verify per source",
                        "token_counts_exact": bool(tok)})
    with open(prov_path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    print(f"wrote {out_path} ({len(mix)} docs) + {prov_path}")
    if not tok:
        print("NOTE: token estimates are chars/4 — re-run with --tokenizer for exact counts.")


if __name__ == "__main__":
    main()