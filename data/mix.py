"""Oblik data pipeline — stage 4: mix.

Builds the final training mixture (spec §5):
- Target 40% Bengali / 50% English / 10% code+math
- Floor: 25% Bengali. If Bengali supply is short, shift the remainder to
  English — never pad with low-quality text to hit the ratio.
- Splits off a 10M-token held-out validation set BEFORE mixing (never trained on).
- Writes provenance.jsonl accumulating source/license/token counts.

Token counts here are estimated with a chars/4 heuristic until the Oblik
tokenizer exists; re-run `--recount` after tokenizer training for exact counts.

Usage:
    python data/mix.py --bn data/deduped/bn/deduped.txt \
        --en data/deduped/en/deduped.txt --code data/raw/code_slice.txt \
        --out data/mixed/ --target-total-tokens 6e9
"""

from __future__ import annotations

import argparse
import json
import os
import random

CHARS_PER_TOKEN_EST = 4.0  # rough; replaced by tokenizer counts later


def read_docs(path: str) -> list[str]:
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [d.strip() for d in f.read().split("\n\n") if d.strip()]


def est_tokens(doc: str) -> int:
    return max(1, len(doc) // CHARS_PER_TOKEN_EST)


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
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    bn_docs, en_docs, code_docs = read_docs(args.bn), read_docs(args.en), read_docs(args.code)
    bn_tok = sum(est_tokens(d) for d in bn_docs)
    en_tok = sum(est_tokens(d) for d in en_docs)
    code_tok = sum(est_tokens(d) for d in code_docs)
    print(f"supply (est tokens): bn={fmt_tok(bn_tok)} en={fmt_tok(en_tok)} code={fmt_tok(code_tok)}")

    # Held-out validation split first, per doc, before any mixing.
    # Val docs are excluded from the training pool (never trained on — spec §5).
    val_target = args.val_tokens
    val_bn, val_en = [], []
    bn_budget = val_target * 0.4
    en_budget = val_target * 0.5
    for d in bn_docs:
        if bn_budget <= 0:
            break
        val_bn.append(d)
        bn_budget -= est_tokens(d)
    for d in en_docs:
        if en_budget <= 0:
            break
        val_en.append(d)
        en_budget -= est_tokens(d)
    val_ids = {id(d) for d in val_bn} | {id(d) for d in val_en}
    with open(os.path.join(args.out, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(val_bn + val_en))
    print(f"held-out val: {len(val_bn)} bn + {len(val_en)} en docs (~{sum(est_tokens(d) for d in val_bn+val_en)/1e6:.1f}M tokens)")

    # Remaining supply after val split (val docs excluded from train pool).
    bn_left = sum(est_tokens(d) for d in bn_docs if id(d) not in val_ids)
    en_left = sum(est_tokens(d) for d in en_docs if id(d) not in val_ids)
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

    print(f"allocation (est): bn={fmt_tok(bn_alloc)} en={fmt_tok(en_alloc)} code={fmt_tok(code_alloc)}")

    def sample_to(docs: list[str], budget: float) -> list[str]:
        """Shuffle and take docs until budget exhausted (doc-granular),
        excluding held-out val docs."""
        pool = [d for d in docs if id(d) not in val_ids]
        rng.shuffle(pool)
        out, used = [], 0.0
        for d in pool:
            if used >= budget:
                break
            out.append(d)
            used += est_tokens(d)
        return out

    mix = []
    mix += sample_to(bn_docs, bn_alloc)
    mix += sample_to(en_docs, en_alloc)
    mix += sample_to(code_docs, code_alloc)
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
        entries.append({"source": src, "path": path, "est_tokens": alloc,
                        "license_note": "CC terms / dataset license — verify per source",
                        "token_counts_exact": False})
    with open(prov_path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    print(f"wrote {out_path} ({len(mix)} docs) + {prov_path}")
    print("NOTE: token estimates are chars/4 — re-run with the trained tokenizer for exact counts.")


if __name__ == "__main__":
    main()