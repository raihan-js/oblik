"""Oblik eval harness (spec §7).

Runs the same benchmark protocol over any checkpoint or baseline model:
1. Held-out val loss — Bengali and English separately (same tokenizer).
2. Belebele-Bangla — multilingual MC, few-shot protocol.
3. FLORES-200 — Bengali test set, few-shot translation, chrF.
4. Custom Bengali QA (~200 Qs) — exact-match + judge model.
5. Baselines: SmolLM2-360M base, Qwen3-0.6B base on the identical harness.

Success bar (est., confirmed by this run): beat SmolLM2-360M on Bengali subset;
within 10% relative of Qwen3-0.6B on aggregate.

Usage:
    python eval/harness.py --model out/phase1/final --lang bn --task val-loss
    python eval/harness.py --model SmolLM2-360M --task belebele
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys


def val_loss(model_path: str, tokenizer_path: str, data_path: str, lang: str, seq_len: int = 4096) -> float:
    """Mean CE loss (nats/token) over a held-out file, per language bucket."""
    import torch
    from tokenizers import Tokenizer
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
    from oblik_model import OblikConfig, OblikForCausalLM

    tok = Tokenizer.from_file(os.path.join(tokenizer_path, "tokenizer.json")
                              if os.path.isdir(tokenizer_path) else tokenizer_path)
    with open(data_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids, dtype=torch.int64)

    ck = torch.load(os.path.join(model_path, "pytorch_model.bin")
                    if os.path.exists(os.path.join(model_path, "pytorch_model.bin"))
                    else model_path, map_location="cpu")
    cfg_dict = ck.get("cfg", {}).get("model") if isinstance(ck, dict) else None
    model_cfg = OblikConfig(**cfg_dict) if cfg_dict else OblikConfig()
    model = OblikForCausalLM(model_cfg)
    if isinstance(ck, dict) and "model" in ck:
        model.load_state_dict(ck["model"])
    model.eval()

    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - 1, seq_len):
            chunk = ids[i:i + seq_len + 1]
            out = model(chunk.unsqueeze(0), labels=chunk.unsqueeze(0))
            n = (chunk.numel() - 1)
            total_loss += out["lm_loss"].item() * n
            total_tokens += n
    return total_loss / max(total_tokens, 1)


def chrf(ref: str, hyp: str, n: int = 6) -> float:
    """Character n-gram F-score (simple implementation; good enough for FLORES reporting)."""
    import collections
    def grams(s, n):
        s = " " + s + " "
        return collections.Counter(s[i:i+n] for i in range(len(s)-n+1))
    r_g, h_g = grams(ref, n), grams(hyp, n)
    common = sum((r_g & h_g).values())
    precision = common / max(sum(h_g.values()), 1)
    recall = common / max(sum(r_g.values()), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/oblik-tokenizer")
    ap.add_argument("--task", choices=["val-loss", "belebele", "flores", "qa"], default="val-loss")
    ap.add_argument("--lang", default="bn")
    ap.add_argument("--data", default=None)
    args = ap.parse_args()

    if args.task == "val-loss":
        for lang in (["bn", "en"] if args.lang == "all" else [args.lang]):
            path = args.data or f"data/mixed/val_{lang}.txt"
            loss = val_loss(args.model, args.tokenizer, path, lang)
            ppl = math.exp(loss)
            print(f"{lang}: val_loss={loss:.4f} ppl={ppl:.2f}")
    else:
        print(f"TODO({args.task}): implement benchmark loader for {args.task} — "
              "protocol is fixed in spec §7; wire dataset + scoring here.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()