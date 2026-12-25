#!/usr/bin/env python3
"""Belebele-Bangla eval (spec §7 item 2).

Protocol (fixed in eval/benchmarks/README.md): k=5 few-shot MC by
answer-token scoring -> accuracy. The prompt template lives in
eval/harness.py (belebele_prompt) and is identical for Oblik AND both
baselines (SmolLM2-360M base, Qwen3-0.6B base) — no per-model tuning.

Dataset: Facebook Belebele, ben_Beng split (CC-BY-SA-4.0) —
data/belebele_ben_Beng.jsonl, 899 questions.

Results go to eval/results/<date>-<model>.json; MODEL_CARD.md's table is
filled from those files only (no invented numbers).

Usage:
    # Oblik, from the HF release (or a local release/ckpt dir):
    python eval/benchmarks/belebele_bn.py --model release/oblik --device cuda
    # Baseline:
    python eval/benchmarks/belebele_bn.py --model HuggingFaceTB/SmolLM2-360M --device cuda
    # Smoke test (20 questions):
    python eval/benchmarks/belebele_bn.py --model release/oblik --limit 20
"""
from __future__ import annotations

import argparse
import datetime
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def default_out(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model.rsplit("/", 1)[-1])
    date = datetime.date.today().isoformat()
    return os.path.join(RESULTS_DIR, f"{date}-{slug}-belebele.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="release dir / .pt ckpt / HF hub id (baselines)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--k", type=int, default=5, help="few-shot examples (default 5)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="first N questions (smoke tests)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None, help=f"default: {RESULTS_DIR}/<date>-<model>-belebele.json")
    args = ap.parse_args()

    path = args.data or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "data", "belebele_ben_Beng.jsonl")
    records = harness.load_belebele(path)
    out = args.out or default_out(args.model)
    scorer = harness.make_scorer(args.model, device=args.device)
    res = harness.run_belebele(scorer, records, k=args.k, seed=args.seed,
                               limit=args.limit, ckpt=harness.ckpt_path_for(out))
    res.update({
        "model": args.model,
        "task": "belebele",
        "dataset": os.path.relpath(path, os.path.dirname(RESULTS_DIR)),
        "dataset_license": "CC-BY-SA-4.0 (Facebook Belebele)",
        "k": args.k,
        "seed": args.seed,
        "device": args.device,
        "scoring": "sum of continuation log-probs, no length normalization",
        "limit": args.limit,
        "run_ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    })

    harness._emit(res, out)


if __name__ == "__main__":
    main()