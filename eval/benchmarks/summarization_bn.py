#!/usr/bin/env python3
"""Bengali summarisation eval (Wave 5; XLSum).

Protocol (fixed in eval/benchmarks/README.md): k=3 few-shot abstractive
summarisation by generation; ROUGE-L F-measure (word-level LCS, beta=1.2)
against the reference. The prompt template lives in eval/harness.py
(summarization_prompt) and is identical for Oblik AND both baselines — no
per-model tuning. Articles are truncated to --max-article-chars (same cap for
every model).

Dataset: XLSum v2.0, csebuetnlp/xlsum bengali (CC-BY-NC-SA-4.0) —
data/summarization_bn.jsonl, 200 test articles, subsampled with seed 42 by
prep_wave5_data.py.

Results go to eval/results/<date>-<model>-summarization.json; MODEL_CARD.md's
table is filled from those files only (no invented numbers).

Usage:
    python eval/benchmarks/summarization_bn.py --model release/oblik --device cpu
    python eval/benchmarks/summarization_bn.py --model Qwen/Qwen3-0.6B
    python eval/benchmarks/summarization_bn.py --model release/oblik --limit 10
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
    return os.path.join(RESULTS_DIR, f"{date}-{slug}-summarization.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="release dir / .pt ckpt / HF hub id (baselines)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--k", type=int, default=3, help="few-shot examples (default 3)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="first N articles (smoke tests)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-article-chars", type=int, default=1500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    path = args.data or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "data", "summarization_bn.jsonl")
    records = harness.load_jsonl(path)
    out = args.out or default_out(args.model)
    scorer = harness.make_scorer(args.model, device=args.device)
    res = harness.run_summarization(scorer, records, k=args.k, seed=args.seed,
                                    limit=args.limit, max_new_tokens=args.max_new_tokens,
                                    max_article_chars=args.max_article_chars,
                                    ckpt=harness.ckpt_path_for(out))
    res.update({
        "model": args.model,
        "task": "summarization",
        "dataset": os.path.relpath(path, os.path.dirname(RESULTS_DIR)),
        "dataset_license": "CC-BY-NC-SA-4.0 (XLSum v2.0)",
        "k": args.k,
        "seed": args.seed,
        "device": args.device,
        "max_new_tokens": args.max_new_tokens,
        "max_article_chars": args.max_article_chars,
        "scoring": "generation; ROUGE-L F-measure (word-level LCS, beta=1.2)",
        "limit": args.limit,
        "run_ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    })

    harness._emit(res, out)


if __name__ == "__main__":
    main()