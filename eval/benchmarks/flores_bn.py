#!/usr/bin/env python3
"""FLORES-200 Bengali eval (spec §7 item 3).

Protocol (fixed in eval/benchmarks/README.md): k=3 few-shot en->bn
translation, chrF against the reference. Same prompt template for Oblik and
both baselines.

Dataset: FLORES-200 dev split — facebook/flores on HF is GATED (one-time
access approval required; approved 2026-12-25, terms accepted on the HF
account). The prepared local file (997 dev records) is already in place:

    python - <<'EOF'
    import json
    from datasets import load_dataset
    # paired config: each row has the English source + the Bengali target
    ds = load_dataset("facebook/flores", "ben_Beng-eng_Latn")
    with open("eval/benchmarks/data/flores_dev_ben.jsonl", "w") as f:
        for r in ds["dev"]:
            f.write(json.dumps({"source": r["sentence_eng_Latn"],
                                "target": r["sentence_ben_Beng"]},
                               ensure_ascii=False) + "\n")
    EOF

Usage:
    python eval/benchmarks/flores_bn.py --model release/oblik --device cuda
    python eval/benchmarks/flores_bn.py --model HuggingFaceTB/SmolLM2-360M --limit 50
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "flores_dev_ben.jsonl")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def default_out(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model.rsplit("/", 1)[-1])
    return os.path.join(RESULTS_DIR, f"{datetime.date.today().isoformat()}-{slug}-flores.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--k", type=int, default=3, help="few-shot examples (default 3)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.data):
        sys.exit(f"ERROR: FLORES data not found at {args.data} — dataset access is "
                 "gated; see this file's docstring for the one-time prep step.")

    with open(args.data, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    out = args.out or default_out(args.model)
    scorer = harness.make_scorer(args.model, device=args.device)
    res = harness.run_flores(scorer, records, k=args.k, seed=args.seed,
                             limit=args.limit, max_new_tokens=args.max_new_tokens,
                             ckpt=harness.ckpt_path_for(out))
    res.update({
        "model": args.model,
        "task": "flores",
        "dataset": os.path.relpath(args.data, os.path.dirname(RESULTS_DIR)),
        "dataset_license": "CC-BY-SA-4.0 (FLORES-200; gated)",
        "k": args.k,
        "seed": args.seed,
        "device": args.device,
        "limit": args.limit,
        "run_ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    })
    harness._emit(res, out)


if __name__ == "__main__":
    main()