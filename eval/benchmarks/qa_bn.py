#!/usr/bin/env python3
"""Custom Bengali QA eval (spec §7 item 4): ~200 questions scored by
exact-match + judge model.

Questions: eval/benchmarks/data/qa_bn_questions.jsonl — one JSON object per
line: {"question": ..., "answer": ..., "category": ...} (general knowledge,
culture, arithmetic word problems). Until the question file exists this
script exits with a clear error.

Scoring:
  - EM: normalized exact match (whitespace collapsed, Bengali digits -> ASCII,
    trailing punctuation stripped). "contains" is reported separately.
  - Judge: a local ollama model decides whether the model's answer matches
    the gold answer in meaning (0/1 + reason). ollama is NEVER killed for
    this (keep-alive policy); the judge call is fire-and-forget per question.

Usage:
    python eval/benchmarks/qa_bn.py --model release/oblik --device cuda
    python eval/benchmarks/qa_bn.py --model release/oblik --judge-only   # re-judge saved outputs
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "qa_bn_questions.jsonl")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

JUDGE_PROMPT = (
    "You are an evaluation judge. Given a question, a gold answer, and a model "
    "answer, decide whether the model answer is correct (matches the gold "
    "answer in meaning, allowing phrasing differences). "
    "Reply with exactly one line: CORRECT or WRONG, then a short reason.\n\n"
    "প্রশ্ন: {question}\nসঠিক উত্তর: {gold}\nমডেলের উত্তর: {hyp}\n\nVerdict:"
)


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_BN_DIGITS)
    s = re.sub(r"\s+", " ", s).strip()
    return s.rstrip("।.!??.")


def ask_judge(judge_model: str, question: str, gold: str, hyp: str) -> dict:
    import urllib.request
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps({"model": judge_model,
                         "prompt": JUDGE_PROMPT.format(question=question, gold=gold, hyp=hyp),
                         "stream": False,
                         "options": {"temperature": 0.0}}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            text = json.load(r).get("response", "")
    except Exception as e:  # noqa: BLE001
        return {"verdict": None, "reason": f"judge error: {e}"}
    verdict = 1 if text.strip().upper().startswith("CORRECT") else 0
    return {"verdict": verdict, "reason": text.strip()[:300]}


def default_out(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model.rsplit("/", 1)[-1])
    return os.path.join(RESULTS_DIR, f"{datetime.date.today().isoformat()}-{slug}-qa.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--judge-model", default="qwen4-35b-a3b-abliterated",
                    help="local ollama model used as judge")
    ap.add_argument("--no-judge", action="store_true", help="EM/contains only")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.data):
        sys.exit(f"ERROR: question file not found at {args.data} — author it "
                 "(~200 Qs: general knowledge, culture, arithmetic word "
                 "problems; one {{question, answer, category}} JSON per line).")

    with open(args.data, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        questions = questions[:args.limit]

    out = args.out or default_out(args.model)
    ckpt = harness.ckpt_path_for(out)  # per-question resume (key "<max_new>:<i>")
    scorer = harness.make_scorer(args.model, device=args.device)
    per_q, em_hits, contains_hits, judge_hits = [], 0, 0, 0
    for i, q in enumerate(questions):
        key = f"{args.max_new_tokens}:{i}"
        if ckpt and key in ckpt.done:
            rec = ckpt.done[key]["rec"]
            per_q.append(rec)
            em_hits += rec["em"]
            contains_hits += rec["contains"]
            judge_hits += rec["judge"] or 0
            print(f"[{i + 1}/{len(questions)}] (resumed) em={rec['em']} "
                  f"contains={rec['contains']} judge={rec['judge']}", flush=True)
            continue
        prompt = f"প্রশ্ন: {q['question']}\nউত্তর:"
        hyp = scorer.generate(prompt, max_new_tokens=args.max_new_tokens).strip()
        gold_n, hyp_n = normalize(q["answer"]), normalize(hyp)
        em = int(gold_n == hyp_n)
        contains = int(bool(gold_n) and gold_n in hyp_n)
        judged = None
        if not args.no_judge:
            j = ask_judge(args.judge_model, q["question"], q["answer"], hyp)
            judged = j["verdict"]
        rec = {"index": i, "question": q["question"], "gold": q["answer"],
               "category": q.get("category"), "hyp": hyp[:300],
               "em": em, "contains": contains, "judge": judged}
        per_q.append(rec)
        if ckpt:
            ckpt.append(key, rec=rec)
        judge_hits += judged or 0
        em_hits += em
        contains_hits += contains
        print(f"[{i + 1}/{len(questions)}] em={em} contains={contains} judge={judged}",
              flush=True)

    n = len(questions)
    res = {
        "model": args.model, "task": "qa", "n": n,
        "em": em_hits / max(n, 1),
        "contains": contains_hits / max(n, 1),
        "judge_accuracy": (judge_hits / max(n, 1)) if not args.no_judge else None,
        "judge_model": None if args.no_judge else args.judge_model,
        "device": args.device, "limit": args.limit,
        "run_ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "per_question": per_q,
    }
    harness._emit({k: v for k, v in res.items() if k != "per_question"}, out)
    # _emit only prints summary; write full results incl. per-question too
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()