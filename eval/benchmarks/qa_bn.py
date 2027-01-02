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
    python eval/benchmarks/qa_bn.py --model release/oblik --rejudge   # re-judge saved outputs

Judge: the verdict is parsed from the judge's reply (CORRECT/WRONG keyword).
A judge error or an unparseable reply yields verdict=None, which is EXCLUDED
from judge_accuracy and counted under judge_errors — a dead judge can no
longer silently pull the score toward 0. Each per-question record keeps the
raw judge reason (judge_reason) for human spot-checks.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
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

# The local judge is a single GPU resource shared by all three eval lanes. Left
# to run concurrently the 35B judge queues on the server's two slots and times
# out (uncontended it answers in ~2s). This lock serialises judge calls across
# lanes so the GPU focuses on one request at a time.
JUDGE_LOCK = os.path.join(RESULTS_DIR, ".judge.lock")


@contextlib.contextmanager
def judge_lock():
    os.makedirs(os.path.dirname(JUDGE_LOCK), exist_ok=True)
    fh = open(JUDGE_LOCK, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()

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


_VERDICT_RE = re.compile(r"\b(INCORRECT|WRONG|RIGHT|CORRECT)\b", re.IGNORECASE)


def parse_verdict(text: str):
    """Return 1 (correct) / 0 (wrong) / None (no verdict found in the head of
    the reply). The judge is instructed to answer CORRECT or WRONG, so those
    (plus RIGHT / INCORRECT synonyms) are the only verdict tokens searched
    for — YES/NO are deliberately excluded because the ordinary word "no"
    appears in prose and would false-positive. Searching for the keyword
    rather than requiring the reply to START with it tolerates phrasing like
    'Verdict: CORRECT' while still flagging unparseable replies as None."""
    m = _VERDICT_RE.search(text[:80])
    if not m:
        return None
    return 0 if m.group(1).upper() in ("WRONG", "INCORRECT") else 1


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
        with urllib.request.urlopen(req, timeout=60) as r:
            text = json.load(r).get("response", "")
    except Exception as e:  # noqa: BLE001
        return {"verdict": None, "reason": f"judge error: {e}"}
    verdict = parse_verdict(text)
    return {"verdict": verdict, "reason": text.strip()[:300]}


def default_out(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model.rsplit("/", 1)[-1])
    return os.path.join(RESULTS_DIR, f"{datetime.date.today().isoformat()}-{slug}-qa.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--judge-model", default="qwen4-35b-a3b-abliterated-en:latest",
                    help="local ollama model used as judge (must be an installed "
                         "tag; `ollama list` to check)")
    ap.add_argument("--no-judge", action="store_true", help="EM/contains only")
    ap.add_argument("--rejudge", action="store_true",
                    help="reuse saved model outputs (from the --out checkpoint) "
                         "and only re-run the judge; use after fixing the judge "
                         "model/rubric so generations are not paid for twice")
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
    n = len(questions)
    per_q, em_hits, contains_hits = [], 0, 0
    for i, q in enumerate(questions):
        key = f"{args.max_new_tokens}:{i}"
        saved = ckpt.done[key]["rec"] if (ckpt and key in ckpt.done) else None
        if saved is not None and not args.rejudge:
            # crash-resume: reuse the stored record (judge included)
            rec = saved
            per_q.append(rec)
            em_hits += rec["em"]
            contains_hits += rec["contains"]
            print(f"[{i + 1}/{n}] (resumed) em={rec['em']} "
                  f"contains={rec['contains']} judge={rec.get('judge')}", flush=True)
            continue
        if saved is not None and args.rejudge and saved.get("hyp") is not None:
            # re-judge: reuse the (deterministic) saved generation, refresh verdict
            hyp, em, contains = saved["hyp"], saved["em"], saved["contains"]
        else:
            prompt = f"প্রশ্ন: {q['question']}\nউত্তর:"
            hyp = scorer.generate(prompt, max_new_tokens=args.max_new_tokens).strip()
            gold_n, hyp_n = normalize(q["answer"]), normalize(hyp)
            em = int(gold_n == hyp_n)
            contains = int(bool(gold_n) and gold_n in hyp_n)
        judged, judge_reason = None, None
        if not args.no_judge:
            with judge_lock():  # serialise across lanes; uncontended ~2s/call
                j = ask_judge(args.judge_model, q["question"], q["answer"], hyp)
            judged, judge_reason = j["verdict"], j.get("reason")
        rec = {"index": i, "question": q["question"], "gold": q["answer"],
               "category": q.get("category"), "hyp": hyp[:300],
               "em": em, "contains": contains, "judge": judged,
               "judge_reason": judge_reason}
        per_q.append(rec)
        if ckpt:
            ckpt.append(key, rec=rec)
        em_hits += em
        contains_hits += contains
        print(f"[{i + 1}/{n}] em={em} contains={contains} judge={judged}",
              flush=True)

    # Judge aggregate is over the questions the judge actually scored: a None
    # verdict (judge error / unparseable) is excluded from the denominator and
    # counted under judge_errors, so a dead judge cannot drag the score to 0.
    scored = [r["judge"] for r in per_q if r.get("judge") is not None]
    judge_hits, judge_scored = sum(scored), len(scored)
    judge_errors = (n - judge_scored) if not args.no_judge else 0
    res = {
        "model": args.model, "task": "qa", "n": n,
        "em": em_hits / max(n, 1),
        "contains": contains_hits / max(n, 1),
        "judge_accuracy": (judge_hits / judge_scored) if judge_scored else None,
        "judge_scored": judge_scored,
        "judge_errors": judge_errors,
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