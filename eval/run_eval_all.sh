#!/usr/bin/env bash
# Oblik v1 eval driver — all models x all tasks, per eval/benchmarks/README.md
# (spec §7). One lane per model, 3 lanes in parallel (12 cores / OMP=4 each).
#
# Fixed protocol: seed 42, Belebele k=5, FLORES k=3, identical harness + prompt
# template for Oblik and both baselines. val-loss subsample: first 1,000,000
# tokens of each held-out file (same N for every model; recorded in each
# results JSON).
#
# Wave 5 adds four Bengali tasks (sentiment k=5, NLI k=5, NER k=3, summarisation
# k=3) on pinned subsets under eval/benchmarks/data/. The qa step uses
# --rejudge: it reuses the checkpointed (deterministic) generations and only
# re-runs the LLM judge with the FIXED judge (correct ollama tag + robust
# CORRECT/WRONG parsing + judge errors excluded from the denominator). On a
# fresh clone with no checkpoint, --rejudge simply generates then judges.
#
# RESUME (added after the 2026-12-25 reboot cost a 3h lane restart):
#   - every finished step is skipped when its --out file exists AND parses;
#   - every step checkpoints per question/chunk to eval/results/ckpt/*.jsonl,
#     so a partially-run step continues where it stopped (deterministic items
#     => resumed results identical to uninterrupted ones);
#   - the driver is run as a systemd user service (~/.config/systemd/user/
#     oblik-eval.service, linger enabled) so a reboot resumes it at boot.
#
# Outputs: eval/results/2026-12-25-<model>-<task>.json  (MODEL_CARD filled
# from these files only).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python3
DATE=2026-12-25
OUT=eval/results
mkdir -p "$OUT"
export OMP_NUM_THREADS=4

run() {  # run <lane-log> <cmd...> — skips when the --out file is already done
  local log="$OUT/$1"; shift
  local prev="" out=""
  for a in "$@"; do [ "$prev" = "--out" ] && out="$a"; prev="$a"; done
  if [ -n "$out" ] && [ -f "$out" ] \
     && $PY -c "import json,sys; json.load(open(sys.argv[1]))" "$out" 2>/dev/null; then
    echo "[driver $(date '+%F %T %z')] SKIP done: $out" >> "$log"
    return 0
  fi
  echo "[driver $(date '+%F %T %z')] START: $*" >> "$log"
  "$@" >> "$log" 2>&1
  local rc=$?
  echo "[driver $(date '+%F %T %z')] END rc=$rc: $*" >> "$log"
  return $rc
}

lane() {  # lane <log-slug> <model> <out-slug> — full task list; rc = #failed steps
  local m=$1 model=$2 slug=$3 fails=0
  run "lane-$m.log" $PY eval/harness.py --model "$model" \
    --task val-loss --lang all --max-tokens 1000000 --device cpu \
    --out "$OUT/$DATE-$slug-valloss.json" || fails=$((fails + 1))
  run "lane-$m.log" $PY eval/benchmarks/belebele_bn.py --model "$model" \
    --device cpu --out "$OUT/$DATE-$slug-belebele.json" || fails=$((fails + 1))
  # qa uses --rejudge: reuse the checkpointed generations, re-run only the
  # (fixed) LLM judge. Safe on a fresh clone too — with no checkpoint it just
  # generates then judges.
  run "lane-$m.log" $PY eval/benchmarks/qa_bn.py --model "$model" \
    --device cpu --rejudge --out "$OUT/$DATE-$slug-qa.json" || fails=$((fails + 1))
  run "lane-$m.log" $PY eval/benchmarks/flores_bn.py --model "$model" \
    --device cpu --out "$OUT/$DATE-$slug-flores.json" || fails=$((fails + 1))
  # Wave 5 Bengali tasks (pinned subsets under eval/benchmarks/data/)
  run "lane-$m.log" $PY eval/benchmarks/sentiment_bn.py --model "$model" \
    --device cpu --out "$OUT/$DATE-$slug-sentiment.json" || fails=$((fails + 1))
  run "lane-$m.log" $PY eval/benchmarks/nli_bn.py --model "$model" \
    --device cpu --out "$OUT/$DATE-$slug-nli.json" || fails=$((fails + 1))
  run "lane-$m.log" $PY eval/benchmarks/ner_bn.py --model "$model" \
    --device cpu --out "$OUT/$DATE-$slug-ner.json" || fails=$((fails + 1))
  run "lane-$m.log" $PY eval/benchmarks/summarization_bn.py --model "$model" \
    --device cpu --out "$OUT/$DATE-$slug-summarization.json" || fails=$((fails + 1))
  return $fails
}

lane oblik release/oblik oblik & P1=$!
lane smol HuggingFaceTB/SmolLM2-360M smollm2-360m & P2=$!
lane qwen Qwen/Qwen3-0.6B qwen3-0.6b & P3=$!

rc1=0; rc2=0; rc3=0
wait $P1 || rc1=$?
wait $P2 || rc2=$?
wait $P3 || rc3=$?
echo "[driver $(date '+%F %T %z')] ALL LANES DONE failed_steps oblik=$rc1 smol=$rc2 qwen=$rc3" \
  >> "$OUT/driver.log"
[ $((rc1 + rc2 + rc3)) -gt 0 ] && exit 1
exit 0