#!/usr/bin/env bash
# Oblik v1 eval driver — all models x all tasks, per eval/benchmarks/README.md
# (spec §7). One lane per model, 3 lanes in parallel (12 cores / OMP=4 each).
#
# Fixed protocol: seed 42, Belebele k=5, identical harness + prompt template
# for Oblik and both baselines. val-loss subsample: first 1,000,000 tokens of
# each held-out file (same N for every model; recorded in each results JSON).
# FLORES is gated on HF dataset access — deliberately absent until approved.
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

run() {  # run <lane-log> <cmd...>
  local log="$OUT/$1"; shift
  echo "[driver $(date '+%F %T %z')] START: $*" >> "$log"
  "$@" >> "$log" 2>&1
  local rc=$?
  echo "[driver $(date '+%F %T %z')] END rc=$rc: $*" >> "$log"
}

# ---- Lane A: Oblik (released weights, release/oblik) ----
(
  run lane-oblik.log $PY eval/harness.py --model release/oblik \
    --task val-loss --lang all --max-tokens 1000000 --device cpu \
    --out $OUT/$DATE-oblik-valloss.json
  run lane-oblik.log $PY eval/benchmarks/belebele_bn.py --model release/oblik \
    --device cpu --out $OUT/$DATE-oblik-belebele.json
  run lane-oblik.log $PY eval/benchmarks/qa_bn.py --model release/oblik \
    --device cpu --out $OUT/$DATE-oblik-qa.json
) &

# ---- Lane B: SmolLM2-360M base ----
(
  run lane-smol.log $PY eval/harness.py --model HuggingFaceTB/SmolLM2-360M \
    --task val-loss --lang all --max-tokens 1000000 --device cpu \
    --out $OUT/$DATE-smollm2-360m-valloss.json
  run lane-smol.log $PY eval/benchmarks/belebele_bn.py \
    --model HuggingFaceTB/SmolLM2-360M --device cpu \
    --out $OUT/$DATE-smollm2-360m-belebele.json
  run lane-smol.log $PY eval/benchmarks/qa_bn.py \
    --model HuggingFaceTB/SmolLM2-360M --device cpu \
    --out $OUT/$DATE-smollm2-360m-qa.json
) &

# ---- Lane C: Qwen3-0.6B base ----
(
  run lane-qwen.log $PY eval/harness.py --model Qwen/Qwen3-0.6B \
    --task val-loss --lang all --max-tokens 1000000 --device cpu \
    --out $OUT/$DATE-qwen3-0.6b-valloss.json
  run lane-qwen.log $PY eval/benchmarks/belebele_bn.py \
    --model Qwen/Qwen3-0.6B --device cpu \
    --out $OUT/$DATE-qwen3-0.6b-belebele.json
  run lane-qwen.log $PY eval/benchmarks/qa_bn.py \
    --model Qwen/Qwen3-0.6B --device cpu \
    --out $OUT/$DATE-qwen3-0.6b-qa.json
) &

wait
echo "[driver $(date '+%F %T %z')] ALL LANES DONE" >> "$OUT/driver.log"