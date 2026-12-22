#!/usr/bin/env bash
# Oblik Phase-1: train, then AUTOMATICALLY convert + upload to HuggingFace.
#
# This wrapper is the whole point of the 2026-12-22 fix. Last run, weights sat
# on the pod disk until RunPod reclaimed it. Here, the moment train.py exits 0,
# release.py runs pod-side and pushes the model to HF — independent of the
# local machine, the watchdog, or any human. The weights become durable within
# minutes of training ending.
#
# Launched detached on the pod (see train/RUNPOD.md §3). Logs to /workspace.
set -uo pipefail

WORKDIR="${WORKDIR:-/workspace}"
OUT_DIR="${OUT_DIR:-$WORKDIR/out/phase1}"
RELEASE_DIR="${RELEASE_DIR:-$WORKDIR/release/oblik}"
LOG_DIR="$WORKDIR/logs"
mkdir -p "$LOG_DIR"

ts() { date -u "+%Y-%m-%d %H:%M:%S UTC"; }
log() { echo "[wrapper $(ts)] $*" | tee -a "$LOG_DIR/wrapper.log"; }

cd "$WORKDIR" || { log "FATAL: cannot cd $WORKDIR"; exit 1; }

# HF write token for the release step (pushed as a secret before launch).
if [ -z "${HF_TOKEN:-}" ] && [ -f "$WORKDIR/.hf_release_token" ]; then
    export HF_TOKEN="$(cat "$WORKDIR/.hf_release_token")"
    log "HF_TOKEN loaded from $WORKDIR/.hf_release_token"
fi

log "=== Oblik Phase-1 wrapper start ==="
log "python: $(python3 --version 2>&1)"
log "config: train/configs/phase1.yaml"

# --- training ---
RESUME_ARG=""
if [ -n "${RESUME:-}" ] && [ -f "${RESUME}" ]; then
    RESUME_ARG="--resume ${RESUME}"
    log "resuming from ${RESUME}"
fi
python3 train/train.py --config train/configs/phase1.yaml ${RESUME_ARG} 2>&1 | tee -a "$LOG_DIR/train_stdout.log"
rc=${PIPESTATUS[0]}
log "train.py exited with code $rc"

if [ "$rc" -ne 0 ]; then
    log "ERROR: training did not complete cleanly (rc=$rc). Not releasing a partial model."
    log "Last checkpoint (if any): $(ls -1 "$OUT_DIR"/ckpt-*.pt 2>/dev/null | tail -1)"
    # Non-zero exit so any supervisor sees the failure.
    exit "$rc"
fi

# --- automatic release (the missing piece) ---
log "training complete -> starting automatic HF release"
python3 train/release.py --out-dir "$OUT_DIR" --release-dir "$RELEASE_DIR" 2>&1 | tee -a "$LOG_DIR/release.log"
rel_rc=${PIPESTATUS[0]}
log "release.py exited with code $rel_rc"

if [ "$rel_rc" -eq 0 ]; then
    log "=== RELEASE SUCCESS: weights are on HuggingFace ($RELEASE_DIR pushed) ==="
    log "Pod can now be safely terminated. HF is the source of truth."
    exit 0
else
    log "=== RELEASE FAILED (rc=$rel_rc). Weights are STILL on pod disk at $OUT_DIR. ==="
    log "Do NOT terminate this pod until the weights are recovered."
    exit "$rel_rc"
fi