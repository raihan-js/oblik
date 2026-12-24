#!/usr/bin/env bash
# Oblik Phase-1 RE-RUN orchestrator — one command from empty balance to
# launched training + watchdog. Built 2026-12-23 after the 12-22 loss.
#
# Stages (fail-fast; each stage prints its own result):
#   1. balance gate (>= $1.50)
#   2. deploy SECURE RTX 4090, disk=50G, stopAt=+14h  (skipped if a live pod exists)
#   3. wait RUNNING
#   4. pod setup (pip + env verify)
#   5. push code (incl. convert/release/wrapper)
#   6. push secrets (FileJump manifest + HF release token)
#   7. FileJump data pull (detached, sha256-verified) — poll to ALL_DOWNLOADED_VERIFIED
#   8. launch train+auto-release wrapper (detached)
#   9. start systemd watchdog
#
# Usage:  train/launch_rerun.sh          # full sequence
#         train/launch_rerun.sh check    # only stage 1 (balance)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
STATE_DIR="$HOME/.config/opencode/oblik-runpod"
POD_ID_FILE="$STATE_DIR/pod_id"
API="https://api.runpod.io/v2"
GRAPHQL="https://api.runpod.io/graphql"
KEY="$(cat "$HOME/.config/runpod/api_key")"
CLOUD="${CLOUD:-SECURE}"
GPU_ID="${GPU_ID:-NVIDIA GeForce RTX 4090}"
STOP_AT_HOURS="${STOP_AT_HOURS:-14}"   # ~11h train + data pull + release + slack

auth() { curl -sS --max-time 60 -H "Authorization: Bearer $KEY" "$@"; }
balance() {
  auth "$GRAPHQL" -H 'Content-Type: application/json' \
    --data '{"query":"{ myself { clientBalance } }"}' |
    sed -n 's/.*"clientBalance":\([0-9.-]*\).*/\1/p'
}
stage() { echo; echo "=== [$1] $2 ==="; }
fail()  { echo "STAGE FAILED: $1" >&2; exit 1; }

# --- stage 1: balance gate ---
stage 1 "balance gate"
BAL=$(balance)
echo "balance: \$$BAL"
awk "BEGIN{exit !(${BAL:-0} < 1.5)}" && fail "balance below \$1.50 — recharge first"

if [ "${1:-}" = "check" ]; then echo "OK to launch."; exit 0; fi

# --- stage 2: deploy (idempotent: reuse a live pod if one exists) ---
stage 2 "deploy ${CLOUD} ${GPU_ID} (disk=50G, stopAt=+${STOP_AT_HOURS}h)"
LIVE=""
if [ -f "$POD_ID_FILE" ]; then
  OLD=$(cat "$POD_ID_FILE")
  ST=$(auth "$API/pods/$OLD" 2>/dev/null | python3 -c "import json,sys
try:
  d=json.load(sys.stdin); print((d.get('desiredStatus') or d.get('status') or 'UNKNOWN').upper())
except Exception: print('GONE')" 2>/dev/null || echo GONE)
  if [ "$ST" = "RUNNING" ]; then LIVE="$OLD"; echo "reusing live pod $OLD"; fi
fi
if [ -z "$LIVE" ]; then
  STOP_AT=$(date -u -d "+${STOP_AT_HOURS} hours" +%Y-%m-%dT%H:%M:%SZ)
  export IMG="runpod/pytorch:3.1.0-cu1290-torch291-ubuntu2404" CLD="$CLOUD"
  PAYLOAD=$(python3 -c "import json,sys,os
print(json.dumps({'name':'oblik-phase1','image':os.environ['IMG'],'cloud':os.environ['CLD'],
 'gpu':{'id':sys.argv[1],'count':1},'startSsh':False,'startJupyter':False,'disk':50,
 'stopAt':sys.argv[2]}))" "$GPU_ID" "$STOP_AT") || fail "payload build"
  RESP=$(auth -X POST "$API/pods" -H 'Content-Type: application/json' --data "$PAYLOAD") \
    || fail "deploy request errored"
  LIVE=$(echo "$RESP" | python3 -c "import json,sys
d=json.load(sys.stdin)
pid=d.get('id')
if not pid: sys.exit('deploy rejected: '+json.dumps(d)[:400])
print(pid)" 2>&1) || fail "deploy: $LIVE"
  echo "$LIVE" > "$POD_ID_FILE"
  echo "pod id: $LIVE (saved)"
fi
POD="$LIVE"

# --- stage 3: wait RUNNING ---
stage 3 "wait for pod RUNNING"
for i in $(seq 1 40); do
  ST=$(auth "$API/pods/$POD" | python3 -c "import json,sys
d=json.load(sys.stdin); print((d.get('desiredStatus') or d.get('status') or 'UNKNOWN').upper())" 2>/dev/null || echo UNKNOWN)
  echo "  [$i] $ST"
  [ "$ST" = "RUNNING" ] && break
  sleep 15
done
[ "${ST:-}" = "RUNNING" ] || fail "pod not RUNNING after 10min (state=$ST)"

# --- stage 3b: wait for container exec readiness ---
# Pod status flips to RUNNING before the container runtime can accept exec
# (HTTP 409 "container is starting"). Poll a trivial exec until it succeeds.
stage 3b "wait for container exec ready"
READY=0
for i in $(seq 1 30); do
  if python3 train/runpod_push.py exec --pod "$POD" --cmd 'echo ready' >/dev/null 2>&1; then
    READY=1; break
  fi
  echo "  [$i] container not ready yet, retrying in 10s"
  sleep 10
done
[ "$READY" = "1" ] || fail "container exec not ready after ~5min"
echo "container exec READY"

# --- stage 4: setup ---
stage 4 "pod setup (pip + env)"
python3 train/runpod_push.py setup --pod "$POD" || fail "setup"

# --- stage 5: push code ---
stage 5 "push code files"
python3 train/runpod_push.py push --pod "$POD" --parallel 4 \
  --paths model/oblik_model.py train/train.py train/configs/phase1.yaml \
    train/pod_tools/decode_stream.py train/pod_tools/fj_pull.py \
    train/convert_to_hf.py train/release.py train/run_phase1_and_release.sh \
  || fail "push"

# --- stage 6: push secrets ---
stage 6 "push secrets (fj manifest + hf token)"
python3 train/runpod_push.py push-secret --pod "$POD" \
  --file "$STATE_DIR/fj_download_manifest.json" --remote fj_download_manifest.json \
  || fail "push fj manifest"
python3 train/runpod_push.py push-secret --pod "$POD" \
  --file "$STATE_DIR/hf_release_token" --remote .hf_release_token \
  || fail "push hf token"
python3 train/runpod_push.py exec --pod "$POD" --cmd 'chmod 600 /workspace/.hf_release_token' >/dev/null

# --- stage 7: FileJump data pull ---
stage 7 "FileJump data pull (detached; polling for ALL_DOWNLOADED_VERIFIED)"
python3 train/runpod_push.py exec --pod "$POD" --cmd \
  'cd /workspace && setsid nohup python3 train/pod_tools/fj_pull.py > /workspace/fj_pull.log 2>&1 & echo started' \
  || fail "fj_pull launch"
VERIFIED=0
for i in $(seq 1 120); do   # up to 30 min (datacenter speed; 3GB)
  OUT=$(python3 train/runpod_push.py exec --pod "$POD" --cmd 'tail -2 /workspace/fj_pull.log' 2>/dev/null || true)
  echo "$OUT" | grep -q "ALL_DOWNLOADED_VERIFIED" && { VERIFIED=1; break; }
  echo "$OUT" | grep -qi "ERROR\|Traceback\|expired" && fail "fj_pull error: $OUT"
  echo "  [$i] $(echo "$OUT" | tail -1 | head -c 120)"
  sleep 15
done
[ "$VERIFIED" = "1" ] || fail "fj_pull not verified after 30min — check /workspace/fj_pull.log"
echo "data pull VERIFIED (sha256 all matched)"

# --- stage 8: launch train + auto-release wrapper ---
stage 8 "launch train+auto-release wrapper (detached)"
python3 train/runpod_push.py exec --pod "$POD" --cmd \
  'cd /workspace && mkdir -p out/phase1 && \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   setsid nohup bash train/run_phase1_and_release.sh \
   > out/phase1/wrapper_stdout.log 2>&1 & echo "launched pid $!"' \
  || fail "wrapper launch"

# --- stage 9: watchdog ---
stage 9 "start systemd watchdog"
bash "$HOME/.config/opencode/scripts/install_watchdog.sh" restart || fail "watchdog"

echo
echo "=== LAUNCH COMPLETE ==="
echo "pod: $POD | watchdog: active | auto-release: armed (HF raihan-js/oblik)"
echo "next: confirm first checkpoint at step 200 (~35 min): tail pod logs"