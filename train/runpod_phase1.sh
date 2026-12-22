#!/bin/bash
# Oblik Phase 1 — main-run launcher (REST API v2). Same playbook as
# train/runpod_phase0.sh (API facts verified there + via /v2/openapi.json
# 2026-12-21). Differences: disk=50GB (ckpt budget — see phase1.yaml),
# 16h auto-stop failsafe, COMMUNITY 4090 default (probe 2026-12-21: in
# stock; $0.34/hr class vs $0.89 secure).
#
# Usage:
#   runpod_phase1.sh deploy    # balance gate + launch pod, save id
#   runpod_phase1.sh status    # pod state + account balance
#   runpod_phase1.sh stop      # terminate the saved pod (ALWAYS when done)
#
# After deploy: train/runpod_push.py setup --pod <id>, then push code+data,
# then launch train.py detached (command in train/RUNPOD.md).
set -euo pipefail

API="https://api.runpod.io/v2"
GRAPHQL="https://api.runpod.io/graphql"
KEY_FILE="$HOME/.config/runpod/api_key"
STATE_DIR="$HOME/.config/opencode/oblik-runpod"
POD_ID_FILE="$STATE_DIR/pod_id"
IMAGE="${IMAGE:-runpod/pytorch:3.1.0-cu1290-torch291-ubuntu2404}"
GPU_ID="${GPU_ID:-NVIDIA GeForce RTX 4090}"
POD_NAME="oblik-phase1"
STOP_AT_HOURS="${STOP_AT_HOURS:-16}"  # runaway-pod failsafe: auto-stop after.
# If a monitored run legitimately needs longer, extend WITHOUT redeploying:
#   PATCH /v2/pods/<id> {"stopAt":"<new UTC iso>"}  (verified 2026-12-21).
# Keep the initial failsafe conservative; extend only while watching progress.

[ -r "$KEY_FILE" ] || { echo "ERROR: missing API key at $KEY_FILE" >&2; exit 1; }
mkdir -p "$STATE_DIR"

KEY="$(cat "$KEY_FILE")"
auth() { curl -sS --max-time 60 -H "Authorization: Bearer $KEY" "$@"; }

balance() {
  auth "$GRAPHQL" -H 'Content-Type: application/json' \
    --data '{"query":"{ myself { clientBalance } }"}' |
    sed -n 's/.*"clientBalance":\([0-9.]*\).*/\1/p'
}

jget() { python3 -c "import json,sys
d = json.load(sys.stdin)
for k in sys.argv[1].split('.'):
    d = d[k] if not isinstance(d, list) else d[int(k)]
print(d)" "$1"; }

cmd="${1:-help}"
case "$cmd" in

deploy)
  BAL=$(balance)
  echo "balance: \$${BAL:-?}"
  awk "BEGIN{exit !(${BAL:-0} < 1.5)}" && {
    echo "ERROR: balance below \$1.50 — refusing to deploy (transfer + eval" >&2
    echo "  need headroom; RUNPOD.md hard stop)." >&2
    exit 1; }

  STOP_AT=$(date -u -d "+${STOP_AT_HOURS} hours" +%Y-%m-%dT%H:%M:%SZ)
  PAYLOAD=$(python3 -c "import json,sys,os
print(json.dumps({
  'name': sys.argv[1], 'image': sys.argv[2],
  'cloud': os.environ.get('CLOUD', 'COMMUNITY'),
  'gpu': {'id': sys.argv[3], 'count': 1},
  'startSsh': False, 'startJupyter': False, 'disk': 50,
  'stopAt': sys.argv[4]}))" \
    "$POD_NAME" "$IMAGE" "$GPU_ID" "$STOP_AT")
  echo "deploying: gpu=$GPU_ID cloud=${CLOUD:-COMMUNITY} image=$IMAGE disk=50G"
  echo "failsafe: auto-stop at $STOP_AT (${STOP_AT_HOURS}h)"
  RESP=$(auth -X POST "$API/pods" -H 'Content-Type: application/json' \
    --data "$PAYLOAD") || { echo "ERROR: deploy request failed (network?)" >&2; exit 1; }
  echo "$RESP" | head -c 900; echo

  if echo "$RESP" | grep -q '"detail"\|"title"\|"errors"'; then
    echo "ERROR: API rejected the request (see above). A 403/422 created" >&2
    echo "  nothing — fix the field and re-run." >&2
    exit 1
  fi
  PID=$(echo "$RESP" | jget id 2>/dev/null || true)
  if [ -z "${PID:-}" ] || [ "$PID" = "None" ]; then
    echo "ERROR: deploy returned no pod id — inspect the response above." >&2
    exit 1
  fi
  echo "$PID" > "$POD_ID_FILE"
  echo "pod id: $PID (saved to $POD_ID_FILE)"
  echo "NEXT: poll 'runpod_phase1.sh status' until RUNNING, then (code via exec"
  echo "  push; the ~3GB token data comes from FileJump share links, NOT exec):"
  echo "  python3 train/runpod_push.py setup --pod $PID"
  echo "  python3 train/runpod_push.py push --pod $PID --parallel 4 \\"
  echo "    --paths model/oblik_model.py train/train.py train/configs/phase1.yaml \\"
  echo "    train/pod_tools/decode_stream.py train/pod_tools/fj_pull.py \\"
  echo "    train/convert_to_hf.py train/release.py train/run_phase1_and_release.sh"
  echo "  python3 train/runpod_push.py push-secret --pod $PID \\"
  echo "    --file ~/.config/opencode/oblik-runpod/fj_download_manifest.json \\"
  echo "    --remote fj_download_manifest.json"
  echo "  # then ON THE POD (datacenter speed, sha256-verified):"
  echo "  #   python3 /workspace/train/pod_tools/fj_pull.py"
  ;;

status)
  echo "balance: \$$(balance)"
  if [ -f "$POD_ID_FILE" ]; then
    PID=$(cat "$POD_ID_FILE")
    echo "saved pod id: $PID"
    auth "$API/pods/$PID" | head -c 700; echo
  else
    echo "no pod id on file — nothing deployed by this script"
    echo "(checking account-wide anyway:)"
    auth "$API/pods" | head -c 300; echo
  fi
  ;;

stop)
  [ -f "$POD_ID_FILE" ] || { echo "no saved pod id — nothing to stop" >&2; exit 1; }
  PID=$(cat "$POD_ID_FILE")
  echo "terminating $PID ..."
  auth -X POST "$API/pods/$PID/action" -H 'Content-Type: application/json' \
    --data '{"action":"terminate"}' | head -c 400; echo
  rm -f "$POD_ID_FILE"
  echo "pod terminated — verify with 'status' that billing stopped."
  ;;

*)
  sed -n '2,17p' "$0"
  ;;
esac