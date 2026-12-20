#!/bin/bash
# Oblik Phase 0 — RunPod smoke-test launcher (REST API v2).
# RTX 4090 24GB community, $0.34/hr. Budget discipline + playbook:
# train/RUNPOD.md. The API key lives at ~/.config/runpod/api_key and is
# NEVER printed.
#
# Usage:
#   runpod_phase0.sh deploy    # preflight + launch pod, save its id
#   runpod_phase0.sh status    # pod state + account balance
#   runpod_phase0.sh stop      # terminate the saved pod (ALWAYS do this
#                              # when done; also the failsafe if a pod
#                              # was ever left running)
#
# ---------------------------------------------------------------------------
# API facts [live-verified 2026-12-20 against the production API]:
#   [x] RunPod moved pods to REST API v2 (https://api.runpod.io/v2);
#       OpenAPI schema: /v2/openapi.json. Old GraphQL v1 pod mutations are
#       the deprecated path — do not use. (GraphQL READS still work: the
#       balance check below uses `{ myself { clientBalance } }`.)
#   [x] gpuTypeId "NVIDIA GeForce RTX 4090" — exact string via GraphQL
#       gpuTypes. (catalog:read scope is NOT granted to this token, so
#       prices come from RUNPOD.md's earlier inventory pull: $0.34/hr.)
#   [x] POST /v2/pods request schema (CreatePodRequest): name (required),
#       image (required unless templateId), cloud: SECURE|COMMUNITY,
#       gpu: {id, count}, startSsh, startJupyter, disk (GB), stopAt
#       (RFC3339; auto-stop failsafe). ports: ["8888/http","22/tcp"] style
#       only needed for EXTRA ports; startSsh/startJupyter expose theirs.
#   [x] GET /v2/pods works with this token (pod read scope); no pods exist.
#   [x] Image runpod/pytorch:3.1.0-cu1290-torch291-ubuntu2404 exists on
#       Docker Hub (HTTP 200). torch 2.9.1; train.py uses only stable APIs.
#   [ ] Actual deploy acceptance (write scope not provable without creating
#       a pod — a 403/422 response creates nothing and is safe to read).
#   [ ] Pod.ssh / Pod.status field shapes — printed raw on deploy; adjust
#       status parsing here if RunPod changes them.
# ---------------------------------------------------------------------------
set -euo pipefail

API="https://api.runpod.io/v2"
GRAPHQL="https://api.runpod.io/graphql"
KEY_FILE="$HOME/.config/runpod/api_key"
STATE_DIR="$HOME/.config/opencode/oblik-runpod"
POD_ID_FILE="$STATE_DIR/pod_id"
IMAGE="${IMAGE:-runpod/pytorch:3.1.0-cu1290-torch291-ubuntu2404}"
GPU_ID="${GPU_ID:-NVIDIA GeForce RTX 4090}"
POD_NAME="oblik-phase0"
STOP_AT_HOURS="${STOP_AT_HOURS:-3}"   # runaway-pod failsafe: auto-stop after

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
  awk "BEGIN{exit !(${BAL:-0} < 1.0)}" && {
    echo "ERROR: balance below \$1 — refusing to deploy (RUNPOD.md hard stop)." >&2
    exit 1; }

  STOP_AT=$(date -u -d "+${STOP_AT_HOURS} hours" +%Y-%m-%dT%H:%M:%SZ)
  PAYLOAD=$(python3 -c "import json,sys,os
print(json.dumps({
  'name': sys.argv[1], 'image': sys.argv[2],
  'cloud': os.environ.get('CLOUD', 'COMMUNITY'),
  'gpu': {'id': sys.argv[3], 'count': 1},
  'startSsh': True, 'startJupyter': True, 'disk': 20,
  'stopAt': sys.argv[4]}))" \
    "$POD_NAME" "$IMAGE" "$GPU_ID" "$STOP_AT")
  echo "deploying: gpu=$GPU_ID cloud=${CLOUD:-COMMUNITY} image=$IMAGE"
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
  echo "NEXT: poll 'runpod_phase0.sh status' until RUNNING, then transfer"
  echo "      ~250MB (train/ model/ tokenizer/ data/tokens/phase0/)."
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
  sed -n '2,14p' "$0"
  ;;
esac