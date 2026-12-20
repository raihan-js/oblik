#!/bin/bash
# Oblik Phase 0 — RunPod smoke-test launcher (RTX 4090 24GB, ~$0.34/hr
# community). Budget discipline + full playbook: train/RUNPOD.md.
# The API key lives at ~/.config/runpod/api_key and is NEVER printed.
#
# Usage:
#   runpod_phase0.sh deploy    # preflight + launch pod, save its id
#   runpod_phase0.sh status    # saved pod id + account balance
#   runpod_phase0.sh stop      # terminate the saved pod (ALWAYS do this when done)
#
# ---------------------------------------------------------------------------
# LIVE-VERIFY checklist (written 2026-12-20 while the machine had no network;
# these RunPod API details could not be confirmed against the live schema):
#   [ ] gpuTypeId — discovered at runtime below (grep "4090" from gpuTypes);
#       if discovery fails, check the exact string in the RunPod console.
#   [ ] IMAGE tag — default is a best guess; override with IMAGE=... env.
#       The runpod/pytorch tags on Docker Hub should be checked first.
#   [ ] podFindAndDeployOnDemand input field names — the mutation below uses
#       the fields from RunPod's public docs example; a rejected field shows
#       up as a GraphQL error (safe: a rejected mutation creates nothing).
#   [ ] transfer method for code+data (~250MB) — try SSH to the pod first;
#       fallback is the Jupyter file-upload UI on port 8888.
# ---------------------------------------------------------------------------
set -euo pipefail

API="https://api.runpod.io/graphql"
KEY_FILE="$HOME/.config/runpod/api_key"
STATE_DIR="$HOME/.config/opencode/oblik-runpod"
POD_ID_FILE="$STATE_DIR/pod_id"
IMAGE="${IMAGE:-runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04}"
POD_NAME="oblik-phase0"

[ -r "$KEY_FILE" ] || { echo "ERROR: missing API key at $KEY_FILE" >&2; exit 1; }
mkdir -p "$STATE_DIR"

gql() {  # gql '<json query>' — prints raw response; errors are informational
  curl -sS --max-time 60 "$API" \
    -H "Authorization: Bearer $(cat "$KEY_FILE")" \
    -H 'Content-Type: application/json' \
    --data "$1"
}

balance() {
  gql '{"query":"{ myself { clientBalance } }"}' | \
    sed -n 's/.*"clientBalance":\([0-9.]*\).*/\1/p'
}

cmd="${1:-help}"
case "$cmd" in

deploy)
  BAL=$(balance)
  echo "balance: \$${BAL:-?}"
  awk "BEGIN{exit !(${BAL:-0} < 1.0)}" && {
    echo "ERROR: balance below \$1 — refusing to deploy (RUNPOD.md hard stop)." >&2
    exit 1; }

  # Discover the exact gpuTypeId for the 4090 (naming varies, e.g.
  # "NVIDIA GeForce RTX 4090"). Read-only query; safe to re-run.
  GPU_ID=$(gql '{"query":"{ gpuTypes { id } }"}' | \
    grep -o '"id":"[^"]*4090[^"]*"' | head -1 | cut -d'"' -f4)
  if [ -z "$GPU_ID" ]; then
    echo "ERROR: could not discover a 4090 gpuTypeId — raw response:" >&2
    gql '{"query":"{ gpuTypes { id } }"}' | head -c 500 >&2
    exit 1
  fi
  echo "gpuTypeId: $GPU_ID"

  RESP=$(gql "{\"query\":\"mutation { podFindAndDeployOnDemand(input: {
      cloudType: COMMUNITY, gpuCount: 1, gpuTypeId: \\\"$GPU_ID\\\",
      name: \\\"$POD_NAME\\\", imageName: \\\"$IMAGE\\\",
      dockerStartCmd: \\\"sleep infinity\\\",
      ports: \\\"22/tcp,8888/http\\\", containerDiskInGb: 20,
      minVcpuCount: 4, minMemoryInGb: 16
    }) { id imageName machineId } }\"}")
  echo "$RESP" | head -c 600; echo
  PID=$(echo "$RESP" | sed -n 's/.*"id":"\([a-z0-9]*\)".*/\1/p' | head -1)
  if [ -z "$PID" ]; then
    echo "ERROR: deploy returned no pod id — see response above (a GraphQL" >&2
    echo "error means a field name is wrong; fix and re-run; nothing was created)." >&2
    exit 1
  fi
  echo "$PID" > "$POD_ID_FILE"
  echo "pod id: $PID (saved to $POD_ID_FILE)"
  echo "NEXT: wait for RUNNING, then transfer ~250MB (train/ model/ tokenizer/"
  echo "      data/tokens/phase0/) — SSH first, Jupyter-upload fallback."
  ;;

status)
  echo "balance: \$$(balance)"
  if [ -f "$POD_ID_FILE" ]; then
    echo "saved pod id: $(cat "$POD_ID_FILE")"
    echo "(pod state: check the RunPod console or extend this script once"
    echo " the read-query field names are verified)"
  else
    echo "no pod id on file — nothing deployed by this script"
  fi
  ;;

stop)
  [ -f "$POD_ID_FILE" ] || { echo "no saved pod id — nothing to stop" >&2; exit 1; }
  PID=$(cat "$POD_ID_FILE")
  echo "stopping $PID ..."
  gql "{\"query\":\"mutation { podStop(id: \\\"$PID\\\") { id } }\"}" | head -c 400; echo
  rm -f "$POD_ID_FILE"
  echo "pod terminated — verify in the console that billing stopped."
  ;;

*)
  sed -n '2,12p' "$0"
  ;;
esac