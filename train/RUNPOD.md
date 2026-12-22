# RunPod playbook — Oblik training

> Facts marked **[API-verified 2026-12-20]** came from the RunPod GraphQL API
> (balance, pod list, GPU inventory + prices). Everything else is an estimate —
> Phase 0 exists to measure it.

## Budget discipline (hard stop)

RunPod balance: **$0.86 [API-verified 2026-12-22]**. History: $6.88 on
2026-12-20 → Phase 0 (~$1.2) → a terminated-late pod burned **$3.80 idle**
(~11h) on 2026-12-21/22 before `DELETE /v2/pods/{id}` stopped the bleeding.
Lesson: terminate pods the moment training is done; the 16h `stopAt` failsafe
is the backstop, not the plan. No pods running **[API-verified 2026-12-22]**.

| Phase | What | Instance | $/hr | Cost |
|---|---|---|---|---|
| 0 | smoke: 190 steps / ~50M tokens | RTX 4090 24GB SECURE | $0.89 | ~$1.2–1.8 (measured below) |
| 1 | main run, speed measured in Phase 0 | see Phase 1 options | — | see below |
| reserve | one debug/redo iteration | — | — | $0 (there is none) |

**Phase 0 RESULT [measured 2026-12-20, pod ej3cqy2eifldwy]:** RTX 4090,
bf16, seq 4096, grad_accum 64 → **~16.2K tokens/s** (~58M tokens/hr,
~1.4B tokens/day), loss fell 60.3 → 45.9 over 30 steps, expert util
balanced (no collapse), grads finite. The old 15–25K tok/s estimate was
right. Community 4090 was out of stock at Phase 0 time; secure $0.89/hr
was used instead.

**$6.88 cannot finish Phase 1 at 4090 speed** (6B tokens ≈ 103 hrs ≈ $35
community / $92 secure). Real options after Phase 0 — user decides:
(a) **partial run ~0.85B tokens** on community 4090 ($0.34/hr, ~15 hrs,
~$5.1) if community stock returns — checkpointed, valid 3060-targeted
artifact at ~1/7 of the planned data;
(b) **bank the credit** and train later with a bigger budget;
(c) H100 SXM is strictly worse here: even at ~4x 4090 speed, 6B tokens
≈ $70+. Not viable.

If Phase 1 is interrupted mid-run at <25% done, kill it and decide again;
a partial 1.5B-token model is still a valid artifact for the 3060 target.

## GPU inventory [API-verified 2026-12-20]

| GPU | Community price | Stock | Notes |
|---|---|---|---|
| RTX 4090 24GB | **$0.34** | High | Phase 0 pick |
| H100 80GB HBM3 (SXM) | **$2.69** | High | Phase 1 pick |
| A100 80GB PCIe | $1.19 | Low | fallback if H100 stock dries |
| RTX A6000 48GB | $0.33 | — | 48GB, slower than 4090 |
| H100 PCIe / NVL / A100-40GB | no price | none | **H100 PCIe is unavailable** — the old $1.99 assumption in this file was wrong |

## Phase 0 — smoke (DONE 2026-12-20)

What actually happened (lessons for Phase 1):
- Community 4090 **and** A6000 were out of stock → deployed **SECURE**
  4090 @ $0.89/hr (`CLOUD=SECURE ./train/runpod_phase0.sh deploy`).
- **SSH/rsync/scp are unusable for bulk transfer**: the pod's SSH proxy
  requires a PTY, which corrupts binary streams and throttles stdin to
  ~55KB/s. Jupyter proxy URLs 404'd. What worked: **`POST /v2/pods/{id}/exec`**
  — base64 payload through argv via the `$@` trick (`sh -c 'printf "%s"
  "$@" >> f' sh ARG...`, ≤4096 chars per argv element, ~1MB/call, ~0.28MB/s).
  105MB payload landed in 6.2 min with per-call size verification.
- Three latent bugs surfaced and were fixed (commit `5a60f26`):
  `torch.fromfile` doesn't exist (use `np.fromfile`); model never moved
  to CUDA; fp32 params OOM'd 24GB (bf16 params + SDPA attention +
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).
- Param smoke on pod: 1081.4M total / 416.6M active ✓, loss finite,
  backward + generate OK.
- Training: 190 steps = 49.8M tokens = one epoch of the phase-0 slice.
  **Gate: PASSED** (loss falling, experts balanced, ~16.2K tok/s).

## Phase 1 — main run (a1 plan, approved 2026-12-21)

**Scope**: partial run — first ~0.75B tokens of `data/mixed/train.txt` on 1x
RTX 4090 **COMMUNITY** (in stock, re-probed 2026-12-21; ~$0.34/hr class).
~13h at the measured 16.1K tok/s. The cosine schedule is absolute, so the
run can stop early and resume later with more credit (`--resume ckpt-last.pt`)
— no config change needed for a continuation session.

Budget check (before deploy): data transfer is now FREE (home → FileJump →
pod share links, no pod time used). Balance must cover ~13h GPU (~$4.40 at
$0.34/hr community) + eval/buffer (~$0.60). `runpod_phase1.sh deploy` gates
at $1.50. Top up only on signal — see the plan in the session notes.

### 1. Tokenize locally (never on the pod)

```bash
# System python3 has NO tokenizers module — use the data venv.
# --max-tokens requires --procs=1; procs=1 runs IN-PROCESS (no pool: a
# crashed pool worker deadlocks the parent — happened 2026-12-21, GPF).
# --resume checkpoints every shard roll; the machine is reboot-prone
# (5 reboots on 2026-12-21), so always pass it.
export TOKENIZERS_PARALLELISM=false
~/.venvs/oblik-data/bin/python data/tokenize_stream.py \
  --in data/mixed/train.txt \
  --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
  --out data/tokens/train --procs 1 --max-tokens 750000000 \
  --max-shard-tokens 50000000 --resume   # small shards = progress signal
# then val.txt -> data/tokens/val (10M tokens, ~1 min), same flags minus --max-tokens
```

Measured ~355K tok/s single-proc → 750M tokens ≈ 36 min. If the process
dies, just re-run with `--resume` (loses ≤50M tokens of work); verified
byte-identical output after kill -9 + resume.

### 2. Deploy + transfer (code via exec API; DATA via FileJump share links)

The ~3GB of token shards do **not** go through the exec API (measured floor
~0.15MB/s, overhead-bound). They are uploaded once from home to FileJump via
its API (folder-scoped, so share links can be minted) and then pulled on the
pod from **credential-free public share links** at datacenter speed. The
FileJump API token stays on the home machine — **no creds on the pod**.

Local prep (already done, resumable script `~/.config/opencode/scripts/`):
- `fj_upload_tokens.py` — uploads `data/tokens/train/*.bin` → folder
  `/oblik/tokens/train`, `data/tokens/val/*.bin` → `/oblik/tokens/val`, and
  `tokenizer.json` → `/oblik/tokens`; records file ids + sha256 in
  `~/.config/opencode/oblik-runpod/fj_manifest.json`.
- `fj_mint_shares.py` — mints short-lived, download-capped share links for
  every file id and writes the pod-side download manifest
  `~/.config/opencode/oblik-runpod/fj_download_manifest.json`
  (`{"/workspace/<target>": {url, sha256, size}}`).

Pod flow after `runpod_phase1.sh status` shows RUNNING:

```bash
train/runpod_phase1.sh deploy        # COMMUNITY 4090, disk=50G, 16h failsafe
train/runpod_phase1.sh status        # poll until RUNNING (~2-5 min)
python3 train/runpod_push.py setup --pod <id>          # pip install pyyaml zstandard
# code only (small): model, trainer, config, pod tools
python3 train/runpod_push.py push --pod <id> --parallel 4 \
  --paths model/oblik_model.py train/train.py train/configs/phase1.yaml \
    train/pod_tools/decode_stream.py train/pod_tools/fj_pull.py \
    train/convert_to_hf.py train/release.py train/run_phase1_and_release.sh
# the share-URL manifest (contains bearer tokens — never commit it):
python3 train/runpod_push.py push-secret --pod <id> \
  --file ~/.config/opencode/oblik-runpod/fj_download_manifest.json \
  --remote fj_download_manifest.json
# then ON THE POD: pull + sha256-verify all data + tokenizer.
# fj_pull exceeds the 25s exec cap (3GB download), so detach + poll:
python3 train/runpod_push.py exec --pod <id> --cmd \
  'cd /workspace && setsid nohup python3 train/pod_tools/fj_pull.py \
   > /workspace/fj_pull.log 2>&1 & echo started'
python3 train/runpod_push.py exec --pod <id> --cmd 'tail -3 /workspace/fj_pull.log'
#   (repeat tail until it prints ALL_DOWNLOADED_VERIFIED — every sha256 matched)
```

Transfer facts: code files travel zstd'd + base64 through argv batches,
verified per call and sha256-checked pod-side by `decode_stream.py`. Data
files download from `https://filejump.com/s/<token>/content` (302 → S3),
resume with `curl -C -`, and are sha256-verified by `fj_pull.py`. Share links
expire ~48h and are download-capped, then revoked; rotate the FileJump API
token after the run.

### 3. Launch detached (train + AUTO-RELEASE wrapper)

Launch the WRAPPER, not bare train.py: when training exits 0 it immediately
converts the best checkpoint and uploads it to HF `raihan-js/oblik` from the
pod (2026-12-22 loss fix — weights never wait on a human or the local box).

```bash
python3 train/runpod_push.py exec --pod <id> --cmd \
  'cd /workspace && mkdir -p out/phase1 && \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   setsid nohup bash train/run_phase1_and_release.sh \
   > out/phase1/wrapper_stdout.log 2>&1 & echo "launched pid $!"'
```

The wrapper needs an HF write token pod-side for the release step. Push it
as a secret BEFORE launch (revoke the token after the run); the wrapper picks
it up from `/workspace/.hf_release_token` automatically:

```bash
python3 train/runpod_push.py push-secret --pod <id> \
  --file ~/.config/opencode/oblik-runpod/hf_release_token \
  --remote .hf_release_token
python3 train/runpod_push.py exec --pod <id> --cmd \
  'chmod 600 /workspace/.hf_release_token'
```

### 4. Monitor

- `tokens_per_s` in `out/phase1/log.jsonl` — expect ~16.1K tok/s (Phase 0).
  If much lower, check `num_workers`/shard locality before blaming the model.
- Progress: steps x 262,144 = tokens. 0.75B tokens ≈ 2,861 steps ≈ 12.9h.
- ETA guard: the 16h `stopAt` failsafe auto-stops the pod. If training ETA
  approaches ~15h wall, terminate manually and resume later (ckpt window is
  ~54 min, ckpt_every=200).
- Checkpoints: `ckpt-*.pt` every 200 steps, keep 3 + `ckpt-best.pt`;
  `ckpt-last.pt` is a symlink (the old double-copy filled the 20GB disk in
  Phase 0 — hence disk=50G here).

### Spot / interruption handling

- Community 4090 stock is not reserved — if the pod dies mid-run, re-deploy
  and resume: push is idempotent (skips verified files), training resumes
  from `ckpt-last.pt` (≤54 min of steps lost).
- Resume command on the pod (wrapper with RESUME — release still auto-fires
  at the end):
  ```bash
  python3 train/runpod_push.py exec --pod <id> --cmd \
    'cd /workspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     RESUME=out/phase1/ckpt-last.pt \
     setsid nohup bash train/run_phase1_and_release.sh \
     > out/phase1/wrapper_stdout.log 2>&1 & echo "pid $!"'
  ```
- ALWAYS `train/runpod_phase1.sh stop` when done — confirm with `status`
  that no pods exist and the balance stops dropping.

### Budget check-in commands

```bash
# tokens done so far:
python - <<'EOF'
import json
steps = [json.loads(l)["step"] for l in open("out/phase1/log.jsonl")]
print(f"steps={steps[-1] if steps else 0} tokens≈{(steps[-1] if steps else 0)*262144/1e9:.2f}B")
EOF
```

```bash
# balance (key at ~/.config/runpod/api_key, never print it):
curl -s https://api.runpod.io/graphql \
  -H "Authorization: Bearer $(cat ~/.config/runpod/api_key)" \
  -H 'Content-Type: application/json' \
  -d '{"query":"{ myself { clientBalance } }"}'
```

## After training

- Eval harness: `eval/harness.py` (see eval/README once written).
- Upload weights: `huggingface-cli upload <hf-username>/oblik-base out/phase1/final/`.