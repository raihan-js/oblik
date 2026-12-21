# RunPod playbook — Oblik training

> Facts marked **[API-verified 2026-12-20]** came from the RunPod GraphQL API
> (balance, pod list, GPU inventory + prices). Everything else is an estimate —
> Phase 0 exists to measure it.

## Budget discipline (hard stop)

RunPod balance: **$6.8819 [API-verified 2026-12-20]** — this is the whole
budget; the original ~$50 spec cap is moot. No existing pods
**[API-verified]**.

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

Budget check (before deploy): balance must cover transfer (~$0.25) + ~13h
GPU (~$4.5) + eval/buffer (~$1). `runpod_phase1.sh deploy` gates at $1.50.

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

### 2. Deploy + push (exec API, no SSH, no filejump creds on the pod)

```bash
train/runpod_phase1.sh deploy        # COMMUNITY 4090, disk=50G, 16h failsafe
train/runpod_phase1.sh status        # poll until RUNNING (~2-5 min)
python3 train/runpod_push.py setup --pod <id>   # pip install pyyaml zstandard
python3 train/runpod_push.py push --pod <id> --parallel 4 \
  --paths model/oblik_model.py train/train.py train/configs/phase1.yaml \
    train/pod_tools/decode_stream.py tokenizer/oblik-tokenizer/tokenizer.json \
    data/tokens/train data/tokens/val
```

Transfer facts: files travel zstd'd (66% off uint32 token shards) + base64,
appended via `printf "%s" "$@"` argv batches (200x4000 chars/call, verified
per call, sha256-checked pod-side by `decode_stream.py`). ~0.28MB/s per
stream, overhead-bound → 4 parallel streams ≈ 1.1MB/s → ~1.4GB (750M-token
slice + code) ≈ 20-25 min. Resume-safe: re-run `push` after any wifi drop;
state lives in `~/.config/opencode/oblik-runpod/push_state.json`.
**First push after deploy: verify the parallel rate holds** (look at the
MB/s lines); if RunPod throttles to ~0.3MB/s aggregate, drop `--parallel 2`
and accept ~50 min, or re-plan.

### 3. Launch detached

```bash
python3 train/runpod_push.py ... # (already done) — then via exec API:
sh -c 'cd /workspace && mkdir -p out/phase1 && \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  setsid nohup python3 train/train.py --config train/configs/phase1.yaml \
  > out/phase1/run.log 2>&1 &'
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
- Resume command on the pod:
  ```bash
  sh -c 'cd /workspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup python3 train/train.py --config train/configs/phase1.yaml \
    --resume out/phase1/ckpt-last.pt > out/phase1/run.log 2>&1 &'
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