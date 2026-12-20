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

## Phase 1 — main run (see budget table for the real options)

If a community 4090 becomes available ($0.34/hr, same hardware as Phase 0
→ same ~16.2K tok/s):
1. **Network volume** (cheap, persistent): mount at `/workspace`, put
   `data/tokens/` and `out/phase1/` there so an interruption doesn't lose
   data or checkpoints.
2. Tokenize locally (never on the pod — CPU-bound, do it here):
   ```bash
   python3 data/tokenize_stream.py \
     --in data/mixed/train.txt \
     --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
     --out data/tokens/train --procs 12
   ```
   (`train.py --tokenize-only` loads the whole file into one list of ints —
   fine for 50M, impossible for 6B; `tokenize_stream.py` is the streaming
   replacement.)
3. Push code+tokens via the exec API (`$@` trick, ~0.28MB/s — the full
   6B-token corpus is ~24GB of uint32 shards, i.e. ~24 hrs of pushing;
   a network volume or a pre-staged volume avoids this entirely).
   Launch detached:
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   setsid nohup python3 train/train.py --config train/configs/phase1.yaml \
     > out/phase1/run.log 2>&1 &
   ```
4. Monitor: `tokens_per_s` — Phase 0 measured **~16.2K tok/s** on a 4090;
   expect the same. If much lower, check `num_workers` and shard locality
   before blaming the model.
5. Checkpoints: every 1000 steps, last 5 + `ckpt-last.pt` kept automatically.

### Spot / interruption handling

- High stock = non-interruptible; Interruptible pods can be reclaimed with
  short notice. For a multi-hour run, non-interruptible is correct — but
  re-check the price delta at deploy time (Phase 0 numbers are in the
  budget table above).
- On any interruption: restart pod, re-mount volume, then
  ```bash
  python train/train.py --config train/configs/phase1.yaml \
    --resume /workspace/out/phase1/ckpt-last.pt
  ```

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