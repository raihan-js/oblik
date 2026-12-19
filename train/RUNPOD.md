# RunPod playbook — Oblik training

> Facts marked **[API-verified 2026-12-20]** came from the RunPod GraphQL API
> (balance, pod list, GPU inventory + prices). Everything else is an estimate —
> Phase 0 exists to measure it.

## Budget discipline (hard stop)

RunPod balance: **$6.8819 [API-verified 2026-12-20]** — this is the whole
budget; the original ~$50 spec cap is moot. No existing pods
**[API-verified]**.

| Phase | What | Instance | $/hr | Est. cost |
|---|---|---|---|---|
| 0 | smoke: 190 steps / ~50M tokens | RTX 4090 24GB, High | $0.34 | $0.20–0.60 |
| 1 | main run, 6B tokens (~10–14 hrs at measured speed) | H100 80GB SXM, High | $2.69 | $27–38 |
| reserve | one debug/redo iteration | — | — | $0 (there is none) |

**$6.88 cannot finish Phase 1.** Options after Phase 0 passes:
(a) buy ~2 hrs of H100 SXM ≈ 1–1.5B tokens (partial run, checkpointed), or
(b) bank the credit and train later. User decision — surface both numbers
with the measured tokens/sec before spending anything.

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

## Phase 0 — smoke (4090, ~$0.20–0.60)

Prereqs built locally first (never on the pod):
- `data/tokens/phase0/` — uint32 `.bin` shards from `data/tokenize_stream.py`
  (~50M tokens, ~200MB).
- `tokenizer/oblik-tokenizer/tokenizer.json`.

1. Community cloud → RTX 4090 (24GB), PyTorch 2.x template, High
   ($0.34/hr). Launch via API script `train/runpod_phase0.sh` (saves
   pod id; never print the API key).
2. Copy in the repo + `data/tokens/phase0/` + tokenizer (rsync/scp; ~250MB).
3. ```bash
   pip install pyyaml tokenizers
   python model/oblik_model.py            # param count + smoke test
   python train/train.py --config train/configs/phase0.yaml
   ```
4. Watch `out/phase0/log.jsonl`: loss must fall smoothly; `expert_util` must
   not collapse to 1–2 experts (all 8 routed experts should get meaningful
   fraction). **Record `tokens_per_s` — this number decides the Phase 1
   cost estimate.** Gate: Phase 1 does not start until this passes.
5. Terminate the pod. Do not leave it idle.

## Phase 1 — main run (H100 SXM, $2.69/hr)

1. Community cloud → H100 80GB HBM3 (SXM), High stock, PyTorch template.
   (H100 PCIe does not exist in community cloud — verified.)
2. **Network volume** (cheap, persistent): mount at `/workspace`, put
   `data/tokens/` and `out/phase1/` there so an interruption doesn't lose
   data or checkpoints.
3. Tokenize locally (never on the pod — CPU-bound, do it here):
   ```bash
   python3 data/tokenize_stream.py \
     --in data/mixed/train.txt \
     --tokenizer tokenizer/oblik-tokenizer/tokenizer.json \
     --out data/tokens/train --procs 12
   ```
   (`train.py --tokenize-only` loads the whole file into one list of ints —
   fine for 50M, impossible for 6B; `tokenize_stream.py` is the streaming
   replacement.)
4. Launch (nohup so an SSH drop doesn't kill it):
   ```bash
   nohup python train/train.py --config train/configs/phase1.yaml \
     > out/phase1/run.log 2>&1 &
   tail -f out/phase1/run.log
   ```
5. Monitor: `tokens_per_s` — the 15–25K/hr figure previously written here
   was **never measured**; Phase 0's number replaces it. If much lower than
   expected, check `num_workers` and shard locality before blaming the model.
6. Checkpoints: every 1000 steps, last 5 + `ckpt-last.pt` kept automatically.

### Spot / interruption handling

- High stock = non-interruptible; the $ premium vs Interruptible is already
  priced in ($2.69). For a 10–14 hr run, non-interruptible is correct.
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