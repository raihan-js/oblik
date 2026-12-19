# RunPod playbook — Oblik training

## Budget discipline (hard cap $50)

| Phase | What | Where | Est. cost |
|---|---|---|---|
| 0 | data + tokenizer + smoke | local 3060 + one 4090 session | $0–2 |
| 1 | main run, 6B tokens | 1× H100 PCIe community | $20–35 |
| reserve | one debug/redo iteration | remainder | $10–15 |

Track spend in the RunPod dashboard. **Hard stop at $50.** If Phase 1 is at
$30 and unfinished, decide then: stop at 5B tokens (spec allows early stop)
or kill and resume from the last checkpoint on a cheaper instance type.

## Phase 0 — smoke (4090, ~$0.30–0.60)

1. Community cloud → RTX 4090 (24GB), PyTorch 2.x template, ~$0.35/hr.
2. Upload repo (or `git clone` from your GitHub repo `oblik`).
3. ```bash
   pip install pyyaml tokenizers
   python model/oblik_model.py            # param count + smoke test (also OK locally)
   python train/train.py --config train/configs/phase0.yaml
   ```
4. Watch `out/phase0/log.jsonl`: loss must fall smoothly; `expert_util` must
   not collapse to 1–2 experts (all 8 routed experts should get meaningful
   fraction). **Gate: Phase 1 does not start until this passes.**
5. Terminate the pod. Do not leave it idle.

## Phase 1 — main run (H100 PCIe, ~$1.99/hr)

1. Community cloud → H100 PCIe 80GB, PyTorch template.
2. **Network volume** (cheap, persistent): mount at `/workspace`, put
   `data/tokens/` and `out/phase1/` there so a spot interruption doesn't lose
   data or checkpoints.
3. Tokenize once (CPU is fine, ~30–60 min for 6B tokens):
   ```bash
   python train/train.py --tokenize-only \
     --tokenize-in data/mixed/train.txt \
     --tokenize-out data/tokens/train \
     --tokenizer tokenizer/oblik-tokenizer/tokenizer.json
   ```
4. Launch (nohup so an SSH drop doesn't kill it):
   ```bash
   nohup python train/train.py --config train/configs/phase1.yaml \
     > out/phase1/run.log 2>&1 &
   tail -f out/phase1/run.log
   ```
5. Monitor: `tokens_per_s` should be ~15–25K on H100 (est.). If much lower,
   check `num_workers` and shard locality before blaming the model.
6. Checkpoints: every 1000 steps, last 5 + `ckpt-last.pt` kept automatically.

### Spot / interruption handling

- On interruption: restart the pod, `git pull` if needed, then
  ```bash
  python train/train.py --config train/configs/phase1.yaml --resume /workspace/out/phase1/ckpt-last.pt
  ```
- Use **Interruptible** instances only for Phase 0. For Phase 1, prefer a
  non-interruptible H100 if the $/hr delta is small; a mid-run eviction costs
  more than the premium on a 12–16 hr run.

### Budget check-in commands

```bash
# tokens done so far:
python - <<'EOF'
import json
steps = [json.loads(l)["step"] for l in open("out/phase1/log.jsonl")]
print(f"steps={steps[-1] if steps else 0} tokens≈{(steps[-1] if steps else 0)*262144/1e9:.2f}B")
EOF
```

## After training

- Eval harness: `eval/harness.py` (see eval/README once written).
- Upload weights: `huggingface-cli upload <hf-username>/oblik-base out/phase1/final/`.