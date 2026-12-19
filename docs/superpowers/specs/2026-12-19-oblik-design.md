# Oblik — Design Spec

**Date:** 2026-12-19
**Status:** Approved — name locked (**Oblik**), ready for implementation
**Author:** Raihan (with AI assistance)
**Budget cap:** $50 total (RunPod)

---

## 1. Summary

Oblik is a small, open-weight, foundation **boilerplate**: a Bengali+English Mixture-of-Experts (MoE) language model trained from scratch on a ~$50 RunPod budget, shipped together with the complete training repo (data pipeline, tokenizer trainer, MoE training loop, eval harness, fine-tuning guide) so that anyone — industries, researchers, the government later — can reproduce it, fine-tune on it, and build on it.

The name: **oblik** is a South Slavic word for "image, appearance, shape, aspect" — sharp, five letters, a hard `-k` ending, in the same European register as the project's naming references. Verified clean at spec time: **zero models named "oblik" on Hugging Face**. Distribution is via the owner's **personal repos** (no organizations): a GitHub repo `oblik` and Hugging Face weights under a personal account. See §10.

## 2. Goals & Non-Goals

### Goals (v1 deliverables)

1. A trained open-weight MoE base model (~1B total / ~400M active params), Bengali+English.
2. The **repo as boilerplate**: data pipeline, tokenizer trainer, single-file MoE definition, training loop, RunPod runbook, eval harness, LoRA fine-tuning guide, model card.
3. An eval report showing Oblik vs same-size open baselines (SmolLM2-360M base, Qwen3-0.6B base).
4. Release under Apache 2.0 on Hugging Face + GitHub.

### Non-goals (v1)

- Frontier-scale capability or commercial serving.
- Native multimodal from scratch (vision is an optional Phase 2 stretch, §11).
- Chat/instruct tuning (the fine-tuning guide shows how; we ship the base).
- **Any citizen PII, including NID data.** See §12 for the government path.
- Speech, RAG infrastructure, serving stack.

## 3. Architecture (starting config)

Single-file PyTorch decoder-only transformer. Numbers below are the starting config; Phase 0 verifies the parameter budget with a count script before the main run.

| Component | Spec |
|---|---|
| Layers | 16 total; layers 0–1 dense, layers 2–15 MoE |
| d_model | 2048 |
| Attention | GQA: 16 query heads, 4 KV heads, head_dim 128 |
| Norm / activation | RMSNorm, SwiGLU |
| Position | RoPE |
| MoE | 8 routed experts per MoE layer, top-2 routing, **1 shared expert** (always active), load-balance aux loss (coef 0.01) + router z-loss (coef 0.001) |
| Expert FFN intermediate | 768 |
| Shared expert FFN intermediate | 768 |
| Dense-layer FFN intermediate | 4096 (layers 0–1) |
| Vocab | 65,536 BPE (see §4; amended 2026-12-19 from 32,768 — see §4 decision note) |
| Context length | 4096 |
| Embeddings | Untied (separate input embedding and LM head) |

**Parameter budget (verified in Phase 0):** ≤ 1.2B total, ≤ 450M active. **Phase 0 verification (2026-12-19, smoke test, vocab 65,536): 1,081.4M total / 416.6M active — both gates pass.** (Active is unchanged by vocab size: the block convention excludes embeddings/LM head; the +134M from 32K→64K vocab lands entirely in the total.)

**Why these choices:** MoE-from-layer-2, shared expert, z-loss, and load-balance loss are the small-scale MoE stability tricks with track records (DeepSeek/Qwen/OLMoE lineage). GQA and untied embeddings are standard quality-per-byte wins. Everything stays implementable in one readable file — that is the point of a boilerplate.

## 4. Tokenizer

- BPE, vocab 65,536, trained on the exact pretraining mix (not generic English text — most inherited tokenizers waste vocab on Latin scripts).
- Special tokens: `<pad>`, `<bos>`, `<eos>`.
- Training: HF `tokenizers` or sentencepiece, CPU, minutes.
- **Phase 0 quality gate:** on held-out text, Bengali tokens-per-word ≤ 2.2 and English ≤ 1.5. If Bengali fails, retrain with a more Bengali-heavy sampling during tokenizer training (cheap; do not skip this gate). English words count numbers (standard TPW convention).
- **Amendment (2026-12-19): vocab 32,768 → 65,536; English TPW word-count = numbers count as words.** Rationale (measured on held-out filtered CC text, 10K docs): at 32K vocab the English gate failed on distributional web text — 1.760 tokens/word letters-only, 1.656 with numbers — and quality filtering could not close the gap (cleanest 50% of docs: 1.547 letters-only). At 65,536 vocab: 1.588 letters-only, **1.494 with numbers → gate passes as written**. Bengali also improves (1.498 → 1.346, limit 2.2). Param gates still pass (block convention: active unaffected; total 1,081.4M ≤ 1.2B). The letters-only convention was non-standard and inflated TPW ~6% specifically on number-heavy web text.

## 5. Data Pipeline (~$0, CPU-only)

### Sources

| Source | Target | Notes |
|---|---|---|
| Common Crawl (WET) | Bengali + English web text | Free; filter by Bangla Unicode range U+0980–U+09FF ratio + language ID |
| Bangla Wikipedia | Bengali | High quality, small |
| Public Bengali news corpora (HF) | Bengali | Tops up scarce CC Bengali |
| **OpenWebMath** (HF, ungated) | English (math) | ~14.7M near-deduped web math word problems (arXiv 2310.06786); fills the math half of the code+math slice |
| **The Stack v1.0** (BigCode, Python + selected langs) | English (code) | Fills the code half. BigCode RAIL: keep per-file original licenses, opt-outs honored — recorded per-file in provenance. If HF gates the download, accepting the license is a free one-click agreement (no payment). |

**Code+math decision (2026-12-19):** 10% of mix ≈ 600M tokens split ~50/50 math/code. OpenWebMath for math (ungated, license-clean, purpose-built). The Stack v1.0 permissive subset for code (largest license-vetted public code corpus; v2 requires gated agreement anyway, v1 is the conservative pick). Rejected: StarCoderData (gated, heavier agreement), CC-derived code (too noisy at this slice size), CodeParrot (license murky).

### Pipeline stages

1. **Fetch** — Common Crawl WET dumps; download public datasets.
2. **Filter** — Bangla script ratio (for Bengali target), language ID (CLD3/lingua), heuristic quality: line-length distribution, stopword presence, punctuation density, boilerplate removal. **Amendment (2026-12-19): `filter.py --lang code`** skips the English-stopword gate for the code slice (prose stopwords like "the/and/of" are absent from `import`/`class`/`def` code — measured 6,271 false rejections on The Stack python shard 0 at stopword_frac=0.0000); it keeps the latin-script, mojibake, concatenated-dump, and punctuation gates. Code retention rose 50.1% → 60.2% docs (93.8% of bytes).
3. **Dedup** — exact-hash dedup + MinHash LSH near-dedup.
4. **Mix** — target **40% Bengali / 50% English / 10% code+math**. Floor: 25% Bengali (if Bengali supply falls short, shift the remainder to English; do not pad with low-quality text to hit the ratio).
5. **Tokenize + shard** — Oblik tokenizer; binary shards + index; a `provenance.jsonl` manifest recording source, license/ToS note, and token count per source (feeds the model card).

### Volume targets

- Total: **6B tokens** (range 5–8B depending on what survives filtering).
- Bengali: **≥ 1.5B tokens** (honest expectation: CC Bengali is scarce; Wikipedia + news top-up is planned for, not optional).
- Held-out validation: **10M tokens split off before mixing** (never trained on).

### Measured supply (2026-12-19, tok64k dry-run tokenizer, pre-dedup)

| Slice | Source(s) | Filtered | Tokens (measured) | Notes |
|---|---|---|---|---|
| Bengali | FineWeb-2 `ben_Beng` sh0 + Bangla Wikipedia | 17GB / 3.26M docs | **~1.42B** (0.207 tok/char) | below 25% floor → top-up with FineWeb-2 sh1 (+~1.0B → ~2.4B ≈ 40%) |
| English | Common Crawl (350 segs) | 24.4GB / ~3.88M docs | ~5.7B (est) | ~2× the 3B target; exact count deferred to `mix.py --tokenizer` |
| Math | OpenWebMath (14 shards) | 1.83GB / 332K docs | **~510M** (0.280 tok/char) | covers ~85% of the 600M code+math slice alone |
| Code | The Stack v1.0 python (shards 0–3 of 8) | ~3GB | ~225M/shard → ~900M | BigCode RAIL; copyleft dropped (0.07%); 4 shards ≫ need given math=510M |

Densities measured on the dry-run tokenizer; the final tokenizer (trained on the real mix) will re-count exactly via `mix.py --tokenizer`. chars/4 is wrong for all four (underestimates code ~1.4×, Bengali unreliable at 2-byte UTF-8).

## 6. Training Plan

### Phase 0 — Smoke test ($0–2)

Local (RTX 3060) + one short RunPod 4090 session:

1. Run the full pipeline on a 500MB sample; verify shards.
2. Train tokenizer; pass the §4 gate.
3. Parameter-count script; verify §3 budget.
4. Train on 50M tokens (~190 steps at full batch) **on the 4090 session** (the RTX 3060's 12GB is too tight for a 1.08B MoE in bf16 — it handles pipeline runs, tokenizer training, and the param-count script); loss must fall smoothly; expert utilization histogram must not collapse to 1–2 experts.
5. **Gate:** Phase 1 does not start until every Phase 0 check passes.

### Phase 1 — Main run (~$20–35)

| Item | Value |
|---|---|
| Hardware | 1× H100 PCIe (RunPod community, ~$1.99/hr) |
| Tokens | 6B (stop early at 5B if budget tracking runs hot) |
| Est. wall time | ~12–16 hrs (est., MoE dispatch overhead included) |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 (excl. embeddings/norms) |
| Schedule | Cosine, warmup ~1,000 steps, peak LR 3e-4 → 10% of peak |
| Batch | Global 262,144 tokens/step (4096-token seqs, grad accum) |
| Steps | ~22.9K for 6B tokens |
| Precision | bf16 |
| Grad clip | 1.0 |
| Checkpointing | Every 1,000 steps; keep last 5 + best-val; fully resumable |
| Logging | train loss, val loss (held-out), expert utilization, grad norm, tokens/sec |

### Budget table ($50 cap)

| Phase | Est. cost |
|---|---|
| 0 — data + tokenizer + smoke | $0–2 |
| 1 — main run | $20–35 |
| Reserve (one debug/redo iteration) | $10–15 (whatever remains after Phase 1) |
| **Total cap** | **$50 — hard stop** |

## 7. Evaluation

1. **Held-out val loss** — Bengali and English separately (same tokenizer).
2. **Belebele-Bangla** — real multilingual MC benchmark; few-shot protocol.
3. **FLORES-200** — Bengali test set, few-shot translation, chrF score.
4. **Custom Bengali QA set** — ~200 questions (general knowledge, culture, arithmetic word problems); scored by exact-match + judge model.
5. **Baselines on the identical harness:** SmolLM2-360M base, Qwen3-0.6B base.

**Success bar (estimates, to be confirmed by the eval run):** beat SmolLM2-360M base on the Bengali subset; land within 10% relative of Qwen3-0.6B base on the aggregate benchmark score.

## 8. Repo Layout (the boilerplate itself)

```
oblik/
├── README.md               # quickstart: train it, run it, fine-tune it
├── data/
│   ├── fetch_cc.py
│   ├── filter.py
│   ├── dedup.py
│   ├── mix.py
│   └── provenance.jsonl    # generated: source/license/token-count per source
├── tokenizer/
│   ├── train_tokenizer.py
│   └── oblik-tokenizer/    # generated artifacts
├── model/
│   ├── oblik_model.py      # single-file MoE definition
│   └── config.py
├── train/
│   ├── train.py            # training loop
│   ├── configs/            # phase0.yaml, phase1.yaml
│   └── RUNPOD.md           # pod setup, spot handling, resume commands
├── eval/
│   ├── harness.py
│   └── benchmarks/         # belebele, flores, custom QA scripts
├── finetune/
│   └── LORA_GUIDE.md       # how industries fine-tune Oblik
└── MODEL_CARD.md           # license, data provenance, evals, limitations
```

## 9. License & Release

- **Code:** Apache 2.0.
- **Weights:** Apache 2.0 (chosen so industries can fine-tune and deploy without friction — that is the project's purpose).
- **Data:** Common Crawl terms respected; third-party datasets keep their own licenses; `provenance.jsonl` + model card document everything. Known restriction noted: CC contains text of varying reuse rights; this is standard practice and disclosed, not hidden.
- Release: GitHub repo `oblik` (code) + Hugging Face weights, under the owner's **personal accounts** — no organizations needed.

## 10. Naming & Handles

- **Name:** Oblik. Rationale: a South Slavic word for "image / appearance / shape" — sharp, 5 letters, hard `-k` ending, European register matching the project's naming references (onyx / prix / oblik / grom).
- **Verified clean (2026-12-19):** zero HF models named "oblik"; the name is unclaimed in the AI space.
- **Distribution: personal repos (no orgs).** Code lives in a GitHub repo named `oblik` under the owner's personal account; weights are uploaded under the owner's personal Hugging Face account (model IDs `<hf-username>/oblik-base`, `<hf-username>/oblik-tokenizer`). No organization creation needed. (The bare GitHub *org* `oblik` is held by an unrelated design studio, but that is irrelevant for a personal-account repo.)
- Domain (optional, later): check `oblik.ai` / `oblik.dev` availability at release time; not a v1 requirement.

## 11. Phase 2 (optional stretch — only if hours and budget remain)

**Vision bolt-on, SmolVLM-style:** freeze the trained Oblik MoE; attach a pretrained SigLIP vision encoder; train only the projector/connector + LoRA on image-caption data + Bengali OCR data (newspaper scans, public forms). This is the only honest path to "multimodal" at this budget — native multimodal from scratch is explicitly out of scope.

## 12. Government / NID Stance

- **v1 contains zero citizen data.** No NID records, no PII of any kind. The open base is Apache 2.0.
- **Future government path (out of scope for v1, documented so the architecture doesn't block it):** a government-derivative built *without* training on raw citizen records —
  1. fine-tune on authorized public government corpora (gazettes, service docs, public notices),
  2. RAG at inference time over government databases (data stays in the database, never in weights),
  3. OCR/document capability trained on **synthetic** NID-format templates (generated layouts, fake data),
  4. delivered as a separately hosted/agreed derivative — the open base stays open.
- Legal context (verified 2026-12): Bangladesh's Personal Data Protection Act 2026 requires free, specific, clear consent for personal-data processing; training an open-weight model on raw NID records without consent is legally nonviable and technically unrecoverable (weights can't be recalled; memorization/extraction attacks are documented). The path above achieves the same government value legitimately.

## 13. Success Criteria (measurable)

1. Total spend ≤ $50.
2. Full training run completes; checkpoints produce fluent Bengali and English generation.
3. Model runs on a 12GB GPU (RTX 3060) at Q8/bf16 (est. ≥10 tok/s).
4. Eval bar from §7 met (Bengali subset > SmolLM2-360M base; overall within ~10% of Qwen3-0.6B base).
5. A third party reproduces the training from README alone (verified by dry-run on a clean machine).
6. Weights + code published under Apache 2.0.

## 14. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Bengali data scarcity | 25% floor with English fallback (§5); Wikipedia+news top-up planned in; synthetic data is a later lever, not v1 |
| MoE router collapse at small scale | aux loss + z-loss + shared expert; expert-utilization histogram logged from step 0; Phase 0 gate blocks Phase 1 on collapse |
| Budget overrun | phase gates, resumable checkpoints, hard $50 cap, community pods, 5B-token early-stop option |
| Bad Bengali tokenizer | §4 tokens-per-word gate before main run; retraining the tokenizer costs minutes |
| Handle squatting | claim HF/GitHub orgs as first implementation action (§10) |
| Model underperforms baselines | it's a boilerplate — the recipe and repo are the product; an honest eval report with lessons learned is still a successful v1 outcome |

## 15. Out of Scope (v1)

Vision/multimodal (Phase 2 stretch), instruct/chat tuning, speech, RAG, serving infra, commercial support, any PII.