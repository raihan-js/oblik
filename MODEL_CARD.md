# Model Card — Oblik

**Version:** v1 (draft — filled in at release)
**License:** Apache 2.0 (code and weights)
**Owner:** personal account distribution (no organization)

## Model details

| | |
|---|---|
| Name | Oblik |
| Type | Bengali+English Mixture-of-Experts causal LM, trained from scratch |
| Total params | 1,081M (verified by `python model/oblik_model.py`) |
| Active params | 417M (block convention: top-2 of 8 routed experts + 1 shared; embeddings/head excluded) |
| Layers | 16 (d_model 2048, GQA 16q/4kv) |
| Context | 4,096 tokens |
| Tokenizer | BPE, 65,536 vocab (gate: Bengali ≤2.2 tok/word, English ≤1.5; numbers count as words) |
| Training tokens | 0.603B (2,300 steps x 262,144 tok/step; reduced-budget run of the 6B plan — mix: 40% Bengali / 50% English / 10% code+math, 25% Bengali floor) |
| Precision | bf16 |

## Training data (provenance)

Full source list, licenses, and per-source token counts: `data/mixed/provenance.jsonl`.

- Common Crawl WET (Bengali + English web text) — CC terms; text of varying
  reuse rights is standard for CC and is disclosed here, not hidden.
- Bangla Wikipedia — high quality, small.
- Public Bengali news corpora (Hugging Face) — keep their own licenses.
- Code + math slice (~10%) — permissive-licensed sources only.
- **No citizen PII / NID data.** (Bangladesh PDPA 2026; the government
  derivative edition, if ever built, will be a separate derivative + RAG and
  will never put raw NID data in weights.)

## Evaluation (fill in after eval run)

| Benchmark | Oblik | SmolLM2-360M | Qwen3-0.6B |
|---|---|---|---|
| Held-out val loss (Bengali) | — | — | — |
| Held-out val loss (English) | — | — | — |
| Belebele-Bangla (few-shot) | — | — | — |
| FLORES-200 bn (chrF) | — | — | — |
| Custom Bengali QA (~200 Qs) | — | — | — |

Success bar: beat SmolLM2-360M on Bengali; within 10% relative of Qwen3-0.6B
on aggregate. (Estimates pending the eval run.)

## Limitations

- Small model: expect factual gaps; not a chat model out of the box (base).
- Bengali web text is scarce; Bengali quality is bounded by data supply.
- 4K context only.
- No safety tuning in v1 — fine-tuners are responsible for their deployment.

## Intended use

Boilerplate + foundation for industries, researchers, and (later) government
derivatives. Fine-tune per `finetune/LORA_GUIDE.md`.