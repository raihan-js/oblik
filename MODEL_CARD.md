# Model Card — Oblik

**Version:** v1 (final — all 12 eval tasks complete)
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

## Evaluation

All numbers come from `eval/results/2026-12-25-<model>-<task>.json` — CPU, greedy
decode, fixed seed 42, one identical harness + prompt template for all three
models. Belebele k=5 few-shot, answer-token scoring → accuracy (chance = 25% on
4-choice). FLORES-200 bn FULL split (997 records) k=3 en→bn → chrF. Custom QA
n=237. Val-loss = first 1,000,000 tokens per language, same N for every model.

| Benchmark | Oblik | SmolLM2-360M | Qwen3-0.6B |
|---|---|---|---|
| Held-out val loss (Bengali) † | 3.956 (ppl 52.3) | 0.994 (ppl 2.7) | 1.418 (ppl 4.1) |
| Held-out val loss (English) † | 3.732 (ppl 41.7) | 2.085 (ppl 8.0) | 2.427 (ppl 11.3) |
| Belebele-Bangla accuracy (n=900) | 25.6% | 23.2% | 27.9% |
| FLORES-200 bn chrF (n=997) § | 0.0014 | 0.0029 | 0.0102 |
| Custom Bengali QA (n=237) ‡ | 6.3% contains | 3.4% contains | 10.1% contains |

† **Cross-tokenizer caveat.** Per-token cross-entropy is *not* comparable across
tokenizers. SmolLM2's byte-fallback tokenizer makes Bengali very predictable per
token, so its low bn loss (0.994) is largely a tokenizer artifact, not better
Bengali. Compare val loss *within* a model, not across models.

‡ **QA.** Exact-match = 0.0 for every model and the LLM judge is low across the
board (Oblik 0.0%, SmolLM2 0.4%, Qwen3 4.2%) — expected for base
(non-instruction-tuned) models, which don't emit canonical short answers.
"Contains" (the reference answer appears anywhere in the generation) is the
discriminating metric here; ranking is Qwen3 (10.1%) > Oblik (6.3%) > SmolLM2
(3.4%).

§ **FLORES-200.** chrF is a 0–1 character F-score. All three base models score
near zero (Oblik 0.14%, SmolLM2 0.29%, Qwen3 1.02%): none was trained
for translation, so en→bn output degenerates into repetition loops or empty
strings (472/997, 775/997 and 476/997 records score exactly 0.0 respectively).
At this scale the numbers are close to noise; Qwen3 leads, and Oblik (0.0014)
lands *below* SmolLM2 (0.0029) despite Oblik producing more non-empty output
(SmolLM2 has more zero-scoring records but higher chrF on the ones it does
score). Treat this row as "translation is unscoreable for any of these bases,"
not a clean ranking.

**Honest read (base models, small training budget).** Oblik sits at/near chance on
Belebele (25.6% vs 25% chance) and EM-0 on QA. It beats SmolLM2-360M on two of the
three scored tasks — Belebele (25.6% vs 23.2%) and QA-contains (6.3% vs 3.4%) — but
lands *below* SmolLM2 on FLORES chrF (0.0014 vs 0.0029), a near-noise row where all
three bases fail at translation. Qwen3-0.6B leads Belebele (27.9%), QA-contains
(10.1%) and FLORES (0.0102); Oblik is within ~8% relative of Qwen3 on Belebele but
trails it on QA-contains and FLORES. This is a weak foundation model; its value is
the open Bengali+English MoE weights, not leaderboard scores.

Success bar — beat SmolLM2-360M on Bengali; within 10% relative of Qwen3-0.6B on
aggregate — is **partially met**: Oblik beats SmolLM2 on Belebele and QA-contains
but not on FLORES chrF, and it trails Qwen3 on QA-contains (6.3% vs 10.1%) and
FLORES (0.0014 vs 0.0102), so it is not within 10% of Qwen3 on aggregate. The bar
is met only on Belebele. Honest verdict: this is a release of open weights and a
training recipe, not a model that wins a benchmark table.

## Limitations

- Small model: expect factual gaps; not a chat model out of the box (base).
- Bengali web text is scarce; Bengali quality is bounded by data supply.
- 4K context only.
- No safety tuning in v1 — fine-tuners are responsible for their deployment.

## Intended use

Boilerplate + foundation for industries, researchers, and (later) government
derivatives. Fine-tune per `finetune/LORA_GUIDE.md`.