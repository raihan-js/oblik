---
license: apache-2.0
pipeline_tag: text-generation
language:
- bn
- en
tags:
- moe
- bengali
---

# Model Card — Oblik

**Version:** v1 (final — all 12 eval tasks complete)
**License:** Apache 2.0 (code and weights)
**Owner:** personal account distribution (no organization)

## Try it

**Colab (free, no install):**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raihan-js/oblik/blob/main/notebooks/oblik_demo.ipynb)

### Run it locally

The repo ships a quantized GGUF (`oblik-q4_k_m.gguf`, ~665 MB) that runs on a
laptop CPU via llama.cpp — no GPU and no account needed. Oblik is a custom
architecture, so the llama.cpp support ships with this repo (`llama-port/`)
instead of waiting on an upstream release — one command clones, patches and
builds it:

```bash
git clone https://github.com/raihan-js/oblik.git
cd oblik/llama-port
./apply.sh                      # clones llama.cpp, applies the Oblik port, builds

# fetch the quantized weights and generate
curl -L -o oblik-q4_k_m.gguf \
  https://huggingface.co/raihan-js/oblik/resolve/main/oblik-q4_k_m.gguf
./llama.cpp/build/bin/llama-cli -m oblik-q4_k_m.gguf -p "আমি বাংলায়" -n 64
```

`llama-server` (same `build/bin/` folder) serves an OpenAI-compatible API and a
small web UI on `http://localhost:8080`. Sampling defaults come from
`generation_config.json`: temperature 0.8, top-p 0.95, top-k off,
repeat-penalty 1.15 — the penalty is on by default because Oblik loops without
it.

**Or from Python** — the repo ships its own model definition, so
`trust_remote_code` is all it takes (needs `transformers`):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "raihan-js/oblik"
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)

prompt = "ঢাকার একটি বিখ্যাত জায়গা হলো"
ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)])
out = model.generate(ids, max_new_tokens=64, temperature=0.7, top_k=40,
                     repetition_penalty=1.15)
print(tok.decode(out[0], skip_special_tokens=True))
```

**Sample output** (seed 11, temperature 0.7, verbatim — base model):

> ঢাকার একটি বিখ্যাত জায়গা হলো , সেটা আপনি এই জায়গা টি পেয়ে যাবেন । এটি এমন
> একটি এলাকা যেখানে এটি আপনার পক্ষে যেতে পারে । …

Fluent Bengali syntax — but drifting off-topic and weak on facts. That is the
honest picture: a 0.6B-token base model completes text; it does not chat. The
measured numbers are in the evaluation table below; what comes next (6B-token
run, SFT, GGUF/Ollama) is in [ROADMAP.md](https://github.com/raihan-js/oblik/blob/main/ROADMAP.md).

## Why Bangla

230M people speak Bengali — among the top languages on Earth by speaker count —
yet most small open-weight models treat it as an afterthought: tokenizers
built for English shatter Bengali into fragments, and the training corpora
that exist are English-first with Bengali bolted on.

Oblik is Bengali-first by construction:

- **Bengali-aware tokenizer.** BPE trained on a 40% Bengali mix with a hard
  quality gate (≤2.2 tokens per Bengali word) — Bengali is not a fallback path.
- **MoE for cheap capacity.** 1,081M total / 417M active parameters: the
  mixture-of-experts design buys total capacity at a fraction of the per-token
  compute — which matters when training on a ~$50 budget and serving on a CPU.
- **An open recipe, not just weights.** Data pipeline, tokenizer trainer,
  training loop, eval harness and fine-tuning guide are all in the repo
  (Apache 2.0). Reproduce it, extend it, ship a Bengali-first derivative.

The honest caveat: at 0.6B training tokens this is a foundation, not a
finished product. Its value is open Bengali+English MoE weights plus a
reproducible recipe — the evaluation below says exactly how good, or not, it
is today.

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

Read this section before deploying. Oblik is an early-stage model — roughly a
two-year-old in language: it has found its feet in two languages, but its world
knowledge, reasoning, and self-coherence are still developing.

- **Base model, not a chat model.** No instruction tuning or chat template in
  v1. It completes text; it does not follow instructions, answer as an
  assistant, or use tools. Q&A-style prompting works best with a few-shot
  prefix ("প্রশ্ন: …\nউত্তর: …").
- **Small model, small budget.** 1,081M total / 417M active parameters
  trained on 0.6B tokens. Expect factual gaps, hallucinated details, and
  weak long-form coherence. It is a foundation to build on, not a
  knowledge source to trust.
- **Repetition-prone at default sampling.** Without a repetition penalty the
  model can loop on phrases. The demo Space applies one; fine-tuners should
  tune this for their deployment (see `generation_config.json`).
- **Two languages only.** Bengali and English; no other languages, no
  code beyond the small code share of training data.
- **Bengali web text is scarce;** Bengali quality is bounded by data supply.
- **4K context only.**
- **No safety tuning in v1** — fine-tuners are responsible for their
  deployment.

## Intended use

Boilerplate + foundation for industries, researchers, and (later) government
derivatives. Fine-tune per `finetune/LORA_GUIDE.md`.