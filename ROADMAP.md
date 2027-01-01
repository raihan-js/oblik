# Oblik Roadmap

**Status:** v1 shipped (weights + recipe + 12/12 eval, Apache 2.0). Wave 4 GGUF
port shipped (quantized `oblik-q4_k_m.gguf` on HF + llama.cpp support in
`llama-port/`). This document plans what comes next.

**Ordering principle:** cheap/free work that compounds comes first. The ~$110
training run (Wave 1) is deliberately scheduled *after* the data improvements
(Wave 2), so the extra tokens are spent on better data, not the same data.

---

## Wave 1 — Finish the 6B run (the documented next step)

**What:** Resume the proven recipe to its full budget: 22,900 steps ≈ 6B tokens,
vs the 0.603B reduced run that shipped. `train/configs/phase1.yaml` already
plans for this: raise `total_steps` toward 22900 and pass `--resume ckpt-last.pt`
(the cosine schedule keys off `total_steps`, so the LR anneals correctly).

**Why:** A 1.08B model is heavily undertrained at 0.6B tokens. Every benchmark
number should improve substantially. This is the single biggest lever.

**How:** Reuse `train/runpod_phase1.sh` + `train/launch_rerun.sh`. Measured
rate: 16.1K tok/s on 1x RTX 4090 @ $0.89/hr. Disk: ≥50GB (ckpt budget per
phase1.yaml comments).

**Optional add-on in the same run:** RoPE-scale context 4K → 8K/16K (cheap,
removes a stated limitation).

**Cost:** ~95–105h training ≈ $85–95, plus eval and data transfer. All-in
estimate: **~$110**.

**Success bar:** Belebele-Bangla meaningfully above 25% chance; val loss drops
on both languages; QA-contains beats 6.3%.

---

## Wave 2 — Data supply (the real bottleneck)

**What:** The model card says it plainly: *Bengali quality is bounded by data
supply.* Before (or alongside) Wave 1:

- MinHash dedup + quality-classifier filtering on the Common Crawl slice.
- More Bengali sources: news archives, literature, open government data.
- Synthetic Bengali textbook-style data (a 35B teacher model is available
  locally; generate, filter, dedup, then mix in at a bounded fraction).
- Test raising the 25% Bengali floor above it.

**Why:** Wave 1's $110 buys more of whatever data it's fed. Better data
multiplies that spend.

**Cost:** time only (CPU preprocessing + local inference for synthesis).

**Success bar:** Updated `data/mixed/provenance.jsonl` with dedup stats;
measured improvement on a held-out Bengali slice before committing to the
full run.

---

## Wave 3 — Post-training: make it actually usable

**What:** Instruction-tune (SFT) the base model into a chat model. Optionally
follow with DPO/ORPO for preference alignment.

**Why:** The biggest practical gap in v1 — "not a chat model out of the box"
(MODEL_CARD.md, Limitations). An SFT'd Oblik is a genuinely useful Bengali
assistant at 417M active params: runnable on a laptop.

**How:** `finetune/LORA_GUIDE.md` already exists. LoRA SFT fits on the same
4090 class of hardware, or locally.

**Cost:** ~$0 locally, or ~$10–20 RunPod for a full SFT pass.

**Success bar:** A chat checkpoint that answers basic Bengali questions
coherently (judge-assisted spot checks + human review), published as a
second HF repo or a revision of the existing one.

---

## Wave 4 — Adoption layer: GGUF + Ollama

**What:** Export to GGUF so the model runs in llama.cpp / Ollama for ordinary
users. Plus a "run Oblik locally in 2 minutes" quickstart.

**Why:** Adoption. A runnable local model does more for the project than
another benchmark point.

**Feasibility probe (2026-12-30):** `model_type: "oblik"` is a custom
architecture (`OblikForCausalLM`) with no native llama.cpp support — but every
building block already exists upstream:

- **Softmax top-k routing** → matches the Mixtral / Qwen2-MoE / DBRX / OLMoE
  family (`build_moe_ffn`, weight-normalized top-k).
- **Shared expert** → already supported (DeepSeek, Qwen2-MoE, Qwen3-Next,
  GLM4-MoE all ship shared-expert branches).
- GQA, RoPE (`ggml_rope_ext`), SwiGLU, RMSNorm, bias-free → all standard.

Closest upstream template: `src/models/qwen2moe.cpp` (softmax top-k + shared
expert). Oblik's deltas: different dims (expert_dim 768, d_model 2048), and
layers 0–1 are dense FFN (dense_dim 4096) before `moe_start_layer: 2`.

llama.cpp's documented workflow (`docs/development/HOWTO-add-model.md`, plus
`skills/add-new-model` for agent contributors): a `TextModel` subclass in
`conversion/`, an `llm_arch` enum + tensor layout, and a graph builder in
`src/models/`. New architectures land upstream within days; the tree treats
them as "a new file with a graph, not a change to the engine."

**Interim (works today):** the HF repo ships `oblik_model.py`, so
`trust_remote_code=True` loads Oblik in transformers on CPU/GPU right now.

**Cost:** 1–2 focused sessions (conversion script + C++ graph + logit-parity
test against `model/oblik_model.py`); CPU-only hardware. Not a research
project — a bounded port.

**Success bar:** `ollama run oblik` (or llama-cli) produces coherent Bengali
continuations from a quantized checkpoint.

**Status (done):** the GGUF half shipped. A from-scratch llama.cpp port lives in
`llama-port/` (converter + `src/models/oblik.cpp` + arch/tokenizer/detokenize
patches against base `6ea86e8`); `./apply.sh` reproduces it. The Q4_K_M file
(`oblik-q4_k_m.gguf`, ~665 MB) is on HF and generates coherent Bengali from
llama-cli and llama-server on CPU, with logit/token parity verified against
`model/oblik_model.py`. Ollama-registry support (`ollama run oblik`) still needs
the arch merged into an Ollama build; the GGUF is already in the format it wants.

---

## Wave 5 — Eval maturity: turn the baseline into a benchmark

**What:**

- A real Bengali eval suite beyond Belebele: summarization, NER, sentiment,
  error correction.
- Fix the LLM judge: judge accuracy was low across the board in v1 (0.0–4.2%
  EM) — better rubric, or human spot-checks on a sample.
- Publish the suite so "beat Oblik's 25.6% on Belebele-Bangla" becomes a
  community target with a fixed harness.

**Why:** The stated value proposition is "a baseline to beat." Make that
baseline rigorous.

**Cost:** time only.

**Success bar:** ≥4 Bengali tasks in `eval/benchmarks/`, reproducible by a
third party from the repo alone.

---

## Wave 6 — Domain derivatives (the PDPA story)

**What:** The model card's plan: verticals (medical, legal, educational Bengali)
as **LoRA adapters + RAG**, never raw NID data in weights. Bangladesh PDPA
2026 compliance by construction.

**Why:** These are the artifacts that make the project real for actual users,
and they're cheap once Waves 3–4 exist.

**Cost:** per-adapter compute is small; the RAG layer is engineering time.

**Success bar:** One public derivative (pick the most data-rich domain) with
its own model card and eval.

---

## Wave 7 — Research layer (optional)

- **Expert specialization analysis:** do the 8 routed experts split by
  language/domain? Routing visualizations + entropy stats per language.
  Publishable on its own for the MoE-at-small-scale story.
- Ablations: expert count, shared-expert necessity, router-collapse behavior
  (the aux/z-loss coefficients exist for a reason — measure what happens
  without them).
- An arXiv technical report. The recipe + the honest eval table (including
  the failures) *is* the paper. Few small-model papers publish their negative
  results; this one would stand out.

**Cost:** ~$0 (analysis on existing checkpoints + the Wave 1 run).

---

## Recommended order

| # | Wave | Cost | Depends on |
|---|------|------|------------|
| 1 | ~~Wave 4 — GGUF/Ollama export~~ **(GGUF done)** | ~$0 (time) | nothing |
| 2 | Wave 5 — eval suite expansion | ~$0 (time) | nothing |
| 3 | Wave 2 — data cleaning + synthetic Bengali | ~$0 | nothing |
| 4 | **Wave 1 — the 6B run** | **~$110** | 3 (so it benefits) |
| 5 | Wave 3 — SFT → chat model | ~$0–20 | 4 |
| 6 | Wave 6 — derivatives + RAG | small | 5 |
| 7 | Wave 7 — analysis + arXiv report | ~$0 | any prior wave |

**What not to do first:** the 6B run with today's data — you'd pay for tokens
without fixing the supply bottleneck.

---

*This roadmap is a plan, not a promise. Costs are estimates from measured
v1 runs (RunPod 4090, $0.89/hr, 16.1K tok/s). Update it as waves complete.*