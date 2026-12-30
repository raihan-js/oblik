# Oblik

A small, open-weight **Bengali+English Mixture-of-Experts** foundation model
trained from scratch on a ~$50 budget — shipped as a complete boilerplate:
model definition, data pipeline, tokenizer trainer, training loop, eval
harness, and fine-tuning guide. Reproduce it, fine-tune it, build on it.

- **Total / active params:** 1,081M total / 417M active (block convention; 8 routed experts, top-2, + 1 shared; untied head; vocab 65,536) — verified by `python model/oblik_model.py`
- **Training data:** 0.603B tokens — 40% Bengali / 50% English / 10% code+math (the reduced-budget run of the planned 6B; see [ROADMAP.md](ROADMAP.md))
- **License:** Apache 2.0 (code + weights)
- **Design spec:** `docs/superpowers/specs/2026-12-19-oblik-design.md`

## Use the model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "raihan-js/oblik"
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)

ids = torch.tensor([tok.encode("ঢাকার একটি বিখ্যাত জায়গা হলো", add_special_tokens=False)])
out = model.generate(ids, max_new_tokens=64, temperature=0.7, top_k=40)
print(tok.decode(out[0], skip_special_tokens=True))
```

Or run it in the browser — free Colab notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raihan-js/oblik/blob/main/notebooks/oblik_demo.ipynb)

It is a **base model** (completes text, does not chat) — the honest eval
table and limitations live in [MODEL_CARD.md](MODEL_CARD.md).

## Quickstart

```bash
pip install torch tokenizers pyyaml numpy datasketch

# 0. Verify the model (CPU, ~10s): param count + forward/backward smoke test
python model/oblik_model.py

# 1. Data (CPU, free)
python data/fetch_cc.py --lang bn --segments-file cc_bn_urls.txt --out data/raw/
python data/filter.py --in data/raw/cc_bn_x.txt --out data/filtered/bn/ --lang bn
python data/dedup.py --in data/filtered/bn/ --out data/deduped/bn/
python data/mix.py --bn data/deduped/bn/deduped.txt --en data/deduped/en/deduped.txt \
    --code data/raw/code_slice.txt --out data/mixed/

# 2. Tokenizer (CPU, minutes) — enforces the Bengali/English tokens-per-word gate
python tokenizer/train_tokenizer.py --train data/mixed/train.txt \
    --val data/mixed/val.txt --out tokenizer/oblik-tokenizer

# 3. Tokenize corpus into shards
python train/train.py --tokenize-only --tokenize-in data/mixed/train.txt \
    --tokenize-out data/tokens/train --tokenizer tokenizer/oblik-tokenizer/tokenizer.json

# 4. Train (GPU — see train/RUNPOD.md for the $50 budget playbook)
python train/train.py --config train/configs/phase0.yaml   # smoke first
python train/train.py --config train/configs/phase1.yaml   # main run
```

## Repo layout

```
oblik/
├── model/oblik_model.py     # single-file MoE definition (self-contained)
├── data/                    # fetch → filter → dedup → mix pipeline
├── tokenizer/               # BPE trainer + quality gate
├── train/                   # training loop, configs, RunPod playbook
├── eval/                    # benchmark harness (val loss, Belebele, FLORES, QA)
├── finetune/LORA_GUIDE.md   # how industries fine-tune Oblik
├── notebooks/               # Colab demo (oblik_demo.ipynb)
├── MODEL_CARD.md            # license, provenance, evals, limitations
└── ROADMAP.md               # next waves: 6B run, SFT, GGUF, derivatives
```

## Status

**Shipped (v1):** trained, evaluated (12/12 tasks), released — weights on
[Hugging Face](https://huggingface.co/raihan-js/oblik), Apache 2.0. See
[MODEL_CARD.md](MODEL_CARD.md) for the honest eval table and limitations.

Next steps are planned in [ROADMAP.md](ROADMAP.md).

## The name

**Oblik** — South Slavic for "image, appearance, shape". Sharp, five letters,
hard `-k` ending.