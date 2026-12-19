# Fine-tuning Oblik (LoRA guide)

Oblik ships as a base model. Industries fine-tune it with LoRA/QLoRA — no
full-weight training needed. Everything below assumes the weights from
`<hf-username>/oblik-base` on Hugging Face.

## When to fine-tune vs. RAG

- **Fine-tune (LoRA):** style, format, domain vocabulary, task shape
  (e.g. "answer in formal Bangla bureaucratic register", form-filling).
- **RAG:** facts that change, citations, anything where you must not
  hallucinate (including the future government edition — see spec §11).

## Quick start (PEFT)

```bash
pip install torch peft datasets transformers accelerate bitsandbytes
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

# Oblik is defined by this repo's model/oblik_model.py — load via that class,
# or export a transformers-compatible checkpoint first (see export step below).
model = ...  # OblikForCausalLM loaded from checkpoint
tokenizer = AutoTokenizer.from_pretrained("<hf-username>/oblik-tokenizer")

peft_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["wq", "wk", "wv", "wo"],  # attention projections
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_cfg)
model.print_trainable_parameters()  # expect ~0.5-1% of params
```

Train with any causal-LM trainer on your instruction data
(JSONL with `instruction`/`input`/`output` fields, formatted as
`<bos>{instruction}\n{output}<eos>`).

## Colab / single-GPU recipe

- 16GB VRAM: QLoRA (4-bit base, r=16) fits comfortably.
- 24GB+: LoRA bf16, batch 706K tokens, ~2-3 epochs on 10-50K examples.
- LR 2e-4 for LoRA, cosine, warmup 5%.

## Exporting the adapter

Save `adapter_model.safetensors` + `adapter_config.json`; ship them next to
the base weights. Inference: base model + `PeftModel.from_pretrained`.

## Rules

1. Never fine-tune on citizen PII / NID data (Bangladesh PDPA 2026).
2. Record your fine-tune data's license in your own provenance file.
3. Evaluate against the base before shipping a fine-tune (regression gate).