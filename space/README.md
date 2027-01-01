---
title: Oblik Demo
emoji: "🐅"
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Oblik demo

Live demo of [Oblik](https://huggingface.co/raihan-js/oblik) — a 1,081M-total /
417M-active **Bengali+English Mixture-of-Experts** causal LM trained from
scratch (Apache 2.0, code + weights).

**It is a base model**: it completes text, it does not chat. Expect fluent
Bengali syntax, weak facts, and the occasional web-text tangent — that is the
honest state of a 0.6B-token run. Measured numbers:
[model card](https://huggingface.co/raihan-js/oblik#evaluation).

Runs on ZeroGPU (free): ~5 min/day of GPU time with a free HF account,
~2 min/day anonymous. Prefer running it on your own machine? A quantized GGUF
runs on a plain laptop CPU — see the
[run-locally quickstart](https://huggingface.co/raihan-js/oblik#run-it-locally).
Next steps — more data, SFT, Ollama — in
[ROADMAP.md](https://github.com/raihan-js/oblik/blob/main/ROADMAP.md).