"""Oblik demo — Gradio app for the ZeroGPU Space.

Oblik: a 1,081M-total / 417M-active Bengali+English Mixture-of-Experts
causal LM trained from scratch. Base model — completes text, does not chat.
Model definition + weights: https://huggingface.co/raihan-js/oblik
"""

import torch
import spaces
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "raihan-js/oblik"
MAX_PROMPT_TOKENS = 1024  # keep latency bounded; the model supports 4096

# Load once at startup. ZeroGPU enables CUDA emulation outside @spaces.GPU
# functions, so placing the model on CUDA at module level is the recommended
# pattern (docs/hub/spaces-zerogpu.md); real CUDA is used inside GPU calls.
# Falls back to CPU if no CUDA at all (e.g. local development).
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True)
if torch.cuda.is_available():
    model = model.to("cuda")
model.eval()
DEVICE = next(model.parameters()).device


@spaces.GPU
def generate(prompt: str, max_new_tokens: int = 64, temperature: float = 0.7,
             top_k: int = 40, seed: int = 11, repetition_penalty: float = 1.15) -> str:
    """Complete the prompt. Returns the full text (prompt + continuation)."""
    if not prompt or not prompt.strip():
        return "Type a prompt first — Bengali or English both work."
    torch.manual_seed(int(seed))
    ids = tokenizer.encode(prompt, add_special_tokens=False)[-MAX_PROMPT_TOKENS:]
    x = torch.tensor([ids], device=DEVICE)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=int(max_new_tokens),
                             temperature=float(temperature), top_k=int(top_k),
                             repetition_penalty=float(repetition_penalty))
    return tokenizer.decode(out[0], skip_special_tokens=True)


if __name__ == "__main__":
    import gradio as gr

    with gr.Blocks(title="Oblik — Bengali+English MoE demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Oblik — a tiny Bengali+English Mixture-of-Experts\n"
            "1,081M total / 417M active parameters, trained from scratch on 0.6B tokens "
            "(40% Bengali / 50% English / 10% code+math). "
            "**Base model** — it completes text, it does not chat. Think of it as a "
            "two-year-old in language: fluent Bengali/English syntax, but world "
            "knowledge and reasoning still developing — expect wrong facts and "
            "off-topic drift. Full details: [Limitations](https://huggingface.co/raihan-js/oblik#limitations).\n\n"
            "[Model card](https://huggingface.co/raihan-js/oblik) · "
            "[GitHub](https://github.com/raihan-js/oblik) · "
            "[Roadmap](https://github.com/raihan-js/oblik/blob/main/ROADMAP.md) · "
            "[Run it locally (CPU, no GPU needed)](https://huggingface.co/raihan-js/oblik#run-it-locally)"
        )
        with gr.Row():
            with gr.Column():
                prompt_box = gr.Textbox(
                    label="Prompt (Bengali or English)",
                    value="ঢাকার একটি বিখ্যাত জায়গা হলো",
                    lines=3,
                )
                with gr.Row():
                    max_new_tokens = gr.Slider(8, 128, value=64, step=8,
                                               label="Max new tokens")
                    temperature = gr.Slider(0.1, 1.5, value=0.7, step=0.05,
                                            label="Temperature")
                with gr.Row():
                    top_k = gr.Slider(1, 100, value=40, step=1, label="Top-k")
                    rep_pen = gr.Slider(1.0, 1.5, value=1.15, step=0.05,
                                        label="Repetition penalty")
                with gr.Row():
                    seed = gr.Number(value=11, label="Seed", precision=0)
                btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                output = gr.Textbox(label="Oblik's output", lines=12,
                                    interactive=False)
        gr.Examples(
            examples=[
                "ঢাকার একটি বিখ্যাত জায়গা হলো",
                "মেশিন লার্নিং কী?",
                "The capital of Bangladesh is",
                "What is a mixture of experts?",
            ],
            inputs=prompt_box,
        )
        gr.Markdown(
            "*Runs on ZeroGPU — free: ~5 min/day of GPU time with a free HF "
            "account, ~2 min/day anonymous. Sampling defaults (temperature "
            "0.7, top-k 40, repetition penalty 1.15) are tested defaults — the "
            "penalty curbs phrase loops; lower it toward 1.0 to see raw "
            "base-model behaviour. No EOS stop — generation is "
            "fixed-length.*"
        )
        btn.click(generate,
                  inputs=[prompt_box, max_new_tokens, temperature, top_k, seed,
                          rep_pen],
                  outputs=output)

    demo.launch()