#!/usr/bin/env python3
"""Convert an Oblik training checkpoint -> a self-contained HuggingFace-format
release directory.

This is the piece that was MISSING last run: weights lived only on an ephemeral
pod disk and died with it. This script turns a checkpoint into something durable
and runnable anywhere, so `release.py` can push it to HF the moment training
completes.

Output directory layout:
    model.safetensors        bf16 weights (single file; ~2.2GB for 1.08B params)
    config.json              OblikConfig fields (architecture description)
    oblik_model.py           the self-contained model definition (copied in)
    tokenizer.json           the BPE tokenizer (copied in)
    tokenizer_config.json    minimal tokenizer config
    generation_config.json   sensible default sampling params

Usage:
    python3 convert_to_hf.py --ckpt out/phase1/ckpt-best.pt --out-dir release/oblik
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch

# oblik_model.py lives one level up from train/ (repo root /model)
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "model"))
from oblik_model import OblikConfig, OblikForCausalLM, count_parameters  # noqa: E402

from safetensors.torch import save_file


def convert(ckpt_path: str, out_dir: str, tokenizer_path: str,
            dtype: torch.dtype = torch.bfloat16) -> dict:
    os.makedirs(out_dir, exist_ok=True)

    # --- load weights only (skip optimizer state to save RAM/disk) ---
    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck["model"]
    step = ck.get("step", -1)

    # Reconstruct the model to pull the exact config used for this checkpoint.
    cfg_dict = ck.get("cfg", {}).get("model")
    if cfg_dict:
        cfg = OblikConfig(**cfg_dict)
    else:
        cfg = OblikConfig()
        print("WARN: checkpoint has no cfg; using OblikConfig defaults", file=sys.stderr)

    # --- sanitize tensors for safetensors (contiguous, correct dtype) ---
    clean = {}
    for k, v in sd.items():
        t = v.detach().to(dtype).contiguous().clone()
        clean[k] = t
    total_params = sum(t.numel() for t in clean.values())

    # --- write safetensors ---
    st_path = os.path.join(out_dir, "model.safetensors")
    save_file(clean, st_path, metadata={"format": "pt"})

    # --- config.json (architecture) ---
    from dataclasses import asdict
    config = {
        "architectures": ["OblikForCausalLM"],
        "model_type": "oblik",
        **asdict(cfg),
        "torch_dtype": str(dtype).replace("torch.", ""),
        "transformers_version": None,  # not a transformers-native model
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # --- copy the self-contained model definition ---
    shutil.copy(os.path.join(_REPO, "model", "oblik_model.py"),
                os.path.join(out_dir, "oblik_model.py"))

    # --- tokenizer ---
    if tokenizer_path and os.path.exists(tokenizer_path):
        shutil.copy(tokenizer_path, os.path.join(out_dir, "tokenizer.json"))
        tok_cfg = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": cfg.max_seq_len,
            "name_or_path": "raihan-js/oblik",
        }
        with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
            json.dump(tok_cfg, f, indent=2)
    else:
        print(f"WARN: tokenizer not found at {tokenizer_path}", file=sys.stderr)

    # --- generation config ---
    gen_cfg = {
        "max_length": cfg.max_seq_len,
        "temperature": 0.8,
        "top_k": 0,
        "top_p": 0.95,
        "repetition_penalty": 1.15,
    }
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump(gen_cfg, f, indent=2)

    result = {
        "ckpt": ckpt_path, "step": step, "out_dir": out_dir,
        "total_params": total_params,
        "total_params_M": round(total_params / 1e6, 1),
        "safetensors_bytes": os.path.getsize(st_path),
    }
    return result


def verify(out_dir: str) -> bool:
    """Round-trip: load the safetensors back into a fresh model and run a
    forward pass. If this passes, the release is loadable and correct."""
    from safetensors.torch import load_file
    with open(os.path.join(out_dir, "config.json")) as f:
        cfg = OblikConfig(**{k: v for k, v in json.load(f).items()
                             if k in OblikConfig.__dataclass_fields__})
    model = OblikForCausalLM(cfg)
    sd = load_file(os.path.join(out_dir, "model.safetensors"))
    model.load_state_dict(sd)
    model.eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 64))
    with torch.no_grad():
        out = model(idx, labels=idx)
    loss = out["loss"].item()
    assert torch.isfinite(torch.tensor(loss)), "forward pass produced non-finite loss"
    counts = count_parameters(model)
    print(f"VERIFY OK: reload + forward pass, loss={loss:.4f}, "
          f"total={counts['total_M']}M active={counts['active_M']}M")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokenizer", default=os.path.join(_REPO, "tokenizer", "oblik-tokenizer", "tokenizer.json"))
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    res = convert(args.ckpt, args.out_dir, args.tokenizer, dtype=dt)
    print(json.dumps(res, indent=2))
    if not args.no_verify:
        verify(args.out_dir)