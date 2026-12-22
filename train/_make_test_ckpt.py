#!/usr/bin/env python3
"""Create a structurally-faithful dummy Oblik checkpoint (random weights) so we
can test convert_to_hf.py end-to-end WITHOUT waiting for an 11h real run."""
import os
import sys

import torch
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "model"))
from oblik_model import OblikConfig, OblikForCausalLM  # noqa: E402

OUT = "/tmp/opencode/oblik-test-ckpt"
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(REPO, "train/configs/phase1.yaml")) as f:
    cfg_dict = yaml.safe_load(f)

torch.manual_seed(0)
model = OblikForCausalLM(OblikConfig(**cfg_dict["model"]))
model.to(torch.float32)

# Mirror train.py's checkpoint format exactly.
ck = {
    "model": model.state_dict(),
    "opt": {"dummy": "optimizer state omitted for test"},  # convert ignores this
    "step": 2300,
    "cfg": cfg_dict,
}
path = os.path.join(OUT, "ckpt-best.pt")
torch.save(ck, path)
print(f"wrote dummy ckpt: {path} ({os.path.getsize(path)/1e9:.2f} GB)")
print(f"step={ck['step']}, n_tensor_keys={len(ck['model'])}")