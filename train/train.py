"""Oblik training loop (spec §6).

- AdamW betas (0.9, 0.95), weight decay 0.1 excluding embeddings/norms
- Cosine schedule, warmup ~1000 steps, peak LR -> 10% of peak
- Global batch 262,144 tokens/step via gradient accumulation (4096-token seqs)
- bf16 autocast, grad clip 1.0
- Checkpoints every --ckpt-every steps; keep last 5 + best-val; fully resumable
- Logs: train loss, val loss, expert utilization, grad norm, tokens/sec
- DDP-ready (torchrun --nproc_per_node=N); single-GPU works too

Usage (single GPU):
    python train/train.py --config train/configs/phase1.yaml
Phase 0 smoke:
    python train/train.py --config train/configs/phase0.yaml
Resume:
    python train/train.py --config train/configs/phase1.yaml --resume out/ckpt-last.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from oblik_model import OblikConfig, OblikForCausalLM  # noqa: E402

try:
    import yaml
except ImportError:
    yaml = None


# --------------------------------------------------------------------------
# Data: pre-tokenized uint32 shards
# --------------------------------------------------------------------------

class PackedDataset(Dataset):
    """Reads .bin files of uint32 token ids; yields fixed-length packed seqs."""

    def __init__(self, data_dir: str, seq_len: int, tokenizer_name: str = "oblik"):
        self.seq_len = seq_len
        self.files = sorted(
            os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".bin")
        )
        if not self.files:
            raise FileNotFoundError(f"no .bin token shards in {data_dir} — run the tokenize step first")
        self.shards = []
        for f in self.files:
            self.shards.append(torch.from_numpy(np.fromfile(f, dtype=np.uint32)))
        # Total packed sequences (floor division per shard; drop the tail of each)
        self.index = []  # (shard_i, start)
        for i, s in enumerate(self.shards):
            n = len(s) // seq_len
            for j in range(n):
                self.index.append((i, j * seq_len))
        self.tok = None  # set lazily per worker for decode/eval

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        shard_i, start = self.index[idx]
        s = self.shards[shard_i]
        chunk = s[start:start + self.seq_len].to(torch.int64)
        return {"input_ids": chunk, "labels": chunk.clone()}


def tokenize_dir_to_shards(text_path: str, out_dir: str, tok_path: str, seq_len: int):
    """One-off helper: tokenize a text file into uint32 .bin shards.
    Usage: python train/train.py --tokenize-only --tokenize-in data/mixed/train.txt ...
    """
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    os.makedirs(out_dir, exist_ok=True)
    with open(text_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ids = tok.encode(text, add_special_tokens=False).ids
    buf = torch.tensor(ids, dtype=torch.uint32)
    # Pack into shards of ~512M tokens max each
    max_shard = 512 * 1024 * 1024
    n_shards = max(1, math.ceil(len(buf) / max_shard))
    per = math.ceil(len(buf) / n_shards)
    for i in range(n_shards):
        part = buf[i * per:(i + 1) * per]
        part.tofile(os.path.join(out_dir, f"shard_{i:05d}.bin"))
    print(f"tokenized {len(ids)} tokens into {n_shards} shards in {out_dir}")


# --------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------

def lr_at(step: int, total_steps: int, peak_lr: float, warmup: int, min_frac: float = 0.1) -> float:
    if step < warmup:
        return peak_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total_steps - warmup, 1)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return peak_lr * (min_frac + (1 - min_frac) * cosine)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def build_param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "emb" in name.lower() or "head" in name.lower() or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--tokenize-only", action="store_true")
    ap.add_argument("--tokenize-in", default=None)
    ap.add_argument("--tokenize-out", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    args = ap.parse_args()

    if args.tokenize_only:
        assert args.tokenize_in and args.tokenize_out and args.tokenizer, "--tokenize-in/--tokenize-out/--tokenizer required"
        tokenize_dir_to_shards(args.tokenize_in, args.tokenize_out, args.tokenizer,
                               args.seq_len or 4096)
        return

    if yaml is None:
        print("pip install pyyaml", file=sys.stderr)
        sys.exit(1)
    with open(args.config) as f:
        cfg_dict = yaml.safe_load(f)

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(rank)

    model_cfg = OblikConfig(**cfg_dict["model"])
    t = cfg_dict["train"]
    seq_len = cfg_dict.get("seq_len", 4096)
    grad_accum = t["grad_accum"]
    total_steps = t["total_steps"]
    peak_lr = t["peak_lr"]
    warmup = t.get("warmup_steps", 1000)

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    model = OblikForCausalLM(model_cfg)
    # bf16 params: fp32 params+grads+AdamW states cost ~13GB before any
    # activation — OOM'd a 24GB 4090 on 2026-12-20. bf16 params cut the
    # static footprint to ~8.6GB; autocast then keeps compute bf16.
    model.to(device=device, dtype=torch.bfloat16)
    if ddp:
        model = DDP(model, device_ids=[rank])
    raw_model = model.module if ddp else model

    opt = torch.optim.AdamW(
        build_param_groups(raw_model, t.get("weight_decay", 0.1)),
        betas=tuple(t.get("betas", [0.9, 0.95])),
    )

    ds = PackedDataset(cfg_dict["data_dir"], seq_len)
    sampler = DistributedSampler(ds, shuffle=True) if ddp else None
    # Global batch = seq_len * grad_accum * world_size tokens/step
    dl = DataLoader(ds, batch_size=1, sampler=sampler, num_workers=t.get("num_workers", 4),
                    pin_memory=True, drop_last=True)

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        if rank == 0:
            print(f"resumed from {args.resume} at step {start_step}")

    # Optional held-out val eval at each checkpoint (spec §6: keep best-val).
    val_dir = t.get("val_dir")
    val_dl = None
    if val_dir and os.path.isdir(val_dir):
        val_ds = PackedDataset(val_dir, seq_len)
        val_dl = DataLoader(val_ds, batch_size=1, num_workers=0, drop_last=True)
        device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

        @torch.no_grad()
        def evaluate(n_batches: int = 20) -> float:
            raw_model.eval()
            tot, n = 0.0, 0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for i, batch in enumerate(val_dl):
                    if i >= n_batches:
                        break
                    ids = batch["input_ids"].to(device)
                    out = raw_model(ids, labels=ids)
                    tot += out["lm_loss"].item()
                    n += 1
            raw_model.train()
            return tot / max(n, 1)
    else:
        evaluate = None

    out_dir = t["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.jsonl")

    model.train()
    step = start_step
    t0 = time.time()
    tokens_since_log = 0
    running_loss = 0.0
    best_val = float("inf")
    data_iter = iter(dl)

    def next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            if sampler:
                sampler.set_epoch(step // max(len(dl), 1))
            data_iter = iter(dl)
            return next(data_iter)

    keep = t.get("ckpt_keep", 5)

    def save_checkpoint(step: int):
        nonlocal best_val
        # Numbered ckpt + ckpt-last as a RELATIVE symlink (a second full copy
        # would waste 6.5GB per save — that disk-full crash on the 2026-12-20
        # 4090 pod) + prune old numbered ckpts.
        ck = {"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step,
              "cfg": cfg_dict}
        name = f"ckpt-{step:07d}.pt"
        torch.save(ck, os.path.join(out_dir, name))
        last = os.path.join(out_dir, "ckpt-last.pt")
        if os.path.islink(last) or os.path.exists(last):
            os.remove(last)
        os.symlink(name, last)
        if evaluate is not None:
            v = evaluate()
            print(f"[val] step {step}: val_loss={v:.4f} (best {min(best_val, v):.4f})")
            if v < best_val:
                best_val = v
                torch.save(ck, os.path.join(out_dir, "ckpt-best.pt"))
        cks = sorted(f for f in os.listdir(out_dir)
                     if f.startswith("ckpt-") and f not in ("ckpt-last.pt", "ckpt-best.pt"))
        for old in cks[:-keep]:
            os.remove(os.path.join(out_dir, old))
        print(f"[ckpt] saved step {step}")

    while step < total_steps:
        opt_lr = lr_at(step, total_steps, peak_lr, warmup)
        for g in opt.param_groups:
            g["lr"] = opt_lr

        opt.zero_grad(set_to_none=True)
        grad_norm_acc = 0.0
        aux_acc = 0.0
        expert_frac_acc = None

        for micro in range(grad_accum):
            batch = next_batch()
            ids = batch["input_ids"].cuda(non_blocking=True) if not ddp else batch["input_ids"].to(torch.cuda.current_device())
            labels = batch["labels"].to(ids.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = raw_model(ids, labels=labels) if not ddp else model(ids, labels=labels)
                loss = out["loss"] / grad_accum
            loss.backward()
            running_loss += out["loss"].item() / grad_accum
            tokens_since_log += ids.numel()
            if "aux_loss" in out:
                aux_acc += out["aux_loss"].item() / grad_accum
                ef = out["expert_frac"].mean(0)
                expert_frac_acc = ef if expert_frac_acc is None else expert_frac_acc + ef

        # DDP syncs gradients inside backward() — no manual all-reduce needed.

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), t.get("grad_clip", 1.0)).item()
        opt.step()
        step += 1

        if rank == 0 and step % t.get("log_every", 10) == 0:
            dt = time.time() - t0
            toks_s = tokens_since_log / max(dt, 1e-9)
            rec = {
                "step": step, "lr": opt_lr, "loss": running_loss,
                "aux_loss": aux_acc, "grad_norm": grad_norm,
                "tokens_per_s": round(toks_s), "elapsed_s": round(dt),
            }
            if expert_frac_acc is not None:
                rec["expert_util"] = [round(x, 4) for x in (expert_frac_acc / grad_accum).tolist()]
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec))
            t0 = time.time()
            running_loss = 0.0
            aux_acc = 0.0
            tokens_since_log = 0

        # Checkpointing on ckpt_every boundaries (rank 0 only)
        if step % t.get("ckpt_every", 1000) == 0 and rank == 0:
            save_checkpoint(step)

    if rank == 0:
        # Final save: a run ending mid-window (e.g. total_steps=2861 with
        # ckpt_every=1000) must not lose its tail between the last boundary
        # and the end.
        if total_steps % t.get("ckpt_every", 1000) != 0:
            save_checkpoint(total_steps)
        print("training complete")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()