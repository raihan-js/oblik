"""Oblik — single-file MoE language model definition.

Self-contained: the model definition only needs torch + stdlib. Copy this
file anywhere and the model runs. Loading from the Hub additionally needs
huggingface_hub + safetensors (both come with transformers):

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = "raihan-js/oblik"
    model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    ids = torch.tensor([tok.encode("বাংলাদেশের রাজধানী কোনটি?", add_special_tokens=False)])
    out = model.generate(ids, max_new_tokens=64, temperature=0.7, top_k=40)
    print(tok.decode(out[0], skip_special_tokens=True))

(The compatibility shims at the bottom of this file make the standard
Auto*/trust_remote_code path work for this plain-dataclass model.)

Architecture (see docs/superpowers/specs/2026-12-19-oblik-design.md):

- ~0.95B total / ~417M active params (block convention, spec §3), trained on
  6B tokens (Bengali+English+code)
- 16 layers, d_model 2048, GQA (16 query heads / 4 kv heads, head_dim 128)
- RoPE positions, RMSNorm (pre-norm), SwiGLU experts, no bias anywhere
- MoE from layer index 2: 8 routed experts (top-2 softmax routing) + 1 always-on
  shared expert; load-balancing aux loss (switch-style) + router z-loss to
  prevent expert collapse and stabilise routing
- Untied embedding / LM head (spec §3), vocab 65536, context 4096

Smoke test (CPU, ~10s):  python model/oblik_model.py
"""

from __future__ import annotations


from dataclasses import dataclass, asdict, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

@dataclass
class OblikConfig:
    vocab_size: int = 65536
    d_model: int = 2048
    n_layers: int = 16
    n_heads: int = 16          # query heads
    n_kv_heads: int = 4        # GQA: key/value heads
    head_dim: int = 128        # n_heads * head_dim == d_model
    max_seq_len: int = 4096
    dropout: float = 0.0

    # MoE (spec §3: expert FFN intermediate 768)
    moe_start_layer: int = 2   # layers 0..moe_start_layer-1 are dense
    n_experts: int = 8         # routed experts per MoE layer
    n_shared_experts: int = 1  # always-on experts per MoE layer
    expert_dim: int = 768      # SwiGLU intermediate dim per expert
    top_k: int = 2             # routed experts per token
    aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.001  # router z-loss (spec §3)

    dense_dim: int = 4096      # intermediate dim of the dense layers (spec §3)

    tie_embeddings: bool = False  # spec §3: untied embedding / LM head

    def to_json(self, path: str) -> None:
        import json
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "OblikConfig":
        import json
        with open(path) as f:
            return cls(**json.load(f))


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    """Returns (max_seq_len, head_dim/2) complex exp(i*theta_k*m) table."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (seq, head_dim/2)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex


def apply_rope(x: torch.Tensor, freqs: torch.Tensor, offset: int = 0) -> torch.Tensor:
    """x: (B, H, T, D) real; freqs: complex (max_len, D/2). Positions are
    taken from [offset : offset+T] so incremental decoding gets correct
    absolute positions."""
    T = x.shape[2]
    xr = x.float().reshape(*x.shape[:-1], -1, 2)
    x_real, x_imag = xr[..., 0], xr[..., 1]
    c = freqs.real[offset:offset + T]
    s = freqs.imag[offset:offset + T]
    out_real = x_real * c[None, None, :, :] - x_imag * s[None, None, :, :]
    out_imag = x_real * s[None, None, :, :] + x_imag * c[None, None, :, :]
    out = torch.stack((out_real, out_imag), dim=-1).flatten(-2)
    return out.type_as(x)


class CausalSelfAttention(nn.Module):
    """GQA causal attention with RoPE."""

    def __init__(self, cfg: OblikConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.max_seq_len = cfg.max_seq_len
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self._rope_cache: Optional[torch.Tensor] = None  # complex (max_seq_len, head_dim/2)

    def _get_rope(self, device) -> torch.Tensor:
        if self._rope_cache is None or self._rope_cache.device != device:
            self._rope_cache = precompute_rope_freqs(self.head_dim, self.max_seq_len).to(device)
        return self._rope_cache

    def forward(self, x: torch.Tensor, kv_cache: Optional[list] = None) -> tuple[torch.Tensor, Optional[list]]:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            if k_prev is not None:
                k = torch.cat([k_prev, k], dim=2)
                v = torch.cat([v_prev, v], dim=2)
            kv_cache[0], kv_cache[1] = k, v

        freqs = self._get_rope(x.device)
        # q sits at absolute positions [T_k - T_q : T_k]; k spans [0 : T_k]
        q = apply_rope(q, freqs, offset=k.shape[2] - T)
        k = apply_rope(k, freqs, offset=0)

        # GQA: repeat kv heads to match q heads
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        # SDPA fused causal attention: never materializes the T x T matrix.
        # (Eager att+mask+softmax OOM'd a 24GB 4090 at seq 4096 on 2026-12-20:
        # ~0.5GB per layer in bf16, retained across 16 layers for backward.)
        T_k = k.shape[2]
        if T_k == T:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        else:
            # generation with kv_cache: q sits at [T_k-T, T_k), attends causally
            pos_q = torch.arange(T_k - T, T_k, device=q.device)
            pos_k = torch.arange(T_k, device=q.device)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=(pos_k[None, :] <= pos_q[:, None]), dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.wo(out), kv_cache


class SwiGLU(nn.Module):
    """One expert / dense FFN: down( silu(gate(x)) * up(x) )."""

    def __init__(self, d_model: int, dim: int):
        super().__init__()
        self.gate = nn.Linear(d_model, dim, bias=False)
        self.up = nn.Linear(d_model, dim, bias=False)
        self.down = nn.Linear(dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoELayer(nn.Module):
    """Top-k routed experts + shared expert(s) + switch-style load-balancing loss."""

    def __init__(self, cfg: OblikConfig):
        super().__init__()
        self.cfg = cfg
        self.gate = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(cfg.d_model, cfg.expert_dim) for _ in range(cfg.n_experts)])
        self.shared = nn.ModuleList([SwiGLU(cfg.d_model, cfg.expert_dim) for _ in range(cfg.n_shared_experts)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T, D = x.shape
        flat = x.view(-1, D)
        logits = self.gate(flat)                       # (N, E)
        probs = F.softmax(logits, dim=-1)
        topk_val, topk_idx = probs.topk(self.cfg.top_k, dim=-1)  # (N, k)
        topk_val = topk_val / topk_val.sum(-1, keepdim=True)     # renormalize

        y = torch.zeros_like(flat)
        # Dispatch: for each expert, gather its tokens (simple, correct; a fused
        # kernel is a Phase-1 perf optimization, not a correctness one).
        for e, expert in enumerate(self.experts):
            tok_idx, slot_idx = torch.where(topk_idx == e)
            if tok_idx.numel() == 0:
                continue
            w = topk_val[tok_idx, slot_idx].unsqueeze(-1)
            y.index_add_(0, tok_idx, expert(flat[tok_idx]) * w)

        for expert in self.shared:
            y = y + expert(x).view(-1, D)

        # Switch-style aux loss: n_experts * sum(f_e * P_e) to spread load.
        n = flat.shape[0]
        counts = torch.zeros(self.cfg.n_experts, device=x.device)
        counts.scatter_add_(0, topk_idx.reshape(-1), torch.ones(topk_idx.numel(), device=x.device))
        f = counts / n
        P = probs.mean(0)
        aux_loss = self.cfg.n_experts * (f * P).sum()

        # Router z-loss (spec §3): penalise large router logits; stabilises
        # routing at small scale.
        z_loss = (torch.logsumexp(logits, dim=-1) ** 2).mean()
        stats = {"aux_loss": aux_loss, "z_loss": z_loss, "expert_frac": f.detach()}
        return y.view(B, T, D), stats


class OblikBlock(nn.Module):
    def __init__(self, cfg: OblikConfig, layer_idx: int):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        if layer_idx >= cfg.moe_start_layer:
            self.moe = MoELayer(cfg)
            self.ffn = None
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.dense_dim)
            self.moe = None
        self.layer_idx = layer_idx

    def forward(self, x: torch.Tensor, kv_cache: Optional[list] = None) -> tuple[torch.Tensor, dict]:
        h, _ = self.attn(self.ln1(x), kv_cache)
        x = x + h
        if self.moe is not None:
            ffn_out, stats = self.moe(self.ln2(x))
        else:
            ffn_out, stats = self.ffn(self.ln2(x)), {}
        x = x + ffn_out
        return x, stats


class OblikForCausalLM(nn.Module):
    def __init__(self, cfg: OblikConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([OblikBlock(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        kv_cache: Optional[list] = None,
    ) -> dict:
        B, T = idx.shape
        x = self.tok_emb(idx)
        total_aux = None
        total_z = None
        expert_fracs = []
        new_cache = []
        for i, block in enumerate(self.blocks):
            cache_slot = kv_cache[i] if kv_cache is not None else None
            x, stats = block(x, cache_slot)
            if kv_cache is not None:
                new_cache.append(cache_slot)
            if stats.get("aux_loss") is not None:
                total_aux = stats["aux_loss"] if total_aux is None else total_aux + stats["aux_loss"]
                total_z = stats["z_loss"] if total_z is None else total_z + stats["z_loss"]
                expert_fracs.append(stats["expert_frac"])

        x = self.ln_f(x)
        logits = self.lm_head(x)

        out = {"logits": logits, "kv_cache": new_cache if kv_cache is not None else None}
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, self.cfg.vocab_size), shift_labels.view(-1))
            out["loss"] = loss
            if total_aux is not None:
                out["loss"] = (loss + self.cfg.aux_loss_coef * total_aux
                               + self.cfg.z_loss_coef * total_z)
                out["lm_loss"] = loss.detach()
                out["aux_loss"] = total_aux.detach()
                out["z_loss"] = total_z.detach()
                out["expert_frac"] = torch.stack(expert_fracs)  # (n_moe_layers, n_experts)
        return out

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int = 0,
                 repetition_penalty: float = 1.0) -> torch.Tensor:
        """Sampling with KV cache. First step runs the full prompt; each later
        step runs only the newest token against the cache. idx: (B, T) prompt.

        repetition_penalty > 1.0 divides positive logits by the penalty and
        multiplies negative logits by it, for every token seen so far (prompt
        + generated) — HF RepetitionPenaltyLogitsProcessor semantics. Applied
        before top-k, so penalized tokens can still win if enough remains.
        """
        kv_cache = [[None, None] for _ in range(self.cfg.n_layers)]
        cur = idx
        seen = idx
        for _ in range(max_new_tokens):
            out = self(cur, kv_cache=kv_cache)
            logits = out["logits"][:, -1, :] / temperature
            if repetition_penalty != 1.0:
                pen = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
                pen[seen.reshape(-1).unique()] = True
                penalized = torch.where(logits > 0, logits / repetition_penalty,
                                        logits * repetition_penalty)
                logits = torch.where(pen, penalized, logits)
            if top_k > 0:
                v, _ = logits.topk(top_k)
                logits = logits.masked_fill(logits < v[:, -1:], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
            seen = torch.cat([seen, next_tok], dim=1)
            cur = next_tok
        return idx


# --------------------------------------------------------------------------
# Param count + smoke test
# --------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> dict:
    """Spec §3 convention: active = transformer blocks only (embeddings and
    LM head excluded); routed experts counted at their top_k/n_experts duty
    cycle. The ≤1.2B total / ≤450M active gates apply to these numbers."""
    total = sum(p.numel() for p in model.parameters())
    routed_total = sum(p.numel() for n, p in model.named_parameters()
                       if ".experts." in n and ".shared." not in n)
    emb_head = sum(p.numel() for n, p in model.named_parameters()
                   if n.startswith("tok_emb") or n.startswith("lm_head"))
    active = total - emb_head - routed_total * (1 - model.cfg.top_k / model.cfg.n_experts)
    return {"total": total, "active": int(active),
            "total_M": round(total / 1e6, 1), "active_M": round(active / 1e6, 1)}


# --------------------------------------------------------------------------
# transformers auto-class compatibility shims (transformers >= 5)
# --------------------------------------------------------------------------
# OblikConfig / OblikForCausalLM are a plain dataclass + nn.Module so this file
# stays torch-only. The shims below let AutoConfig / AutoModelForCausalLM load
# the model through the "auto_map" entry in config.json (the standard
# trust_remote_code path) without subclassing PretrainedConfig /
# PreTrainedModel. Hub loading additionally needs huggingface_hub +
# safetensors; manual construction needs neither.

def _oblik_config_fields(cfg_json: dict) -> dict:
    return {k: v for k, v in cfg_json.items() if k in OblikConfig.__dataclass_fields__}


def _oblik_load_config_json(directory: str) -> dict:
    import json
    import os
    with open(os.path.join(directory, "config.json")) as f:
        return json.load(f)


def _oblik_resolve_dir(pretrained_model_name_or_path) -> str:
    """Local directory as-is; otherwise download the repo from the Hub."""
    import os
    p = str(pretrained_model_name_or_path)
    if os.path.isdir(p):
        return p
    from huggingface_hub import snapshot_download
    return snapshot_download(p)


if not hasattr(OblikConfig, "register_for_auto_class"):
    # transformers >= 5 calls this on remote-code config classes. The auto_map
    # in config.json already carries the mapping, so a no-op is enough.
    OblikConfig.register_for_auto_class = classmethod(lambda cls, *a, **k: cls)


if not hasattr(OblikConfig, "from_pretrained"):
    # transformers >= 5 contract: returns the config, or (config, unused_kwargs)
    # when return_unused_kwargs=True. Hub-level kwargs (cache_dir, token, ...)
    # are re-passed by the caller, so only truly unused ones belong in the
    # second slot — there are none.
    @classmethod
    def _oblik_cfg_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        return_unused = kwargs.pop("return_unused_kwargs", False)
        cfg_json = _oblik_load_config_json(_oblik_resolve_dir(pretrained_model_name_or_path))
        cfg = cls(**_oblik_config_fields(cfg_json))
        cfg.auto_map = cfg_json.get("auto_map", {})
        cfg.model_type = cfg_json.get("model_type", "oblik")
        return (cfg, {}) if return_unused else cfg

    OblikConfig.from_pretrained = _oblik_cfg_from_pretrained


if not hasattr(OblikForCausalLM, "register_for_auto_class"):
    OblikForCausalLM.register_for_auto_class = classmethod(lambda cls, *a, **k: cls)


if not hasattr(OblikForCausalLM, "from_pretrained"):
    @classmethod
    def _oblik_model_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        import os
        p = _oblik_resolve_dir(pretrained_model_name_or_path)
        cfg = OblikConfig(**_oblik_config_fields(_oblik_load_config_json(p)))
        model = cls(cfg)
        from safetensors.torch import load_file
        state = load_file(os.path.join(p, "model.safetensors"))
        model.load_state_dict(state, strict=True)
        return model

    OblikForCausalLM.from_pretrained = _oblik_model_from_pretrained


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = OblikConfig()
    model = OblikForCausalLM(cfg)
    model = model.to(torch.float32)

    counts = count_parameters(model)
    print(f"total params:  {counts['total_M']}M  (Phase 0 gate: <=1200M, spec §3)")
    print(f"active params: {counts['active_M']}M  (Phase 0 gate: <=450M, block convention, spec §3)")
    # Phase 0 gates (spec §3) — enforced mechanically, not by comment.
    assert counts["total"] <= 1.2e9, "PHASE 0 GATE FAIL: total params > 1.2B"
    assert counts["active"] <= 450e6, "PHASE 0 GATE FAIL: active params > 450M"

    # Forward + backward smoke test on CPU
    idx = torch.randint(0, cfg.vocab_size, (2, 128))
    labels = idx.clone()
    out = model(idx, labels=labels)
    print(f"loss: {out['loss'].item():.4f}  lm: {out['lm_loss'].item():.4f}  "
          f"aux: {out['aux_loss'].item():.4f}  z: {out['z_loss'].item():.4f}")
    out["loss"].backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(f"backward ok, all grads finite: {grad_ok}")

    # Generation smoke test (with KV cache)
    gen = model.generate(idx[:, :8], max_new_tokens=8, temperature=1.0)
    print(f"generate ok: prompt {idx[:, :8].shape} -> {gen.shape}")
    assert gen.shape == (2, 16)
    print("ALL SMOKE TESTS PASSED")