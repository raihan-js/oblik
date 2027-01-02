"""Oblik eval harness (spec §7).

Runs the same benchmark protocol over any checkpoint or baseline model:
1. Held-out val loss — Bengali and English separately (same tokenizer).
2. Belebele-Bangla — multilingual MC, few-shot protocol (k=5, answer-token
   scoring; see eval/benchmarks/README.md).
3. FLORES-200 — Bengali test set, few-shot translation (k=3), chrF.
4. Custom Bengali QA (~200 Qs) — exact-match + judge model (eval/benchmarks/qa_bn.py).
5. Baselines: SmolLM2-360M base, Qwen3-0.6B base on the identical harness.

Model loading supports every artifact this project produces:
  - an HF release directory (config.json + model.safetensors)  <- what the pod pushes
  - a training checkpoint (*.pt: ckpt-best.pt, ckpt-NNNNNNN.pt)
  - a directory containing pytorch_model.bin
  - a HuggingFace hub id (baselines; needs `transformers`)

Scorers share one interface — `score(prompt, [continuations]) -> [sum_logprob]`
— so Oblik and the transformers baselines run the identical prompt template
(no per-model tuning, per eval/benchmarks/README.md).

Success bar (est., confirmed by this run): beat SmolLM2-360M on Bengali subset;
within 10% relative of Qwen3-0.6B on aggregate.

Usage:
    python eval/harness.py --model release/oblik --lang bn --task val-loss
    python eval/harness.py --model release/oblik --task belebele --out eval/results/x.json
    python eval/harness.py --model SmolLM2-360M --task belebele   # baseline
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

def load_oblik(model_path: str, device: str = "cpu"):
    """Load an Oblik model from a release dir / .pt checkpoint / *.bin dir.

    Returns (model, cfg). The release format (config.json + model.safetensors)
    is filtered through OblikConfig.__dataclass_fields__ exactly like
    train/convert_to_hf.py:verify() does, so extra keys (architectures,
    torch_dtype, ...) never reach the dataclass.
    """
    import torch
    sys.path.insert(0, os.path.join(_repo_root(), "model"))
    from oblik_model import OblikConfig, OblikForCausalLM

    cfg = None
    state = None
    st_path = os.path.join(model_path, "model.safetensors") if os.path.isdir(model_path) else None
    bin_path = os.path.join(model_path, "pytorch_model.bin") if os.path.isdir(model_path) else None

    if st_path and os.path.exists(st_path):
        from safetensors.torch import load_file
        with open(os.path.join(model_path, "config.json")) as f:
            cfg_json = json.load(f)
        cfg = OblikConfig(**{k: v for k, v in cfg_json.items()
                             if k in OblikConfig.__dataclass_fields__})
        state = load_file(st_path)
    else:
        path = bin_path if (bin_path and os.path.exists(bin_path)) else model_path
        ck = torch.load(path, map_location="cpu")
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        if isinstance(ck, dict):
            cfg_dict = ck.get("cfg", {}).get("model")
            cfg = OblikConfig(**cfg_dict) if cfg_dict else OblikConfig()

    model = OblikForCausalLM(cfg if cfg is not None else OblikConfig())
    model.load_state_dict(state)
    model.eval()
    return model.to(device), (cfg if cfg is not None else OblikConfig())


# --------------------------------------------------------------------------
# Scorers — one interface, native Oblik and transformers backends
# --------------------------------------------------------------------------

class OblikScorer:
    """Native Oblik backend. `score` returns the SUM of log-probs of each
    continuation's tokens conditioned on the prompt (Belebele answer-token
    scoring, spec §7). Tokenization note: the prompt is encoded once and each
    continuation is encoded separately, then id lists are concatenated (the
    standard prefix-scoring approximation; identical treatment for every
    choice, so the comparison is fair)."""

    def __init__(self, model, tokenizer, device: str = "cpu", max_len: int = 4096):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.max_len = max_len  # model hard limit (RoPE cache size)

    @classmethod
    def from_path(cls, model_path: str, device: str = "cpu"):
        import torch
        from tokenizers import Tokenizer
        model, cfg = load_oblik(model_path, device=device)
        tok_path = os.path.join(_repo_root(), "tokenizer", "oblik-tokenizer", "tokenizer.json")
        if not os.path.exists(tok_path):  # a release dir carries its own copy
            tok_path = os.path.join(model_path, "tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        return cls(model, tok, device=device, max_len=cfg.max_seq_len)

    def score(self, prompt: str, continuations: list) -> list:
        import copy
        import torch
        p_ids = self.tok.encode(prompt, add_special_tokens=False).ids
        c_ids = [self.tok.encode(c, add_special_tokens=False).ids for c in continuations]
        max_c = max(len(c) for c in c_ids)
        if len(p_ids) + max_c > self.max_len:
            # truncate from the FRONT: drop oldest few-shot examples first;
            # the question + choices (the tail) are never cut
            p_ids = p_ids[-(self.max_len - max_c):]
        # KV sharing: run the long prompt ONCE, then score each continuation
        # against a deepcopy of that cache. Oblik caches un-roped K/V and
        # re-ropes the concatenated sequence each forward (q offset = cached
        # len), so the post-prompt cache is position-valid for every choice.
        # ~4x fewer tokens forwarded per question than scoring choices apart.
        cache = [[None, None] for _ in range(self.model.cfg.n_layers)]
        with torch.no_grad():
            out = self.model(torch.tensor([p_ids], dtype=torch.long, device=self.device),
                             kv_cache=cache)
            pl = torch.log_softmax(out["logits"][0, -1, :].float(), dim=-1)
        res = []
        for c in c_ids:
            if not c:
                res.append(0.0)
                continue
            tot = pl[c[0]].item()  # last prompt position predicts first choice token
            if len(c) > 1:
                cc = copy.deepcopy(cache)
                with torch.no_grad():
                    oc = self.model(torch.tensor([c], dtype=torch.long, device=self.device),
                                    kv_cache=cc)
                cl = torch.log_softmax(oc["logits"][0].float(), dim=-1)
                # continuation position j (0-based) predicts token n+j+1
                for j in range(len(c) - 1):
                    tot += cl[j, c[j + 1]].item()
            res.append(tot)
        return res

    def count_tokens(self, continuations: list) -> list:
        return [len(self.tok.encode(c, add_special_tokens=False).ids) for c in continuations]

    def generate(self, prompt: str, max_new_tokens: int, temperature: float = 0.001,
                 repetition_penalty: float = 1.15) -> str:
        """Greedy-ish decode (very low temperature saturates the softmax).

        The prompt is stripped from the output (matches HFScorer.generate —
        both return ONLY the generated continuation). repetition_penalty=1.15
        mirrors the model's declared sampling default (GGUF
        general.sampling.penalty_repeat) so evaluation matches the shipped
        artifact; baselines get the same penalty via HFScorer.generate."""
        import torch
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens=max_new_tokens,
                                  temperature=temperature,
                                  repetition_penalty=repetition_penalty)
        return self.tok.decode(out[0][len(ids):].tolist())


class HFScorer:
    """Transformers backend for baseline models (SmolLM2-360M, Qwen3-0.6B).
    Same score() semantics as OblikScorer; same prompt templates."""

    def __init__(self, model_id: str, device: str = "cpu", max_length: int = 4096):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        self.model.eval()
        self.model.to(device)

    def score(self, prompt: str, continuations: list) -> list:
        import copy
        import torch
        p_ids = self.tok.encode(prompt, add_special_tokens=False)  # transformers 5: plain list
        c_ids = [self.tok.encode(c, add_special_tokens=False) for c in continuations]
        max_c = max(len(c) for c in c_ids)
        if len(p_ids) + max_c > self.max_length:
            p_ids = p_ids[-(self.max_length - max_c):]  # drop oldest shots first
        # KV sharing (transformers 5 `cache=` API): forward the prompt once,
        # deepcopy its DynamicCache per continuation. Verified identical to the
        # full-sequence forward (max |diff| ~2.5e-6 = fp32 noise).
        with torch.no_grad():
            out = self.model(torch.tensor([p_ids], device=self.device), use_cache=True)
            pl = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        prompt_cache = out.past_key_values
        res = []
        for c in c_ids:
            if not c:
                res.append(0.0)
                continue
            tot = pl[c[0]].item()  # last prompt position predicts first choice token
            if len(c) > 1:
                cc = copy.deepcopy(prompt_cache)
                with torch.no_grad():
                    oc = self.model(torch.tensor([c], device=self.device), cache=cc)
                cl = torch.log_softmax(oc.logits[0].float(), dim=-1)
                for j in range(len(c) - 1):
                    tot += cl[j, c[j + 1]].item()
            res.append(tot)
        return res

    def count_tokens(self, continuations: list) -> list:
        return [len(self.tok.encode(c, add_special_tokens=False)) for c in continuations]

    def generate(self, prompt: str, max_new_tokens: int, temperature: float = 0.001,
                 repetition_penalty: float = 1.15) -> str:
        import torch
        ids = torch.tensor([self.tok.encode(prompt, add_special_tokens=False)],
                           dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens,
                                      do_sample=temperature > 0.01,
                                      temperature=max(temperature, 1e-4),
                                      repetition_penalty=repetition_penalty,
                                      pad_token_id=(getattr(self.tok, "pad_id", None)
                                                    or self.tok.pad_token_id
                                                    or self.tok.eos_token_id))
        return self.tok.decode(out[0][ids.shape[1]:].tolist(), skip_special_tokens=True)


def make_scorer(model_arg: str, device: str = "cpu"):
    """Local path / .pt -> native Oblik; anything else -> transformers hub id."""
    if os.path.exists(model_arg):
        return OblikScorer.from_path(model_arg, device=device)
    return HFScorer(model_arg, device=device)


# --------------------------------------------------------------------------
# Resume support — append-only checkpoints (crash/reboot safe)
# --------------------------------------------------------------------------

class Checkpoint:
    """Append-only JSONL checkpoint: keyed items survive a crash or reboot so
    an interrupted eval resumes instead of restarting. Every eval item is
    deterministic (fixed seed, greedy decode, temperature-0 judge), so the
    final aggregate over {resumed + newly computed} items is identical to an
    uninterrupted run. A torn last line (hard kill mid-write) is skipped and
    recomputed."""

    def __init__(self, path: str | None = None):
        self.path = path
        self.done: dict = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.done[r["key"]] = r

    def append(self, key, **fields) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, **fields}, ensure_ascii=False) + "\n")


def ckpt_path_for(out_path: str | None) -> Checkpoint | None:
    """Checkpoint file alongside a results file: <dir>/ckpt/<basename>.jsonl."""
    if not out_path:
        return None
    d = os.path.dirname(out_path)
    return Checkpoint(os.path.join(d, "ckpt", os.path.basename(out_path) + ".jsonl"))


# --------------------------------------------------------------------------
# 1. Held-out val loss
# --------------------------------------------------------------------------

def val_loss(model_path: str, tokenizer_path: str, data_path: str, lang: str,
             seq_len: int = 4096, device: str = "cpu",
             max_tokens: int | None = None, ckpt: Checkpoint | None = None) -> float:
    """Mean CE loss (nats/token) over a held-out file, per language bucket.

    max_tokens: evaluate only the FIRST N tokens of the file (CPU-budget
    subsample). The same N is passed for every model under comparison, so
    the comparison stays fair; the recorded value in results is the
    subsample's loss, never the full-file loss unless N is None.

    ckpt: per-chunk checkpoint (key "<lang>:<seq_len>:<offset>") so a reboot
    resumes mid-file; chunk contents depend only on the offset, and the sum
    is order-stable, so resumed != uninterrupted is impossible (fp32 noise
    aside, which is zero: stored per-chunk weighted sums are exact).
    """
    import torch
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(tokenizer_path, "tokenizer.json")
                              if os.path.isdir(tokenizer_path) else tokenizer_path)
    with open(data_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids, dtype=torch.int64)
    if max_tokens is not None:
        ids = ids[:max_tokens]

    model, cfg = load_oblik(model_path, device=device)
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - 1, seq_len):
            key = f"{lang}:{seq_len}:{i}"
            if ckpt and key in ckpt.done:
                total_loss += ckpt.done[key]["loss_w"]
                total_tokens += ckpt.done[key]["n"]
                continue
            # model shifts internally (logits[:-1] vs labels[1:]), so pass the
            # SAME seq_len-token chunk as idx and labels; T must stay <= max_seq_len
            chunk = ids[i:i + seq_len]
            out = model(chunk.unsqueeze(0), labels=chunk.unsqueeze(0))
            n = (chunk.numel() - 1)
            loss_w = out["lm_loss"].item() * n
            if ckpt:
                ckpt.append(key, loss_w=loss_w, n=n)
            total_loss += loss_w
            total_tokens += n
    return total_loss / max(total_tokens, 1)


def val_loss_hf(model_id: str, data_path: str, seq_len: int = 4096,
                device: str = "cpu", max_tokens: int | None = None,
                lang: str = "", ckpt: Checkpoint | None = None) -> float:
    """Val-loss for a transformers hub model (baselines): same held-out text,
    same 4096-token chunking, model's OWN tokenizer (spec §7: identical
    harness, per-model tokenizer is intrinsic). HF CausalLM shifts labels
    internally, so chunk-as-input-and-labels matches the Oblik path.
    `lang` + `ckpt`: per-chunk resume (key "<lang>:<seq_len>:<offset>")."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    with open(data_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ids = torch.tensor(tok(text, add_special_tokens=False)["input_ids"],
                       dtype=torch.int64)
    if max_tokens is not None:
        ids = ids[:max_tokens]

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.to(device).eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - 1, seq_len):
            key = f"{lang}:{seq_len}:{i}"
            if ckpt and key in ckpt.done:
                total_loss += ckpt.done[key]["loss_w"]
                total_tokens += ckpt.done[key]["n"]
                continue
            chunk = ids[i:i + seq_len]
            out = model(chunk.unsqueeze(0), labels=chunk.unsqueeze(0))
            n = (chunk.numel() - 1)
            loss_w = out.loss.item() * n
            if ckpt:
                ckpt.append(key, loss_w=loss_w, n=n)
            total_loss += loss_w
            total_tokens += n
    return total_loss / max(total_tokens, 1)


# --------------------------------------------------------------------------
# 2. Belebele-Bangla (spec §7 item 2; protocol per eval/benchmarks/README.md)
# --------------------------------------------------------------------------

_BENGALI_DIGITS = "১২৩৪"


def belebele_prompt(passage: str, question: str, choices: list) -> str:
    """The ONE prompt template, used for Oblik and both baselines alike."""
    opts = "\n".join(f"{d}) {c}" for d, c in zip(_BENGALI_DIGITS, choices))
    return f"প্যারাগ্রাফ: {passage}\n\nপ্রশ্ন: {question}\nবিকল্পগুলো:\n{opts}\n\nউত্তর:"


def belebele_example(rec: dict) -> str:
    """A few-shot example: the same template, answered with the correct
    choice text (matching the answer-token scoring format)."""
    choices = [rec["mc_answer1"], rec["mc_answer2"], rec["mc_answer3"], rec["mc_answer4"]]
    correct = choices[rec["correct_answer_num"] - 1]
    return belebele_prompt(rec["flores_passage"], rec["question"], choices) + " " + correct


def load_belebele(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    for r in recs:  # correct_answer_num is stored as a string in the JSONL
        r["correct_answer_num"] = int(r["correct_answer_num"])
    return recs


def run_belebele(scorer, records: list, k: int = 5, seed: int = 42,
                 limit: int | None = None, ckpt: Checkpoint | None = None) -> dict:
    """k-shot few-shot MC by answer-token scoring. Few-shot examples are
    sampled ONCE with a fixed seed (recorded in the result); a question that
    lands in its own example set is deterministically replaced. Score = sum
    of continuation log-probs (no length normalization; primary metric — the
    mean variant is recorded alongside for reference).

    ckpt: per-question checkpoint (key "<k>:<seed>:<index>"). Questions are
    scored independently and the few-shot set is seed-deterministic, so a
    resumed run is identical to an uninterrupted one."""
    n_all = len(records)
    rng = random.Random(seed)
    example_idx = rng.sample(range(n_all), min(k, n_all))  # sampled from FULL set
    eval_records = records[:limit] if limit else records

    per_q = []
    for qi, rec in enumerate(eval_records):
        key = f"{k}:{seed}:{qi}"
        if ckpt and key in ckpt.done:
            per_q.append(ckpt.done[key]["rec"])
            continue
        ex = list(example_idx)
        if qi in ex:  # the question would see its own answer; replace it
            repl = next(i for i in range(n_all) if i != qi and i not in ex)
            ex[ex.index(qi)] = repl
        fewshot = "\n\n".join(belebele_example(records[i]) for i in ex)  # FULL list
        prompt = fewshot + "\n\n" + belebele_prompt(
            rec["flores_passage"], rec["question"],
            [rec["mc_answer1"], rec["mc_answer2"], rec["mc_answer3"], rec["mc_answer4"]])
        choices = [f" {rec[f'mc_answer{j}']}" for j in (1, 2, 3, 4)]
        scores = scorer.score(prompt, choices)
        gold = rec["correct_answer_num"] - 1
        # primary: sum of continuation log-probs (literal "answer-token
        # scoring"); reference: per-token mean (length-normalized — choice
        # lengths differ, so the two rankings can disagree)
        counts = scorer.count_tokens(choices)
        mean_scores = [s / max(c, 1) for s, c in zip(scores, counts)]
        pred = max(range(4), key=lambda j: scores[j])
        pred_mean = max(range(4), key=lambda j: mean_scores[j])
        hit = int(pred == gold)
        hit_mean = int(pred_mean == gold)
        entry = {"question_number": rec.get("question_number"),
                 "gold": gold + 1, "pred": pred + 1, "correct": hit,
                 "pred_mean": pred_mean + 1, "correct_mean": hit_mean,
                 "scores": [round(s, 4) for s in scores],
                 "mean_scores": [round(s, 4) for s in mean_scores]}
        per_q.append(entry)
        if ckpt:
            ckpt.append(key, rec=entry)
    n = len(eval_records)
    correct = sum(r["correct"] for r in per_q)
    correct_mean = sum(r["correct_mean"] for r in per_q)
    return {"n": n, "accuracy": correct / max(n, 1),
            "mean_logprob_accuracy": correct_mean / max(n, 1),
            "per_question": per_q}


# --------------------------------------------------------------------------
# 3. FLORES-200 Bengali (spec §7 item 3)
# --------------------------------------------------------------------------

def chrf(ref: str, hyp: str, n: int = 6) -> float:
    """Character n-gram F-score (simple implementation; good enough for FLORES reporting)."""
    import collections
    def grams(s, n):
        s = " " + s + " "
        return collections.Counter(s[i:i + n] for i in range(len(s) - n + 1))
    r_g, h_g = grams(ref, n), grams(hyp, n)
    common = sum((r_g & h_g).values())
    precision = common / max(sum(h_g.values()), 1)
    recall = common / max(sum(r_g.values()), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


_FLORES_KEYS = (("source", "target"), ("src_txt", "tgt_txt"),
                ("en", "bn"), ("src", "tgt"))


def _flores_pair(rec: dict):
    for src_k, tgt_k in _FLORES_KEYS:
        if src_k in rec and tgt_k in rec:
            return rec[src_k], rec[tgt_k]
    # nested translation.{en,bn} form
    tr = rec.get("translation", {})
    if "en" in tr and "bn" in tr:
        return tr["en"], tr["bn"]
    raise KeyError(f"no en/bn pair found in keys {list(rec)}")


def run_flores(scorer, records: list, k: int = 3, seed: int = 42,
               limit: int | None = None, max_new_tokens: int = 256,
               ckpt: Checkpoint | None = None) -> dict:
    """en->bn few-shot translation, chrF against the reference. Same prompt
    template for every model. ckpt: per-item resume (key "<k>:<seed>:<index>");
    items are independent, so resumed == uninterrupted (the stored "cw" is
    the full-precision chrF used for the mean; per_q shows the rounded one)."""
    pairs_all = [_flores_pair(r) for r in records]
    n_all = len(pairs_all)
    rng = random.Random(seed)
    example_idx = rng.sample(range(n_all), min(k, n_all))  # FULL set
    pairs = pairs_all[:limit] if limit else pairs_all

    def prompt_for(en: str, ex_idx: list) -> str:
        shots = []
        for i in ex_idx:
            src, tgt = pairs_all[i]  # FULL list
            shots.append(f"ইংরেজি: {src}\nবাংলা অনুবাদ: {tgt}")
        return "\n".join(shots) + f"\n\nইংরেজি: {en}\nবাংলা অনুবাদ:"

    per_q, chrf_sum = [], 0.0
    for qi, (en, bn) in enumerate(pairs):
        key = f"{k}:{seed}:{qi}"
        if ckpt and key in ckpt.done:
            done = ckpt.done[key]
            per_q.append(done["rec"])
            chrf_sum += done["cw"]
            continue
        ex = list(example_idx)
        if qi in ex:
            repl = next(i for i in range(n_all) if i != qi and i not in ex)
            ex[ex.index(qi)] = repl
        hyp = scorer.generate(prompt_for(en, ex), max_new_tokens=max_new_tokens)
        # generation can ramble past the translation; score the full output
        c = chrf(bn, hyp.strip())
        chrf_sum += c
        entry = {"index": qi, "chrf": round(c, 4), "hyp": hyp.strip()[:300]}
        per_q.append(entry)
        if ckpt:
            ckpt.append(key, rec=entry, cw=c)
    return {"n": len(pairs), "chrf": chrf_sum / max(len(pairs), 1), "per_question": per_q}


# --------------------------------------------------------------------------
# 4. Wave-5 Bengali tasks: sentiment, NLI, NER, summarization
#    (data pinned under eval/benchmarks/data/, see prep_wave5_data.py).
#    All share the belebele/flores protocol shape: few-shot examples sampled
#    ONCE with a fixed seed (recorded in the result), a question that lands in
#    its own example set is deterministically replaced, and the prompt
#    template is identical for Oblik and both baselines.
# --------------------------------------------------------------------------

def load_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _sample_examples(n_all: int, k: int, seed: int) -> list:
    return random.Random(seed).sample(range(n_all), min(k, n_all))


def _replace_self(example_idx: list, qi: int, n_all: int) -> list:
    ex = list(example_idx)
    if qi in ex:
        repl = next(i for i in range(n_all) if i != qi and i not in ex)
        ex[ex.index(qi)] = repl
    return ex


# --- sentiment (BLUGE-TSC: 0=neutral 1=positive 2=negative) ---------------

_SENT_LABELS = ["নিরপেক্ষ", "ইতিবাচক", "নেতিবাচক"]  # indexed by label id


def sentiment_prompt(text: str) -> str:
    """The ONE prompt template, used for Oblik and both baselines alike."""
    return f"বাক্য: {text}\n\nভাব:"


def sentiment_example(rec: dict) -> str:
    return sentiment_prompt(rec["text"]) + " " + rec["label_word"]


def run_sentiment(scorer, records: list, k: int = 5, seed: int = 42,
                  limit: int | None = None, ckpt: Checkpoint | None = None) -> dict:
    """k-shot 3-way sentiment by answer-token scoring -> accuracy. ckpt:
    per-question resume (key "<task>:<k>:<seed>:<index>")."""
    n_all = len(records)
    example_idx = _sample_examples(n_all, k, seed)
    eval_records = records[:limit] if limit else records
    choices = [f" {w}" for w in _SENT_LABELS]
    per_q = []
    for qi, rec in enumerate(eval_records):
        key = f"sent:{k}:{seed}:{qi}"
        if ckpt and key in ckpt.done:
            per_q.append(ckpt.done[key]["rec"])
            continue
        fewshot = "\n\n".join(sentiment_example(records[i])
                              for i in _replace_self(example_idx, qi, n_all))
        prompt = fewshot + "\n\n" + sentiment_prompt(rec["text"])
        scores = scorer.score(prompt, choices)
        gold = int(rec["label"])
        pred = max(range(len(choices)), key=lambda j: scores[j])
        entry = {"index": qi, "gold": gold, "pred": pred,
                 "correct": int(pred == gold),
                 "scores": [round(s, 4) for s in scores]}
        per_q.append(entry)
        if ckpt:
            ckpt.append(key, rec=entry)
    n = len(eval_records)
    correct = sum(r["correct"] for r in per_q)
    return {"n": n, "accuracy": correct / max(n, 1), "per_question": per_q}


# --- NLI (BLUGE: 0=entailment 1=neutral 2=contradiction) ------------------

_NLI_LABELS = ["অনুমান", "নিরপেক্ষ", "বৈপরীত্য"]  # indexed by label id


def nli_prompt(premise: str, hypothesis: str) -> str:
    return f"বাক্য ১: {premise}\nবাক্য ২: {hypothesis}\n\nসম্পর্ক:"


def nli_example(rec: dict) -> str:
    return nli_prompt(rec["premise"], rec["hypothesis"]) + " " + rec["label_word"]


def run_nli(scorer, records: list, k: int = 5, seed: int = 42,
            limit: int | None = None, ckpt: Checkpoint | None = None) -> dict:
    """k-shot 3-way NLI by answer-token scoring -> accuracy. ckpt: per-item
    resume (key "<task>:<k>:<seed>:<index>")."""
    n_all = len(records)
    example_idx = _sample_examples(n_all, k, seed)
    eval_records = records[:limit] if limit else records
    choices = [f" {w}" for w in _NLI_LABELS]
    per_q = []
    for qi, rec in enumerate(eval_records):
        key = f"nli:{k}:{seed}:{qi}"
        if ckpt and key in ckpt.done:
            per_q.append(ckpt.done[key]["rec"])
            continue
        fewshot = "\n\n".join(nli_example(records[i])
                              for i in _replace_self(example_idx, qi, n_all))
        prompt = fewshot + "\n\n" + nli_prompt(rec["premise"], rec["hypothesis"])
        scores = scorer.score(prompt, choices)
        gold = int(rec["label"])
        pred = max(range(len(choices)), key=lambda j: scores[j])
        entry = {"index": qi, "gold": gold, "pred": pred,
                 "correct": int(pred == gold),
                 "scores": [round(s, 4) for s in scores]}
        per_q.append(entry)
        if ckpt:
            ckpt.append(key, rec=entry)
    n = len(eval_records)
    correct = sum(r["correct"] for r in per_q)
    return {"n": n, "accuracy": correct / max(n, 1), "per_question": per_q}


# --- NER (BLUGE IOB; generation -> entity micro-F1) -----------------------

import re as _re  # noqa: E402  (used by the NER/ROUGE helpers below)

_NER_PUNCT = _re.compile(r"[()।,.;:!?\-–—\"'‘’“”\[\]{}|…·×/]+")


def ner_normalize(s: str) -> str:
    """Strip punctuation, collapse whitespace: makes surface-span matching
    robust to parenthesisation / spacing differences in generated text."""
    return _re.sub(r"\s+", " ", _NER_PUNCT.sub(" ", s)).strip()


def ner_prompt(sentence: str) -> str:
    return f"বাক্য: {sentence}\n\nসত্তা:"


def ner_example(rec: dict) -> str:
    return ner_prompt(rec["sentence"]) + " " + ", ".join(rec["entities"])


def _parse_entities(text: str) -> list:
    out = []
    for part in _re.split(r"[\n,]+", text):
        n = ner_normalize(part)
        if n:
            out.append(n)
    return out


def run_ner(scorer, records: list, k: int = 3, seed: int = 42,
            limit: int | None = None, max_new_tokens: int = 64,
            ckpt: Checkpoint | None = None) -> dict:
    """k-shot few-shot NER by generation; entity-level micro precision /
    recall / F1 over predicted-vs-gold surface spans (normalised set
    comparison). ckpt: per-item resume (key "<task>:<k>:<seed>:<i>:<mnt>")."""
    n_all = len(records)
    example_idx = _sample_examples(n_all, k, seed)
    eval_records = records[:limit] if limit else records
    per_q, tp, fp, fn = [], 0, 0, 0
    for qi, rec in enumerate(eval_records):
        key = f"ner:{k}:{seed}:{qi}:{max_new_tokens}"
        if ckpt and key in ckpt.done:
            d = ckpt.done[key]
            per_q.append(d["rec"])
            tp += d["tp"]; fp += d["fp"]; fn += d["fn"]
            continue
        fewshot = "\n\n".join(ner_example(records[i])
                              for i in _replace_self(example_idx, qi, n_all))
        prompt = fewshot + "\n\n" + ner_prompt(rec["sentence"])
        hyp = scorer.generate(prompt, max_new_tokens=max_new_tokens).strip()
        gold = {ner_normalize(e) for e in rec["entities"] if ner_normalize(e)}
        pred = set(_parse_entities(hyp))
        t, f_, n_ = len(gold & pred), len(pred - gold), len(gold - pred)
        tp += t; fp += f_; fn += n_
        entry = {"index": qi, "gold": sorted(gold), "pred": sorted(pred),
                 "hyp": hyp[:200], "tp": t, "fp": f_, "fn": n_}
        per_q.append(entry)
        if ckpt:
            ckpt.append(key, rec=entry, tp=t, fp=f_, fn=n_)
    prec = tp / max(tp + fp, 1)
    rec_ = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0
    return {"n": len(eval_records), "entity_precision": prec,
            "entity_recall": rec_, "entity_f1": f1, "per_question": per_q}


# --- summarization (XLSum-bn; generation -> ROUGE-L F1) -------------------

def _rouge_l(ref: str, hyp: str, beta: float = 1.2) -> float:
    """ROUGE-L F-measure (word-level LCS, standard beta=1.2). Whitespace
    tokenisation after NFKC normalisation; identical treatment for every
    model's output."""
    import unicodedata
    rw = unicodedata.normalize("NFKC", ref).split()
    hw = unicodedata.normalize("NFKC", hyp).split()
    if not rw or not hw:
        return 0.0
    prev = [0] * (len(hw) + 1)
    for i in range(1, len(rw) + 1):
        cur = [0] * (len(hw) + 1)
        ri = rw[i - 1]
        for j in range(1, len(hw) + 1):
            cur[j] = prev[j - 1] + 1 if ri == hw[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[len(hw)]
    p = lcs / len(hw)
    r = lcs / len(rw)
    if p + r == 0:
        return 0.0
    return (1 + beta * beta) * p * r / (beta * beta * p + r)


def summarization_prompt(article: str) -> str:
    return f"প্রবন্ধ: {article}\n\nসারসংক্ষেপ:"


def summarization_example(rec: dict) -> str:
    return summarization_prompt(rec["article"]) + " " + rec["summary"]


def run_summarization(scorer, records: list, k: int = 3, seed: int = 42,
                      limit: int | None = None, max_new_tokens: int = 128,
                      max_article_chars: int = 1500,
                      ckpt: Checkpoint | None = None) -> dict:
    """k-shot few-shot abstractive summarisation by generation; ROUGE-L F1
    against the reference. Articles are truncated to max_article_chars (same
    cap for every model). ckpt: per-item resume (key "<task>:<k>:<seed>:<i>:"
    "<mnt>:<cap>")."""
    n_all = len(records)
    example_idx = _sample_examples(n_all, k, seed)
    eval_records = records[:limit] if limit else records
    per_q, rouge_sum = [], 0.0
    for qi, rec in enumerate(eval_records):
        key = f"sum:{k}:{seed}:{qi}:{max_new_tokens}:{max_article_chars}"
        if ckpt and key in ckpt.done:
            d = ckpt.done[key]
            per_q.append(d["rec"])
            rouge_sum += d["cw"]
            continue
        fewshot = "\n\n".join(
            summarization_example({**records[i],
                                   "article": records[i]["article"][:max_article_chars]})
            for i in _replace_self(example_idx, qi, n_all))
        prompt = fewshot + "\n\n" + summarization_prompt(rec["article"][:max_article_chars])
        hyp = scorer.generate(prompt, max_new_tokens=max_new_tokens).strip()
        c = _rouge_l(rec["summary"], hyp)
        rouge_sum += c
        entry = {"index": qi, "rouge_l": round(c, 4), "hyp": hyp[:300]}
        per_q.append(entry)
        if ckpt:
            ckpt.append(key, rec=entry, cw=c)
    n = len(eval_records)
    return {"n": n, "rouge_l": rouge_sum / max(n, 1), "per_question": per_q}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="release dir / .pt ckpt / local model dir / HF hub id (baselines)")
    ap.add_argument("--tokenizer", default="tokenizer/oblik-tokenizer")
    ap.add_argument("--task",
                    choices=["val-loss", "belebele", "flores", "qa",
                             "sentiment", "nli", "ner", "summarization"],
                    default="val-loss")
    ap.add_argument("--lang", default="bn")
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--k", type=int, default=None, help="few-shot count (task default)")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="val-loss: evaluate only the first N tokens (CPU-budget "
                         "subsample; pass the SAME N for every model compared)")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="generation tasks (ner/summarization): max tokens to "
                         "generate (task default if omitted)")
    ap.add_argument("--max-article-chars", type=int, default=1500,
                    help="summarization: truncate articles to this many chars")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="first N records (smoke tests)")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args()

    if args.task == "val-loss":
        is_oblik = os.path.exists(args.model)
        ckpt = ckpt_path_for(args.out)
        results = {}
        for lang in (["bn", "en"] if args.lang == "all" else [args.lang]):
            path = args.data or f"data/mixed/val_{lang}.txt"
            if is_oblik:
                loss = val_loss(args.model, args.tokenizer, path, lang,
                                device=args.device, max_tokens=args.max_tokens,
                                ckpt=ckpt)
            else:
                loss = val_loss_hf(args.model, path, device=args.device,
                                   max_tokens=args.max_tokens, lang=lang, ckpt=ckpt)
            ppl = math.exp(loss)
            print(f"{lang}: val_loss={loss:.4f} ppl={ppl:.2f}", flush=True)
            results[lang] = {"val_loss": loss, "ppl": ppl}
        if args.out:
            res = {"model": args.model, "task": "val-loss",
                   "max_tokens": args.max_tokens, "device": args.device,
                   "per_lang": results,
                   "run_ts": __import__("datetime").datetime.now().astimezone()
                   .isoformat(timespec="seconds")}
            _emit(res, args.out)
        return

    if args.task == "belebele":
        k = args.k if args.k is not None else 5
        path = args.data or os.path.join(_repo_root(), "eval", "benchmarks", "data",
                                         "belebele_ben_Beng.jsonl")
        scorer = make_scorer(args.model, device=args.device)
        res = run_belebele(scorer, load_belebele(path), k=k, seed=args.seed,
                           limit=args.limit, ckpt=ckpt_path_for(args.out))
        res.update({"model": args.model, "task": "belebele", "k": k, "seed": args.seed,
                    "scoring": "sum continuation log-prob, no length norm",
                    "limit": args.limit})
        _emit(res, args.out)
        return

    if args.task == "flores":
        k = args.k if args.k is not None else 3
        path = args.data or os.path.join(_repo_root(), "eval", "benchmarks", "data",
                                         "flores_dev_ben.jsonl")
        if not os.path.exists(path):
            sys.exit(f"ERROR: FLORES data not found at {path} (dataset access still gated;"
                     " see eval/benchmarks/README.md)")
        scorer = make_scorer(args.model, device=args.device)
        with open(path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        res = run_flores(scorer, records, k=k, seed=args.seed, limit=args.limit,
                         ckpt=ckpt_path_for(args.out))
        res.update({"model": args.model, "task": "flores", "k": k, "seed": args.seed,
                    "limit": args.limit})
        _emit(res, args.out)
        return

    # Wave-5 Bengali tasks: sentiment / NLI / NER / summarization
    _wave5 = {
        "sentiment": ("sentiment_bn.jsonl", 5),
        "nli": ("nli_bn.jsonl", 5),
        "ner": ("ner_bn.jsonl", 3),
        "summarization": ("summarization_bn.jsonl", 3),
    }
    if args.task in _wave5:
        fname, default_k = _wave5[args.task]
        path = args.data or os.path.join(_repo_root(), "eval", "benchmarks", "data", fname)
        if not os.path.exists(path):
            sys.exit(f"ERROR: data not found at {path} — run "
                     "eval/benchmarks/prep_wave5_data.py first.")
        k = args.k if args.k is not None else default_k
        records = load_jsonl(path)
        scorer = make_scorer(args.model, device=args.device)
        ckpt = ckpt_path_for(args.out)
        if args.task == "sentiment":
            res = run_sentiment(scorer, records, k=k, seed=args.seed,
                                limit=args.limit, ckpt=ckpt)
        elif args.task == "nli":
            res = run_nli(scorer, records, k=k, seed=args.seed,
                          limit=args.limit, ckpt=ckpt)
        elif args.task == "ner":
            mnt = args.max_new_tokens if args.max_new_tokens is not None else 64
            res = run_ner(scorer, records, k=k, seed=args.seed, limit=args.limit,
                          max_new_tokens=mnt, ckpt=ckpt)
        else:  # summarization
            mnt = args.max_new_tokens if args.max_new_tokens is not None else 128
            res = run_summarization(scorer, records, k=k, seed=args.seed,
                                    limit=args.limit, max_new_tokens=mnt,
                                    max_article_chars=args.max_article_chars,
                                    ckpt=ckpt)
        res.update({"model": args.model, "task": args.task, "k": k, "seed": args.seed,
                    "dataset": os.path.relpath(path, _repo_root()),
                    "limit": args.limit,
                    "run_ts": __import__("datetime").datetime.now().astimezone()
                    .isoformat(timespec="seconds")})
        _emit(res, args.out)
        return

    # qa
    sys.exit("qa: run eval/benchmarks/qa_bn.py (custom ~200 Qs; EM + judge model)")


def _emit(res: dict, out_path: str | None):
    summary = {k: v for k, v in res.items() if k != "per_question"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"[harness] results written to {out_path}")


if __name__ == "__main__":
    main()