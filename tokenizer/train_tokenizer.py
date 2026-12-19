"""Oblik tokenizer trainer — BPE, vocab 65536 (spec §4).

Trains on a Bengali-heavy sampling of the mixed corpus (the gate below can
force a re-run with more Bengali). Enforces the Phase-0 quality gate:
    Bengali tokens-per-word <= 2.2   AND   English tokens-per-word <= 1.5
on held-out text. English words count numbers (standard TPW convention;
see EN_WORD note below). Fails loudly if the gate is not met.

Usage:
    python tokenizer/train_tokenizer.py --train data/mixed/train.txt \
        --val data/mixed/val.txt --out tokenizer/oblik-tokenizer

Requires: pip install tokenizers
"""

from __future__ import annotations

import argparse
import os
import re
import sys

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, normalizers

BN_RE = re.compile(r"[\u0980-\u09ff]")
# Maximal Bengali-script runs = one Bengali word. NB: allowing \s inside the
# match (as the first version did) counts a whole sentence as one word and
# inflates tokens/word ~10x — the gate would fail on every tokenizer.
BN_WORD = re.compile(r"[\u0980-\u09ff]+")
# Standard TPW convention: numbers count as words. The v1 letters-only regex
# ([A-Za-z]+) left digit-tokens uncounted, inflating TPW ~6% on number-heavy
# web text (measured 2026-12-19: 32K vocab val bucket 1.760 letters-only vs
# 1.656 with numbers; 64K vocab: 1.588 vs 1.494).
EN_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")

BN_TPW_GATE = 2.2
EN_TPW_GATE = 1.5


def count_words(text: str, lang: str) -> int:
    if lang == "bn":
        return len(BN_WORD.findall(text))
    return len(EN_WORD.findall(text))


def tokens_per_word(tokenizer: Tokenizer, text: str, lang: str) -> float:
    words = count_words(text, lang)
    if words == 0:
        return float("inf")
    return len(tokenizer.encode(text, add_special_tokens=False).ids) / words


def split_lang(text: str) -> tuple[str, str]:
    """Crude sentence-level split into Bengali-ish and English-ish buckets."""
    bn, en = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        bn_chars = len(BN_RE.findall(line))
        if bn_chars > len(line) * 0.3:
            bn.append(line)
        else:
            en.append(line)
    return "\n".join(bn), "\n".join(en)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="tokenizer/oblik-tokenizer")
    ap.add_argument("--vocab-size", type=int, default=65536)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--bn-reweight", type=int, default=1,
                    help="repeat Bengali lines N times (raise if gate fails on Bengali)")
    ap.add_argument("--en-reweight", type=int, default=1,
                    help="repeat English lines N times (raise if gate fails on "
                         "English; 2026-12-20: 150MB sample gave en 1.507 > 1.5 "
                         "with bn 1.435 << 2.2, so en side needs the merge budget)")
    args = ap.parse_args()

    with open(args.train, encoding="utf-8", errors="replace") as f:
        train_text = f.read()
    with open(args.val, encoding="utf-8", errors="replace") as f:
        val_text = f.read()

    bn_text, en_text = split_lang(train_text)
    if args.bn_reweight > 1:
        bn_text = "\n".join(bn_text.splitlines() * args.bn_reweight)
    if args.en_reweight > 1:
        en_text = "\n".join(en_text.splitlines() * args.en_reweight)
    print(f"train text: {len(bn_text)/1e6:.1f}M chars Bengali, {len(en_text)/1e6:.1f}M chars English")

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    # Whitespace + punctuation pre-tokenization handles both scripts well;
    # Bangla has no word boundaries, so BPE merges must do the work.
    # NB: tokenizers 1.0.0 removed `trainers` from the top-level import and
    # renamed BertWordPieceTokenizer -> BertPreTokenizer (verified 2026-12-19
    # on 0.23.3). Pinned to tokenizers<1.0 in the scratch venv.
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        show_progress=True,
    )
    # Tokenizer.train() takes file paths, not raw strings; stream via iterator.
    tok.train_from_iterator([bn_text, en_text], trainer)

    os.makedirs(args.out, exist_ok=True)
    tok.save(os.path.join(args.out, "tokenizer.json"))

    # ---- Phase-0 quality gate on held-out text ----
    val_bn, val_en = split_lang(val_text)
    bn_tpw = tokens_per_word(tok, val_bn, "bn")
    en_tpw = tokens_per_word(tok, val_en, "en")
    print(f"GATE: Bengali tokens/word = {bn_tpw:.3f} (limit {BN_TPW_GATE})")
    print(f"GATE: English tokens/word = {en_tpw:.3f} (limit {EN_TPW_GATE})")

    ok = bn_tpw <= BN_TPW_GATE and en_tpw <= EN_TPW_GATE
    if not ok:
        print("GATE FAILED — retrain with more reweighting on the failing side:",
              file=sys.stderr)
        if bn_tpw > BN_TPW_GATE:
            print("  python tokenizer/train_tokenizer.py ... --bn-reweight 3",
                  file=sys.stderr)
        if en_tpw > EN_TPW_GATE:
            print("  python tokenizer/train_tokenizer.py ... --en-reweight 2",
                  file=sys.stderr)
        sys.exit(1)
    print("GATE PASSED — tokenizer saved to", args.out)


if __name__ == "__main__":
    main()