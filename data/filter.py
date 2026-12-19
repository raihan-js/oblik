"""Oblik data pipeline — stage 2: filter.

Quality gates (per spec §5):
- Bengali target: Bangla Unicode ratio (U+0980-U+09FF) >= --min-bn-ratio
- Language ID: optional CLD3/lingua pass (skipped by default — script-ratio is
  the cheap, dependency-free filter that works for Bangla because Bangla script
  is nearly unique to Bengali)
- Heuristics: line-length distribution, stopword presence, punctuation density,
  boilerplate stripping (repeated header/footer lines)

Usage:
    python data/filter.py --in data/raw/cc_bn_x.txt --out data/filtered/bn/ \
        --lang bn --min-bn-ratio 0.30
    python data/filter.py --in data/raw/cc_en_x.txt --out data/filtered/en/ --lang en
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata

BN_STOPWORDS = {
    "এবং", "এর", "এটি", "থেকে", "সঙ্গে", "করে", "হয়", "কিন্তু", "যে", "জন্য",
    "এই", "তা", "ও", "একটি", "ছিল", "আছে", "না", "নিয়ে", "দিয়ে", "হয়ে",
    "ইত্যাদি", "অথবা", "যেমন", "প্রতি", "সম্পর্কে", "পরে", "সাথে", "করা",
}
EN_STOPWORDS = {"the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "was", "on", "be"}

BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*(cookies?|privacy policy|terms of (use|service)|all rights reserved)\b", re.I),
    re.compile(r"^\s*(share|tweet|facebook|twitter|whatsapp)\s*(this|button)?\s*$", re.I),
    re.compile(r"^\s*[\W\d_]{0,3}\s*$"),  # near-empty lines
]


def bangla_ratio(text: str) -> float:
    total = sum(1 for c in text if unicodedata.category(c)[0] in "LN")
    if total == 0:
        return 0.0
    bn = sum(1 for c in text if "\u0980" <= c <= "\u09ff")
    return bn / total


def latin_ratio(text: str) -> float:
    """Latin letters / all letters. Catches CJK/kana/etc. spam mislabeled 'eng'
    by CC langid (measured 2026-12-19: 3-13% CJK per segment, chat-room spam
    family). ASCII + Latin Ext-A/B + Latin Ext-Add ranges cover real English.
    Numerator is restricted to category-L letters so the ratio is <= 1.0
    (emoji-mojibake chars like U+2021 are not letters and must not inflate it)."""
    total = sum(1 for c in text if unicodedata.category(c)[0] in "LN")
    if total == 0:
        return 0.0
    latin = sum(1 for c in text
                if unicodedata.category(c)[0] == "L"
                and ("\u0041" <= c <= "\u024f" or "\u1e00" <= c <= "\u1eff"))
    return latin / total


# Mojibake signatures (UTF-8 bytes misdecoded as CP1251/CP1252/Latin-1):
#   â€  family (smart quotes/dashes), Ð/Ñ + CP1251 high chars (Cyrillic),
#   Ã/Â + high chars (accented Latin). Measured 2026-12-19 on filtered CC-en:
#   distribution is bimodal (p99 = 0.000%, p99.9 = 1.1%, max 45.6%) — only
#   genuinely broken docs carry these, so a 2%-of-letters gate is safe.
MOJI_RE = re.compile(
    r"â€"
    r"|Ð[\u0080-\u00bf\u2018\u2019\u201c\u201d\u00a0-\u00ff\u2013\u2014]"
    r"|Ñ[\u0080-\u00bf\u2018-\u201d]"
    r"|Ã[\u0080-\u00bf\u2013\u2014\u2018-\u201d]"
    r"|Â[\u0080-\u00bf]"
)


def moji_letter_frac(text: str) -> float:
    """Mojibake-signature hits as % of letters."""
    letters = sum(1 for c in text if c.isalpha())
    if letters == 0:
        return 0.0
    return len(MOJI_RE.findall(text)) / letters * 100.0


def stopword_hits(text: str, lang: str) -> float:
    # NB: \w+ is wrong for Bengali — vowel signs (matras) are Unicode Mn marks
    # and \w does not match them, fragmenting words into single consonants
    # (measured 2026-12-19: stopword_frac median 0.000, 41% false rejections).
    # Bengali/English words are whitespace-delimited: split, then trim punctuation.
    words = [w for w in (re.sub(r"^\W+|\W+$", "", x) for x in text.lower().split()) if w]
    if not words:
        return 0.0
    stops = BN_STOPWORDS if lang == "bn" else EN_STOPWORDS
    return sum(1 for w in words if w in stops) / len(words)


def strip_boilerplate(text: str) -> str:
    lines = [l for l in text.splitlines() if not any(p.match(l) for p in BOILERPLATE_PATTERNS)]
    text = "\n".join(lines)
    # empty ()/[] left by stripped templates (observed in bnwiki output)
    return re.sub(r"\(\s*\)|\[\s*\]", "", text)


def heuristic_ok(text: str, lang: str) -> tuple[bool, dict]:
    stats = {}
    if len(text) < 200:
        return False, {"reason": "too_short"}
    lines = text.splitlines()
    # wall-of-text detector: a single >3000-char line means concatenated page
    # dump. (Previous long-line-fraction gate rejected 33% of normal Bengali
    # articles — headline line + one long paragraph line is standard structure,
    # measured 2026-12-19.)
    if lines and max(len(l) for l in lines) > 3000:
        return False, {"reason": "concatenated_dump"}
    sw = stopword_hits(text, lang)
    stats["stopword_frac"] = sw
    # The stopword gate is a prose-quality signal; code files legitimately
    # contain ~zero English stopwords (measured 2026-12-19 on The Stack python
    # shard 0: 6271 false rejections at stopword_frac=0.0000). Skip it for code.
    if lang != "code" and sw < 0.01:
        return False, {**stats, "reason": "no_stopwords"}
    punct = sum(1 for c in text if c in ".,;:!?।,؟")
    stats["punct_per_1k"] = punct / max(len(text), 1) * 1000
    if stats["punct_per_1k"] < 0.5:
        return False, {**stats, "reason": "no_punctuation"}
    return True, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="input .txt (documents separated by blank lines)")
    ap.add_argument("--out", dest="out", required=True, help="output directory")
    ap.add_argument("--lang", choices=["bn", "en", "code"], required=True,
                    help="'code' keeps script/mojibake/structure gates but skips "
                         "the English-stopword gate (code files contain ~zero "
                         "prose stopwords — measured 6271 false rejections on "
                         "The Stack python shard 0, 2026-12-19)")
    ap.add_argument("--min-bn-ratio", type=float, default=0.30, help="for --lang bn only")
    ap.add_argument("--report", action="store_true", help="write filter_report.json alongside output")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.inp, encoding="utf-8", errors="replace") as f:
        raw = f.read()
    docs = [d.strip() for d in raw.split("\n\n") if d.strip()]

    kept, rejected = 0, {"too_short": 0, "script_ratio": 0, "mojibake": 0,
                         "boilerplate": 0, "heuristic": 0}
    out_parts = []
    for doc in docs:
        doc = strip_boilerplate(doc)
        if len(doc) < 200:
            rejected["too_short"] += 1
            continue
        if args.lang == "bn":
            r = bangla_ratio(doc)
            if r < args.min_bn_ratio:
                rejected["script_ratio"] += 1
                continue
        else:
            r = latin_ratio(doc)
            if r < 0.50:
                rejected["script_ratio"] += 1
                continue
            if moji_letter_frac(doc) > 2.0:
                rejected["mojibake"] += 1
                continue
        ok, _ = heuristic_ok(doc, args.lang)
        if not ok:
            rejected["heuristic"] += 1
            continue
        kept += 1
        out_parts.append(doc)
        if kept % 10000 == 0:
            print(f"  ...kept {kept}", file=sys.stderr)

    out_path = os.path.join(args.out, os.path.basename(args.inp).replace(".txt", ".filtered.txt"))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(out_parts))

    if args.report:
        report = {"input": args.inp, "output": out_path, "lang": args.lang,
                  "input_docs": len(docs), "kept": kept, "rejected": rejected}
        with open(os.path.join(args.out, "filter_report.json"), "a") as f:
            f.write(json.dumps(report) + "\n")
    print(f"{args.lang}: kept {kept}/{len(docs)} -> {out_path}")


if __name__ == "__main__":
    main()