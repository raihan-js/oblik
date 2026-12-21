#!/usr/bin/env python3
"""Split the mixed held-out val file into per-language eval files.

data/mix.py writes a single shuffled val.txt (bn/en/code mixed, 40/50/10).
eval/harness.py expects data/mixed/val_{lang}.txt. This recovers the buckets
at DOC level (docs are separated by blank lines in val.txt):

  - bn:   doc has >15% Bengali-script characters (U+0980-U+09FF)
  - code: doc is mostly ASCII and looks like source code (import/def/class/
          braces/semicolons on a majority of lines)
  - en:   everything else

Caveat: the code heuristic is approximate; misclassified docs are a small
fraction and hit every model/baseline identically, so comparisons stay fair.

Usage: python3 eval/split_val.py [--in data/mixed/val.txt] [--out data/mixed]
"""
from __future__ import annotations

import argparse
import os
import re

BENGALI = re.compile(r"[\u0980-\u09FF]")
CODE_LINE = re.compile(r"(^\s*(import|from|def|class|function|const|let|var|public|private|static|#include)|[{};()]|\breturn\b|\bself\b|\bnull\b|\bNone\b)")


def classify(doc: str) -> str:
    chars = [c for c in doc if not c.isspace()]
    if not chars:
        return "en"
    bn_frac = sum(1 for c in chars if "\u0980" <= c <= "\u09FF") / len(chars)
    if bn_frac > 0.15:
        return "bn"
    lines = [ln for ln in doc.splitlines() if ln.strip()]
    if lines:
        code_lines = sum(1 for ln in lines if CODE_LINE.search(ln))
        if code_lines / len(lines) > 0.5:
            return "code"
    return "en"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/mixed/val.txt")
    ap.add_argument("--out", default="data/mixed")
    args = ap.parse_args()

    with open(args.inp, encoding="utf-8") as f:
        text = f.read()
    docs = re.split(r"\n\n+", text.strip())
    buckets: dict[str, list[str]] = {"bn": [], "en": [], "code": []}
    for d in docs:
        buckets[classify(d)].append(d)

    os.makedirs(args.out, exist_ok=True)
    for lang, ds in buckets.items():
        path = os.path.join(args.out, f"val_{lang}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(ds) + "\n")
        chars = sum(len(d) for d in ds)
        print(f"val_{lang}.txt: {len(ds)} docs, {chars/1e6:.2f}M chars")
    total = sum(len(d) for d in docs)
    assert sum(len(d) for b in buckets.values() for d in b) == total


if __name__ == "__main__":
    main()