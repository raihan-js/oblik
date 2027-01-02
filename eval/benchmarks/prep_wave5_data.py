#!/usr/bin/env python3
"""Build the pinned Wave-5 eval subsets (sentiment / NLI / NER / summarization).

Each benchmark is a deterministic subsample of a free, ungated upstream
dataset, written as JSONL under eval/benchmarks/data/ so a third party can
reproduce the suite from the repo alone. Upstream provenance (dataset id,
split, fetch date) is printed and recorded in data/SOURCE.md.

Sources
  sentiment      nahid-hub/BLUGE-bengali-sentiment-classification  (CC-BY-4.0)
  nli            nahid-hub/BLUGE-bengali-nli                       (CC-BY-4.0)
  ner            nahid-hub/BLUGE-bengali-ner                       (CC-BY-4.0)
  summarization  csebuetnlp/xlsum, bengali v2.0                    (CC-BY-NC-SA-4.0)

Label / tag semantics (from the upstream READMEs):
  sentiment  0=neutral  1=positive  2=negative
  nli        0=entailment  1=neutral  2=contradiction
  ner        IOB, 9 tags: 0=O 1=B-PER 2=I-PER 3=B-ORG 4=I-ORG
                    5=B-LOC 6=I-LOC 7=B-OBJ 8=I-OBJ

Usage:
    python eval/benchmarks/prep_wave5_data.py            # build all subsets
    python eval/benchmarks/prep_wave5_data.py --sizes sentiment_bn=400 ...
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# Default evaluation-subset sizes (fixed, committed; the full upstream set stays
# available for anyone who wants to scale up).
DEFAULT_SIZES = {
    "sentiment_bn": 400,
    "nli_bn": 400,
    "ner_bn": 250,
    "summarization_bn": 200,
}
SEED = 42

# Bengali answer words for the classification tasks (answer-token scoring).
SENTIMENT_WORDS = {0: "নিরপেক্ষ", 1: "ইতিবাচক", 2: "নেতিবাচক"}
NLI_WORDS = {0: "অনুমান", 1: "নিরপেক্ষ", 2: "বৈপরীত্য"}
NER_TAG_NAMES = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG",
                 5: "B-LOC", 6: "I-LOC", 7: "B-OBJ", 8: "I-OBJ"}


def _today() -> str:
    return datetime.date.today().isoformat()


def _subsample(records: list, n: int, seed: int = SEED) -> list:
    """Deterministic subsample; returns a list (shuffled-free, seed-stable)."""
    if n >= len(records):
        return list(records)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(records)), n))
    return [records[i] for i in idx]


# --------------------------------------------------------------------------
# BLUGE tasks (sentiment / NLI / NER)
# --------------------------------------------------------------------------

def load_bluge(dataset_id: str, split: str):
    from datasets import load_dataset
    return load_dataset(dataset_id, split=split)


def build_sentiment(n: int):
    test = load_bluge("nahid-hub/BLUGE-bengali-sentiment-classification", "test")
    recs = []
    for row in test:
        recs.append({"text": row["text"], "label": int(row["label"]),
                     "label_word": SENTIMENT_WORDS[int(row["label"])]})
    sub = _subsample(recs, n)
    return sub, "nahid-hub/BLUGE-bengali-sentiment-classification", "test"


def build_nli(n: int):
    test = load_bluge("nahid-hub/BLUGE-bengali-nli", "test")
    recs = []
    for row in test:
        recs.append({"premise": row["premise"], "hypothesis": row["hypothesis"],
                     "label": int(row["label"]), "label_word": NLI_WORDS[int(row["label"])]})
    sub = _subsample(recs, n)
    return sub, "nahid-hub/BLUGE-bengali-nli", "test"


def _iob_entities(tokens: list, tags: list) -> list:
    """Maximal B-..(I-..)* spans -> surface strings (space-joined tokens)."""
    entities, cur = [], []
    for tok, tag in zip(tokens, tags):
        t = NER_TAG_NAMES[tag]
        if t.startswith("B-"):
            if cur:
                entities.append(" ".join(cur))
            cur = [tok]
        elif t.startswith("I-") and cur:
            cur.append(tok)
        else:  # O or a B/I mismatch: close any open span
            if cur:
                entities.append(" ".join(cur))
                cur = []
    if cur:
        entities.append(" ".join(cur))
    return entities


def build_ner(n: int):
    test = load_bluge("nahid-hub/BLUGE-bengali-ner", "test")
    recs = []
    for row in test:
        tokens = list(row["tokens"])
        tags = [int(t) for t in row["ner_tags"]]
        recs.append({"sentence": " ".join(tokens), "tokens": tokens,
                     "ner_tags": tags, "entities": _iob_entities(tokens, tags)})
    # keep only sentences that actually contain an entity (a benchmark on
    # entity extraction should not be diluted by empty-answer sentences)
    recs = [r for r in recs if r["entities"]]
    sub = _subsample(recs, n)
    return sub, "nahid-hub/BLUGE-bengali-ner", "test"


# --------------------------------------------------------------------------
# XLSum Bengali (summarization)
# --------------------------------------------------------------------------

XLSUM_URL = ("https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/"
             "data/bengali_XLSum_v2.0.tar.bz2")


def _xlsum_extract(cache_dir: str) -> str:
    """Ensure bengali_XLSum_v2.0 is extracted; return the directory path."""
    os.makedirs(cache_dir, exist_ok=True)
    if os.path.exists(os.path.join(cache_dir, "bengali_test.jsonl")):
        return cache_dir
    tar_path = os.path.join(cache_dir, "bengali_XLSum_v2.0.tar.bz2")
    if not os.path.exists(tar_path):
        print(f"[prep] downloading {XLSUM_URL}", flush=True)
        subprocess.run(["curl", "-sL", XLSUM_URL, "-o", tar_path], check=True)
    subprocess.run(["tar", "xjf", tar_path, "-C", cache_dir], check=True)
    return cache_dir


def build_summarization(n: int):
    cache = _xlsum_extract(os.path.join(os.path.dirname(DATA_DIR), ".cache", "xlsum_bn"))
    recs = []
    with open(os.path.join(cache, "bengali_test.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text, summary = row.get("text", ""), row.get("summary", "")
            if text and summary:
                recs.append({"article": text, "summary": summary})
    sub = _subsample(recs, n)
    return sub, "csebuetnlp/xlsum (bengali v2.0)", "test"


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

BUILDERS = {
    "sentiment_bn": (build_sentiment, "sentiment"),
    "nli_bn": (build_nli, "nli"),
    "ner_bn": (build_ner, "ner"),
    "summarization_bn": (build_summarization, "summarization"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="*", default=None,
                    help="override sizes, e.g. sentiment_bn=400 ner_bn=250")
    ap.add_argument("--only", nargs="*", default=None,
                    help="build only these subsets (default: all)")
    args = ap.parse_args()

    sizes = dict(DEFAULT_SIZES)
    for spec in (args.sizes or []):
        k, v = spec.split("=")
        sizes[k] = int(v)

    os.makedirs(DATA_DIR, exist_ok=True)
    provenance = []
    targets = args.only or list(BUILDERS)
    for name in targets:
        builder, _ = BUILDERS[name]
        n = sizes[name]
        print(f"[prep] building {name} (n={n})", flush=True)
        sub, source, split = builder(n)
        out = os.path.join(DATA_DIR, f"{name}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in sub:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[prep] wrote {len(sub)} records -> {out}  (source={source} split={split})",
              flush=True)
        provenance.append({"file": f"{name}.jsonl", "n": len(sub), "source": source,
                           "split": split, "seed": SEED, "fetched": _today()})

    prov_path = os.path.join(DATA_DIR, "wave5_provenance.json")
    existing = []
    if os.path.exists(prov_path):
        with open(prov_path, encoding="utf-8") as f:
            existing = json.load(f)
    by_file = {p["file"]: p for p in existing}
    for p in provenance:
        by_file[p["file"]] = p
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(list(by_file.values()), f, ensure_ascii=False, indent=2)
    print(f"[prep] provenance -> {prov_path}", flush=True)


if __name__ == "__main__":
    main()