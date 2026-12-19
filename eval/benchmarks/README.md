# Benchmark scripts — protocol fixed in spec §7

The harness (`eval/harness.py`) implements val-loss and chrF. These loaders
are wired at eval time against the pinned dataset versions:

| Script | Dataset | Protocol | Metric |
|---|---|---|---|
| `belebele_bn.py` | Facebook Belebele, bn subset | few-shot MC (k=5), answer-token scoring | accuracy |
| `flores_bn.py` | FLORES-200 dev/bn | few-shot translation (k=3), en→bn prompt | chrF |
| `qa_bn.py` | custom ~200 Qs (see `qa_bn_questions.jsonl`) | exact-match + judge model | EM / judge score |

Rules:
- Identical harness + prompt template for Oblik **and** both baselines
  (SmolLM2-360M base, Qwen3-0.6B base). No per-model tuning.
- Few-shot examples sampled with a fixed seed, recorded in the results file.
- Results go to `eval/results/<date>-<model>.json`; MODEL_CARD.md table is
  filled from those files only (no invented numbers).

Success bar (est., to be confirmed by the eval run):
- Beat SmolLM2-360M base on the Bengali subset.
- Within 10% relative of Qwen3-0.6B base on the aggregate score.