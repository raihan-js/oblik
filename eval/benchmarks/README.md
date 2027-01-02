# Benchmark scripts — protocol fixed in spec §7

The harness (`eval/harness.py`) implements every task below. These loaders are
wired at eval time against the pinned dataset versions:

| Script | Dataset | Protocol | Metric |
|---|---|---|---|
| `belebele_bn.py` | Facebook Belebele, bn subset | few-shot MC (k=5), answer-token scoring | accuracy |
| `flores_bn.py` | FLORES-200 dev/bn | few-shot translation (k=3), en→bn prompt | chrF |
| `qa_bn.py` | custom ~200 Qs (see `qa_bn_questions.jsonl`) | exact-match + judge model | EM / judge score |
| `sentiment_bn.py` | BLUGE bengali-sentiment, test (400) | few-shot 3-way (k=5), answer-token scoring | accuracy |
| `nli_bn.py` | BLUGE bengali-nli, test (400) | few-shot 3-way (k=5), answer-token scoring | accuracy |
| `ner_bn.py` | BLUGE bengali-ner, test (250) | few-shot extraction (k=3), generation | entity micro P/R/F1 |
| `summarization_bn.py` | XLSum bengali v2.0, test (200) | few-shot abstractive (k=3), generation | ROUGE-L F1 |

Rules:
- Identical harness + prompt template for Oblik **and** both baselines
  (SmolLM2-360M base, Qwen3-0.6B base). No per-model tuning.
- Few-shot examples sampled with a fixed seed (42), recorded in the results
  file; a question that lands in its own example set is replaced.
- Results go to `eval/results/<date>-<model>-<task>.json`; MODEL_CARD.md tables
  are filled from those files only (no invented numbers).
- Every task checkpoints per item (`eval/results/ckpt/`), so an interrupted run
  resumes instead of restarting (deterministic items => resumed results are
  identical to an uninterrupted run).

## Wave 5 — fixed QA judge + four new Bengali tasks

**The v1 QA judge was broken.** Its default ollama tag 404'd, so every judge
call errored and `judge_accuracy` collapsed to 0.0–4.2% — a dead judge, not a
dead model. The v2 judge fixes this:

- Default tag `qwen4-35b-a3b-abliterated-en:latest` (an installed tag; check
  `ollama list`).
- The verdict is parsed only from `CORRECT | WRONG | RIGHT | INCORRECT` near the
  head of the reply. YES/NO are deliberately excluded — the ordinary word "no"
  appears in prose and false-positived.
- An unparseable reply or a judge error yields `verdict=None`, which is
  **excluded** from the `judge_accuracy` denominator and counted under
  `judge_errors`, so a dead judge can no longer silently drag the score toward
  0. Each per-question record keeps the raw `judge_reason` for spot-checks.
- `--rejudge` reuses the checkpointed (deterministic) generations and re-runs
  only the judge, so fixing the judge never re-pays for generation.
- Judge calls are serialised across the three eval lanes with a file lock
  (`eval/benchmarks/results/.judge.lock`). The 35B judge is a single GPU
  resource; concurrent calls from all lanes made it queue on the server's two
  slots and time out (~60% of verdicts timed out). Serialised, it answers in
  ~2 s and errors approach 0. The judge timeout is 60 s to bound lock-hold time.

**The four new tasks** (sentiment, NLI, NER, summarisation) follow the same
harness, prompt-template, seed-42 few-shot and per-item checkpointing rules as
belebele/flores. Sentiment and NLI are answer-token *scoring* (fast); NER and
summarisation are *generation* tasks. Label semantics: sentiment
0=neutral/1=positive/2=negative; NLI 0=entailment/1=neutral/2=contradiction;
NER is IOB over PER/ORG/LOC/OBJ. Summarisation articles are truncated to 1500
chars (same cap for every model) and scored with word-level ROUGE-L F1
(β=1.2).

Data subsets are pinned under `eval/benchmarks/data/` and rebuilt
reproducibly with `prep_wave5_data.py`; `wave5_provenance.json` records each
source dataset, split and seed.

**GEC gap (honest note).** Grammatical-error correction was considered as a
fifth task and dropped: no free, clean Bengali GEC dataset could be pinned (8
Hugging Face search variants came up empty). Rather than ship a noisy proxy it
is documented as a gap; revisit if a clean set appears.

Success bar (est., to be confirmed by the eval run):
- Beat SmolLM2-360M base on the Bengali subset.
- Within 10% relative of Qwen3-0.6B base on the aggregate score.