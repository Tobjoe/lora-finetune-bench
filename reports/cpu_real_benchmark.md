# Benchmark — real CPU run (measured)

> **These numbers are MEASURED on CPU (this run)** — no stub, no fabrication.
> Hardware: arm64 CPU (Darwin 25.5.0), no CUDA GPU · Date: 2026-07-21
> Dataset: German 6-intent support tickets · train n=204 · test n=48 · 6 intents

| Condition | Accuracy | Macro-F1 | N | Train time |
|---|---|---|---|---|
| Zero-shot NLI (no training) | 0.583 | 0.546 | 48 | - |
| TF-IDF + LogReg baseline (sklearn) | 1.000 | 1.000 | 48 | 0.0s |
| distilbert-multilingual fine-tuned | 1.000 | 1.000 | 48 | 15.8s |

**Notes:** TF-IDF (char_wb 2-5grams) + logistic regression baseline. distilbert-base-multilingual-cased fine-tuned 4 epochs on CPU in 16s. Zero-shot NLI baseline (mDeBERTa-v3 XNLI, no training) included.
