# lora-finetune-bench

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-4C72B0?style=flat-square)
![Tests](https://img.shields.io/badge/tests-45%20passing-4C72B0?style=flat-square)
![Coverage](https://img.shields.io/badge/coverage-98%25-4C72B0?style=flat-square)
![LoRA](https://img.shields.io/badge/LoRA-PEFT-DD8452?style=flat-square)
![Benchmark](https://img.shields.io/badge/benchmark-illustrative%20(GPU%20run%20pending)-B22222?style=flat-square)
[![CPU benchmark](https://img.shields.io/badge/CPU%20benchmark-measured-2E7D32?style=flat-square)](#benchmark--real-cpu-run-measured)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tobjoe/lora-finetune-bench/blob/main/colab_gpu_run.ipynb)

A LoRA fine-tuning pipeline for a small open LLM, benchmarked rigorously against the
**base model** and a **prompting baseline** on a concrete task:
**intent classification of short German support tickets** ("ticket triage").

The engineering story this project makes: *for a narrow, high-volume classification
task, fine-tuning a tiny open model (0.5B) can beat prompting a big hosted model —
while being drastically cheaper and faster to serve.*

> ⚠️ **Honesty note (read this first).** There are **two** benchmark tracks here, kept
> strictly separate:
>
> 1. **Real CPU run (measured).** A genuine, feasible-on-a-laptop comparison —
>    zero-shot NLI vs. sklearn TF-IDF+LogReg vs. a fine-tuned distilbert encoder — with
>    numbers **actually measured on this CPU** (see
>    [Benchmark — real CPU run](#benchmark--real-cpu-run-measured)). No fabrication.
> 2. **LoRA GPU run (pending / stub).** The Qwen2.5-0.5B LoRA numbers in
>    `reports/benchmark.md` are an **offline deterministic stub**, labeled ILLUSTRATIVE
>    everywhere, until someone runs the one-click Colab on a GPU
>    ([Full GPU benchmark](#full-gpu-benchmark)). The *harness* is fully real and tested;
>    only those LoRA predictions are stubbed. Nothing here fabricates GPU results.

---

## Why fine-tune a small model instead of just prompting a big one?

| | Prompt a large hosted model | Fine-tune a small open model (this project) |
|---|---|---|
| Per-ticket cost | High (per-token API billing) | ~Free after training (on-box) |
| Latency | Network + large decode (~1s) | On-box 0.5B decode (~40ms) |
| Data privacy | Tickets leave your infra | Stays on your infra |
| Task accuracy | Good, but generic | Can exceed prompting on the *specific* label space |
| Ops complexity | Trivial | Needs a training + eval pipeline (this repo) |

For a support desk handling tens of thousands of tickets per month over a **fixed set
of 6 intents**, the small fine-tuned model is the better long-run tradeoff. This repo
builds the pipeline to prove or disprove that with real numbers.

## Pipeline

```mermaid
flowchart LR
    A[Deterministic dataset<br/>generator] --> B[Stratified split<br/>train / val / test]
    B --> C1[Chat/SFT format]
    B --> C2[Classification format]
    C1 --> D[LoRA SFT<br/>Qwen2.5-0.5B + peft]
    D --> E[LoRA adapter]
    C2 --> F[Eval harness]
    E --> F
    F --> G1[Base zero-shot]
    F --> G2[Base few-shot]
    F --> G3[LoRA fine-tuned]
    G1 & G2 & G3 --> H[Benchmark report<br/>MD + JSON]
```

## Dataset

Synthetic but realistic German support tickets, generated **deterministically** (seeded,
no wall-clock randomness) so the whole thing is reproducible.

- **6 intents:** `rechnung`, `technisches_problem`, `kuendigung`, `lieferung`,
  `konto_zugang`, `produkt_frage`.
- **~300 tickets**, balanced across intents, split stratified into train/val/test.
- Written as real JSONL under `data/` in three shapes per split:
  - `*.jsonl` — raw `{id, text, intent}`
  - `*.chat.jsonl` — instruction/chat format for SFT (`messages` with system/user/assistant)
  - `*.cls.jsonl` — flat `{prompt, text, label}` for the eval harness

Regenerate:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/lora-bench build-data          # writes data/
```

## Benchmark (illustrative)

> **⚠️ These numbers are ILLUSTRATIVE — produced by a deterministic stub predictor, NOT a real GPU training run. Do not cite them as measured results.** The harness (dataset, metrics, eval loop, report) is fully real and tested; only the model predictions are stubbed until the training runs on a GPU.

![Benchmark comparison chart: base zero-shot vs few-shot vs LoRA, accuracy and macro-F1, watermarked ILLUSTRATIVE](docs/benchmark.png)

Runs with **no GPU and no torch** using deterministic stub predictors, so the report
harness is exercised end-to-end in CI:

```bash
.venv/bin/lora-bench report                        # writes reports/benchmark.md + .json
.venv/bin/python scripts/render_benchmark_chart.py # re-renders docs/benchmark.png
```

Current stub output (ILLUSTRATIVE placeholders — replace with a real run):

| Condition | Accuracy | Macro-F1 |
|---|---|---|
| Base model, zero-shot prompt | 0.375 | 0.378 |
| Base model, few-shot prompt | 0.750 | 0.746 |
| LoRA fine-tuned (this project) | 0.875 | 0.876 |

Plus an illustrative cost/latency argument (~75x cheaper, ~22x lower latency at 50k
tickets/month) in `reports/benchmark.md`.

## Benchmark — real CPU run (measured)

> ✅ **These numbers are MEASURED on CPU (this run)** — no stub, no fabrication. They are
> a legitimate *fine-tune vs. baseline* comparison that runs on a laptop in ~1 minute.
> This is the honest counterpart to the still-pending LoRA GPU numbers above.

Because no CUDA GPU is available on the dev machine, the real measured comparison uses a
small multilingual **encoder classifier** fine-tuned on CPU, benchmarked against two real
baselines:

- **Zero-shot NLI** — `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, no training (shows how
  far you get *without* fitting to the label space).
- **TF-IDF + LogReg** — sklearn char n-gram baseline, trains in <0.1 s.
- **distilbert fine-tuned** — `distilbert-base-multilingual-cased` with a 6-way head,
  fine-tuned 4 epochs on CPU.

![Real CPU benchmark: zero-shot NLI vs TF-IDF+LogReg vs fine-tuned distilbert, accuracy and macro-F1, measured](docs/benchmark_real.png)

**Measured on CPU (this run)** — arm64 macOS, no CUDA GPU · 2026-07-21 · train n=204, test n=48, 6 intents:

| Condition | Accuracy | Macro-F1 | N | Train time |
|---|---|---|---|---|
| Zero-shot NLI (no training) | 0.583 | 0.546 | 48 | – |
| TF-IDF + LogReg baseline (sklearn) | 1.000 | 1.000 | 48 | ~0.0 s |
| distilbert-multilingual fine-tuned | 1.000 | 1.000 | 48 | ~16 s |

**Honest reading of these numbers.** Fitting *any* supervised model to the fixed 6-intent
label space crushes naive zero-shot (0.58 → 1.00): the fine-tuning-beats-prompting thesis
holds even on CPU. On this **synthetic, template-generated** dataset the task is easily
separable, so the cheap TF-IDF baseline already saturates and the distilbert fine-tune
matches it rather than exceeding it — real support traffic would be noisier and would
separate the two. The distilbert arm confirms the encoder trains end-to-end on CPU.

Reproduce (installs torch CPU + transformers if not present):

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers datasets scikit-learn
.venv/bin/python scripts/run_cpu_real_benchmark.py            # writes reports/cpu_real_benchmark.{json,md}
.venv/bin/python scripts/render_real_chart.py                 # re-renders docs/benchmark_real.png
# sklearn-only (skip the model downloads, still real numbers):
.venv/bin/python scripts/run_cpu_real_benchmark.py --no-transformer --no-zero-shot
```

## Full GPU benchmark

The proper large-model result — LoRA fine-tuning **Qwen2.5-0.5B-Instruct** and scoring it
against real base zero-shot / few-shot prompting — needs a CUDA GPU. It is packaged as a
**one-click Colab** (free T4 is enough):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tobjoe/lora-finetune-bench/blob/main/colab_gpu_run.ipynb)

The notebook runs top-to-bottom: installs `requirements-train.txt`, builds the dataset,
does a smoke run then the full LoRA SFT, evaluates the three real predictors with
`HFPredictor`, writes `reports/benchmark.json` with `is_stub=False`, and re-renders
`docs/benchmark.png` (watermark drops automatically once `is_stub=False`). Until you run
it, those Qwen LoRA numbers stay ILLUSTRATIVE.

## Reproduction (real GPU run)

The training + real inference code is complete and idiomatic but requires a CUDA GPU
and the heavy deps in `requirements-train.txt` (torch, transformers, peft, datasets,
trl, bitsandbytes). It is **not** installed on the CPU dev box on purpose.

On a GPU box or **Google Colab (free T4 is enough for 0.5B)**:

```bash
pip install -r requirements.txt -r requirements-train.txt
pip install -e .

# 1. Build the dataset
lora-bench build-data

# 2. Smoke run (~2-4 min on a T4) to sanity-check the loop
python -m lora_bench.train.sft_lora --epochs 1 --batch-size 2 --output-dir outputs/smoke

# 3. Full LoRA fine-tune (~10-20 min on a T4 for 0.5B, 3 epochs)
python -m lora_bench.train.sft_lora --epochs 3 --lora-r 16 --output-dir outputs/lora-qwen
```

Then wire the real `HFPredictor` (in `src/lora_bench/eval/model_predictor.py`) into the
benchmark to replace the stub, and re-render the report with `is_stub=False`.

**Resource estimates (Qwen2.5-0.5B-Instruct, LoRA r=16, 4-bit optional):**

| Setting | VRAM | Wall time (T4) |
|---|---|---|
| Smoke (1 epoch, bs 2) | ~3 GB | ~2-4 min |
| Full (3 epochs, bs 8) | ~5-7 GB | ~10-20 min |

## Design decisions & tradeoffs

- **LoRA vs full fine-tuning.** LoRA trains <1% of parameters, fits a 0.5B model on a
  free T4, and yields a tiny (~10-30 MB) portable adapter. Full FT would need far more
  VRAM for no benefit on this small task.
- **Model choice (Qwen2.5-0.5B-Instruct).** Small enough for CPU-free CI reasoning and
  free-tier GPUs, instruction-tuned (so few-shot prompting is a fair baseline), strong
  multilingual/German coverage. Swap via `--base-model` (e.g. `Llama-3.2-1B`).
- **4-bit (QLoRA) optional.** `--load-in-4bit` (default on) cuts memory further via
  bitsandbytes nf4; disable with `--no-4bit` on bigger GPUs for speed.
- **Classification as generation.** We fine-tune the LM to emit the label token rather
  than adding a classification head — keeps the pipeline model-agnostic and matches how
  the prompting baselines are scored (`normalize_label` maps output → intent).
- **Deterministic everything.** Seeded generation/splits and a hash-based stub make the
  offline pipeline fully reproducible and testable without heavy deps.

## Testing

```bash
.venv/bin/pytest --cov            # 38 tests, ~98% coverage on data/eval/report logic
.venv/bin/ruff check src tests
```

Tests **never import torch** — heavy imports are guarded inside functions so the suite
runs on any machine. Training/GPU-only modules are excluded from coverage.

## Project layout

```
src/lora_bench/
  data/      schema, deterministic generator, templates, split, formats, JSONL IO, build
  train/     config + LoRA SFT script (torch lazy-imported; GPU only)
  eval/      metrics (sklearn), predictor interface + stub, model predictors, runner
  report/    cost model, markdown/json render, offline benchmark orchestration
  cli.py     lora-bench build-data | report
tests/       pure-python tests (no torch)
data/        generated JSONL dataset
reports/     generated benchmark.md + benchmark.json
configs/     smoke.json
```

## Limitations & honest status

- **Benchmark numbers are placeholders.** No real training has been run; the accuracy
  table is from a stub with hand-set target accuracies. Do not cite them as results.
- **Dataset is synthetic.** Template-generated tickets are cleaner and less ambiguous
  than real support traffic; real-world accuracy will differ.
- **Cost/latency figures are order-of-magnitude estimates**, not measurements.
- **Real inference path (`HFPredictor`) is untested by CI** because it needs a GPU; it
  is written carefully but should be validated on first real run.

To make the story real: run the GPU steps above, plug `HFPredictor` into
`report/benchmark.py`, re-render with `is_stub=False`, and commit the true numbers.
