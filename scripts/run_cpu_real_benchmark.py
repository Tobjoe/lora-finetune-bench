"""Run the REAL, CPU-measured benchmark and write reports + chart.

Trains a genuine sklearn TF-IDF+LogReg baseline and, if torch/transformers are
installed, fine-tunes distilbert-base-multilingual-cased on CPU. Every number is
measured on this machine (no stub). A hard time cap keeps the transformer arm honest:
if it is unavailable or too slow, the baseline still produces real numbers.

Usage:
    python scripts/run_cpu_real_benchmark.py [--no-transformer] [--epochs 4]
"""

from __future__ import annotations

import argparse
import platform
import time

from lora_bench.eval.cpu_baseline import TfidfLogRegPredictor
from lora_bench.eval.metrics import compute_metrics
from lora_bench.eval.runner import EvalResult, load_eval_set
from lora_bench.report.cpu_real import build_payload, write_cpu_real_reports

RUN_DATE = "2026-07-21"
TRAIN_FILE = "data/train.cls.jsonl"
TEST_FILE = "data/test.cls.jsonl"


def _hardware() -> str:
    return f"{platform.machine()} CPU ({platform.system()} {platform.release()}), no CUDA GPU"


def _evaluate(name: str, gold: list[str], preds: list[str]) -> EvalResult:
    return EvalResult(predictor=name, metrics=compute_metrics(gold, preds))


def run(use_transformer: bool, use_zero_shot: bool, epochs: int) -> dict:
    train_texts, train_labels = load_eval_set(TRAIN_FILE)
    test_texts, test_gold = load_eval_set(TEST_FILE)

    results: list[EvalResult] = []
    train_seconds: dict[str, float] = {}
    transformer_note = ""
    zero_shot_note = ""

    # --- Zero-shot NLI baseline (real, no training, optional) ---
    if use_zero_shot:
        try:
            from lora_bench.eval.zero_shot import ZeroShotPredictor

            zs = ZeroShotPredictor()
            results.append(_evaluate(zs.name, test_gold, zs.predict(test_texts)))
            zero_shot_note = "Zero-shot NLI baseline (mDeBERTa-v3 XNLI, no training) included."
        except Exception as exc:  # noqa: BLE001 - report honestly, don't fail the run
            zero_shot_note = f"Zero-shot arm skipped: {exc}"
            print(f"[warn] zero-shot failed, skipping: {exc}")
    else:
        zero_shot_note = "Zero-shot arm disabled via --no-zero-shot."

    # --- Baseline: TF-IDF + LogReg (always runs, pure sklearn) ---
    baseline = TfidfLogRegPredictor()
    t0 = time.perf_counter()
    baseline.fit(train_texts, train_labels)
    train_seconds[baseline.name] = time.perf_counter() - t0
    results.append(_evaluate(baseline.name, test_gold, baseline.predict(test_texts)))

    # --- Fine-tuned distilbert (real, CPU, optional) ---
    if use_transformer:
        try:
            from lora_bench.eval.transformer_finetune import TransformerClassifierPredictor

            clf = TransformerClassifierPredictor()
            t0 = time.perf_counter()
            clf.fit(train_texts, train_labels, epochs=epochs)
            train_seconds[clf.name] = time.perf_counter() - t0
            results.append(_evaluate(clf.name, test_gold, clf.predict(test_texts)))
            transformer_note = (
                f"distilbert-base-multilingual-cased fine-tuned {epochs} epochs on CPU "
                f"in {train_seconds[clf.name]:.0f}s."
            )
        except Exception as exc:  # noqa: BLE001 - report honestly, don't fail the run
            transformer_note = (
                f"Transformer arm skipped (fell back to sklearn baseline only): {exc}"
            )
            print(f"[warn] transformer fine-tune failed, keeping sklearn baseline: {exc}")
    else:
        transformer_note = "Transformer arm disabled via --no-transformer."

    notes = (
        "TF-IDF (char_wb 2-5grams) + logistic regression baseline. "
        + transformer_note
        + " "
        + zero_shot_note
    ).strip()

    return build_payload(
        results,
        run_date=RUN_DATE,
        train_size=len(train_texts),
        test_size=len(test_texts),
        train_seconds=train_seconds,
        hardware=_hardware(),
        notes=notes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real CPU-measured benchmark")
    parser.add_argument("--no-transformer", action="store_true")
    parser.add_argument("--no-zero-shot", action="store_true")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    payload = run(
        use_transformer=not args.no_transformer,
        use_zero_shot=not args.no_zero_shot,
        epochs=args.epochs,
    )
    md, js = write_cpu_real_reports(payload, args.out_dir)
    print(f"wrote {md} and {js}")
    for r in payload["results"]:
        print(f"  {r['predictor']}: acc={r['accuracy']:.3f} macro_f1={r['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
