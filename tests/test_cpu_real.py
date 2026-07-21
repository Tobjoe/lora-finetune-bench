"""Tests for the REAL CPU-measured benchmark code.

Covers the sklearn baseline (fast, real training) and the report assembly. The
transformer / zero-shot arms need heavy model downloads and are exercised by the
runner script, not the unit suite — but their heavy imports stay lazy, verified here.
"""

import json
import sys

from lora_bench.data.build import build_dataset
from lora_bench.eval.cpu_baseline import TfidfLogRegPredictor
from lora_bench.eval.metrics import compute_metrics
from lora_bench.eval.runner import EvalResult, load_eval_set
from lora_bench.report.cpu_real import (
    build_payload,
    payload_to_markdown,
    write_cpu_real_reports,
)


def test_cpu_real_never_imports_torch():
    # Importing the CPU-real modules must not drag torch into the process.
    assert "torch" not in sys.modules


def test_tfidf_logreg_learns_the_training_labels(tmp_path):
    build_dataset(tmp_path, n_per_intent=20)
    train_texts, train_labels = load_eval_set(str(tmp_path / "train.cls.jsonl"))
    test_texts, test_gold = load_eval_set(str(tmp_path / "test.cls.jsonl"))

    predictor = TfidfLogRegPredictor().fit(train_texts, train_labels)
    preds = predictor.predict(test_texts)

    assert len(preds) == len(test_gold)
    metrics = compute_metrics(test_gold, preds)
    # Real, non-trivial signal on the separable synthetic set (well above chance = 1/6).
    assert metrics.accuracy > 0.5


def test_predict_before_fit_raises():
    try:
        TfidfLogRegPredictor().predict(["hallo"])
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass


def test_fit_rejects_empty_input():
    try:
        TfidfLogRegPredictor().fit([], [])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def _sample_results() -> list[EvalResult]:
    gold = ["rechnung", "lieferung", "kuendigung"]
    pred = ["rechnung", "lieferung", "rechnung"]
    return [EvalResult(predictor="tfidf_logreg", metrics=compute_metrics(gold, pred))]


def test_build_payload_is_not_stub():
    payload = build_payload(
        _sample_results(),
        run_date="2026-07-21",
        train_size=204,
        test_size=48,
        train_seconds={"tfidf_logreg": 0.01},
        hardware="arm64 CPU, no CUDA GPU",
        notes="test",
    )
    assert payload["is_stub"] is False
    assert payload["measured_on"] == "CPU (this run)"
    assert payload["dataset"]["train_size"] == 204
    assert len(payload["results"]) == 1


def test_markdown_labels_numbers_as_measured():
    payload = build_payload(
        _sample_results(),
        run_date="2026-07-21",
        train_size=204,
        test_size=48,
        train_seconds={"tfidf_logreg": 0.5},
        hardware="arm64 CPU, no CUDA GPU",
        notes="TF-IDF baseline.",
    )
    md = payload_to_markdown(payload)
    assert "MEASURED on CPU" in md
    assert "2026-07-21" in md
    assert "ILLUSTRATIVE" not in md


def test_write_cpu_real_reports_creates_files(tmp_path):
    payload = build_payload(
        _sample_results(),
        run_date="2026-07-21",
        train_size=10,
        test_size=3,
        train_seconds={"tfidf_logreg": 0.01},
        hardware="test",
        notes="test",
    )
    md, js = write_cpu_real_reports(payload, tmp_path)
    assert md.exists() and js.exists()
    loaded = json.loads(js.read_text(encoding="utf-8"))
    assert loaded["is_stub"] is False
