import sys

import pytest

from lora_bench.data.schema import INTENTS
from lora_bench.eval.metrics import compute_metrics
from lora_bench.eval.predictor import DeterministicStubPredictor, normalize_label
from lora_bench.eval.runner import evaluate, load_eval_set, run_benchmark


def test_eval_never_imports_torch():
    assert "torch" not in sys.modules


def test_perfect_predictions_score_one():
    gold = list(INTENTS)
    m = compute_metrics(gold, gold)
    assert m.accuracy == 1.0
    assert m.macro_f1 == 1.0
    assert set(m.per_class_f1) == set(INTENTS)


def test_all_wrong_scores_zero_accuracy():
    gold = ["rechnung", "lieferung"]
    pred = ["kuendigung", "kuendigung"]
    m = compute_metrics(gold, pred)
    assert m.accuracy == 0.0


def test_metrics_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics(["rechnung"], ["rechnung", "lieferung"])


def test_metrics_empty_raises():
    with pytest.raises(ValueError):
        compute_metrics([], [])


def test_normalize_label_extracts_known_intent():
    assert normalize_label("Kategorie: rechnung.") == "rechnung"
    assert normalize_label("  KONTO_ZUGANG ") == "konto_zugang"


def test_normalize_label_falls_back():
    assert normalize_label("völliger Unsinn") == INTENTS[0]


def test_stub_predictor_is_deterministic():
    gold = list(INTENTS) * 3
    p1 = DeterministicStubPredictor("x", gold, accuracy=0.7, salt="a")
    p2 = DeterministicStubPredictor("x", gold, accuracy=0.7, salt="a")
    assert p1.predict(["t"] * len(gold)) == p2.predict(["t"] * len(gold))


def test_stub_higher_accuracy_scores_higher():
    gold = list(INTENTS) * 8
    lo = DeterministicStubPredictor("lo", gold, accuracy=0.3, salt="s")
    hi = DeterministicStubPredictor("hi", gold, accuracy=0.9, salt="s")
    r_lo = evaluate(lo, ["t"] * len(gold), gold)
    r_hi = evaluate(hi, ["t"] * len(gold), gold)
    assert r_hi.metrics.accuracy > r_lo.metrics.accuracy


def test_stub_accuracy_out_of_range_raises():
    with pytest.raises(ValueError):
        DeterministicStubPredictor("x", ["rechnung"], accuracy=1.5)


def test_run_benchmark_scores_all_predictors():
    gold = list(INTENTS) * 4
    preds = [
        DeterministicStubPredictor("zero", gold, accuracy=0.5, salt="z"),
        DeterministicStubPredictor("lora", gold, accuracy=0.95, salt="l"),
    ]
    results = run_benchmark(preds, ["t"] * len(gold), gold)
    assert [r.predictor for r in results] == ["zero", "lora"]


def test_load_eval_set(tmp_path):
    from lora_bench.data.build import build_dataset

    build_dataset(tmp_path, n_per_intent=6)
    texts, gold = load_eval_set(str(tmp_path / "test.cls.jsonl"))
    assert len(texts) == len(gold) > 0
    assert all(g in INTENTS for g in gold)
