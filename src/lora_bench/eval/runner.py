"""Eval runner: score any Predictor against a labeled classification set."""

from __future__ import annotations

from dataclasses import dataclass

from lora_bench.data.io import read_jsonl
from lora_bench.eval.metrics import Metrics, compute_metrics
from lora_bench.eval.predictor import Predictor


@dataclass(frozen=True)
class EvalResult:
    predictor: str
    metrics: Metrics

    def as_dict(self) -> dict:
        return {"predictor": self.predictor, **self.metrics.as_dict()}


def load_eval_set(cls_jsonl: str) -> tuple[list[str], list[str]]:
    """Load a *.cls.jsonl file into (texts, gold_labels)."""
    rows = read_jsonl(cls_jsonl)
    texts = [r["text"] for r in rows]
    gold = [r["label"] for r in rows]
    return texts, gold


def evaluate(predictor: Predictor, texts: list[str], gold: list[str]) -> EvalResult:
    """Run a predictor and score it. Fails if it returns the wrong count."""
    preds = predictor.predict(texts)
    if len(preds) != len(gold):
        raise ValueError(f"{predictor.name} returned {len(preds)} preds, expected {len(gold)}")
    return EvalResult(predictor=predictor.name, metrics=compute_metrics(gold, preds))


def run_benchmark(
    predictors: list[Predictor], texts: list[str], gold: list[str]
) -> list[EvalResult]:
    """Evaluate every predictor over the same eval set."""
    return [evaluate(p, texts, gold) for p in predictors]
