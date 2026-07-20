"""Classification metrics via scikit-learn. Pure, testable, no torch."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import accuracy_score, f1_score

from lora_bench.data.schema import INTENTS


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    macro_f1: float
    per_class_f1: dict[str, float]
    n: int

    def as_dict(self) -> dict:
        return {
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "per_class_f1": {k: round(v, 4) for k, v in self.per_class_f1.items()},
            "n": self.n,
        }


def compute_metrics(gold: list[str], pred: list[str]) -> Metrics:
    """Accuracy, macro-F1, and per-class F1 over the fixed intent label space."""
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have equal length")
    if not gold:
        raise ValueError("cannot compute metrics on empty input")

    labels = list(INTENTS)
    acc = float(accuracy_score(gold, pred))
    macro = float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0))
    per_class = f1_score(gold, pred, labels=labels, average=None, zero_division=0)
    per_class_map = {label: float(score) for label, score in zip(labels, per_class, strict=True)}
    return Metrics(accuracy=acc, macro_f1=macro, per_class_f1=per_class_map, n=len(gold))
