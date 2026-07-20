"""Pluggable predictor interface + an offline deterministic stub.

The real model-backed predictors (base zero-shot, base few-shot, LoRA) live in
``model_predictor.py`` and import torch lazily. This module is torch-free so the
whole benchmark harness can run offline via DeterministicStubPredictor.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

from lora_bench.data.schema import INTENTS, INTENT_SET


class Predictor(Protocol):
    """Maps a list of ticket texts to a list of predicted intent labels."""

    name: str

    def predict(self, texts: list[str]) -> list[str]: ...


def normalize_label(raw: str) -> str:
    """Map a free-form model output onto a canonical intent label.

    Real LLMs emit noisy text ("Kategorie: rechnung."). We take the first known
    intent that appears; fall back to the first intent if none matches.
    """
    low = raw.strip().lower()
    for intent in INTENTS:
        if intent in low:
            return intent
    return INTENTS[0]


class DeterministicStubPredictor:
    """Offline stand-in that produces stable, quality-tunable predictions.

    ``accuracy`` controls how often it returns the gold label. Wrongness is
    deterministic (hash-based), so benchmark tables are reproducible without a GPU.
    NOTE: outputs are ILLUSTRATIVE placeholders, not real model results.
    """

    def __init__(self, name: str, gold: list[str], accuracy: float, salt: str = ""):
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("accuracy must be in [0, 1]")
        if any(g not in INTENT_SET for g in gold):
            raise ValueError("gold contains unknown intent")
        self.name = name
        self._gold = list(gold)
        self._accuracy = accuracy
        self._salt = salt

    def predict(self, texts: list[str]) -> list[str]:
        if len(texts) != len(self._gold):
            raise ValueError("stub predictor requires len(texts) == len(gold)")
        return [self._one(i, g) for i, g in enumerate(self._gold)]

    def _one(self, index: int, gold: str) -> str:
        digest = hashlib.sha256(f"{self._salt}:{index}".encode()).digest()
        roll = digest[0] / 255.0
        if roll < self._accuracy:
            return gold
        # Deterministic wrong label: pick a different intent by hash.
        offset = 1 + (digest[1] % (len(INTENTS) - 1))
        wrong_idx = (INTENTS.index(gold) + offset) % len(INTENTS)
        return INTENTS[wrong_idx]
