"""Real zero-shot baseline via a multilingual NLI model (no training).

Uses transformers' zero-shot-classification pipeline with a multilingual
NLI checkpoint to classify each ticket against German label descriptions.
This is a genuine, untrained baseline: it shows how far you get WITHOUT
fitting to the label space, so the supervised numbers have something to beat.

Heavy imports are lazy so the offline test suite never loads them.
"""

from __future__ import annotations

from lora_bench.data.schema import INTENTS

# Small-ish multilingual zero-shot NLI checkpoint (~560MB), CPU-friendly.
DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

# Natural-language German descriptions of each intent for the hypothesis template.
INTENT_DESCRIPTIONS: dict[str, str] = {
    "rechnung": "Rechnung oder Bezahlung",
    "technisches_problem": "technisches Problem oder Fehler",
    "kuendigung": "Kündigung oder Vertragsende",
    "lieferung": "Lieferung oder Versand",
    "konto_zugang": "Konto oder Login-Zugang",
    "produkt_frage": "Frage zum Produkt",
}

_DESC_TO_INTENT = {v: k for k, v in INTENT_DESCRIPTIONS.items()}


class ZeroShotPredictor:
    """Zero-shot NLI classifier over the 6 German intents. GPU optional. Heavy deps lazy."""

    name = "zero_shot_nli"

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self._model_name = model_name
        self._pipe = None

    def _ensure_pipe(self) -> None:
        if self._pipe is None:
            from transformers import pipeline

            self._pipe = pipeline(
                "zero-shot-classification", model=self._model_name, device=-1
            )

    def predict(self, texts: list[str]) -> list[str]:
        self._ensure_pipe()
        candidate_labels = [INTENT_DESCRIPTIONS[i] for i in INTENTS]
        preds: list[str] = []
        for text in texts:
            out = self._pipe(
                text,
                candidate_labels,
                hypothesis_template="Dieses Ticket handelt von {}.",
                multi_label=False,
            )
            preds.append(_DESC_TO_INTENT[out["labels"][0]])
        return preds
