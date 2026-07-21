"""Real CPU fine-tune of a small multilingual encoder classifier.

Fine-tunes `distilbert-base-multilingual-cased` (a sequence-classification head over
the 6 intents) on the train split. Trains on CPU in a few minutes and yields genuinely
measured accuracy / macro-F1 on the test split.

Heavy imports (torch / transformers) are lazy so the offline test suite never loads
them. This module is the honest "fine-tune vs baseline" arm of the CPU benchmark.
"""

from __future__ import annotations

from lora_bench.data.schema import INTENTS

DEFAULT_MODEL = "distilbert-base-multilingual-cased"
SEED = 42

_LABEL_TO_ID = {label: i for i, label in enumerate(INTENTS)}
_ID_TO_LABEL = dict(enumerate(INTENTS))


class TransformerClassifierPredictor:
    """Fine-tuned encoder classifier. GPU optional; runs on CPU. Heavy deps lazy."""

    name = "distilbert_finetuned"

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self._model_name = model_name
        self._model = None
        self._tokenizer = None

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        epochs: int = 4,
        batch_size: int = 16,
        lr: float = 5e-5,
    ) -> TransformerClassifierPredictor:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(SEED)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._model_name,
            num_labels=len(INTENTS),
            id2label=_ID_TO_LABEL,
            label2id=_LABEL_TO_ID,
        )
        self._model.train()

        enc = self._tokenizer(
            texts, truncation=True, padding=True, max_length=64, return_tensors="pt"
        )
        y = torch.tensor([_LABEL_TO_ID[label] for label in labels], dtype=torch.long)
        dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], y)
        generator = torch.Generator().manual_seed(SEED)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=lr)
        for _ in range(epochs):
            for input_ids, attention_mask, target in loader:
                optimizer.zero_grad()
                out = self._model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=target
                )
                out.loss.backward()
                optimizer.step()
        self._model.eval()
        return self

    def predict(self, texts: list[str], batch_size: int = 32) -> list[str]:
        import torch

        if self._model is None or self._tokenizer is None:
            raise RuntimeError("predictor must be fit before predict")

        preds: list[str] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = self._tokenizer(
                chunk, truncation=True, padding=True, max_length=64, return_tensors="pt"
            )
            with torch.no_grad():
                logits = self._model(**enc).logits
            for idx in logits.argmax(dim=-1).tolist():
                preds.append(_ID_TO_LABEL[idx])
        return preds
