"""Real model-backed predictors. Heavy imports are lazy — GPU only.

Provides zero-shot / few-shot prompting on the base model and inference on the
LoRA-fine-tuned adapter. Not imported by the offline test suite.
"""

from __future__ import annotations

from lora_bench.data.formats import classification_prompt
from lora_bench.data.schema import INTENTS
from lora_bench.eval.predictor import normalize_label

# A handful of curated few-shot exemplars (one per intent) for the prompting baseline.
FEW_SHOT_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("Auf meiner Rechnung wurde ein falscher Betrag berechnet.", "rechnung"),
    ("Die App stürzt beim Öffnen sofort ab.", "technisches_problem"),
    ("Ich möchte meinen Vertrag zum Dezember kündigen.", "kuendigung"),
    ("Mein Paket ist nie angekommen.", "lieferung"),
    ("Ich kann mich nicht mehr in mein Konto einloggen.", "konto_zugang"),
    ("Unterstützt die App auch den Export nach PDF?", "produkt_frage"),
)


def build_few_shot_prefix() -> str:
    """Concatenate exemplars into a prompt prefix."""
    lines = [f"Ticket: {t}\nKategorie: {label}" for t, label in FEW_SHOT_EXAMPLES]
    return "\n\n".join(lines) + "\n\n"


class HFPredictor:
    """Base-model prompting predictor (zero-shot or few-shot). GPU only."""

    def __init__(self, base_model: str, few_shot: bool = False, adapter_dir: str | None = None):
        self.name = _predictor_name(few_shot, adapter_dir)
        self._few_shot = few_shot
        self._model, self._tokenizer = _load(base_model, adapter_dir)

    def predict(self, texts: list[str]) -> list[str]:
        prefix = build_few_shot_prefix() if self._few_shot else ""
        return [self._predict_one(prefix, t) for t in texts]

    def _predict_one(self, prefix: str, text: str) -> str:
        import torch

        prompt = prefix + classification_prompt(text)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        gen = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return normalize_label(gen)


def _predictor_name(few_shot: bool, adapter_dir: str | None) -> str:
    if adapter_dir:
        return "lora_finetuned"
    return "base_few_shot" if few_shot else "base_zero_shot"


def _load(base_model: str, adapter_dir: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


# Sanity guard: keep exemplars aligned with the label space.
assert {label for _, label in FEW_SHOT_EXAMPLES} == set(INTENTS)
