"""Offline benchmark orchestration using the deterministic stub predictors.

Produces a real comparison table (base zero-shot vs few-shot vs LoRA) whose numbers
are ILLUSTRATIVE placeholders until a real GPU run replaces the predictors.
"""

from __future__ import annotations

from pathlib import Path

from lora_bench.eval.predictor import DeterministicStubPredictor
from lora_bench.eval.runner import EvalResult, load_eval_set, run_benchmark
from lora_bench.report.cost import CostComparison
from lora_bench.report.render import results_to_json, results_to_markdown

# Plausible, ordered target accuracies for the offline illustration only.
# The whole point of the project: fine-tuning lifts a tiny model above prompting it.
STUB_ACCURACIES = {
    "base_zero_shot": 0.55,
    "base_few_shot": 0.72,
    "lora_finetuned": 0.93,
}


def run_offline_benchmark(cls_jsonl: str) -> list[EvalResult]:
    """Score the three stub conditions over a real *.cls.jsonl eval set."""
    texts, gold = load_eval_set(cls_jsonl)
    predictors = [
        DeterministicStubPredictor(name, gold, accuracy=acc, salt=name)
        for name, acc in STUB_ACCURACIES.items()
    ]
    return run_benchmark(predictors, texts, gold)


def write_reports(
    results: list[EvalResult],
    out_dir: str | Path,
    monthly_tickets: int = 50_000,
    is_stub: bool = True,
) -> tuple[Path, Path]:
    """Write benchmark.md and benchmark.json. Returns their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cost = CostComparison(monthly_tickets=monthly_tickets)
    md_path = out / "benchmark.md"
    json_path = out / "benchmark.json"
    md_path.write_text(results_to_markdown(results, cost, is_stub), encoding="utf-8")
    json_path.write_text(results_to_json(results, cost, is_stub), encoding="utf-8")
    return md_path, json_path
