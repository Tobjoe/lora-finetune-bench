"""Render benchmark results to Markdown and JSON."""

from __future__ import annotations

import json

from lora_bench.eval.runner import EvalResult
from lora_bench.report.cost import CostComparison

DISCLAIMER = (
    "> **ILLUSTRATIVE placeholders.** These accuracy/F1 numbers come from an offline "
    "deterministic stub, not a real GPU training run. Replace them by running the real "
    "pipeline (see README > Reproduction). The harness that produced this table is real."
)

# Human-friendly labels for the three benchmark conditions.
LABELS = {
    "base_zero_shot": "Base model, zero-shot prompt",
    "base_few_shot": "Base model, few-shot prompt",
    "lora_finetuned": "LoRA fine-tuned (this project)",
}


def results_to_json(results: list[EvalResult], cost: CostComparison, is_stub: bool) -> str:
    payload = {
        "is_stub": is_stub,
        "results": [r.as_dict() for r in results],
        "cost": cost.as_dict(),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def results_to_markdown(results: list[EvalResult], cost: CostComparison, is_stub: bool) -> str:
    parts = ["# Benchmark: German ticket intent classification\n"]
    if is_stub:
        parts.append(DISCLAIMER + "\n")
    parts.append(_accuracy_table(results))
    parts.append("\n" + _cost_table(cost))
    return "\n".join(parts) + "\n"


def _accuracy_table(results: list[EvalResult]) -> str:
    header = "| Condition | Accuracy | Macro-F1 | N |\n|---|---|---|---|"
    rows = [
        f"| {LABELS.get(r.predictor, r.predictor)} "
        f"| {r.metrics.accuracy:.3f} | {r.metrics.macro_f1:.3f} | {r.metrics.n} |"
        for r in results
    ]
    return "\n".join([header, *rows])


def _cost_table(cost: CostComparison) -> str:
    c = cost.as_dict()
    lines = [
        "## Cost & latency argument (illustrative estimates)\n",
        f"At **{c['monthly_tickets']:,} tickets/month**:\n",
        "| Approach | Cost/month | Latency/ticket |",
        "|---|---|---|",
        f"| Hosted API prompting | ${c['api_cost_usd']:,.2f} | {c['api_latency_ms']} ms |",
        f"| Local LoRA small model | ${c['local_cost_usd']:,.2f} | {c['local_latency_ms']} ms |",
        f"\n~**{c['savings_factor']:.0f}x cheaper** and ~"
        f"{c['api_latency_ms'] // c['local_latency_ms']}x lower latency per ticket.",
    ]
    return "\n".join(lines)
