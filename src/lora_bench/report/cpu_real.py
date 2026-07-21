"""Assemble the REAL, CPU-measured benchmark report.

Unlike report/benchmark.py (deterministic stub), everything here is genuinely measured
on this machine: sklearn TF-IDF+LogReg baseline and, when torch is available, a
fine-tuned distilbert encoder. Numbers are labeled "measured on CPU".
"""

from __future__ import annotations

import json
from pathlib import Path

from lora_bench.eval.runner import EvalResult

LABELS = {
    "zero_shot_nli": "Zero-shot NLI (no training)",
    "tfidf_logreg": "TF-IDF + LogReg baseline (sklearn)",
    "distilbert_finetuned": "distilbert-multilingual fine-tuned",
}


def build_payload(
    results: list[EvalResult],
    *,
    run_date: str,
    train_size: int,
    test_size: int,
    train_seconds: dict[str, float],
    hardware: str,
    notes: str,
) -> dict:
    """Build the cpu_real_benchmark.json payload. Pure — easy to unit-test."""
    return {
        "is_stub": False,
        "measured_on": "CPU (this run)",
        "run_date": run_date,
        "hardware": hardware,
        "dataset": {
            "name": "German 6-intent support tickets",
            "train_size": train_size,
            "test_size": test_size,
            "intents": 6,
        },
        "train_seconds": {k: round(v, 2) for k, v in train_seconds.items()},
        "notes": notes,
        "results": [r.as_dict() for r in results],
    }


def payload_to_markdown(payload: dict) -> str:
    d = payload["dataset"]
    header = (
        f"# Benchmark — real CPU run (measured)\n\n"
        f"> **These numbers are MEASURED on CPU (this run)** — no stub, no fabrication.\n"
        f"> Hardware: {payload['hardware']} · Date: {payload['run_date']}\n"
        f"> Dataset: {d['name']} · train n={d['train_size']} · test n={d['test_size']} · "
        f"{d['intents']} intents\n"
    )
    table = ["\n| Condition | Accuracy | Macro-F1 | N | Train time |", "|---|---|---|---|---|"]
    for r in payload["results"]:
        secs = payload["train_seconds"].get(r["predictor"])
        train_col = f"{secs:.1f}s" if secs is not None else "-"
        label = LABELS.get(r["predictor"], r["predictor"])
        table.append(
            f"| {label} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['n']} | {train_col} |"
        )
    notes = f"\n\n**Notes:** {payload['notes']}\n"
    return header + "\n".join(table) + notes


def write_cpu_real_reports(payload: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "cpu_real_benchmark.json"
    md_path = out / "cpu_real_benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(payload_to_markdown(payload), encoding="utf-8")
    return md_path, json_path
