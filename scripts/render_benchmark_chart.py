"""Render the illustrative benchmark comparison chart from reports/benchmark.json.

Produces a grouped bar chart (accuracy + macro-F1 per condition) at docs/benchmark.png.
The chart is explicitly watermarked ILLUSTRATIVE because the numbers come from a
deterministic stub predictor, not a real GPU training run.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BENCH_JSON = ROOT / "reports" / "benchmark.json"
OUT_PNG = ROOT / "docs" / "benchmark.png"

LABELS = {
    "base_zero_shot": "Base\nzero-shot",
    "base_few_shot": "Base\nfew-shot",
    "lora_finetuned": "LoRA\nfine-tuned",
}
COLOR_ACC = "#4C72B0"
COLOR_F1 = "#DD8452"


def main() -> None:
    data = json.loads(BENCH_JSON.read_text())
    results = data["results"]
    is_stub = data.get("is_stub", True)

    conditions = [LABELS.get(r["predictor"], r["predictor"]) for r in results]
    accuracy = [r["accuracy"] for r in results]
    macro_f1 = [r["macro_f1"] for r in results]

    x = range(len(conditions))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars_acc = ax.bar([i - width / 2 for i in x], accuracy, width,
                      label="Accuracy", color=COLOR_ACC)
    bars_f1 = ax.bar([i + width / 2 for i in x], macro_f1, width,
                     label="Macro-F1", color=COLOR_F1)

    for bars in (bars_acc, bars_f1):
        for b in bars:
            ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 2),
                        textcoords="offset points")

    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Ticket triage: base vs. prompting vs. LoRA (German support tickets)",
                 fontsize=13, fontweight="bold", y=0.98)

    n = results[0].get("n", "?")
    if is_stub:
        ax.set_title("ILLUSTRATIVE — stub predictor, pending real GPU run",
                     fontsize=11, color="#B22222", fontstyle="italic", pad=10)
        # Diagonal watermark so the image is never mistaken for measured results.
        fig.text(0.5, 0.5, "ILLUSTRATIVE", fontsize=64, color="gray",
                 alpha=0.14, ha="center", va="center", rotation=30, weight="bold")
        caption = f"n={n} test tickets · numbers from deterministic stub, not measured"
    else:
        ax.set_title("MEASURED — real LoRA GPU run (Qwen2.5-0.5B)",
                     fontsize=11, color="#2E7D32", fontstyle="italic", pad=10)
        caption = f"n={n} test tickets · real measured GPU results"
    fig.text(0.99, 0.01, caption, ha="right", va="bottom", fontsize=8, color="gray")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT_PNG, dpi=150)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
