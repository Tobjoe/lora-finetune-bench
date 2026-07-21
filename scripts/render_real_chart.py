"""Render the REAL (measured-on-CPU) benchmark chart from cpu_real_benchmark.json.

Grouped bar chart (accuracy + macro-F1 per condition) at docs/benchmark_real.png.
NO 'illustrative' watermark — these numbers are genuinely measured on this CPU. The
caption states the model, hardware, and run date so the image can't be misread.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BENCH_JSON = ROOT / "reports" / "cpu_real_benchmark.json"
OUT_PNG = ROOT / "docs" / "benchmark_real.png"

LABELS = {
    "zero_shot_nli": "Zero-shot\nNLI",
    "tfidf_logreg": "TF-IDF+\nLogReg",
    "distilbert_finetuned": "distilbert\nfine-tuned",
}
COLOR_ACC = "#2E7D32"
COLOR_F1 = "#DD8452"


def main() -> None:
    data = json.loads(BENCH_JSON.read_text())
    results = data["results"]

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
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("German ticket triage — MEASURED on CPU (this run)",
                 fontsize=13, fontweight="bold", y=0.98)
    d = data["dataset"]
    ax.set_title(
        f"train n={d['train_size']} · test n={d['test_size']} · "
        f"{data['hardware']} · {data['run_date']}",
        fontsize=9, color="#2E7D32", pad=10,
    )

    fig.text(0.99, 0.01,
             "Real measured results — no stub. distilbert-base-multilingual-cased fine-tune "
             "+ sklearn baseline + zero-shot NLI.",
             ha="right", va="bottom", fontsize=7.5, color="gray")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT_PNG, dpi=150)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
