"""Render the accuracy comparison figure used in the README.

Reads the committed result files in ``results/`` and writes
``results/accuracy_comparison.png``. Run from the repository root:

    python src/plot_results.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Baselines reported by Dar et al. (IEEE ICACS 2022) using CNN-LSTM on ECG only.
BASELINE_8CLASS = 0.6664
BASELINE_4CLASS = 0.6966

ORDER = [
    "HGB",
    "MegaEnsemble",
    "ExtraTrees",
    "LightGBM",
    "Hierarchical",
    "CatBoost",
    "XGBoost",
    "RandomForest",
]


def load(name):
    with open(RESULTS / name, encoding="utf-8") as fh:
        return json.load(fh)


def best_scores(payload):
    algos = payload["algorithms"]
    return {name: algos[name]["best"] for name in ORDER if name in algos}


def main():
    eight = best_scores(load("emotion_8class_results.json"))
    four = best_scores(load("four_class_push_results.json"))

    labels = [name for name in ORDER if name in eight or name in four]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bars_8 = ax.bar(
        x - width / 2,
        [eight.get(n, 0) * 100 for n in labels],
        width,
        label="8-class emotion",
        color="#2F6FEB",
        edgecolor="white",
        linewidth=0.8,
    )
    bars_4 = ax.bar(
        x + width / 2,
        [four.get(n, 0) * 100 for n in labels],
        width,
        label="4-class valence-arousal",
        color="#F7931E",
        edgecolor="white",
        linewidth=0.8,
    )

    ax.axhline(
        BASELINE_8CLASS * 100,
        color="#2F6FEB",
        linestyle="--",
        linewidth=1.5,
        alpha=0.9,
        label=f"CNN-LSTM baseline, 8-class ({BASELINE_8CLASS * 100:.2f}%)",
    )
    ax.axhline(
        BASELINE_4CLASS * 100,
        color="#F7931E",
        linestyle="--",
        linewidth=1.5,
        alpha=0.9,
        label=f"CNN-LSTM baseline, 4-class ({BASELINE_4CLASS * 100:.2f}%)",
    )

    for bars in (bars_8, bars_4):
        for bar in bars:
            height = bar.get_height()
            if height <= 0:
                continue
            ax.annotate(
                f"{height:.1f}",
                (bar.get_x() + bar.get_width() / 2, height),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8,
                color="#24292F",
            )

    ax.set_ylim(60, 88)
    ax.set_ylabel("Trial-level accuracy (%)", fontsize=10)
    ax.set_title(
        "Gradient boosting ensembles vs. the published CNN-LSTM baseline\n"
        "YAAD dataset - multimodal ECG + GSR, 88 handcrafted features",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    out = RESULTS / "accuracy_comparison.png"
    fig.savefig(out, facecolor="white")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
