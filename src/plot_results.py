"""
Summary figure: test accuracy of every model in this project next to the
results reported in the reference paper.

Reads results_seeds.csv (created by run_seeds.py). Single-run results
(our LDA) and the paper's results are entered by hand below.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
OURS_COLOR = "#257de0"
PAPER_COLOR = "#f47230"
GRID_COLOR = "#e6e6e6"

LABELS = {
    "mlp_raw": "MLP (raw pixels)",
    "mlp_hog": "MLP (HOG 1)",
    "cnn": "CNN",
    "cnn_clahe": "CNN + CLAHE",
    "cnn_augmented": "CNN + augmentation",
    "cnn_clahe_augmented": "CNN + CLAHE + augmentation",
}

OUR_SINGLE_RUNS = [
        ("LDA (HOG 1, our features)", 92.05),
]

PAPER_RESULTS = [
    ("Committee of CNNs (IDSIA)", 99.46),
    ("Human (average)", 98.84),
    ("Multi-scale CNN (Sermanet)", 98.31),
    ("Random forests (HOG 2)", 96.14),
    ("LDA (HOG 2)", 95.68),
    ("LDA (HOG 1)", 93.18),
]


# ---------------------------------------------------------------
# Data
# ---------------------------------------------------------------
def collect_rows():
    """Return (label, mean, std, source) for every model, sorted by accuracy."""
    df = pd.read_csv("results/results_seeds.csv")
    summary = df.groupby("experiment")["test_acc"].agg(["mean", "std"]) * 100

    rows = []
    for name, label in LABELS.items():
        mean, std = summary.loc[name, "mean"], summary.loc[name, "std"]
        rows.append((f"{label}   {mean:.2f} ± {std:.2f}", mean, std, "ours"))
    for label, acc in OUR_SINGLE_RUNS:
        rows.append((f"{label}   {acc:.2f}", acc, 0.0, "ours"))
    for label, acc in PAPER_RESULTS:
        rows.append((f"{label}   {acc:.2f}", acc, 0.0, "paper"))

    return sorted(rows, key=lambda row: row[1])


# ---------------------------------------------------------------
# Plot
# ---------------------------------------------------------------
def plot_comparison(rows, filename):
    """Dot plot with ±1 std error bars; our results and the paper's in different colours and markers."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for y, (_, mean, std, source) in enumerate(rows):
        ours = source == "ours"
        ax.errorbar(
            mean, y,
            xerr=std if std > 0 else None,
            fmt="o" if ours else "D",
            color=OURS_COLOR if ours else PAPER_COLOR,
            markersize=8, capsize=4, elinewidth=2,
        )

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row[0] for row in rows])
    ax.set_xlim(85, 100)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_title("GTSRB test accuracy: this project vs. the reference paper")

    ax.grid(axis="x", color=GRID_COLOR)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)

    legend_items = [
        Line2D([], [], marker="o", color=OURS_COLOR, linestyle="none", markersize=8,
               label="This project (mean ± std over 3 seeds)"),
        Line2D([], [], marker="D", color=PAPER_COLOR, linestyle="none", markersize=8,
               label="Stallkamp et al. (2012)"),
    ]
    ax.legend(handles=legend_items, loc="upper left", frameon=False)

    plt.tight_layout()
    plt.savefig(f"results/{filename}", dpi=150)
    plt.show()


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    plot_comparison(collect_rows(), "results_comparison.png")