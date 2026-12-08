"""Spatial block CV accuracy: spectral RF vs AlphaEarth RF.

Reads the pooled block-CV confusion matrices (rows = reference, columns =
predicted) and writes a summary table and a comparison figure.

AI assistance: drafted with help from Claude (Anthropic), an AI assistant;
reviewed, edited and run by the author.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, DERIVED, FIGS, SHORT_NAMES, YEARS

cm = pd.read_csv(DATA / "accuracy_block_cv_confusion.csv")

rows = []
for _, r in cm.iterrows():
    M = np.array([[int(v) for v in row.split(",")] for row in r.matrix_rows_reference_cols_predicted.split("|")])
    n = M.sum()
    oa = np.trace(M) / n
    pe = (M.sum(0) * M.sum(1)).sum() / n ** 2
    kappa = (oa - pe) / (1 - pe)
    pa = np.diag(M) / M.sum(1)
    ua = np.diag(M) / M.sum(0)
    row = {"year": r.year, "model": r.model, "n_points": n, "overall": oa, "kappa": kappa}
    row.update({f"PA_{c}": v for c, v in zip(SHORT_NAMES, pa)})
    row.update({f"UA_{c}": v for c, v in zip(SHORT_NAMES, ua)})
    row.update({f"n_{c}": v for c, v in zip(SHORT_NAMES, M.sum(1))})
    rows.append(row)

summary = pd.DataFrame(rows)
summary.round(3).to_csv(DERIVED / "accuracy_block_cv_summary.csv", index=False)
print(summary[["year", "model", "n_points", "overall", "kappa"]].round(3).to_string(index=False))

# Figure: overall accuracy by year, plus producer's accuracy for pond and lagoon
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=170, gridspec_kw={"width_ratios": [1, 1.4]})
x = np.arange(len(YEARS))
w = 0.36
colors = {"spectral": "#b0b0b0", "alphaearth": "#1f6f73"}
labels = {"spectral": "Spectral RF (Sentinel-2 bands + indices)", "alphaearth": "AlphaEarth RF (64-D embeddings)"}

ax = axes[0]
for i, m in enumerate(["spectral", "alphaearth"]):
    vals = [summary.query("year == @y and model == @m").overall.item() for y in YEARS]
    bars = ax.bar(x + (i - 0.5) * w, vals, w, color=colors[m], label=labels[m])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}",
                ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([str(y) for y in YEARS])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Overall accuracy (spatial block CV)")
ax.set_title("Overall accuracy", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
cls = ["Pond", "Industrial", "Halite", "Marginal", "Lagoon", "Alluvium"]
xc = np.arange(len(cls))
for i, m in enumerate(["spectral", "alphaearth"]):
    vals = [summary.query("model == @m")[f"PA_{c}"].mean() for c in cls]
    ax.bar(xc + (i - 0.5) * w, vals, w, color=colors[m])
ax.set_xticks(xc)
ax.set_xticklabels(cls, fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Producer's accuracy (mean of 3 years)")
ax.set_title("Producer's accuracy by class", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)

fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.suptitle("Spectral vs AlphaEarth Random Forest — same training points, same 5 km spatial blocks",
             fontsize=11, fontweight="bold")
fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.2, wspace=0.25)
fig.savefig(FIGS / "fig_accuracy_comparison.png")
