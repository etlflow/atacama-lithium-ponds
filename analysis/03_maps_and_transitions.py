"""Study-area map, yearly class maps, pond change maps, from->to transition
matrices and the "what did new ponds replace" chart (AlphaEarth maps).

Map-based change is unadjusted post-classification comparison; area change
with confidence intervals comes from 02_area_estimates.py.

AI assistance: drafted with help from Claude (Anthropic), an AI assistant;
reviewed, edited and run by the author.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from common import (YEARS, YEAR_LABELS, CLASS_NAMES, SHORT_NAMES, PALETTE, NODATA, NODATA_COLOR,
                    PIXEL_KM2, N0, E0, CRS_LINE, DERIVED, FIGS, read_map, extent_of, class_cmap,
                    to_display, km_grid, north_arrow, scale_bar, dilate_blocks)

maps = {y: read_map(y) for y in YEARS}
cmap, norm = class_cmap()
S = 4  # display stride (40 m) for full-AOI figures

legend_classes = [Patch(facecolor=c, edgecolor="#555", lw=0.4, label=n) for c, n in zip(PALETTE, CLASS_NAMES)]
legend_classes.append(Patch(facecolor=NODATA_COLOR, edgecolor="#555", lw=0.4, label="Masked (slope ≥ 8°)"))

# ---------------------------------------------------------------- study area
fig, ax = plt.subplots(figsize=(7.2, 7.4), dpi=170)
a = maps[2024]
ax.imshow(to_display(a[::S, ::S]), cmap=cmap, norm=norm, extent=extent_of(a), interpolation="nearest")
km_grid(ax)
north_arrow(ax)
scale_bar(ax, 10)
labels = [((566000, 7406500), "Pond cluster N"), ((557500, 7399500), "Pond cluster C"),
          ((573500, 7389500), "Pond cluster S"), ((578000, 7402000), "Halite nucleus"),
          ((591000, 7393000), "Marginal\nsalar"), ((585500, 7419000), "Lagoons"),
          ((558500, 7377500), "Cordón de Lila\n(masked)")]
for (x, y), t in labels:
    ax.text(x, y, t, fontsize=8.5, fontweight="bold", ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="#444", lw=0.5, alpha=0.85, boxstyle="round,pad=0.25"))
ax.set_xlabel("Easting (km)", fontsize=8)
ax.set_ylabel("Northing (km)", fontsize=8)
ax.set_title("Study area: Salar de Atacama, Antofagasta Region, Chile", fontsize=11, fontweight="bold")
inset = ax.inset_axes([0.03, 0.865, 0.3, 0.1])
inset.set_xticks([]); inset.set_yticks([])
inset.text(0.5, 0.5, "≈ 23.3–23.8° S, 68.0–68.6° W\n55 × 60 km AOI · 2,300 m a.s.l.\nhyperarid closed basin",
           ha="center", va="center", fontsize=7)
inset.set_facecolor("white")
fig.legend(handles=legend_classes, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.5, 0.025))
fig.text(0.5, 0.005, CRS_LINE + " · land cover: AlphaEarth RF, 2024", ha="center", fontsize=6.5, color="#444")
fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.14)
fig.savefig(FIGS / "fig_study_area.png")
plt.close(fig)

# ---------------------------------------------------------------- class maps
fig, axes = plt.subplots(1, 3, figsize=(13, 5.6), dpi=170)
for ax, y in zip(axes, YEARS):
    ax.imshow(to_display(maps[y][::S, ::S]), cmap=cmap, norm=norm, extent=extent_of(maps[y]),
              interpolation="nearest")
    ax.set_title(YEAR_LABELS[y], fontsize=11, fontweight="bold")
    km_grid(ax)
    north_arrow(ax)
    scale_bar(ax, 10)
    ax.set_xlabel("Easting (km)", fontsize=8)
axes[0].set_ylabel("Northing (km)", fontsize=8)
fig.legend(handles=legend_classes, loc="lower center", ncol=7, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 0.03))
fig.suptitle("Land cover of the Salar de Atacama — AlphaEarth Random Forest classification",
             fontsize=13, fontweight="bold", y=0.985)
fig.text(0.5, 0.005, CRS_LINE + " · Data: Google Satellite Embedding V1 (AlphaEarth Foundations); "
         "Sentinel-2 L2A (Copernicus)", ha="center", fontsize=7, color="#444")
fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.15, wspace=0.12)
fig.savefig(FIGS / "fig_classmaps_alphaearth.png")
plt.close(fig)

# ---------------------------------------------------------------- transitions
def transition(a, b):
    v = (a != NODATA) & (b != NODATA)
    idx = a[v].astype(np.int64) * 6 + b[v]
    return np.bincount(idx, minlength=36).reshape(6, 6) * PIXEL_KM2


for y0, y1 in [(2019, 2022), (2022, 2024), (2019, 2024)]:
    M = transition(maps[y0], maps[y1])
    pd.DataFrame(M, index=[f"{n} {y0}" for n in SHORT_NAMES],
                 columns=[f"{n} {y1}" for n in SHORT_NAMES]).round(2).to_csv(
        DERIVED / f"transition_ae_{y0}_{y1}.csv")

# ---------------------------------------------------------------- pond change maps
r0, r1 = int((N0 - 7412000) / 10), int((N0 - 7378000) / 10)
c0, c1 = int((553000 - E0) / 10), int((578000 - E0) / 10)


def change(a, b):
    out = np.zeros(a.shape, np.int8)
    valid = (a != NODATA) & (b != NODATA)
    out[(a == 0) & (b == 0)] = 1
    out[(a != 0) & (b == 0) & valid] = 2
    out[(a == 0) & (b != 0) & valid] = 3
    out[~valid] = 4
    return out


ccols = ["#f4f1ea", "#4fc3c7", "#d7301f", "#6a51a3", NODATA_COLOR]
cnames = ["Not pond in either year", "Pond in both years", "New pond (gain)", "Pond lost (loss)", "Masked"]
fig, axes = plt.subplots(1, 2, figsize=(10, 7.4), dpi=170)
for ax, (y0, y1) in zip(axes, [(2019, 2024), (2022, 2024)]):
    a, b = maps[y0][r0:r1, c0:c1], maps[y1][r0:r1, c0:c1]
    ch = change(a, b)
    ax.imshow(ch[::2, ::2], cmap=ListedColormap(ccols), norm=BoundaryNorm(range(6), 5),
              extent=extent_of(a, r0, c0), interpolation="nearest")
    gain, loss = (ch == 2).sum() * PIXEL_KM2, (ch == 3).sum() * PIXEL_KM2
    ax.set_title(f"{y0} → {y1}\nmapped gain {gain:.1f} km² · loss {loss:.1f} km²", fontsize=10.5, fontweight="bold")
    km_grid(ax, 5000)
    north_arrow(ax, x=0.9, y=0.86)
    scale_bar(ax, 5)
    ax.set_xlabel("Easting (km)", fontsize=8)
axes[0].set_ylabel("Northing (km)", fontsize=8)
fig.legend(handles=[Patch(facecolor=c, edgecolor="#555", lw=0.4, label=n) for c, n in zip(ccols, cnames)],
           loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.03))
fig.suptitle("Evaporation-pond change, pond clusters (AlphaEarth maps, unadjusted)", fontsize=12.5,
             fontweight="bold", y=0.985)
fig.text(0.5, 0.005, CRS_LINE + " · Gains and losses inside pond clusters largely reflect the pond operating "
         "cycle and classification noise.", ha="center", fontsize=7, color="#444")
fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12, wspace=0.15)
fig.savefig(FIGS / "fig_pond_change.png")
plt.close(fig)

# ---------------------------------------------------------------- what did new ponds replace
names = ["Industrial /\nprocessing", "Halite\nnucleus", "Marginal\nsalar", "Lagoon", "Alluvium /\nrock"]
rows, vals = [], {}
for y0, y1 in [(2019, 2022), (2022, 2024)]:
    a, b = maps[y0], maps[y1]
    near = dilate_blocks(a == 0)                     # within ~1 km of earlier-year ponds
    vals[(y0, y1)] = [((a == i) & (b == 0) & near).sum() * PIXEL_KM2 for i in range(1, 6)]
    for i, v in zip(range(1, 6), vals[(y0, y1)]):
        rows.append({"period": f"{y0}-{y1}", "from_class": SHORT_NAMES[i], "to_pond_km2": round(v, 3)})
pd.DataFrame(rows).to_csv(DERIVED / "new_pond_sources.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=170)
x, w = np.arange(5), 0.38
for k, ((y0, y1), col) in enumerate(zip(vals, ["#9ecae1", "#1f6f73"])):
    bars = ax.bar(x + (k - 0.5) * w, vals[(y0, y1)], w, color=col, label=f"{y0} → {y1}")
    for bb in bars:
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.1, f"{bb.get_height():.1f}",
                ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylabel("Area mapped as converted to pond (km²)")
ax.set_title("What land cover did new ponds replace?\n(mapped transitions within 1 km of existing ponds)",
             fontsize=10.5)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGS / "fig_pond_replaced.png")
plt.close(fig)
print("maps and transitions done")
