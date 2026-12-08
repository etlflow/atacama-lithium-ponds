"""Methods workflow diagram for the site.

AI assistance: drafted with help from Claude (Anthropic), an AI assistant;
reviewed, edited and run by the author.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import FIGS

boxes = [
    (0.02, 0.62, "Sentinel-2 L2A\nannual median\n(Cloud Score+), 6 bands\n+ NDVI, NDWI, MNDWI", "#e8f1f2"),
    (0.02, 0.18, "AlphaEarth\nSatellite Embedding\n64-D, annual", "#e8f1f2"),
    (0.25, 0.40, "Training points\n6 classes, 2019/22/24\ncapped 60 / class / year", "#fdf3e1"),
    (0.47, 0.62, "Random Forest\n(spectral)", "#eeeeee"),
    (0.47, 0.18, "Random Forest\n(AlphaEarth)", "#d6ecec"),
    (0.68, 0.40, "Spatial block CV\n5 km blocks, 5 folds\n→ model choice", "#fdf3e1"),
    (0.86, 0.62, "Stratified reference\nsample (Olofsson)\n130 pts / year, blind", "#fdf3e1"),
    (0.86, 0.18, "Pond area ± 95% CI\nG₁, G₂, Δ → H1 / H2\nfrom→to transitions", "#d6ecec"),
]
fig, ax = plt.subplots(figsize=(11, 3.4), dpi=170)
ax.set_xlim(0, 1.04)
ax.set_ylim(0, 1)
ax.axis("off")
W, H = 0.15, 0.27
for x, y, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.01", facecolor=c, edgecolor="#555", lw=0.8))
    ax.text(x + W / 2, y + H / 2, t, ha="center", va="center", fontsize=7.8)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#333", lw=1.1))


arrow(0.17, 0.755, 0.47, 0.755)      # Sentinel-2 -> RF spectral
arrow(0.17, 0.315, 0.47, 0.315)      # AlphaEarth -> RF AlphaEarth
arrow(0.40, 0.60, 0.47, 0.68)        # training -> RF spectral
arrow(0.40, 0.48, 0.47, 0.40)        # training -> RF AlphaEarth
arrow(0.62, 0.72, 0.68, 0.62)        # RF spectral -> CV
arrow(0.62, 0.34, 0.68, 0.46)        # RF AlphaEarth -> CV
arrow(0.83, 0.58, 0.86, 0.70)        # CV -> reference sample
arrow(0.935, 0.62, 0.935, 0.45)      # reference sample -> results
ax.set_title("Workflow", fontsize=11, fontweight="bold", loc="left")
fig.tight_layout()
fig.savefig(FIGS / "fig_workflow.png")
print("workflow done")
