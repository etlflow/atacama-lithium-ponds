"""Shared paths, class definitions, raster reading and cartographic helpers.

AI assistance: drafted with help from Claude (Anthropic), an AI assistant;
reviewed, edited and run by the author.
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MAPS = DATA / "maps"
REF = DATA / "reference"
DERIVED = DATA / "derived"
FIGS = ROOT / "figures"
DERIVED.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

YEARS = [2019, 2022, 2024]
YEAR_LABELS = {2019: "2019 · pre-boom", 2022: "2022 · price peak", 2024: "2024 · post-crash"}

# Raster grid of the GEE exports: UTM 19S (EPSG:32719), 10 m, upper-left corner
E0, N0, RES = 545000, 7425000, 10
PIXEL_KM2 = (RES * RES) / 1e6
NODATA = 255

CLASS_NAMES = ["Evaporation pond", "Industrial / processing", "Halite nucleus",
               "Marginal salar", "Lagoon", "Alluvium / rock"]
SHORT_NAMES = ["Pond", "Industrial", "Halite", "Marginal", "Lagoon", "Alluvium"]
PALETTE = ["#4fc3c7", "#7a7a7a", "#efe6cf", "#c49a6c", "#2b6cb0", "#8d8466"]
NODATA_COLOR = "#d4d4d4"

CRS_LINE = "WGS 84 / UTM zone 19S (EPSG:32719) · 10 m pixels"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def read_map(year, model="alphaearth"):
    """Classified map exported from GEE (uint8, 255 = masked / no data)."""
    return np.array(Image.open(MAPS / f"class_{year}_{model}.tif"))


def extent_of(a, r0=0, c0=0):
    h, w = a.shape
    return [E0 + c0 * RES, E0 + (c0 + w) * RES, N0 - (r0 + h) * RES, N0 - r0 * RES]


def class_cmap():
    return ListedColormap(PALETTE + [NODATA_COLOR]), BoundaryNorm(list(range(8)), 7)


def to_display(a):
    b = a.astype(np.int16)
    b[b == NODATA] = 6
    return b


def km_grid(ax, step=10000):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xt = np.arange(np.ceil(x0 / step) * step, x1 + 1, step)
    yt = np.arange(np.ceil(y0 / step) * step, y1 + 1, step)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{int(v / 1000)}" for v in xt], fontsize=7)
    ax.set_yticklabels([f"{int(v / 1000)}" for v in yt], fontsize=7)
    ax.tick_params(length=2, pad=1)
    ax.grid(color="white", lw=0.4, alpha=0.6)


def north_arrow(ax, x=0.92, y=0.86, size=0.07):
    ax.annotate("", xy=(x, y + size), xytext=(x, y), xycoords="axes fraction",
                arrowprops=dict(facecolor="black", edgecolor="black", width=3,
                                headwidth=9, headlength=8))
    ax.text(x, y + size + 0.015, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=10, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.5))


def scale_bar(ax, length_km=10, x=0.06, y=0.05, segments=2):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    W, H = x1 - x0, y1 - y0
    bx, by = x0 + x * W, y0 + y * H
    L = length_km * 1000
    seg = L / segments
    hgt = 0.012 * H
    ax.add_patch(Rectangle((bx - 0.015 * W, by - 0.03 * H), L + 0.06 * W, hgt + 0.07 * H,
                           facecolor="white", alpha=0.8, edgecolor="none", zorder=4))
    for i in range(segments):
        ax.add_patch(Rectangle((bx + i * seg, by), seg, hgt,
                               facecolor="black" if i % 2 == 0 else "white",
                               edgecolor="black", lw=0.6, zorder=5))
    for i in range(segments + 1):
        v = length_km * i / segments
        lab = f"{int(v)}" if float(v).is_integer() else f"{v}"
        ax.text(bx + i * seg, by + hgt + 0.008 * H, lab + (" km" if i == segments else ""),
                ha="center", va="bottom", fontsize=7, zorder=6)


def dilate_blocks(mask, block=10, radius_blocks=10):
    """Approximate buffer: mask dilated on a coarse grid (block = 100 m, radius 1 km)."""
    h, w = mask.shape
    hb, wb = h // block, w // block
    blk = mask[:hb * block, :wb * block].reshape(hb, block, wb, block).any(axis=(1, 3))
    k = radius_blocks
    pad = np.pad(blk, k)
    out = np.zeros_like(blk)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= pad[k + dy:k + dy + hb, k + dx:k + dx + wb]
    full = np.zeros_like(mask)
    full[:hb * block, :wb * block] = np.repeat(np.repeat(out, block, 0), block, 1)
    return full
