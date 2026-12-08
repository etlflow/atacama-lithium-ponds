"""Digitized pond footprints (GEE Section 20): areas, year-to-year additions,
and overlay with the AlphaEarth pond class.

Polygons are rasterized on the 10 m analysis grid (EPSG:32719) with
matplotlib.path, so areas here are pixel counts and differ slightly from the
geodesic areas Earth Engine reports.

AI assistance: drafted with help from Claude (Anthropic), an AI assistant;
reviewed, edited and run by the author.
"""
import json

import numpy as np
import pandas as pd
from matplotlib.path import Path

from common import DATA, DERIVED, YEARS, E0, N0, RES, PIXEL_KM2, read_map

FP_DIR = DATA / "footprints"


def lonlat_to_utm19s(lon, lat):
    """WGS 84 geographic -> UTM zone 19S (EPSG:32719), Krüger series."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    lon0 = np.radians(-69.0)
    phi, lam = np.radians(lat), np.radians(lon)
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    T, C = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2
    A = np.cos(phi) * (lam - lon0)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi)
             - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))
    x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120)
    y = k0 * (M + N * np.tan(phi) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                                     + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
    return x + 500000.0, y + 10000000.0


def rings(geojson):
    """Outer rings of every polygon, in UTM metres."""
    out = []
    for feat in geojson["features"]:
        g = feat["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            ring = np.array(poly[0])
            x, y = lonlat_to_utm19s(ring[:, 0], ring[:, 1])
            out.append(np.column_stack([x, y]))
    return out


def rasterize(polys, shape):
    """Pixel-centre inside test on the analysis grid."""
    mask = np.zeros(shape, bool)
    for p in polys:
        c0, c1 = int((p[:, 0].min() - E0) // RES), int((p[:, 0].max() - E0) // RES) + 1
        r0, r1 = int((N0 - p[:, 1].max()) // RES), int((N0 - p[:, 1].min()) // RES) + 1
        cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        pts = np.column_stack([E0 + (cc.ravel() + 0.5) * RES, N0 - (rr.ravel() + 0.5) * RES])
        inside = Path(p).contains_points(pts).reshape(cc.shape)
        mask[r0:r1, c0:c1] |= inside
    return mask


shape = read_map(2024).shape
polys = {y: rings(json.loads((FP_DIR / f"pond_footprint_{y}.geojson").read_text())) for y in YEARS}
masks = {y: rasterize(polys[y], shape) for y in YEARS}
gee = pd.read_csv(DATA / "pond_footprint_areas.csv").set_index("year").footprint_km2

rows = []
for y in YEARS:
    pond = read_map(y) == 0
    m = masks[y]
    rows.append({"year": y, "polygons": len(polys[y]), "footprint_gee_km2": gee[y],
                 "footprint_raster_km2": m.sum() * PIXEL_KM2,
                 "mapped_pond_inside_km2": (pond & m).sum() * PIXEL_KM2,
                 "mapped_pond_outside_km2": (pond & ~m).sum() * PIXEL_KM2,
                 "share_of_footprint_mapped_pond": (pond & m).sum() / m.sum()})
summary = pd.DataFrame(rows)
summary.round(3).to_csv(DERIVED / "pond_footprint_summary.csv", index=False)

change = []
for y0, y1 in [(2019, 2022), (2022, 2024), (2019, 2024)]:
    change.append({"from": y0, "to": y1,
                   "added_km2": (masks[y1] & ~masks[y0]).sum() * PIXEL_KM2,
                   "removed_km2": (masks[y0] & ~masks[y1]).sum() * PIXEL_KM2})
change = pd.DataFrame(change)
change.round(3).to_csv(DERIVED / "pond_footprint_change.csv", index=False)

np.savez_compressed(DERIVED / "pond_footprint_masks.npz", **{str(y): masks[y] for y in YEARS})

print(summary.round(3).to_string(index=False))
print(change.round(3).to_string(index=False))

# Figure: mapped pond vs digitized footprint, 2019 and 2024
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import FIGS, NODATA, NODATA_COLOR, CRS_LINE, extent_of, km_grid, north_arrow, scale_bar

r0, r1 = int((N0 - 7412000) / RES), int((N0 - 7378000) / RES)
c0, c1 = int((553000 - E0) / RES), int((578000 - E0) / RES)
cols = ["#f4f1ea", "#1f6f73", "#e08a2c", NODATA_COLOR]
names = ["Not pond", "Mapped pond inside footprint", "Mapped pond outside footprint", "Masked"]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.6))
for ax, y in zip(axes, [2019, 2024]):
    cls = read_map(y)[r0:r1, c0:c1]
    m = masks[y][r0:r1, c0:c1]
    v = np.zeros(cls.shape, np.int8)
    v[(cls == 0) & m] = 1
    v[(cls == 0) & ~m] = 2
    v[cls == NODATA] = 3
    ext = extent_of(cls, r0, c0)
    ax.imshow(v[::2, ::2], cmap=ListedColormap(cols), norm=BoundaryNorm(range(5), 4),
              extent=ext, interpolation="nearest")
    for p in polys[y]:
        ax.plot(p[:, 0], p[:, 1], color="black", lw=0.6)
    if y == 2024:
        add = (masks[2024] & ~masks[2019])[r0:r1, c0:c1]
        xs = E0 + (np.arange(c0, c1) + 0.5) * RES
        ys = N0 - (np.arange(r0, r1) + 0.5) * RES
        ax.contour(xs, ys, add.astype(float), levels=[0.5], colors="#c0392b", linewidths=1.6)
    s = summary.set_index("year").loc[y]
    ax.set_title(f"{y}: footprint {s.footprint_gee_km2:.1f} km²\n"
                 f"mapped pond outside it {s.mapped_pond_outside_km2:.1f} km²", loc="left")
    km_grid(ax, 5000)
    north_arrow(ax, x=0.9, y=0.84)
    scale_bar(ax, 5)
    ax.set_xlabel("Easting (km)")
axes[0].set_ylabel("Northing (km)")
handles = [Patch(facecolor=c, edgecolor="#555", lw=0.4, label=n) for c, n in zip(cols, names)]
handles += [Line2D([], [], color="black", lw=0.8, label="Digitized footprint"),
            Line2D([], [], color="#c0392b", lw=1.6, label="Footprint added 2019–2024")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
fig.text(0.5, -0.03, CRS_LINE + "\nPond class from the AlphaEarth Random Forest maps; footprints digitized "
         "on each year's Sentinel-2 composite.", ha="center", fontsize=7, color="#444")
fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.2, wspace=0.18)
fig.savefig(FIGS / "fig_footprint_vs_map.png")
