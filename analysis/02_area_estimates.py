"""Pond area with 95% confidence intervals (Olofsson et al. 2014) and the
H1 / H2 test on annualized growth.

Strata on the AlphaEarth map: 1 = mapped pond, 2 = not pond within 300 m of
a mapped pond, 3 = all other pixels. Reference labels: 1 = pond, 0 = not
pond, 9 = unsure (excluded).

AI assistance: drafted with help from Claude (Anthropic), an AI assistant;
reviewed, edited and run by the author.
"""
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, DERIVED, FIGS, REF, YEARS, PIXEL_KM2

Z = 1.96
results = {}
strata_rows = []

for y in YEARS:
    s = pd.read_csv(REF / f"strata_counts_{y}.csv")["stratum"][0]
    counts = {int(k): float(v) for k, v in re.findall(r"(\d+)=([\d.E+-]+)", s)}
    area = {h: counts[h] * PIXEL_KM2 for h in counts}        # km2 per stratum
    total = sum(area.values())
    weight = {h: area[h] / total for h in area}

    ref = pd.read_csv(REF / f"reference_{y}.csv")
    ref = ref[ref.ref_pond.isin([0, 1])]                       # unsure (9) excluded

    p_hat, var = 0.0, 0.0
    for h in [1, 2, 3]:
        r = ref[ref.stratum == h]
        n, p = len(r), r.ref_pond.mean()
        p_hat += weight[h] * p
        var += weight[h] ** 2 * p * (1 - p) / (n - 1)
        strata_rows.append({"year": y, "stratum": h, "area_km2": area[h], "n": n,
                            "ponds": int(r.ref_pond.sum()), "proportion_pond": p})

    est, se = total * p_hat, total * np.sqrt(var)
    p1 = ref[ref.stratum == 1].ref_pond.mean()
    results[y] = {"map_area_km2": area[1], "area_km2": est, "se_km2": se,
                  "ci_low": est - Z * se, "ci_high": est + Z * se,
                  "users_acc_pond": p1, "producers_acc_pond": weight[1] * p1 / p_hat}

table = pd.DataFrame(results).T.rename_axis("year").reset_index()
table.round(3).to_csv(DERIVED / "pond_area_estimates.csv", index=False)
pd.DataFrame(strata_rows).round(4).to_csv(DERIVED / "pond_area_strata.csv", index=False)

# Annualized growth and the difference between the two periods
A = {y: results[y]["area_km2"] for y in YEARS}
V = {y: results[y]["se_km2"] ** 2 for y in YEARS}
g1, g2 = (A[2022] - A[2019]) / 3, (A[2024] - A[2022]) / 2
se_g1, se_g2 = np.sqrt(V[2022] + V[2019]) / 3, np.sqrt(V[2024] + V[2022]) / 2
delta = A[2024] / 2 - (5 / 6) * A[2022] + A[2019] / 3           # = G2 - G1
se_delta = np.sqrt(V[2024] / 4 + (5 / 6) ** 2 * V[2022] + V[2019] / 9)
lo, hi = delta - Z * se_delta, delta + Z * se_delta

if 2 * Z * se_delta > abs(g1):
    outcome = "inconclusive (CI width exceeds |G1|)"
elif hi < 0:
    outcome = "consistent with H1 (growth slowed)"
else:
    outcome = "consistent with H2 (no detectable slowdown)"

growth = {"G1_km2_per_yr": g1, "G1_ci95": Z * se_g1, "G2_km2_per_yr": g2, "G2_ci95": Z * se_g2,
          "delta": delta, "delta_ci_low": lo, "delta_ci_high": hi, "decision": outcome}

# Digitized pond footprints (outer dikes, one polygon per grid) as a cross-check
fp = pd.read_csv(DATA / "pond_footprint_areas.csv").set_index("year").footprint_km2
fp_g1, fp_g2 = (fp[2022] - fp[2019]) / 3, (fp[2024] - fp[2022]) / 2
growth.update({"footprint_km2": {int(k): v for k, v in fp.items()},
               "footprint_G1_km2_per_yr": fp_g1, "footprint_G2_km2_per_yr": fp_g2,
               "footprint_delta": fp_g2 - fp_g1,
               "footprint_within_ci": {int(y): bool(results[y]["ci_low"] <= fp[y] <= results[y]["ci_high"])
                                       for y in YEARS}})
table["footprint_km2"] = table.year.map(fp)
table.round(3).to_csv(DERIVED / "pond_area_estimates.csv", index=False)
(DERIVED / "growth_test.json").write_text(json.dumps(growth, indent=2))
print(table.round(2).to_string(index=False))
print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in growth.items()}, indent=2))

# Figure: price context (top) and pond area (bottom)
price = pd.read_csv(DATA / "lithium_price_usgs.csv")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.4), dpi=170, sharex=True,
                               gridspec_kw={"height_ratios": [1, 1.4]})
ax1.plot(price.year, price.price_usd_per_t / 1000, "-o", color="#b5651d", lw=2, ms=5)
for yy in YEARS:
    v = price.loc[price.year == yy, "price_usd_per_t"].item() / 1000
    ax1.annotate(f"${v:.1f}k", (yy, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax1.set_ylabel("Lithium carbonate\n(US$ thousand / t)")
ax1.set_ylim(0, 80)
ax1.set_title("Lithium price vs evaporation-pond area, Salar de Atacama", fontsize=11, fontweight="bold")
ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(axis="y", alpha=0.3)

est = table.area_km2.values
ci = Z * table.se_km2.values
ax2.errorbar(YEARS, est, yerr=ci, fmt="o", color="#1f6f73", capsize=6, lw=2, ms=8,
             label="Stratified estimate ± 95% CI")
ax2.plot(YEARS, table.map_area_km2.values, "s--", color="#9e9e9e", ms=7, label="Map pixel count (unadjusted)")
ax2.plot(YEARS, table.footprint_km2.values, "D:", color="#c0392b", ms=6, mfc="white", mew=1.5,
         label="Digitized pond footprint (incl. dikes)")
for yy, e, c in zip(YEARS, est, ci):
    ax2.annotate(f"{e:.0f} ± {c:.0f}", (yy, e), textcoords="offset points", xytext=(12, -18),
                 fontsize=8.5, color="#1f6f73")
ax2.set_ylabel("Pond area (km²)")
ax2.set_ylim(0, 130)
ax2.set_xticks(range(2019, 2025))
ax2.spines[["top", "right"]].set_visible(False)
ax2.grid(axis="y", alpha=0.3)
ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.text(0.01, 0.005, "Price: USGS Mineral Commodity Summaries 2024–2025 (U.S. annual average, battery-grade). "
         "Area: AlphaEarth RF map + 130 reference points per year.", fontsize=6.5, color="#444")
fig.tight_layout(rect=[0, 0.02, 1, 1])
fig.savefig(FIGS / "fig_price_vs_area.png")
