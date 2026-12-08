# Did Lithium Ponds Follow the Price? Salar de Atacama, 2019–2024

GIST 501b remote sensing mini project. Maps lithium evaporation ponds in the Salar de Atacama (Chile) for 2019, 2022 and 2024, compares a spectral Sentinel-2 Random Forest with an AlphaEarth-embedding Random Forest under spatial block cross-validation, and estimates pond area with 95% confidence intervals using a stratified reference sample (Olofsson et al., 2014).

**Site:** https://etlflow.github.io/atacama-lithium-ponds/

## Main results

| Year | Pond area, stratified estimate (km²) | 95% CI | Digitized footprint (km²) | Map pixel count (km²) |
|---|---|---|---|---|
| 2019 | 62.6 | 29.2 – 96.0 | 59.0 | 113.3 |
| 2022 | 60.2 | 44.4 – 76.1 | 59.0 | 68.1 |
| 2024 | 54.4 | 46.6 – 62.2 | 59.8 | 68.4 |

- AlphaEarth overall accuracy 0.88 / 0.93 / 0.95 vs spectral 0.74 / 0.78 / 0.86 (5 km spatial blocks, 5 folds).
- Growth test (H1 price response vs H2 construction lag): Δ = −2.1 km²/yr, 95% CI −19.8 to +15.6 → inconclusive under the pre-registered rule.
- Digitized pond footprints (outer dikes, GEE Section 20): 59.0 / 59.0 / 59.8 km², inside every 95% CI; growth +0.02 → +0.39 km²/yr.

## Repository layout

```
gee/atacama_lithium_ponds.js     Earth Engine script: composites, embeddings, classification,
                                 block CV, exports, reference-sample labeling app
analysis/                        Python: accuracy, area estimates, maps, transitions, figures
  common.py                      paths, classes, raster reading, cartography helpers
  01_accuracy.py                 block-CV accuracy summary + comparison figure
  02_area_estimates.py           Olofsson stratified area, G1, G2, Δ, price figure
  03_maps_and_transitions.py     study area, class maps, change maps, transition matrices
  04_workflow.py                 methods diagram
  05_footprints.py               digitized footprints: rasterized areas, additions, overlay figure
data/maps/                       classified GeoTIFFs exported from GEE (uint8, 255 = masked)
data/reference/                  blind reference labels + stratum pixel counts per year
data/accuracy_block_cv_confusion.csv   pooled block-CV confusion matrices
data/lithium_price_usgs.csv      USGS annual lithium carbonate price (context)
data/pond_footprint_areas.csv    hand-digitized pond footprint areas (GEE Section 20)
data/footprints/                 digitized footprint polygons per year (GeoJSON, WGS 84)
data/derived/                    tables produced by the analysis scripts
figures/                         figures used on the site
index.qmd, _quarto.yml, styles.css, references.bib   Quarto site
```

## Reproduce

1. **Earth Engine** (Code Editor): open `gee/atacama_lithium_ponds.js`, draw the ten training-point imports described in Section 7, run with `RUN_CLASSIFICATION = true`, and run the export tasks (Drive GeoTIFFs, accuracy table, asset maps). Then set `EXPORT_REFERENCE_SAMPLES = true` to export the reference points and stratum counts, and use `RUN_REFERENCE_LABELING = true` with `YEAR_TO_LABEL` to label each year.
2. **Python** (3.10+): `pip install -r analysis/requirements.txt`, then from `analysis/` run `01_accuracy.py`, `02_area_estimates.py`, `03_maps_and_transitions.py`, `04_workflow.py`, `05_footprints.py`.
3. **Site:** `quarto preview`; pushing to `main` builds and deploys to GitHub Pages via `.github/workflows/publish.yml`.

## Data sources

- Sentinel-2 L2A surface reflectance (Copernicus), `COPERNICUS/S2_SR_HARMONIZED`
- Cloud Score+ (Google), `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`
- Google Satellite Embedding V1 (AlphaEarth Foundations), `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` — "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
- SRTM 1 arc-second DEM, `USGS/SRTMGL1_003`
- USGS Mineral Commodity Summaries 2024 and 2025 (lithium carbonate price)

## AI use statement

Portions of the code and documentation in this repository were drafted with help from Claude (Anthropic), an AI assistant, and were reviewed, edited and run by the author. The research question, study design decisions, all training labels and all reference (accuracy) labels are the author's own.
