# Adonia 2026 Coupled Global Climate Model (v10)

Self-contained Python physical climate solver and `4 km` World Robinson (`ESRI:54030`) Köppen–Geiger downscaler for the **Adonia 2026 GIS Physical Geography Atlas**. All paths resolve relative to the repository root, and every tracked file is under GitHub's `50 MB` standard limit (no Git LFS required).

---

## Planetary Constants (1.00 AU Baseline)
- **Radius:** `6,371.0 km` | **Gravity:** `9.807 m/s²` (`1.0 g`)
- **Solar Constant:** `1,361 W/m²` | **Obliquity:** `24.3°` | **Rotation (`Ω`):** `7.292115e-5 rad/s`
- **4 km Grid:** `8,503 × 4,313` pixels in `ESRI:54030` (World Robinson)

---

## Repository Layout
- `scripts/07_global_climate_model.py` — 12-month `0.5°` spherical climate PDE solver:
  1. Migrating ITCZ, sea-level pressure (`MSLP`), and Ekman–Guldberg–Mohn surface winds (`U`, `V`) with terrain barrier deflection
  2. Wind-driven Barotropic Stommel–Munk ocean gyres, circumpolar channels, and advective–diffusive SST (`SST`)
  3. Upwind maritime-advection / radiative-relaxation surface air temperature (`T_sl`, v10 continentality)
  4. Moisture advection + orographic depletion (`L_rain`), ITCZ convection, subtropical subsidence, and storm-track precipitation (`P_05`, `Q_05`)
- `scripts/08_koppen_and_atlas_climate.py` — `4 km` Robinson downscaler (`-6.5 °C/km` lapse rate, `4 km` terrain slope orographic rain/shadow, canonical Okaiken seasonal blend) and exact Beck et al. (2018) 30-class Köppen–Geiger classifier, GeoTIFF/GeoPackage exporter, and QA plotter.
- `dem/` — `4 km` land elevation (`Adonia_DEM_Land_4km.tif`) and hillshade (`Adonia_Hillshade_4km.tif`).
- `reference/` — `4 km` land/ellipse masks, `207`-country borders (`Adonia_Land_2026_54030.gpkg`), and Okaiken seasonal precipitation anchors.
- *(Note: `climate/Adonia_Climate_Monthly_0p5deg.npz` is excluded from Git to avoid large-file warnings and is generated automatically in ~70 seconds when you run `python scripts/07_global_climate_model.py`.)*

---

## Quick Start

1. **Install Python dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Stage 7 (`0.5°` global climate solver, ~60–90 seconds):**
   ```bash
   python scripts/07_global_climate_model.py
   ```
   Creates `climate/Adonia_Climate_Monthly_0p5deg.npz`, `climate/Adonia_Ocean_Currents_2026.gpkg`, `climate/Adonia_Winds_2026.gpkg`, and `qa/07_*.png`.

3. **Run Stage 8 (`4 km` downscaling & Köppen–Geiger maps, ~4–5 minutes):**
   ```bash
   python scripts/08_koppen_and_atlas_climate.py
   ```
   Outputs all `4 km` temperature, precipitation, wind, ocean-current, and Köppen–Geiger GeoTIFFs + `climate/Adonia_Koppen_Geiger_2026.gpkg` + `qa/*.png`.

---

## Key Tunable Physics Knobs (`scripts/07_global_climate_model.py`)
- **Continentality & Seasonal Swing (`solve_surface_air_temp`):**
  - `C_cont = 1.0 - np.exp(-d_coast_km / 520.0)` — e-folding inland distance scale (`520 km`)
  - `tau_base = 85_000.0 + 35_000.0 * (1.0 - C_cont)` — faster radiative tracking inland, slower near coasts
  - `K_mix = 1.1e5` — horizontal turbulent heat diffusivity (`m²/s`)
  - `polar_drop` (`26.0 °C` above `|lat| > 34°`) & `sum_boost` (`11.0 °C` centered at `|lat| = 42°`) — continental winter cooling & summer heating amplitudes
- **Moisture & Deserts (`solve_global_precip`):**
  - `L_rain = 2400_000.0 - 2020_000.0 * barrier_loss` — rainout distance (`2,400 km` lowlands down to `380 km` over mountains)
  - `sub_strength` — subtropical high drying strength (modulates west-margin cold-current deserts vs. warm-WBC east coasts)
  - `q_att = np.clip(0.24 + 0.76 * (q_full / 0.75), 0.14, 1.35)` — moisture attenuation floor limiting minimum convective rain inside deep continental rain-shadows
