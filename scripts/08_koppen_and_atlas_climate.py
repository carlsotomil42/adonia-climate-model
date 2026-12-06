# -*- coding: utf-8 -*-
"""Step 8: High-resolution 4 km ESRI:54030 Climate Downscaling & World-Wide Koppen-Geiger Map.
Reads 12-month 0.5 deg climate fields from Step 7, downscales on the 8503 x 4313 grid using
4 km DEM lapse rates (-6.5 C/km), 4 km terrain-slope orographic lifting & rain-shadowing,
and canonical Okaiken seasonal precipitation, then computes exact Beck et al. (2018) 30-class
Koppen-Geiger classification, GeoTIFFs, vector GPKG, and QA plates."""
import os
import time
import math
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.warp import reproject, Resampling
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from shapely import make_valid
from shapely.geometry import shape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ATLAS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(ATLAS_DIR, "reference")
DEM_DIR = os.path.join(ATLAS_DIR, "dem")
CLIM_DIR = os.path.join(ATLAS_DIR, "climate")
QA_DIR = os.path.join(ATLAS_DIR, "qa")
os.makedirs(CLIM_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

OK_GIS_DIR = os.path.join(REF_DIR, "okaiken_precip")
OK_ANN_TIF = os.path.join(OK_GIS_DIR, "Okaiken_precip_annual_mm.tif")
OK_DJF_TIF = os.path.join(OK_GIS_DIR, "Okaiken_precip_DJF_mm_per_month.tif")
OK_JJA_TIF = os.path.join(OK_GIS_DIR, "Okaiken_precip_JJA_mm_per_month.tif")

CRS_54030 = "ESRI:54030"
CRS_4326 = "EPSG:4326"

# Beck et al. (2018) 30-class Koppen-Geiger official table:
# id: (code, name, group, (R, G, B))
KOPPEN_META = {
    1:  ("Af",  "Tropical, rainforest",                       "Tropical (A)",     (  0,   0, 255)),
    2:  ("Am",  "Tropical, monsoon",                          "Tropical (A)",     (  0, 120, 255)),
    3:  ("Aw",  "Tropical, savannah",                         "Tropical (A)",     ( 70, 170, 250)),
    4:  ("BWh", "Arid, desert, hot",                          "Arid (B)",         (255,   0,   0)),
    5:  ("BWk", "Arid, desert, cold",                         "Arid (B)",         (255, 150, 150)),
    6:  ("BSh", "Arid, steppe, hot",                          "Arid (B)",         (245, 165,   0)),
    7:  ("BSk", "Arid, steppe, cold",                         "Arid (B)",         (255, 220, 100)),
    8:  ("Csa", "Temperate, dry summer, hot summer",          "Temperate (C)",    (255, 255,   0)),
    9:  ("Csb", "Temperate, dry summer, warm summer",         "Temperate (C)",    (200, 200,   0)),
    10: ("Csc", "Temperate, dry summer, cold summer",         "Temperate (C)",    (150, 150,   0)),
    11: ("Cwa", "Temperate, dry winter, hot summer",          "Temperate (C)",    (150, 255, 150)),
    12: ("Cwb", "Temperate, dry winter, warm summer",         "Temperate (C)",    (100, 200, 100)),
    13: ("Cwc", "Temperate, dry winter, cold summer",         "Temperate (C)",    ( 50, 150,  50)),
    14: ("Cfa", "Temperate, no dry season, hot summer",       "Temperate (C)",    (200, 255,  80)),
    15: ("Cfb", "Temperate, no dry season, warm summer",      "Temperate (C)",    (100, 255,  80)),
    16: ("Cfc", "Temperate, no dry season, cold summer",      "Temperate (C)",    ( 50, 200,   0)),
    17: ("Dsa", "Cold, dry summer, hot summer",               "Continental (D)",  (255,   0, 255)),
    18: ("Dsb", "Cold, dry summer, warm summer",              "Continental (D)",  (200,   0, 200)),
    19: ("Dsc", "Cold, dry summer, cold summer",              "Continental (D)",  (150,  50, 150)),
    20: ("Dsd", "Cold, dry summer, very cold winter",         "Continental (D)",  (150, 100, 150)),
    21: ("Dwa", "Cold, dry winter, hot summer",               "Continental (D)",  (170, 175, 255)),
    22: ("Dwb", "Cold, dry winter, warm summer",              "Continental (D)",  ( 90, 120, 220)),
    23: ("Dwc", "Cold, dry winter, cold summer",              "Continental (D)",  ( 75,  80, 180)),
    24: ("Dwd", "Cold, dry winter, very cold winter",         "Continental (D)",  ( 50,   0, 135)),
    25: ("Dfa", "Cold, no dry season, hot summer",            "Continental (D)",  (  0, 255, 255)),
    26: ("Dfb", "Cold, no dry season, warm summer",           "Continental (D)",  ( 55, 200, 255)),
    27: ("Dfc", "Cold, no dry season, cold summer",           "Continental (D)",  (  0, 125, 125)),
    28: ("Dfd", "Cold, no dry season, very cold winter",      "Continental (D)",  (  0,  70,  95)),
    29: ("ET",  "Polar, tundra",                              "Polar (E)",        (178, 178, 178)),
    30: ("EF",  "Polar, frost / perpetual ice",               "Polar (E)",        (102, 102, 102)),
}


def write_gtiff(path, arr, profile, desc=""):
    p = profile.copy()
    with rasterio.open(path, "w", **p) as dst:
        if arr.ndim == 2:
            dst.write(arr, 1)
        else:
            for i in range(arr.shape[0]):
                dst.write(arr[i], i + 1)
        if desc:
            dst.update_tags(DESCRIPTION=desc)


def build_4km_lonlat(H, W, transform, ell_mask):
    """Fast inverse ESRI:54030 -> EPSG:4326 coordinate grids via 4x coarse sampling + bilinear upsample."""
    tf43 = Transformer.from_crs(CRS_54030, CRS_4326, always_xy=True)
    step = 4
    rs_c = np.arange(0, H + step, step)
    cs_c = np.arange(0, W + step, step)
    rg_c, cg_c = np.meshgrid(rs_c, cs_c, indexing="ij")
    xm_c = transform.c + (cg_c + 0.5) * transform.a
    ym_c = transform.f + (rg_c + 0.5) * transform.e

    # Clamp inside ellipse slightly for clean inverse
    lo_c, la_c = tf43.transform(xm_c, ym_c)
    bad = (~np.isfinite(lo_c)) | (~np.isfinite(la_c)) | (np.abs(lo_c) > 180.01) | (np.abs(la_c) > 90.0)
    # Fill outside ellipse using nearest valid inner column along each row
    for r in range(lo_c.shape[0]):
        good = np.where(~bad[r])[0]
        if len(good):
            lo_c[r, :good[0]] = -180.0
            lo_c[r, good[-1] + 1:] = 180.0
            la_c[r, :good[0]] = la_c[r, good[0]]
            la_c[r, good[-1] + 1:] = la_c[r, good[-1]]
        else:
            lo_c[r, :] = 0.0
            la_c[r, :] = 90.0 if r < lo_c.shape[0] // 2 else -90.0

    rr_g, cc_g = np.meshgrid(
        np.arange(H, dtype=np.float32) / step,
        np.arange(W, dtype=np.float32) / step,
        indexing="ij",
    )
    lon_4km = np.clip(
        map_coordinates(lo_c.astype(np.float32), [rr_g, cc_g], order=1, mode="nearest"),
        -180.0, 180.0
    ).astype(np.float32)
    lat_4km = np.clip(
        map_coordinates(la_c.astype(np.float32), [rr_g, cc_g], order=1, mode="nearest"),
        -89.75, 89.75
    ).astype(np.float32)
    return lon_4km, lat_4km


def sample_0p5_to_4km(arr_05, sample_r, sample_c):
    """Sample a (360, 720) 0.5-deg periodic field onto (4313, 8503) precomputed coords."""
    pad = np.pad(arr_05.astype(np.float32), ((0, 0), (1, 1)), mode="wrap")
    return map_coordinates(pad, [sample_r, sample_c], order=1, mode="nearest").astype(np.float32)


def classify_koppen(T_mat, T_hot, T_cold, n_ge10, P_ann, P_dry, P_sum, P_win, P_sdry, P_swet, P_wdry, P_wwet, land26):
    """Exact Peel et al. (2007) / Beck et al. (2018) 30-class Koppen-Geiger classifier."""
    kg = np.zeros(T_mat.shape, dtype=np.uint8)
    valid = land26 & np.isfinite(T_mat) & np.isfinite(P_ann)

    # E: Polar
    is_E = valid & (T_hot < 10.0)
    kg[is_E & (T_hot <= 0.0)] = 30  # EF
    kg[is_E & (T_hot >  0.0)] = 29  # ET

    # B: Arid
    rem = valid & (~is_E)
    p_thresh = np.where(
        P_win >= 0.70 * P_ann, 2.0 * T_mat,
        np.where(P_sum >= 0.70 * P_ann, 2.0 * T_mat + 28.0, 2.0 * T_mat + 14.0)
    )
    p_thresh = np.maximum(p_thresh, 2.0)
    is_B = rem & (P_ann < 10.0 * p_thresh)
    is_BW = is_B & (P_ann < 5.0 * p_thresh)
    is_BS = is_B & (~is_BW)
    kg[is_BW & (T_mat >= 18.0)] = 4  # BWh
    kg[is_BW & (T_mat <  18.0)] = 5  # BWk
    kg[is_BS & (T_mat >= 18.0)] = 6  # BSh
    kg[is_BS & (T_mat <  18.0)] = 7  # BSk

    # A: Tropical
    rem = rem & (~is_B)
    is_A = rem & (T_cold >= 18.0)
    kg[is_A & (P_dry >= 60.0)] = 1  # Af
    is_Am = is_A & (P_dry < 60.0) & (P_dry >= (100.0 - P_ann / 25.0))
    kg[is_Am] = 2                   # Am
    kg[is_A & (P_dry < 60.0) & (~is_Am)] = 3  # Aw

    # C & D: Temperate vs Continental
    rem = rem & (~is_A)
    is_C = rem & (T_cold > 0.0)
    is_D = rem & (T_cold <= 0.0)

    is_dry_s = (P_sdry < 40.0) & (P_sdry < (P_wwet / 3.0))
    is_dry_w = (~is_dry_s) & (P_wdry < (P_swet / 10.0))
    is_f = (~is_dry_s) & (~is_dry_w)

    # C heat suffix: a (>=22), b (<22 & n>=4), c (n<4)
    c_a = is_C & (T_hot >= 22.0)
    c_b = is_C & (T_hot < 22.0) & (n_ge10 >= 4)
    c_c = is_C & (T_hot < 22.0) & (n_ge10 < 4)

    kg[is_C & is_dry_s & c_a] = 8;  kg[is_C & is_dry_s & c_b] = 9;  kg[is_C & is_dry_s & c_c] = 10
    kg[is_C & is_dry_w & c_a] = 11; kg[is_C & is_dry_w & c_b] = 12; kg[is_C & is_dry_w & c_c] = 13
    kg[is_C & is_f     & c_a] = 14; kg[is_C & is_f     & c_b] = 15; kg[is_C & is_f     & c_c] = 16

    # D heat suffix: d (T_cold < -38), else a/b/c
    d_d = is_D & (T_cold < -38.0)
    d_a = is_D & (~d_d) & (T_hot >= 22.0)
    d_b = is_D & (~d_d) & (T_hot < 22.0) & (n_ge10 >= 4)
    d_c = is_D & (~d_d) & (T_hot < 22.0) & (n_ge10 < 4)

    kg[is_D & is_dry_s & d_a] = 17; kg[is_D & is_dry_s & d_b] = 18; kg[is_D & is_dry_s & d_c] = 19; kg[is_D & is_dry_s & d_d] = 20
    kg[is_D & is_dry_w & d_a] = 21; kg[is_D & is_dry_w & d_b] = 22; kg[is_D & is_dry_w & d_c] = 23; kg[is_D & is_dry_w & d_d] = 24
    kg[is_D & is_f     & d_a] = 25; kg[is_D & is_f     & d_b] = 26; kg[is_D & is_f     & d_c] = 27; kg[is_D & is_f     & d_d] = 28

    return kg


def main():
    t0 = time.time()
    with rasterio.open(os.path.join(REF_DIR, "land_mask_2026.tif")) as s:
        land26 = s.read(1) > 0
        CRS = s.crs
        TFM = s.transform
        H, W = s.height, s.width
    with rasterio.open(os.path.join(REF_DIR, "world_ellipse_mask.tif")) as s:
        ell = s.read(1) > 0
    with rasterio.open(os.path.join(DEM_DIR, "Adonia_DEM_Land_4km.tif")) as s:
        dem_land = np.where(s.read(1) > -9000.0, s.read(1), 0.0).astype(np.float32)
    with rasterio.open(os.path.join(DEM_DIR, "Adonia_Hillshade_4km.tif")) as s:
        hs_raw = s.read(1)
        hs_norm = np.where(hs_raw > -9000.0, np.clip(hs_raw / 255.0, 0.35, 1.0), 0.85).astype(np.float32)

    print("1. Computing fast 4km inverse Robinson -> lon/lat sampling coordinates...")
    lon_4km, lat_4km = build_4km_lonlat(H, W, TFM, ell)
    sample_r = np.clip((lat_4km + 89.75) / 0.5, 0.0, 359.0).astype(np.float32)
    sample_c = (((lon_4km + 179.75) % 360.0) / 0.5 + 1.0).astype(np.float32)
    is_nh_land = (lat_4km >= 0.0)

    # Precompute 4 km smoothed terrain slope (north-up grid: gz_y_north = -d(zs)/d(row) / 4000m)
    zs = gaussian_filter(np.where(land26, dem_land, 0.0), sigma=3.0)
    d_row, d_col = np.gradient(zs / 4000.0)
    gz_x = np.where(land26, d_col, 0.0).astype(np.float32)
    gz_y = np.where(land26, -d_row, 0.0).astype(np.float32)

    # Reproject canonical Okaiken DJF / JJA / ANN precip inside Okaiken_Footprint_54030.gpkg
    ok_g = gpd.read_file(os.path.join(REF_DIR, "Okaiken_Footprint_54030.gpkg"))
    ok_mask = (rasterize([(g, 1) for g in ok_g.geometry], out_shape=(H, W), transform=TFM, fill=0, dtype="uint8") > 0) & land26
    ok_djf = np.zeros((H, W), dtype=np.float32)
    ok_jja = np.zeros((H, W), dtype=np.float32)
    for src_p, dst_arr in [(OK_DJF_TIF, ok_djf), (OK_JJA_TIF, ok_jja)]:
        if os.path.exists(src_p):
            with rasterio.open(src_p) as osr:
                reproject(
                    source=rasterio.band(osr, 1), destination=dst_arr,
                    src_transform=osr.transform, src_crs=osr.crs,
                    dst_transform=TFM, dst_crs=CRS,
                    resampling=Resampling.bilinear, dst_nodata=0.0,
                )
    ok_valid = ok_mask & np.isfinite(ok_djf) & (ok_djf > 0) & np.isfinite(ok_jja) & (ok_jja > 0)

    print("2. Loading 12-month 0.5 deg global climate archive & streaming 4 km downscaling...")
    clim = np.load(os.path.join(CLIM_DIR, "Adonia_Climate_Monthly_0p5deg.npz"))
    T_sl_05 = clim["T_sl"]
    P_05 = clim["P_05"]
    Q_05 = clim["Q_05"]
    U_05 = clim["U"]
    V_05 = clim["V"]
    SST_05 = clim["SST"]
    MSLP_05 = clim["MSLP"]
    u_cur_05 = clim["u_cur"]
    v_cur_05 = clim["v_cur"]

    # Running accumulators (low memory!)
    t_sum = np.zeros((H, W), dtype=np.float32)
    t_hot = np.full((H, W), -99.0, dtype=np.float32)
    t_cold = np.full((H, W), 99.0, dtype=np.float32)
    n_ge10 = np.zeros((H, W), dtype=np.uint8)
    t_djf_sum = np.zeros((H, W), dtype=np.float32)
    t_jja_sum = np.zeros((H, W), dtype=np.float32)

    p_sum = np.zeros((H, W), dtype=np.float32)
    p_dry = np.full((H, W), 9999.0, dtype=np.float32)
    p_sum_warm = np.zeros((H, W), dtype=np.float32)
    p_win_cold = np.zeros((H, W), dtype=np.float32)
    p_sdry = np.full((H, W), 9999.0, dtype=np.float32)
    p_swet = np.zeros((H, W), dtype=np.float32)
    p_wdry = np.full((H, W), 9999.0, dtype=np.float32)
    p_wwet = np.zeros((H, W), dtype=np.float32)
    p_djf_sum = np.zeros((H, W), dtype=np.float32)
    p_jja_sum = np.zeros((H, W), dtype=np.float32)

    K_O_4K = 1900.0
    K_S_4K = 1100.0

    for mi in range(12):
        # A) Temperature at 4 km (with -6.5 C/km terrain lapse rate over land)
        tsl_4 = sample_0p5_to_4km(T_sl_05[mi], sample_r, sample_c)
        sst_4 = sample_0p5_to_4km(SST_05[mi], sample_r, sample_c)
        t_m = np.where(land26, tsl_4 - 0.0065 * dem_land, sst_4)

        t_sum += t_m
        t_hot = np.maximum(t_hot, t_m)
        t_cold = np.minimum(t_cold, t_m)
        n_ge10 += (t_m >= 10.0).astype(np.uint8)
        if mi in (11, 0, 1):
            t_djf_sum += t_m
        if mi in (5, 6, 7):
            t_jja_sum += t_m

        # B) Precipitation at 4 km (0.5 deg synoptic + 4km orographic + canonical Okaiken seasonal blend)
        p_syn = sample_0p5_to_4km(P_05[mi], sample_r, sample_c)
        u_4 = sample_0p5_to_4km(U_05[mi], sample_r, sample_c)
        v_4 = sample_0p5_to_4km(V_05[mi], sample_r, sample_c)
        q_4 = sample_0p5_to_4km(Q_05[mi], sample_r, sample_c)

        upslope = u_4 * gz_x + v_4 * gz_y
        gain = gaussian_filter(K_O_4K * q_4 * np.clip(upslope, 0.0, None), sigma=3.5)
        loss = gaussian_filter(K_S_4K * q_4 * np.clip(-upslope, 0.0, None), sigma=3.5)
        p_m = np.where(land26, np.maximum(p_syn + gain - loss, 1.5), 0.0).astype(np.float32)

        # Blend canonical Okaiken monthly climate model smoothly
        if ok_valid.any():
            w_djf = float(np.clip(0.5 + 0.55 * math.cos(2.0 * math.pi * mi / 12.0), 0.0, 1.0))
            ok_m = w_djf * ok_djf + (1.0 - w_djf) * ok_jja
            p_m = np.where(ok_valid, ok_m, p_m)

        p_sum += p_m
        p_dry = np.minimum(p_dry, p_m)
        if mi in (11, 0, 1):
            p_djf_sum += p_m
        if mi in (5, 6, 7):
            p_jja_sum += p_m

        # Hemisphere-aware summer vs winter half-years (Apr-Sep: mi in 3..8 is NH summer / SH winter)
        is_apr_sep = (3 <= mi <= 8)
        m_is_summer = is_nh_land if is_apr_sep else (~is_nh_land)
        p_sum_warm = np.where(m_is_summer, p_sum_warm + p_m, p_sum_warm)
        p_win_cold = np.where(~m_is_summer, p_win_cold + p_m, p_win_cold)
        p_sdry = np.where(m_is_summer, np.minimum(p_sdry, p_m), p_sdry)
        p_swet = np.where(m_is_summer, np.maximum(p_swet, p_m), p_swet)
        p_wdry = np.where(~m_is_summer, np.minimum(p_wdry, p_m), p_wdry)
        p_wwet = np.where(~m_is_summer, np.maximum(p_wwet, p_m), p_wwet)

    T_mat = (t_sum / 12.0).astype(np.float32)
    T_djf = (t_djf_sum / 3.0).astype(np.float32)
    T_jja = (t_jja_sum / 3.0).astype(np.float32)
    P_djf = (p_djf_sum / 3.0).astype(np.float32)
    P_jja = (p_jja_sum / 3.0).astype(np.float32)

    print(f"   4 km Land Temp Mean = {T_mat[land26 & ell].mean():.2f} C (min={T_mat[land26 & ell].min():.1f}, max={T_mat[land26 & ell].max():.1f})")
    print(f"   4 km Sim Land Precip Mean = {p_sum[land26 & ell].mean():.1f} mm/yr (Okaiken={p_sum[ok_valid].mean():.1f} mm/yr)")

    print("3. Classifying world-wide 30-class Koppen-Geiger climate zones...")
    kg_raw = classify_koppen(
        T_mat, t_hot, t_cold, n_ge10,
        p_sum, p_dry, p_sum_warm, p_win_cold, p_sdry, p_swet, p_wdry, p_wwet,
        land26 & ell
    )
    # Remove single-pixel salt-and-pepper noise via 3x3 median strictly inside land
    kg_clean = np.where(land26 & ell, median_filter(kg_raw, size=3), 0).astype(np.uint8)
    # Keep tiny coastal/island pixels that median_filter would zero
    kg = np.where((land26 & ell) & (kg_clean == 0), kg_raw, kg_clean).astype(np.uint8)

    # Print global land area share per Koppen class
    total_land_px = max(1, int((land26 & ell).sum()))
    print("   Koppen-Geiger global land breakdown:")
    grp_tot = {}
    for kid in sorted(KOPPEN_META.keys()):
        cnt = int((kg == kid).sum())
        if cnt == 0:
            continue
        code, nm, grp, _ = KOPPEN_META[kid]
        pct = 100.0 * cnt / total_land_px
        grp_tot[grp] = grp_tot.get(grp, 0.0) + pct
        print(f"     {kid:2d} {code:4s}: {pct:5.2f}%  ({nm})")
    print("   By major group:", ", ".join(f"{k}: {v:.1f}%" for k, v in sorted(grp_tot.items())))

    # Paint RGB Koppen map blended softly with terrain hillshade
    rgb = np.full((3, H, W), 255, dtype=np.uint8)
    # Muted pale ocean background (similar to Okaiken physical ocean)
    ocean = (~land26) & ell
    rgb[0, ocean] = 208
    rgb[1, ocean] = 227
    rgb[2, ocean] = 242
    for kid, (_, _, _, (cr, cg, cb)) in KOPPEN_META.items():
        m = (kg == kid)
        if not m.any():
            continue
        shade = 0.84 + 0.22 * (hs_norm[m] - 0.72)
        rgb[0, m] = np.clip(cr * shade, 0, 255).astype(np.uint8)
        rgb[1, m] = np.clip(cg * shade, 0, 255).astype(np.uint8)
        rgb[2, m] = np.clip(cb * shade, 0, 255).astype(np.uint8)

    # 4. Save all 4 km Deflate-tiled GeoTIFFs
    print("4. Writing all 4 km Deflate-tiled GeoTIFFs...")
    prof_f32 = {
        "driver": "GTiff", "height": H, "width": W, "count": 1,
        "dtype": "float32", "crs": CRS, "transform": TFM,
        "nodata": np.nan, "compress": "deflate", "tiled": True,
        "blockxsize": 256, "blockysize": 256,
    }
    prof_u8 = {
        "driver": "GTiff", "height": H, "width": W, "count": 1,
        "dtype": "uint8", "crs": CRS, "transform": TFM,
        "nodata": 0, "compress": "deflate", "tiled": True,
        "blockxsize": 256, "blockysize": 256,
    }
    prof_rgb = {
        "driver": "GTiff", "height": H, "width": W, "count": 3,
        "dtype": "uint8", "crs": CRS, "transform": TFM,
        "compress": "deflate", "tiled": True,
        "blockxsize": 256, "blockysize": 256,
    }

    ocean_m = (~land26) & ell
    land_m = land26 & ell

    # Ocean SST (annual, DJF, JJA)
    sst_ann = sample_0p5_to_4km(SST_05.mean(axis=0), sample_r, sample_c)
    sst_djf = sample_0p5_to_4km(SST_05[[11, 0, 1]].mean(axis=0), sample_r, sample_c)
    sst_jja = sample_0p5_to_4km(SST_05[[5, 6, 7]].mean(axis=0), sample_r, sample_c)
    for fn, arr, ds in [
        ("Adonia_Ocean_SST_Annual_C_4km.tif", sst_ann, "Mean annual sea surface temperature (C)"),
        ("Adonia_Ocean_SST_DJF_C_4km.tif",    sst_djf, "DJF sea surface temperature (C)"),
        ("Adonia_Ocean_SST_JJA_C_4km.tif",    sst_jja, "JJA sea surface temperature (C)"),
    ]:
        write_gtiff(os.path.join(CLIM_DIR, fn), np.where(ocean_m, arr, np.nan).astype(np.float32), prof_f32, ds)

    # Ocean currents
    uc4 = np.where(ocean_m, sample_0p5_to_4km(u_cur_05, sample_r, sample_c), np.nan).astype(np.float32)
    vc4 = np.where(ocean_m, sample_0p5_to_4km(v_cur_05, sample_r, sample_c), np.nan).astype(np.float32)
    spdc4 = np.hypot(uc4, vc4).astype(np.float32)
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Ocean_Current_u_ms_4km.tif"), uc4, prof_f32, "Ocean surface current u (m/s, east)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Ocean_Current_v_ms_4km.tif"), vc4, prof_f32, "Ocean surface current v (m/s, north)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Ocean_Current_Speed_ms_4km.tif"), spdc4, prof_f32, "Ocean surface current speed (m/s)")

    # Winds & MSLP
    for tag, idxs in [("ANN", list(range(12))), ("DJF", [11, 0, 1]), ("JJA", [5, 6, 7])]:
        uw4 = sample_0p5_to_4km(U_05[idxs].mean(axis=0), sample_r, sample_c)
        vw4 = sample_0p5_to_4km(V_05[idxs].mean(axis=0), sample_r, sample_c)
        spdw4 = np.where(ell, np.hypot(uw4, vw4), np.nan).astype(np.float32)
        write_gtiff(os.path.join(CLIM_DIR, f"Adonia_Wind_Speed_{tag}_ms_4km.tif"), spdw4, prof_f32, f"Surface wind speed {tag} (m/s)")
        if tag in ("DJF", "JJA"):
            p4 = np.where(ell, sample_0p5_to_4km(MSLP_05[idxs].mean(axis=0), sample_r, sample_c), np.nan).astype(np.float32)
            write_gtiff(os.path.join(CLIM_DIR, f"Adonia_MSLP_{tag}_hPa_4km.tif"), p4, prof_f32, f"Mean sea-level pressure {tag} (hPa)")

    # Air Temperature (annual, DJF, JJA, land-only annual)
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Temp_Annual_C_4km.tif"), np.where(ell, T_mat, np.nan).astype(np.float32), prof_f32, "Mean annual surface air temperature (C)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Temp_DJF_C_4km.tif"), np.where(ell, T_djf, np.nan).astype(np.float32), prof_f32, "DJF mean surface air temperature (C)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Temp_JJA_C_4km.tif"), np.where(ell, T_jja, np.nan).astype(np.float32), prof_f32, "JJA mean surface air temperature (C)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Temp_Land_Annual_C_4km.tif"), np.where(land_m, T_mat, np.nan).astype(np.float32), prof_f32, "Mean annual land air temperature (C)")

    # Simulated Precipitation
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Precip_Sim_Annual_mm_4km.tif"), np.where(land_m, p_sum, np.nan).astype(np.float32), prof_f32, "Simulated annual precipitation (mm/year)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Precip_Sim_DJF_mm_mo_4km.tif"), np.where(land_m, P_djf, np.nan).astype(np.float32), prof_f32, "Simulated DJF precipitation (mm/month)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Precip_Sim_JJA_mm_mo_4km.tif"), np.where(land_m, P_jja, np.nan).astype(np.float32), prof_f32, "Simulated JJA precipitation (mm/month)")

    # Koppen Rasters
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Koppen_Geiger_4km.tif"), kg, prof_u8, "Koppen-Geiger climate classification (1..30, Beck et al. 2018)")
    write_gtiff(os.path.join(CLIM_DIR, "Adonia_Koppen_Geiger_RGB_4km.tif"), rgb, prof_rgb, "Koppen-Geiger climate map RGB blended with terrain hillshade")

    # 5. Polygonize Koppen-Geiger 4km -> Adonia_Koppen_Geiger_2026.gpkg
    print("5. Polygonizing Koppen-Geiger zones -> GeoPackage...")
    poly_rows = []
    for geom_dict, val in shapes(kg, mask=(kg > 0), transform=TFM):
        kid = int(val)
        if kid not in KOPPEN_META:
            continue
        code, name, grp, (cr, cg, cb) = KOPPEN_META[kid]
        poly = make_valid(shape(geom_dict))
        if poly.is_empty or poly.area <= 0:
            continue
        poly_rows.append({
            "koppen_id": kid,
            "code": code,
            "name": name,
            "group": grp,
            "color_hex": f"#{cr:02x}{cg:02x}{cb:02x}",
            "area_km2": round(poly.area / 1e6, 2),
            "geometry": poly,
        })
    gdf_kg = gpd.GeoDataFrame(poly_rows, crs=CRS_54030)
    kg_gpkg = os.path.join(CLIM_DIR, "Adonia_Koppen_Geiger_2026.gpkg")
    gdf_kg.to_file(kg_gpkg, layer="koppen_zones", driver="GPKG")
    print(f"   Saved {len(gdf_kg)} valid polygons across {gdf_kg['code'].nunique()} classes -> {kg_gpkg}")

    # 6. Render QA Maps (Temperature, Precipitation, World Koppen Map, 4-Panel Regional Koppen Zooms)
    print("6. Rendering QA figures...")
    ext54 = [TFM.c, TFM.c + W * TFM.a, TFM.f + H * TFM.e, TFM.f]
    countries = gpd.read_file(os.path.join(REF_DIR, "Adonia_Land_2026_54030.gpkg"), layer="countries")

    # A) Seasonal Temperature (Annual / DJF / JJA)
    figt, axt = plt.subplots(1, 3, figsize=(23, 6.2), dpi=150)
    figt.patch.set_facecolor("white")
    for ax_i, arr, title in [
        (axt[0], np.where(ell, T_mat, np.nan), "Annual Mean Surface Temperature (°C)"),
        (axt[1], np.where(ell, T_djf, np.nan), "DJF Mean Temperature (°C)"),
        (axt[2], np.where(ell, T_jja, np.nan), "JJA Mean Temperature (°C)"),
    ]:
        im_t = ax_i.imshow(arr[::2, ::2], extent=ext54, cmap="RdYlBu_r", vmin=-42, vmax=34, interpolation="bilinear")
        countries.boundary.plot(ax=ax_i, color="#222222", linewidth=0.2, alpha=0.55)
        ax_i.set_title(title, fontsize=10.5, fontweight="bold")
        ax_i.set_axis_off()
        plt.colorbar(im_t, ax=ax_i, shrink=0.72, pad=0.02, label="°C")
    figt.savefig(os.path.join(QA_DIR, "07_temperature_seasonal.png"), bbox_inches="tight", dpi=150)
    plt.close(figt)

    # B) Seasonal Simulated Precipitation
    figp, axp = plt.subplots(1, 3, figsize=(23, 6.2), dpi=150)
    figp.patch.set_facecolor("white")
    for ax_i, arr, vmax, lbl, title in [
        (axp[0], np.where(land_m, p_sum, np.nan), 3200, "mm/year", "Simulated Annual Precipitation (4 km)"),
        (axp[1], np.where(land_m, P_djf, np.nan), 320, "mm/month", "DJF Precipitation (Austral Summer Monsoon)"),
        (axp[2], np.where(land_m, P_jja, np.nan), 320, "mm/month", "JJA Precipitation (Boreal Summer Monsoon)"),
    ]:
        ax_i.set_facecolor("#e3eef7")
        im_p = ax_i.imshow(arr[::2, ::2], extent=ext54, cmap="YlGnBu", vmin=0, vmax=vmax, interpolation="bilinear")
        countries.boundary.plot(ax=ax_i, color="#333333", linewidth=0.2, alpha=0.5)
        ax_i.set_title(title, fontsize=10.5, fontweight="bold")
        ax_i.set_axis_off()
        plt.colorbar(im_p, ax=ax_i, shrink=0.72, pad=0.02, label=lbl)
    figp.savefig(os.path.join(QA_DIR, "07_precipitation_seasonal.png"), bbox_inches="tight", dpi=150)
    plt.close(figp)

    # C) Worldwide Koppen-Geiger Climate Map
    rgb_hwc = np.moveaxis(rgb, 0, -1)
    figk, axk = plt.subplots(figsize=(22, 12), dpi=180)
    figk.patch.set_facecolor("white")
    axk.imshow(rgb_hwc[::2, ::2], extent=ext54, interpolation="nearest")
    countries.boundary.plot(ax=axk, color="#2b2b2b", linewidth=0.22, alpha=0.55)
    present_kids = [k for k in sorted(KOPPEN_META.keys()) if (kg == k).any()]
    handles = []
    for k in present_kids:
        code, nm, _, (cr, cg, cb) = KOPPEN_META[k]
        pct = 100.0 * int((kg == k).sum()) / total_land_px
        handles.append(Patch(facecolor=(cr / 255.0, cg / 255.0, cb / 255.0), edgecolor="#444444", linewidth=0.4,
                             label=f"{code}: {nm} ({pct:.1f}%)"))
    axk.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=7.5, frameon=True)
    axk.set_title("Adonia 2026 Worldwide Köppen–Geiger Climate Classification (1.00 AU Earth-Equivalent, 4 km)",
                  fontsize=14.5, fontweight="bold")
    axk.set_axis_off()
    figk.savefig(os.path.join(QA_DIR, "08_koppen_world_map.png"), bbox_inches="tight", dpi=180)
    plt.close(figk)

    # D) 4-Panel Regional Zoom Audit
    tf54 = Transformer.from_crs(CRS_4326, CRS_54030, always_xy=True)
    def bx54(lo0, lo1, la0, la1):
        xs, ys = tf54.transform([lo0, lo1, lo0, lo1], [la0, la0, la1, la1])
        return (min(xs), max(xs)), (min(ys), max(ys))

    zooms = [
        ("1. Abyala & Haitan (Cordillera / Akutuku / Maranon)", bx54(-140, -45, -2, 65)),
        ("2. Lurandia & Sinchew (Passive West / Cordillera)",   bx54(-178, -32, -78, 12)),
        ("3. Illypnia, Kaftia & Fosia (Deserts / Alps / Himalaya)", bx54(-38, 145, -66, 50)),
        ("4. Okaiken, Almuria & Eastern Borealia",              bx54(102, 180, -46, 86)),
    ]
    figz, axz = plt.subplots(2, 2, figsize=(19, 14), dpi=160)
    figz.patch.set_facecolor("white")
    for axi, (title, (xl, yl)) in zip(axz.ravel(), zooms):
        axi.imshow(rgb_hwc[::2, ::2], extent=ext54, interpolation="nearest")
        countries.boundary.plot(ax=axi, color="#222222", linewidth=0.35, alpha=0.65)
        axi.set_xlim(*xl); axi.set_ylim(*yl)
        axi.set_title(title, fontsize=11.0, fontweight="bold")
        axi.set_axis_off()
    figz.suptitle("Adonia Köppen–Geiger Regional Audit (4 km Resolution)", fontsize=14, fontweight="bold", y=0.98)
    figz.savefig(os.path.join(QA_DIR, "08_koppen_regional_zooms.png"), bbox_inches="tight", dpi=160)
    plt.close(figz)

    print(f"Step 8 complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
