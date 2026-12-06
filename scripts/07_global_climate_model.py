# -*- coding: utf-8 -*-
"""Step 7: Global Spherical Climate Solver for Adonia (1.00 AU Earth-equivalent insolation).
Solves coupled 12-month:
  1. Migrating ITCZ, Sea-Level Pressure (MSLP), and Ekman-Guldberg-Mohn Winds (0.5 deg)
  2. Wind-driven Barotropic Stommel-Munk Ocean Gyres + Circumpolar Channels (1.0 deg) & SST PDE
  3. Upwind Maritime-Advection Surface Air Temperature (T_sl, 0.5 deg)
  4. Moisture-Advection + ITCZ/Monsoon + Subtropical-Subsidence + Frontal Precipitation (0.5 deg)
Outputs:
  - climate/Adonia_Climate_Monthly_0p5deg.npz
  - climate/Adonia_Ocean_Currents_2026.gpkg
  - climate/Adonia_Winds_2026.gpkg
  - qa/07_ocean_currents_sst.png, qa/07_winds_pressure_seasonal.png
"""
import os
import time
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point
from shapely import make_valid
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ATLAS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(ATLAS_DIR, "reference")
DEM_DIR = os.path.join(ATLAS_DIR, "dem")
CLIM_DIR = os.path.join(ATLAS_DIR, "climate")
QA_DIR = os.path.join(ATLAS_DIR, "qa")
os.makedirs(CLIM_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

CRS_4326 = "EPSG:4326"
CRS_54030 = "ESRI:54030"
R_EARTH = 6_371_000.0
OMEGA = 7.292115e-5
OBLIQUITY_DEG = 24.3
SOLAR_CONST = 1361.0
DAY_MIDS = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=np.float64)

_tf_to_54 = Transformer.from_crs(CRS_4326, CRS_54030, always_xy=True)


def periodic_lon_gaussian(arr, sigma_y, sigma_x):
    """Gaussian blur periodic in longitude (axis=1) and reflected in latitude."""
    pad_x = max(4, int(math.ceil(4 * sigma_x)))
    padded = np.pad(arr, ((0, 0), (pad_x, pad_x)), mode="wrap")
    blurred = gaussian_filter(padded, sigma=(sigma_y, sigma_x), mode=("nearest", "wrap"))
    return blurred[:, pad_x:-pad_x].astype(arr.dtype)


def periodic_grad_sphere(field, dlat_rad, dlon_rad, lat_rad_1d):
    """Return (df/dy, df/dx) in physical units [m^-1] using periodic lon central diffs."""
    ny, nx = field.shape
    dy = R_EARTH * dlat_rad
    cos_lat = np.maximum(np.cos(lat_rad_1d), math.cos(math.radians(84.5)))[:, None]
    dx = R_EARTH * cos_lat * dlon_rad

    df_dy = np.gradient(field, dy, axis=0)
    f_east = np.roll(field, -1, axis=1)
    f_west = np.roll(field, 1, axis=1)
    df_dx = (f_east - f_west) / (2.0 * dx)
    return df_dy, df_dx


def esat_hpa(T_c):
    """Magnus-Tetens saturation vapor pressure (hPa)."""
    Tc = np.clip(T_c, -60.0, 48.0)
    return 6.112 * np.exp((17.67 * Tc) / (Tc + 243.5))


def build_0p5deg_surface():
    """Reproject 4km land mask and DEM onto regular 0.5 deg EPSG:4326 grid (360 x 720, south->north)."""
    res = 0.5
    nx, ny = 720, 360
    lons = np.arange(-179.75, 180.0, res, dtype=np.float64)
    lats = np.arange(-89.75, 90.0, res, dtype=np.float64)  # ascending south->north
    dst_tfm = from_bounds(-180.0, -90.0, 180.0, 90.0, nx, ny)  # north-up

    land_n = np.zeros((ny, nx), dtype=np.float32)
    with rasterio.open(os.path.join(REF_DIR, "land_mask_2026.tif")) as s:
        reproject(
            source=rasterio.band(s, 1), destination=land_n,
            src_transform=s.transform, src_crs=s.crs,
            dst_transform=dst_tfm, dst_crs=CRS_4326,
            resampling=Resampling.average,
        )
    dem_n = np.zeros((ny, nx), dtype=np.float32)
    with rasterio.open(os.path.join(DEM_DIR, "Adonia_DEM_Land_4km.tif")) as s:
        src_arr = np.where(s.read(1) > -9000.0, s.read(1), 0.0).astype(np.float32)
        reproject(
            source=src_arr, destination=dem_n,
            src_transform=s.transform, src_crs=s.crs,
            dst_transform=dst_tfm, dst_crs=CRS_4326,
            resampling=Resampling.average,
        )
    # Flip north->south to south->north ascending latitude
    land_frac = np.clip(land_n[::-1, :], 0.0, 1.0)
    dem = np.maximum(dem_n[::-1, :], 0.0)
    land_mask = land_frac >= 0.40
    # Distance to coast on sphere approx via wrapped distance_transform_edt (in km)
    wrap_land = np.tile(land_mask, (1, 3))
    d_pix = distance_transform_edt(wrap_land)[:, nx:2 * nx]
    lat_rad = np.radians(lats)[:, None]
    d_coast_km = (d_pix * 55.6 * np.maximum(np.cos(lat_rad), 0.25)).astype(np.float32)
    d_ocean_pix = distance_transform_edt(~wrap_land)[:, nx:2 * nx]
    d_ocean_km = (d_ocean_pix * 55.6 * np.maximum(np.cos(lat_rad), 0.25)).astype(np.float32)
    return lons, lats, land_mask, land_frac, dem, d_coast_km, d_ocean_km


def compute_mslp_and_winds(lons, lats, land_mask, land_frac, dem):
    """Solve 12-month MSLP, migrating ITCZ, Ekman-Guldberg-Mohn winds, and terrain barrier deflection."""
    ny, nx = land_mask.shape
    LON, LAT = np.meshgrid(lons, lats)
    lat_rad = np.radians(lats)
    dlat_rad = math.radians(0.5)
    dlon_rad = math.radians(0.5)

    land_sm = periodic_lon_gaussian(land_frac, sigma_y=9.0, sigma_x=11.0)
    land_sm_tight = periodic_lon_gaussian(land_frac, sigma_y=3.0, sigma_x=4.0)

    # Terrain barrier gradients on 0.5 deg grid
    dem_sm = periodic_lon_gaussian(dem, sigma_y=1.2, sigma_x=1.2)
    gz_y, gz_x = np.gradient(dem_sm)
    gm = np.hypot(gz_x, gz_y) + 1e-6
    bnx, bny = gz_x / gm, gz_y / gm
    barrier_B = np.clip((gm - 90.0) / 550.0, 0.0, 0.72) * land_sm_tight

    # Drag parameters & Coriolis
    f_cor = 2.0 * OMEGA * np.sin(lat_rad)[:, None]
    k_drag = (1.4e-5 + (3.2e-5 - 1.4e-5) * land_sm_tight).astype(np.float64)
    rho_air = 1.225

    MSLP = np.zeros((12, ny, nx), dtype=np.float32)
    U = np.zeros((12, ny, nx), dtype=np.float32)
    V = np.zeros((12, ny, nx), dtype=np.float32)
    ITCZ_LAT = np.zeros((12, nx), dtype=np.float32)

    # Tropical/subtropical land fraction near equator for stronger continental ITCZ migration
    trop_mask = np.exp(-((lats / 28.0) ** 2))[:, None]
    trop_land_lon = np.sum(land_frac * trop_mask, axis=0) / np.sum(trop_mask)  # (nx,)

    for mi in range(12):
        # Thermal season lags solar declination by ~28 days (delta peaks late Jun -> thermal peaks late Jul)
        decl_therm = OBLIQUITY_DEG * math.sin(2.0 * math.pi * ((DAY_MIDS[mi] - 28.0) - 80.0) / 365.0)
        sin_d = math.sin(math.radians(decl_therm))
        cos_d = math.cos(math.radians(decl_therm))

        # Migrating ITCZ latitude per longitude: +-7.5 deg over ocean, up to +-19 deg over warm tropical continents (Kaftia/Fosia/Abyala)
        phi_itcz = (0.31 + 0.72 * np.clip(trop_land_lon * 1.45, 0.0, 1.0)) * decl_therm
        phi_itcz = periodic_lon_gaussian(phi_itcz[None, :], 0.1, 14.0)[0]
        ITCZ_LAT[mi] = phi_itcz.astype(np.float32)

        dphi_itcz = LAT - phi_itcz[None, :]
        # Zonal pressure profile around ITCZ (hPa)
        p_itcz = -11.0 * np.exp(-((dphi_itcz / 9.5) ** 2))
        p_subtrop_n = +10.5 * np.exp(-(((LAT - (phi_itcz[None, :] * 0.55 + 31.0)) / 12.5) ** 2))
        p_subtrop_s = +10.5 * np.exp(-(((LAT - (phi_itcz[None, :] * 0.55 - 31.0)) / 12.5) ** 2))
        p_subpol = -15.5 * np.exp(-(((np.abs(LAT) - 61.0) / 9.5) ** 2))
        p_boreal_hi = +15.0 * np.exp(-(((LAT - 83.0) / 11.5) ** 2))

        # Continental thermal lows in summer / highs in winter (hPa)
        # Hemisphere thermal swing: + in NH summer (decl_therm>0)
        therm_swing = np.sin(np.radians(LAT)) * (decl_therm / 24.3)
        # Land cools deeply in winter (+13 hPa high) & heats strongly in summer (-10 hPa low)
        dp_land = -12.5 * land_sm * np.clip(therm_swing * 1.45, -1.1, 1.1)
        # Subtropical oceanic anticyclones intensify in respective summer
        dp_ocean_sub = +4.8 * (1.0 - land_sm) * np.exp(-(((np.abs(LAT) - 32.0) / 11.0) ** 2)) * np.clip(therm_swing * 1.6, -0.5, 1.0)

        p_tot = 1013.0 + p_itcz + p_subtrop_n + p_subtrop_s + p_subpol + p_boreal_hi + dp_land + dp_ocean_sub
        p_tot = periodic_lon_gaussian(p_tot.astype(np.float64), 1.5, 1.8)
        MSLP[mi] = p_tot.astype(np.float32)

        dp_dy, dp_dx = periodic_grad_sphere(p_tot * 100.0, dlat_rad, dlon_rad, lat_rad)  # Pa / m
        denom = rho_air * (f_cor ** 2 + k_drag ** 2)
        u_raw = -(k_drag * dp_dx + f_cor * dp_dy) / denom
        v_raw = -(k_drag * dp_dy - f_cor * dp_dx) / denom

        # Mild realistic scaling so peak ocean trades/westerlies are ~7-12 m/s
        u_raw *= 1.15
        v_raw *= 1.15

        # Terrain barrier deflection + surface friction slowdown
        into = u_raw * bnx + v_raw * bny
        u_def = (u_raw - barrier_B * into * bnx) * (1.0 - 0.35 * barrier_B - 0.18 * land_sm_tight)
        v_def = (v_raw - barrier_B * into * bny) * (1.0 - 0.35 * barrier_B - 0.18 * land_sm_tight)
        U[mi] = np.clip(u_def, -22.0, 22.0).astype(np.float32)
        V[mi] = np.clip(v_def, -22.0, 22.0).astype(np.float32)

    return MSLP, U, V, ITCZ_LAT


def solve_ocean_currents_and_sst(lons_05, lats_05, land_mask_05, U_05, V_05):
    """Solve 1.0 deg wind-driven Barotropic Stommel-Munk Gyre + Circumpolar Channels + 12-mo Upwind SST PDE."""
    # Downsample to 1.0 deg (180 x 360) for crisp, fast Stommel-Munk PDE
    lons = 0.5 * (lons_05[0::2] + lons_05[1::2])
    lats = 0.5 * (lats_05[0::2] + lats_05[1::2])
    ny, nx = len(lats), len(lons)  # 180, 360

    land_10 = (land_mask_05[0::2, 0::2].astype(int) + land_mask_05[1::2, 0::2].astype(int) +
               land_mask_05[0::2, 1::2].astype(int) + land_mask_05[1::2, 1::2].astype(int)) >= 2
    ocean_10 = ~land_10

    U_ann_05 = U_05.mean(axis=0)
    V_ann_05 = V_05.mean(axis=0)
    u_w = 0.25 * (U_ann_05[0::2, 0::2] + U_ann_05[1::2, 0::2] + U_ann_05[0::2, 1::2] + U_ann_05[1::2, 1::2])
    v_w = 0.25 * (V_ann_05[0::2, 0::2] + V_ann_05[1::2, 0::2] + V_ann_05[0::2, 1::2] + V_ann_05[1::2, 1::2])

    dlat = math.radians(1.0)
    dlon = math.radians(1.0)
    lat_rad = np.radians(lats)
    cos_lat = np.maximum(np.cos(lat_rad), math.cos(math.radians(84.5)))
    dy = R_EARTH * dlat
    dx_1d = R_EARTH * cos_lat * dlon  # (ny,)

    # Wind stress tau = rho_a * C_D * |V| * V
    spd_w = np.hypot(u_w, v_w)
    tau_x = 1.225 * 1.4e-3 * spd_w * u_w
    tau_y = 1.225 * 1.4e-3 * spd_w * v_w
    dtauy_dx = (np.roll(tau_y, -1, axis=1) - np.roll(tau_y, 1, axis=1)) / (2.0 * dx_1d[:, None])
    dtaux_dy = np.gradient(tau_x * cos_lat[:, None], dy, axis=0) / cos_lat[:, None]
    curl_tau = dtauy_dx - dtaux_dy

    # Mask connected ocean grid points: Stommel-Munk R*nabla^2(psi) + beta*dpsi/dx = curl_tau / (rho0 * H)
    R_stom = 9.5e-6
    rho0 = 1025.0
    H_eff = 220.0
    rhs_full = curl_tau / (rho0 * H_eff)
    beta_1d = (2.0 * OMEGA * cos_lat / R_EARTH)

    oc_idx = np.full((ny, nx), -1, dtype=np.int32)
    oc_pts = np.argwhere(ocean_10)
    n_oc = len(oc_pts)
    for k, (r, c) in enumerate(oc_pts):
        oc_idx[r, c] = k

    rows_sp, cols_sp, vals_sp = [], [], []
    b_vec = np.zeros(n_oc, dtype=np.float64)

    for k, (r, c) in enumerate(oc_pts):
        dx = float(dx_1d[r])
        c_e = (c + 1) % nx
        c_w = (c - 1) % nx
        inv_dx2 = 1.0 / (dx * dx)
        inv_dy2 = 1.0 / (dy * dy)
        diag = -2.0 * R_stom * (inv_dx2 + inv_dy2)
        rows_sp.append(k); cols_sp.append(k); vals_sp.append(diag)

        # East neighbor
        if oc_idx[r, c_e] >= 0:
            rows_sp.append(k); cols_sp.append(oc_idx[r, c_e])
            vals_sp.append(R_stom * inv_dx2 + float(beta_1d[r]) / (2.0 * dx))
        # West neighbor
        if oc_idx[r, c_w] >= 0:
            rows_sp.append(k); cols_sp.append(oc_idx[r, c_w])
            vals_sp.append(R_stom * inv_dx2 - float(beta_1d[r]) / (2.0 * dx))
        # North neighbor (cos weight factor)
        if r + 1 < ny and oc_idx[r + 1, c] >= 0:
            rows_sp.append(k); cols_sp.append(oc_idx[r + 1, c])
            vals_sp.append(R_stom * inv_dy2)
        # South neighbor
        if r - 1 >= 0 and oc_idx[r - 1, c] >= 0:
            rows_sp.append(k); cols_sp.append(oc_idx[r - 1, c])
            vals_sp.append(R_stom * inv_dy2)

        b_vec[k] = float(rhs_full[r, c])

    A_sm = sp.coo_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n_oc, n_oc)).tocsc()
    psi_sol = spla.spsolve(A_sm, b_vec)
    psi = np.zeros((ny, nx), dtype=np.float64)
    psi[oc_pts[:, 0], oc_pts[:, 1]] = psi_sol

    # Barotropic circumpolar channels (unblocked zonal latitude bands >= 92% ocean!)
    open_frac_lat = ocean_10.mean(axis=1)
    # Also allow high-latitude circumpolar corridors (>85% open water in NH ~54-64N, SH ~-78..-89S)
    circ_weight = np.clip((open_frac_lat - 0.85) / 0.15, 0.0, 1.0)[:, None]
    u_circ = circ_weight * np.clip(u_w.mean(axis=1, keepdims=True) * 0.06, -0.3, 0.75) * ocean_10
    u_circ = periodic_lon_gaussian(u_circ.astype(np.float32), 1.5, 4.0) * ocean_10

    # Velocity from streamfunction: u = -dpsi/dy, v = +dpsi/dx (interior velocities ~0.05..0.3, WBCs ~0.9..1.4 m/s)
    dpsi_dy, dpsi_dx = periodic_grad_sphere(psi, dlat, dlon, lat_rad)
    # Apply one-sided clean boundary mask so no bleed into land
    u_gyre = -dpsi_dy * ocean_10
    v_gyre = +dpsi_dx * ocean_10
    # Boost scale slightly to surface-layer speeds (Ekman + geostrophic shear)
    scale_g = 3.6
    # Weak surface Ekman drift (1.2% of wind rotated 35 deg right in NH, left in SH)
    f_sign = np.sign(lats)[:, None]
    rot = np.deg2rad(35.0) * f_sign
    u_ek = 0.012 * (u_w * np.cos(rot) + v_w * np.sin(rot)) * ocean_10
    v_ek = 0.012 * (-u_w * np.sin(rot) + v_w * np.cos(rot)) * ocean_10

    u_cur = (u_gyre * scale_g + u_circ + u_ek).astype(np.float64)
    v_cur = (v_gyre * scale_g + v_ek).astype(np.float64)
    spd_c = np.hypot(u_cur, v_cur)
    max_cap = 1.45
    cap_fac = np.where(spd_c > max_cap, max_cap / np.maximum(spd_c, 1e-6), 1.0)
    u_cur *= cap_fac
    v_cur *= cap_fac

    # Pre-build coastal upwelling index (eastern ocean margins with equatorward winds + Ekman offshore drift)
    wrap_oc = np.tile(ocean_10, (1, 3))
    d_land_pix = distance_transform_edt(wrap_oc)[:, nx:2 * nx]
    near_coast = ocean_10 & (d_land_pix <= 3.5)
    # Equatorward coastal Ekman upwelling strongest when v_w * (-sign(lat)) > 0 on west-facing coastlines (eastern ocean margins)
    grad_l_y, grad_l_x = np.gradient(periodic_lon_gaussian(land_10.astype(np.float32), 1.0, 1.0))
    # grad_l_x < 0 -> land is WEST of ocean (western ocean margin, warm poleward WBC); grad_l_x > 0 -> land is EAST (eastern ocean margin, upwelling!)
    eastern_margin = np.clip(grad_l_x, 0.0, None)
    upwell_belt = np.exp(-(((np.abs(lats)[:, None] - 24.0) / 14.0) ** 2))
    upwell_cool = 3.8 * np.clip(eastern_margin * 2.5, 0.0, 1.0) * near_coast * upwell_belt * np.clip((-v_w * f_sign) / 5.0 + 0.35, 0.0, 1.2)
    upwell_cool = periodic_lon_gaussian(upwell_cool.astype(np.float32), 1.5, 2.0) * ocean_10

    # Solve 12-month Advective-Diffusive SST PDE via spsolve
    K_H = 1.8e4
    tau_relax = 105.0 * 86400.0
    SST_10 = np.zeros((12, ny, nx), dtype=np.float32)

    for mi in range(12):
        # SST lags solar declination by ~46 days (1.5 months)
        decl_sst = OBLIQUITY_DEG * math.sin(2.0 * math.pi * ((DAY_MIDS[mi] - 46.0) - 80.0) / 365.0)
        # 1.00 AU radiative equilibrium ocean temperature (-2.0C at pole, 27.8C near thermal equator)
        lat_eff = lats - 0.42 * decl_sst
        t_eq = 27.8 * (np.cos(np.radians(np.clip(lat_eff, -90.0, 90.0))) ** 1.38) - 2.2
        t_eq = np.clip(t_eq, -1.8, 29.0)
        T_eq_2d = np.broadcast_to(t_eq[:, None], (ny, nx)) - upwell_cool

        # Build sparse matrix with 1st-order upwind advection + K_H Laplacian + 1/tau_relax
        rows_t, cols_t, vals_t = [], [], []
        rhs_t = np.zeros(n_oc, dtype=np.float64)
        inv_tau = 1.0 / tau_relax

        for k, (r, c) in enumerate(oc_pts):
            dx = float(dx_1d[r])
            uc = float(u_cur[r, c])
            vc = float(v_cur[r, c])
            c_e = (c + 1) % nx
            c_w = (c - 1) % nx

            diag = inv_tau
            # X diffusion (only to wet neighbors -> Neumann 0 flux at land coasts!)
            kx_coeff = K_H / (dx * dx)
            if oc_idx[r, c_e] >= 0:
                diag += kx_coeff
                val_e = -kx_coeff + (uc / dx if uc < 0 else 0.0)
                if uc < 0:
                    diag -= uc / dx
                rows_t.append(k); cols_t.append(oc_idx[r, c_e]); vals_t.append(val_e)
            if oc_idx[r, c_w] >= 0:
                diag += kx_coeff
                val_w = -kx_coeff - (uc / dx if uc > 0 else 0.0)
                if uc > 0:
                    diag += uc / dx
                rows_t.append(k); cols_t.append(oc_idx[r, c_w]); vals_t.append(val_w)

            # Y diffusion & upwind
            ky_coeff = K_H / (dy * dy)
            if r + 1 < ny and oc_idx[r + 1, c] >= 0:
                diag += ky_coeff
                val_n = -ky_coeff + (vc / dy if vc < 0 else 0.0)
                if vc < 0:
                    diag -= vc / dy
                rows_t.append(k); cols_t.append(oc_idx[r + 1, c]); vals_t.append(val_n)
            if r - 1 >= 0 and oc_idx[r - 1, c] >= 0:
                diag += ky_coeff
                val_s = -ky_coeff - (vc / dy if vc > 0 else 0.0)
                if vc > 0:
                    diag += vc / dy
                rows_t.append(k); cols_t.append(oc_idx[r - 1, c]); vals_t.append(val_s)

            rows_t.append(k); cols_t.append(k); vals_t.append(diag)
            rhs_t[k] = float(T_eq_2d[r, c]) * inv_tau

        A_t = sp.coo_matrix((vals_t, (rows_t, cols_t)), shape=(n_oc, n_oc)).tocsc()
        t_sol = spla.spsolve(A_t, rhs_t)
        sst_grid = np.broadcast_to(t_eq[:, None], (ny, nx)).copy()
        sst_grid[oc_pts[:, 0], oc_pts[:, 1]] = np.clip(t_sol, -1.8, 30.5)
        SST_10[mi] = sst_grid.astype(np.float32)

    # Bilinearly upsample 1.0 deg SST, u_cur, v_cur, psi to 0.5 deg (360 x 720)
    def upsample_05(arr2d):
        # periodic pad before map_coordinates
        pad = np.pad(arr2d, ((0, 0), (1, 1)), mode="wrap")
        rr = np.clip((np.arange(360) - 0.5) * 0.5, 0.0, 179.0)
        cc = (np.arange(720) - 0.5) * 0.5 + 1.0
        rg, cg = np.meshgrid(rr, cc, indexing="ij")
        return map_coordinates(pad, [rg, cg], order=1, mode="nearest").astype(np.float32)

    SST_05 = np.stack([upsample_05(SST_10[m]) for m in range(12)], axis=0)
    u_cur_05 = upsample_05(u_cur) * (~land_mask_05)
    v_cur_05 = upsample_05(v_cur) * (~land_mask_05)
    psi_05 = upsample_05(psi) * (~land_mask_05)

    sst_ann = SST_05.mean(axis=0)
    zonal_sst = np.zeros((360, 1), dtype=np.float64)
    for r in range(360):
        wet = ~land_mask_05[r]
        zonal_sst[r, 0] = float(sst_ann[r, wet].mean()) if wet.any() else -1.5
    sst_anom = np.where(~land_mask_05, sst_ann - zonal_sst, 0.0).astype(np.float32)

    return SST_05, u_cur_05, v_cur_05, psi_05, sst_anom


def solve_surface_air_temp(lons, lats, land_mask, d_coast_km, dem, SST_05, U_05, V_05):
    """Solve 12-month 0.5 deg upwind maritime heat advection-relaxation over land."""
    ny, nx = land_mask.shape
    dlat = math.radians(0.5)
    dlon = math.radians(0.5)
    lat_rad = np.radians(lats)
    cos_lat = np.maximum(np.cos(lat_rad), math.cos(math.radians(84.5)))
    dy = R_EARTH * dlat
    dx_1d = R_EARTH * cos_lat * dlon

    land_pts = np.argwhere(land_mask)
    n_l = len(land_pts)
    l_idx = np.full((ny, nx), -1, dtype=np.int32)
    for k, (r, c) in enumerate(land_pts):
        l_idx[r, c] = k

    # Continentality increases seasonal swing away from ocean coasts; mountain barriers impede maritime heat
    C_cont = 1.0 - np.exp(-d_coast_km / 520.0)
    barrier = np.clip(1.0 - (dem - 900.0) / 1400.0, 0.20, 1.0)
    tau_base = 85_000.0 + 35_000.0 * (1.0 - C_cont)  # seconds (~1-3 days inland radiative relaxation at ~10 m/s -> 800-1500 km scale)

    T_sl = np.zeros((12, ny, nx), dtype=np.float32)

    for mi in range(12):
        # Land thermal lag ~22 days
        decl_l = OBLIQUITY_DEG * math.sin(2.0 * math.pi * ((DAY_MIDS[mi] - 22.0) - 80.0) / 365.0)
        lat_eff = np.clip(lats - 0.72 * decl_l, -90.0, 90.0)
        # 1.00 AU sea-level continental radiative equilibrium
        t_rad = 28.5 * (np.cos(np.radians(lat_eff)) ** 1.35) - 3.5
        # Extra high-latitude winter polar cooling & summer continental heating
        lat_sign = np.sign(lats)
        win_factor = np.clip(-lat_sign * (decl_l / 24.3), 0.0, 1.0)
        sum_factor = np.clip(lat_sign * (decl_l / 24.3), 0.0, 1.0)
        polar_drop = 26.0 * win_factor * (np.clip((np.abs(lats) - 34.0) / 34.0, 0.0, 1.0) ** 1.15)
        sum_boost = 11.0 * sum_factor * np.exp(-(((np.abs(lats) - 42.0) / 20.0) ** 2))
        # Borealia persistent polar ice-sheet albedo cooling north of 66N
        ice_alb = 11.0 * np.clip((lats - 64.0) / 18.0, 0.0, 1.0)

        t_eq_land = (t_rad[:, None] - C_cont * polar_drop[:, None] + C_cont * sum_boost[:, None] - ice_alb[:, None]).astype(np.float64)

        u_m = U_05[mi].astype(np.float64)
        v_m = V_05[mi].astype(np.float64)
        sst_m = SST_05[mi].astype(np.float64)

        rows_sp, cols_sp, vals_sp = [], [], []
        rhs_sp = np.zeros(n_l, dtype=np.float64)
        K_mix = 1.1e5

        for k, (r, c) in enumerate(land_pts):
            dx = float(dx_1d[r])
            inv_tau = 1.0 / float(tau_base[r, c])
            um = float(u_m[r, c]) * float(barrier[r, c])
            vm = float(v_m[r, c]) * float(barrier[r, c])
            c_e = (c + 1) % nx
            c_w = (c - 1) % nx

            diag = inv_tau
            rhs_val = float(t_eq_land[r, c]) * inv_tau

            kx = K_mix / (dx * dx)
            ky = K_mix / (dy * dy)

            # East neighbor
            adv_e = -min(um, 0.0) / dx  # inflow from east when um < 0
            diag += kx + adv_e
            if l_idx[r, c_e] >= 0:
                rows_sp.append(k); cols_sp.append(l_idx[r, c_e]); vals_sp.append(-(kx + adv_e))
            else:
                rhs_val += (kx + adv_e) * float(sst_m[r, c_e])

            # West neighbor
            adv_w = max(um, 0.0) / dx  # inflow from west when um > 0
            diag += kx + adv_w
            if l_idx[r, c_w] >= 0:
                rows_sp.append(k); cols_sp.append(l_idx[r, c_w]); vals_sp.append(-(kx + adv_w))
            else:
                rhs_val += (kx + adv_w) * float(sst_m[r, c_w])

            # North neighbor
            adv_n = -min(vm, 0.0) / dy
            if r + 1 < ny:
                diag += ky + adv_n
                if l_idx[r + 1, c] >= 0:
                    rows_sp.append(k); cols_sp.append(l_idx[r + 1, c]); vals_sp.append(-(ky + adv_n))
                else:
                    rhs_val += (ky + adv_n) * float(sst_m[r + 1, c])

            # South neighbor
            adv_s = max(vm, 0.0) / dy
            if r - 1 >= 0:
                diag += ky + adv_s
                if l_idx[r - 1, c] >= 0:
                    rows_sp.append(k); cols_sp.append(l_idx[r - 1, c]); vals_sp.append(-(ky + adv_s))
                else:
                    rhs_val += (ky + adv_s) * float(sst_m[r - 1, c])

            rows_sp.append(k); cols_sp.append(k); vals_sp.append(diag)
            rhs_sp[k] = rhs_val

        A_l = sp.coo_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n_l, n_l)).tocsc()
        t_sol = spla.spsolve(A_l, rhs_sp)
        t_out = sst_m.copy()
        t_out[land_pts[:, 0], land_pts[:, 1]] = t_sol
        T_sl[mi] = t_out.astype(np.float32)

    return T_sl


def solve_global_precip(lons, lats, land_mask, dem, d_coast_km, SST_05, sst_anom, MSLP_05, U_05, V_05, ITCZ_LAT):
    """Solve 12-month 0.5 deg upwind moisture advection + rainout + ITCZ/monsoon + subtropical subsidence + storms."""
    ny, nx = land_mask.shape
    dlat = math.radians(0.5)
    dlon = math.radians(0.5)
    lat_rad = np.radians(lats)
    cos_lat = np.maximum(np.cos(lat_rad), math.cos(math.radians(84.5)))
    dy = R_EARTH * dlat
    dx_1d = R_EARTH * cos_lat * dlon

    land_pts = np.argwhere(land_mask)
    n_l = len(land_pts)
    l_idx = np.full((ny, nx), -1, dtype=np.int32)
    for k, (r, c) in enumerate(land_pts):
        l_idx[r, c] = k

    # Moisture depletion scale over land: ~2,400 km in lowlands -> drops sharply to ~360 km across mountain barriers!
    dem_sm = periodic_lon_gaussian(dem, sigma_y=0.9, sigma_x=0.9)
    barrier_loss = np.clip((dem_sm - 750.0) / 1600.0, 0.0, 1.0)
    L_rain = 2400_000.0 - 2020_000.0 * barrier_loss

    # Propagate nearby ocean thermal anomaly (warm WBCs vs cold upwelling east margins) smoothly ~900 km inland
    wrap_sst = np.tile(np.where(~land_mask, sst_anom, 0.0), (1, 3))
    wrap_wet = np.tile(~land_mask, (1, 3))
    _, nn_wet = distance_transform_edt(~wrap_wet, return_indices=True)
    nearest_sst_anom = wrap_sst[nn_wet[0], nn_wet[1]][:, nx:2 * nx]
    nearest_sst_anom = periodic_lon_gaussian(nearest_sst_anom.astype(np.float32), sigma_y=3.0, sigma_x=4.0)

    # Identify eastern vs western continental margins to modulate subtropical anticyclone subsidence vs warm-WBC moisture
    land_sm_f = periodic_lon_gaussian(land_mask.astype(np.float32), sigma_y=3.5, sigma_x=4.5)
    _, dland_dx = np.gradient(land_sm_f)
    # West coast / eastern-ocean margin has dland_dx > 0; East coast / warm-WBC margin has dland_dx < 0
    west_margin = np.clip(dland_dx * 8.0, 0.0, 1.0)
    east_margin = np.clip(-dland_dx * 8.0, 0.0, 1.0)
    cold_ocean_suppress = np.clip(-nearest_sst_anom / 2.2, 0.0, 1.0)
    warm_ocean_boost = np.clip(+nearest_sst_anom / 2.2, 0.0, 1.0)

    P_05 = np.zeros((12, ny, nx), dtype=np.float32)
    Q_05 = np.zeros((12, ny, nx), dtype=np.float32)

    for mi in range(12):
        sst_m = SST_05[mi].astype(np.float64)
        u_m = U_05[mi].astype(np.float64)
        v_m = V_05[mi].astype(np.float64)
        p_m = MSLP_05[mi].astype(np.float64)
        spd = np.hypot(u_m, v_m)

        # Ocean atmospheric moisture availability normalized gently by latitude-appropriate saturation
        q_ocean = (0.30 + 0.70 * (esat_hpa(sst_m) / esat_hpa(24.0))) * (0.72 + 0.28 * np.clip(spd / 7.5, 0.0, 1.4))

        rows_q, cols_q, vals_q = [], [], []
        rhs_q = np.zeros(n_l, dtype=np.float64)
        K_q = 1.8e5

        for k, (r, c) in enumerate(land_pts):
            dx = float(dx_1d[r])
            um, vm = float(u_m[r, c]), float(v_m[r, c])
            spd_k = max(2.2, math.hypot(um, vm))
            inv_tau_q = spd_k / float(L_rain[r, c])
            c_e = (c + 1) % nx
            c_w = (c - 1) % nx

            diag = inv_tau_q
            rhs_val = 0.0

            kx = K_q / (dx * dx)
            ky = K_q / (dy * dy)

            adv_e = -min(um, 0.0) / dx
            diag += kx + adv_e
            if l_idx[r, c_e] >= 0:
                rows_q.append(k); cols_q.append(l_idx[r, c_e]); vals_q.append(-(kx + adv_e))
            else:
                rhs_val += (kx + adv_e) * float(q_ocean[r, c_e])

            adv_w = max(um, 0.0) / dx
            diag += kx + adv_w
            if l_idx[r, c_w] >= 0:
                rows_q.append(k); cols_q.append(l_idx[r, c_w]); vals_q.append(-(kx + adv_w))
            else:
                rhs_val += (kx + adv_w) * float(q_ocean[r, c_w])

            adv_n = -min(vm, 0.0) / dy
            if r + 1 < ny:
                diag += ky + adv_n
                if l_idx[r + 1, c] >= 0:
                    rows_q.append(k); cols_q.append(l_idx[r + 1, c]); vals_q.append(-(ky + adv_n))
                else:
                    rhs_val += (ky + adv_n) * float(q_ocean[r + 1, c])

            adv_s = max(vm, 0.0) / dy
            if r - 1 >= 0:
                diag += ky + adv_s
                if l_idx[r - 1, c] >= 0:
                    rows_q.append(k); cols_q.append(l_idx[r - 1, c]); vals_q.append(-(ky + adv_s))
                else:
                    rhs_val += (ky + adv_s) * float(q_ocean[r - 1, c])

            rows_q.append(k); cols_q.append(k); vals_q.append(diag)
            rhs_q[k] = rhs_val

        A_q = sp.coo_matrix((vals_q, (rows_q, cols_q)), shape=(n_l, n_l)).tocsc()
        q_land = np.clip(spla.spsolve(A_q, rhs_q), 0.02, 1.7)
        q_full = q_ocean.copy()
        q_full[land_pts[:, 0], land_pts[:, 1]] = q_land
        Q_05[mi] = q_full.astype(np.float32)

        # Horizontal moisture convergence -div(q V)
        dqv_dy, _ = periodic_grad_sphere(q_full * v_m, dlat, dlon, lat_rad)
        _, dqu_dx = periodic_grad_sphere(q_full * u_m, dlat, dlon, lat_rad)
        conv = np.clip(-(dqu_dx + dqv_dy) * 1.1e5, 0.0, 2.8)
        conv = periodic_lon_gaussian(conv.astype(np.float32), 1.5, 1.8)

        # 1) ITCZ & Summer Monsoon Convection (broad tropical/subtropical monsoon band along migrating ITCZ)
        dphi_itcz = lats[:, None] - ITCZ_LAT[mi][None, :]
        p_itcz = (230.0 + 95.0 * conv) * np.exp(-((dphi_itcz / 13.0) ** 2))

        # 2) Subtropical High Subsidence (strong in western-margin cold-current deserts & dry interiors; WEAK on warm-WBC east coasts!)
        subtrop_dist = np.abs(np.abs(lats[:, None] - 0.55 * ITCZ_LAT[mi][None, :]) - 26.5)
        high_p = np.clip((p_m - 1013.0) / 9.0, 0.0, 1.5)
        sub_belt = np.exp(-((subtrop_dist / 8.5) ** 2))
        interior = 1.0 - np.exp(-d_coast_km / 700.0)
        # Strongest drying on west coasts + cold currents + interiors; warm WBC eastern coasts stay humid!
        sub_strength = np.clip(0.55 + 0.45 * west_margin + 0.40 * cold_ocean_suppress + 0.35 * interior - 0.60 * east_margin - 0.50 * warm_ocean_boost, 0.10, 1.35)
        dry_factor = np.clip(1.0 - 0.72 * sub_belt * sub_strength * (0.45 + 0.55 * high_p), 0.10, 1.0)

        # 3) Mid-Latitude Baroclinic Storm Tracks & Mediterranean Winter Frontal Belts (~32-44 deg winter wet / summer dry)
        decl_therm = OBLIQUITY_DEG * math.sin(2.0 * math.pi * ((DAY_MIDS[mi] - 28.0) - 80.0) / 365.0)
        storm_shift = 0.25 * decl_therm
        storm_band = (np.exp(-(((lats[:, None] - (50.0 + storm_shift)) / 13.5) ** 2)) +
                      np.exp(-(((lats[:, None] - (-50.0 + storm_shift)) / 13.5) ** 2)))
        win_nh = np.clip(-decl_therm / 24.3, 0.0, 1.0)
        win_sh = np.clip(+decl_therm / 24.3, 0.0, 1.0)
        med_front = (0.75 * win_nh * np.exp(-(((lats[:, None] - 36.5) / 6.0) ** 2)) +
                     0.75 * win_sh * np.exp(-(((lats[:, None] + 36.5) / 6.0) ** 2)))

        # Moist subtropical east-coast warm advection rain (keeps Okaiken, East Abyala, East Fosia humid!)
        warm_onshore = (east_margin + 0.65 * warm_ocean_boost) * np.exp(-(((np.abs(lats[:, None]) - 22.0) / 14.0) ** 2)) * 95.0

        p_storm = 128.0 * (storm_band + med_front) * (0.55 + 0.45 * np.clip(q_full, 0.0, 1.2))

        # 4) Combine moisture delivery * rain regimes (single q attenuation — no double damping!)
        q_att = np.clip(0.24 + 0.76 * (q_full / 0.75), 0.14, 1.35)
        p_raw = (p_itcz + p_storm + warm_onshore + 35.0 * conv) * dry_factor * q_att
        p_raw *= (1.0 + 0.22 * np.exp(-d_coast_km / 160.0))
        P_05[mi] = np.clip(p_raw, 2.5, 450.0).astype(np.float32)

    return P_05, Q_05


def trace_ocean_streamlines(lons, lats, land_mask, u_cur, v_cur, sst_anom):
    """RK2 integrate ocean currents in EPSG:4326 on open ocean cells and output clean GeoDataFrames."""
    nx, ny = len(lons), len(lats)
    spd_cur = np.hypot(u_cur, v_cur)

    def sample_uv(lon, lat):
        # wrap lon
        lo = ((lon + 180.0) % 360.0) - 180.0
        c = (lo + 179.75) / 0.5
        r = np.clip((lat + 89.75) / 0.5, 0.0, ny - 1.0)
        pad_u = np.pad(u_cur, ((0, 0), (1, 1)), mode="wrap")
        pad_v = np.pad(v_cur, ((0, 0), (1, 1)), mode="wrap")
        pad_l = np.pad(land_mask.astype(np.float32), ((0, 0), (1, 1)), mode="wrap")
        pad_s = np.pad(sst_anom, ((0, 0), (1, 1)), mode="wrap")
        c_p = c + 1.0
        is_l = map_coordinates(pad_l, [[r], [c_p]], order=1, mode="nearest")[0]
        if is_l > 0.35:
            return None
        u = float(map_coordinates(pad_u, [[r], [c_p]], order=1, mode="nearest")[0])
        v = float(map_coordinates(pad_v, [[r], [c_p]], order=1, mode="nearest")[0])
        anom = float(map_coordinates(pad_s, [[r], [c_p]], order=1, mode="nearest")[0])
        return u, v, anom

    line_rows = []
    arrow_rows = []
    # Seed grid every 5.5 deg lon x 4.5 deg lat on sufficiently strong currents
    dt_sec = 8.0 * 86400.0
    for lat0 in np.arange(-84.0, 82.0, 5.0):
        for lon0 in np.arange(-176.0, 178.0, 6.0):
            s0 = sample_uv(lon0, lat0)
            if s0 is None or math.hypot(s0[0], s0[1]) < 0.04:
                continue
            pts = [(lon0, lat0)]
            anoms = [s0[2]]
            spds = [math.hypot(s0[0], s0[1])]
            cur_lon, cur_lat = lon0, lat0
            for _ in range(16):
                res1 = sample_uv(cur_lon, cur_lat)
                if res1 is None:
                    break
                u1, v1, a1 = res1
                spd1 = math.hypot(u1, v1)
                if spd1 < 0.025:
                    break
                # Fixed visual angular step (~1.8 deg / step normalized gently toward local speed)
                dlon1 = (u1 * dt_sec) / (R_EARTH * max(math.cos(math.radians(cur_lat)), 0.15)) * (180.0 / math.pi)
                dlat1 = (v1 * dt_sec) / R_EARTH * (180.0 / math.pi)
                nxt_lon = cur_lon + dlon1
                nxt_lat = cur_lat + dlat1
                # Break cleanly on +/-180 antimeridian crossing!
                if nxt_lon > 179.5 or nxt_lon < -179.5 or abs(nxt_lat) > 88.5:
                    break
                res2 = sample_uv(nxt_lon, nxt_lat)
                if res2 is None:
                    break
                pts.append((nxt_lon, nxt_lat))
                anoms.append(res2[2])
                spds.append(math.hypot(res2[0], res2[1]))
                cur_lon, cur_lat = nxt_lon, nxt_lat

            if len(pts) >= 4:
                xs, ys = _tf_to_54.transform([p[0] for p in pts], [p[1] for p in pts])
                ln = LineString(zip(xs, ys))
                if ln.length < 150_000.0:
                    continue
                m_anom = float(np.mean(anoms))
                t_cls = "warm" if m_anom > 0.7 else ("cold" if m_anom < -0.7 else "neutral")
                m_spd = float(np.mean(spds))
                line_rows.append({
                    "stream_id": len(line_rows) + 1,
                    "thermal_class": t_cls,
                    "sst_anom_C": round(m_anom, 2),
                    "speed_ms": round(m_spd, 3),
                    "geometry": ln,
                })
                # Tangent arrowhead at 75% along streamline
                p_a = ln.interpolate(0.68, normalized=True)
                p_b = ln.interpolate(0.75, normalized=True)
                arrow_rows.append({
                    "stream_id": len(line_rows),
                    "thermal_class": t_cls,
                    "speed_ms": round(m_spd, 3),
                    "geometry": LineString([(p_a.x, p_a.y), (p_b.x, p_b.y)]),
                })

    return gpd.GeoDataFrame(line_rows, crs=CRS_54030), gpd.GeoDataFrame(arrow_rows, crs=CRS_54030)


def trace_wind_streamlines(lons, lats, u_fld, v_fld):
    """RK2 integrate global atmospheric wind streamlines in EPSG:4326 -> ESRI:54030."""
    ny, nx = u_fld.shape

    def samp(lon, lat):
        lo = ((lon + 180.0) % 360.0) - 180.0
        c_p = (lo + 179.75) / 0.5 + 1.0
        r = np.clip((lat + 89.75) / 0.5, 0.0, ny - 1.0)
        pad_u = np.pad(u_fld, ((0, 0), (1, 1)), mode="wrap")
        pad_v = np.pad(v_fld, ((0, 0), (1, 1)), mode="wrap")
        u = float(map_coordinates(pad_u, [[r], [c_p]], order=1, mode="nearest")[0])
        v = float(map_coordinates(pad_v, [[r], [c_p]], order=1, mode="nearest")[0])
        return u, v

    rows = []
    dt_sec = 0.25 * 86400.0
    for lat0 in np.arange(-80.0, 82.0, 8.0):
        for lon0 in np.arange(-172.0, 174.0, 10.0):
            pts = [(lon0, lat0)]
            spds = []
            clon, clat = lon0, lat0
            for _ in range(28):
                u1, v1 = samp(clon, clat)
                spd1 = math.hypot(u1, v1)
                if spd1 < 1.3:
                    break
                spds.append(spd1)
                dlon1 = (u1 * dt_sec) / (R_EARTH * max(math.cos(math.radians(clat)), 0.15)) * (180.0 / math.pi)
                dlat1 = (v1 * dt_sec) / R_EARTH * (180.0 / math.pi)
                mlon, mlat = clon + 0.5 * dlon1, clat + 0.5 * dlat1
                if abs(mlon) > 179.5 or abs(mlat) > 88.5:
                    break
                u2, v2 = samp(mlon, mlat)
                if (u1 * u2 + v1 * v2) < 0.0:
                    break
                dlon = (u2 * dt_sec) / (R_EARTH * max(math.cos(math.radians(mlat)), 0.15)) * (180.0 / math.pi)
                dlat = (v2 * dt_sec) / R_EARTH * (180.0 / math.pi)
                nlon, nlat = clon + dlon, clat + dlat
                if abs(nlon) > 179.5 or abs(nlat) > 88.5:
                    break
                pts.append((nlon, nlat))
                clon, clat = nlon, nlat
            if len(pts) >= 4:
                xs, ys = _tf_to_54.transform([p[0] for p in pts], [p[1] for p in pts])
                ln = LineString(zip(xs, ys))
                if ln.length >= 250_000.0:
                    rows.append({"wind_id": len(rows) + 1, "speed_ms": round(float(np.mean(spds)), 2), "geometry": ln})
    return gpd.GeoDataFrame(rows, crs=CRS_54030)


def main():
    t0 = time.time()
    print("1. Reprojecting complete 2026 coastline & DEM onto 0.5 deg spherical grid (360 x 720)...")
    lons, lats, land_mask, land_frac, dem, d_coast_km, d_ocean_km = build_0p5deg_surface()
    print(f"   Land fraction = {100.0 * land_mask.mean():.1f}%, max DEM = {dem.max():.0f}m")

    print("2. Computing 12-month migrating ITCZ, MSLP & Ekman-Guldberg-Mohn winds...")
    MSLP_05, U_05, V_05, ITCZ_LAT = compute_mslp_and_winds(lons, lats, land_mask, land_frac, dem)

    print("3. Solving Barotropic Stommel-Munk ocean currents + circumpolar channels & 12-month SST PDE...")
    SST_05, u_cur_05, v_cur_05, psi_05, sst_anom = solve_ocean_currents_and_sst(lons, lats, land_mask, U_05, V_05)
    cos_w = np.cos(np.radians(lats))[:, None]
    mean_sst = float(np.sum(SST_05.mean(axis=0) * (~land_mask) * cos_w) / np.sum((~land_mask) * cos_w))
    print(f"   Global area-weighted mean SST = {mean_sst:.2f} C, max current = {np.hypot(u_cur_05, v_cur_05).max():.2f} m/s")

    print("4. Solving 12-month maritime-advection sea-level air temperature...")
    T_sl_05 = solve_surface_air_temp(lons, lats, land_mask, d_coast_km, dem, SST_05, U_05, V_05)
    t_surf_approx = np.where(land_mask, T_sl_05.mean(axis=0) - 0.0065 * dem, SST_05.mean(axis=0))
    gmat = float(np.sum(t_surf_approx * cos_w) / np.sum(cos_w * np.ones_like(land_mask)))
    print(f"   Global mean surface air temperature (~1.00 AU) = {gmat:.2f} C")

    print("5. Solving 12-month upwind moisture transport & global precipitation...")
    P_05, Q_05 = solve_global_precip(lons, lats, land_mask, dem, d_coast_km, SST_05, sst_anom, MSLP_05, U_05, V_05, ITCZ_LAT)
    ann_p = P_05.sum(axis=0)
    print(f"   0.5 deg land precip mean = {ann_p[land_mask].mean():.1f} mm/yr (min={ann_p[land_mask].min():.0f}, max={ann_p[land_mask].max():.0f})")

    # Save monthly 0.5 deg archive
    npz_out = os.path.join(CLIM_DIR, "Adonia_Climate_Monthly_0p5deg.npz")
    np.savez_compressed(
        npz_out,
        lons=lons, lats=lats, land_mask=land_mask, dem_05=dem,
        MSLP=MSLP_05, U=U_05, V=V_05, ITCZ_LAT=ITCZ_LAT,
        SST=SST_05, u_cur=u_cur_05, v_cur=v_cur_05, psi=psi_05, sst_anom=sst_anom,
        T_sl=T_sl_05, P_05=P_05, Q_05=Q_05,
    )
    print(f"Saved 0.5 deg 12-month cache -> {npz_out}")

    # Export vector streamlines (Ocean Currents + Seasonal Winds & ITCZ)
    print("6. Exporting Ocean Currents & Wind Streamlines GPKGs...")
    gdf_cur, gdf_cur_arr = trace_ocean_streamlines(lons, lats, land_mask, u_cur_05, v_cur_05, sst_anom)
    cur_gpkg = os.path.join(CLIM_DIR, "Adonia_Ocean_Currents_2026.gpkg")
    gdf_cur.to_file(cur_gpkg, layer="current_streamlines", driver="GPKG")
    gdf_cur_arr.to_file(cur_gpkg, layer="current_arrows", driver="GPKG")

    # DJF = [11, 0, 1], JJA = [5, 6, 7]
    u_djf = U_05[[11, 0, 1]].mean(axis=0); v_djf = V_05[[11, 0, 1]].mean(axis=0)
    u_jja = U_05[[5, 6, 7]].mean(axis=0);  v_jja = V_05[[5, 6, 7]].mean(axis=0)
    u_ann = U_05.mean(axis=0);              v_ann = V_05.mean(axis=0)
    wind_gpkg = os.path.join(CLIM_DIR, "Adonia_Winds_2026.gpkg")
    trace_wind_streamlines(lons, lats, u_djf, v_djf).to_file(wind_gpkg, layer="winds_DJF", driver="GPKG")
    trace_wind_streamlines(lons, lats, u_jja, v_jja).to_file(wind_gpkg, layer="winds_JJA", driver="GPKG")
    trace_wind_streamlines(lons, lats, u_ann, v_ann).to_file(wind_gpkg, layer="winds_ANN", driver="GPKG")

    for s_lbl, idxs in [("DJF", [11, 0, 1]), ("JJA", [5, 6, 7])]:
        it_lat = ITCZ_LAT[idxs].mean(axis=0)
        xs, ys = _tf_to_54.transform(lons, it_lat)
        gpd.GeoDataFrame([{"season": s_lbl, "geometry": LineString(zip(xs, ys))}], crs=CRS_54030).to_file(
            wind_gpkg, layer=f"itcz_{s_lbl}", driver="GPKG"
        )
    print(f"Saved vectors -> {cur_gpkg} & {wind_gpkg}")

    # Regional physical check summary
    land_g = gpd.read_file(os.path.join(REF_DIR, "Adonia_Land_2026_54030.gpkg"), layer="countries")
    def region_stats(name_str, box_ll):
        lon0, lon1, lat0, lat1 = box_ll
        m = land_mask & (lons[None, :] >= lon0) & (lons[None, :] <= lon1) & (lats[:, None] >= lat0) & (lats[:, None] <= lat1)
        if not m.any():
            return
        t_djf = (T_sl_05[[11, 0, 1]].mean(axis=0) - 0.0065 * dem)[m].mean()
        t_jja = (T_sl_05[[5, 6, 7]].mean(axis=0) - 0.0065 * dem)[m].mean()
        p_yr = ann_p[m].mean()
        print(f"   {name_str:20s}: DJF={t_djf:+5.1f}C | JJA={t_jja:+5.1f}C | Precip={p_yr:6.0f} mm/yr (range {ann_p[m].min():.0f}-{ann_p[m].max():.0f})")

    print("7. Physical sanity checks by region:")
    for nm, bx in [
        ("Borealia (>65N)",   (-180, 180,  65, 90)),
        ("Kaftia",            ( -35,  88, -18, 46)),
        ("Abyala",            (-140, -50,   0, 62)),
        ("Haitan/Sanrobonia", (-128,-102,   8, 42)),
        ("Okaiken",           ( 155, 173, -27,-11)),
        ("Sinchew",           (-120, -93, -11,  0)),
        ("Illypnia",          ( -15,  90, -72,-12)),
        ("Fosia",             (  45, 175, -70,  4)),
    ]:
        region_stats(nm, bx)

    # 8. QA Plots
    ell_lons = list(np.linspace(-180, 180, 361)) + [180]*181 + list(np.linspace(180, -180, 361)) + [-180]*181
    ell_lats = [90]*361 + list(np.linspace(90, -90, 181)) + [-90]*361 + list(np.linspace(-90, 90, 181))
    ex, ey = _tf_to_54.transform(ell_lons, ell_lats)
    ellipse = make_valid(Polygon(zip(ex, ey)))

    # Grid of 0.5 deg points in 54030 for crisp Robinson pcolormesh
    LON_05, LAT_05 = np.meshgrid(lons, lats)
    X54, Y54 = _tf_to_54.transform(LON_05, LAT_05)

    # Plot 1: Ocean Currents & SST
    fig, ax = plt.subplots(figsize=(20, 10.5), dpi=170)
    fig.patch.set_facecolor("white")
    sst_ann = np.where(~land_mask, SST_05.mean(axis=0), np.nan)
    pcm = ax.pcolormesh(X54, Y54, sst_ann, cmap="RdYlBu_r", vmin=-2.0, vmax=29.5, shading="auto", zorder=1)
    land_g.plot(ax=ax, color="#dcd5c7", edgecolor="#555555", linewidth=0.35, zorder=2)
    for cls, col, alpha in [("warm", "#c91414", 0.85), ("cold", "#0d4ed4", 0.85), ("neutral", "#444444", 0.55)]:
        sub = gdf_cur[gdf_cur["thermal_class"] == cls]
        if len(sub):
            sub.plot(ax=ax, color=col, linewidth=1.25, alpha=alpha, zorder=3, label=f"{cls.capitalize()} Current")
    for _, r in gdf_cur_arr.iterrows():
        cs = list(r.geometry.coords)
        col = "#c91414" if r["thermal_class"] == "warm" else ("#0d4ed4" if r["thermal_class"] == "cold" else "#444444")
        ax.annotate("", xy=cs[1], xytext=cs[0], arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=8), zorder=4)

    # Annotate canonical Adonia currents
    canon_lbls = [
        (169.0, -19.0, "Aishio\nCurrent", "#8c0000"),
        (173.0, -34.0, "Kanshio", "#003388"),
        (153.5, -18.5, "Yanbaru", "#8c0000"),
        (-58.0,  28.0, "Saba Current\n(Cold Upwelling)", "#003388"),
        (-112.0, 26.0, "Sanrobone", "#8c0000"),
        (  0.0,  58.0, "Boreal Circumpolar Current", "#003388"),
        (  0.0, -83.5, "Notian Current", "#003388"),
    ]
    for lo, la, txt_l, cl in canon_lbls:
        px, py = _tf_to_54.transform(lo, la)
        ax.text(px, py, txt_l, fontsize=7.5, fontweight="bold", color=cl, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=cl, lw=0.6, alpha=0.82), zorder=5)

    gpd.GeoSeries([ellipse], crs=CRS_54030).boundary.plot(ax=ax, color="#333333", linewidth=1.0, zorder=6)
    cbar = plt.colorbar(pcm, ax=ax, shrink=0.62, pad=0.02, label="Mean Annual Sea Surface Temperature (°C)")
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    ax.set_title("Adonia Wind-Driven Ocean Currents (Barotropic Stommel–Munk Gyres) & Sea Surface Temperature", fontsize=13.5, fontweight="bold")
    ax.set_axis_off()
    qa_cur = os.path.join(QA_DIR, "07_ocean_currents_sst.png")
    fig.savefig(qa_cur, bbox_inches="tight", dpi=170)
    plt.close(fig)

    # Plot 2: Seasonal MSLP & Winds + Migrating ITCZ
    figw, axes = plt.subplots(1, 2, figsize=(22, 7.5), dpi=160)
    figw.patch.set_facecolor("white")
    for ax_w, s_lbl, idxs in [(axes[0], "DJF (Austral Summer / Boreal Winter)", [11, 0, 1]),
                              (axes[1], "JJA (Boreal Summer / Austral Winter)", [5, 6, 7])]:
        mslp_s = MSLP_05[idxs].mean(axis=0)
        pcmw = ax_w.pcolormesh(X54, Y54, mslp_s, cmap="PuOr_r", vmin=992, vmax=1028, shading="auto", zorder=1)
        land_g.plot(ax=ax_w, color="none", edgecolor="#3b362e", linewidth=0.35, zorder=2)
        u_s, v_s = U_05[idxs].mean(axis=0), V_05[idxs].mean(axis=0)
        w_gdf = trace_wind_streamlines(lons, lats, u_s, v_s)
        w_gdf.plot(ax=ax_w, color="#1a1a1a", linewidth=0.85, alpha=0.72, zorder=3)
        ix, iy = _tf_to_54.transform(lons, ITCZ_LAT[idxs].mean(axis=0))
        ax_w.plot(ix, iy, color="#e60000", lw=2.3, linestyle="--", zorder=4, label="ITCZ (Thermal Equator)")
        gpd.GeoSeries([ellipse], crs=CRS_54030).boundary.plot(ax=ax_w, color="#333333", linewidth=0.9, zorder=5)
        ax_w.set_title(f"Surface Winds & MSLP — {s_lbl}", fontsize=11.5, fontweight="bold")
        ax_w.legend(loc="lower left", fontsize=8.0, framealpha=0.9)
        ax_w.set_axis_off()
        plt.colorbar(pcmw, ax=ax_w, shrink=0.7, pad=0.02, label="MSLP (hPa)")

    qa_wnd = os.path.join(QA_DIR, "07_winds_pressure_seasonal.png")
    figw.savefig(qa_wnd, bbox_inches="tight", dpi=160)
    plt.close(figw)
    print(f"Saved QA -> {qa_cur} & {qa_wnd} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
