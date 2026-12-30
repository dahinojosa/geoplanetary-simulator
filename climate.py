#!/usr/bin/env python3
"""
Coupled energy-balance, wind, ocean-current, and precipitation solver
extracted from world-gen-2.py for modular testing and parity verification.

Fixes applied in this version:
- land_smooth and coast_prox use scipy.ndimage.gaussian_filter with
  mode=("nearest", "wrap") so coasts wrap seamlessly across the antimeridian
  (col=0 / col=W-1) without bleeding across opposite poles.
- Upwind moisture/orography sampling uses (-u_hat * d, +v_hat * d) so rain
  shadows fall on the leeward side of mountains instead of windward.
- make_stommel_solver uses cross-pole _pole_pad instead of edge clamping.

Note: Updating world-gen-2.py and test_climate_parity.py's reference copy
to match these fixes is required if strict bit-parity checks are run.
"""
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, TypedDict, Union

import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse.linalg import splu

from wg_common import DTYPE, _pole_pad, box_blur

ArrayF32 = np.ndarray
ArrayB = np.ndarray
FbmSampler = Callable[[ArrayF32, ArrayF32, ArrayF32, float, int, float, float], ArrayF32]
DiagnosticValue = Union[float, int]


@dataclass(frozen=True)
class ClimateParams:
    passes: int = 5
    omega: float = 0.0000727220521664
    coriolis_min: float = 1e-5
    cos_lat_min: float = 0.3

    # Radiation & EBM
    solar_constant: float = 1361.0
    olr_a: float = 203.3
    olr_b: float = 2.09
    ocean_albedo: float = 0.26
    land_albedo: float = 0.30
    ice_albedo: float = 0.62
    ice_onset_c: float = 0.0
    ice_transition_c: float = 10.0
    climate_diffusivity: float = 0.6
    climate_pseudo_step: float = 0.1
    climate_inner_ebm_steps: int = 14
    lapse_rate_c_per_km: float = 6.5
    max_elev_km: float = 8.0
    temp_norm_min_c: float = -25.0
    temp_norm_max_c: float = 41.0
    advection_coupling_atmos: float = 0.35
    advection_coupling_ocean: float = 0.55

    # Winds & orography
    eq_trade_band_deg: float = 5.0
    eq_trade_blend_deg: float = 10.0
    trade_wind_speed: float = 0.6
    wind_base_zonal: float = 0.7
    wind_base_meridional: float = 0.25
    wind_pressure_weight: float = 0.5
    wind_turbulence_amp: float = 0.08
    wind_noise_freq: float = 4.0
    wind_noise_octaves: int = 2
    wind_noise_persistence: float = 0.5
    wind_noise_lacunarity: float = 2.0
    hemisphere_smooth_deg: float = 8.0
    pressure_coupling: float = 6.0
    friction_turn_deg: float = 25.0
    friction_strength: float = 0.5
    orographic_blocking: float = 0.6
    orographic_deflection: float = 0.5
    wind_orographic_smooth_radius: int = 2

    # Ocean currents, coastline smoothing & Stommel gyre
    coast_smooth_sigma: float = 10.0
    coast_prox_sigma: float = 25.0
    air_density: float = 1.2
    wind_stress_cd: float = 0.0013
    ekman_deflection_deg: float = 45.0
    stommel_friction_rad: float = 0.04
    stommel_max_coarse_width: int = 512
    current_wind_coupling: float = 0.8
    current_gyre_coupling: float = 0.9
    current_relax_iterations: int = 30
    # Note: CURRENT_RELAX_ALPHA (0.75) is declared in world-gen-2.py constants
    # but unused in its relaxation loop; omitted here.


class ClimateInputs(TypedDict):
    altitude: ArrayF32
    alt_above_sea_norm: ArrayF32
    land_mask: ArrayB
    ocean_mask: ArrayB
    lat_1d: np.ndarray
    lat_grid: ArrayF32
    metric_rows: ArrayF32
    coriolis_f: ArrayF32
    insolation: ArrayF32
    px: ArrayF32
    py: ArrayF32
    pz: ArrayF32
    fbm_fn: FbmSampler


class ClimateOutputs(TypedDict):
    t_sea_level_c: ArrayF32
    temperature_c: ArrayF32
    temperature_norm: ArrayF32
    precipitation: ArrayF32
    wind_u: ArrayF32
    wind_v: ArrayF32
    current_u: ArrayF32
    current_v: ArrayF32
    coast_prox: ArrayF32
    psi: ArrayF32
    diagnostics: Dict[str, DiagnosticValue]


def _gradient_east_north(a: ArrayF32, metric: Optional[ArrayF32] = None):
    a_wrap = np.pad(a, ((0, 0), (1, 1)), mode="wrap")
    g_east = (a_wrap[:, 2:] - a_wrap[:, :-2]) / 2.0
    a_p = _pole_pad(a, 1)
    g_north = -(a_p[2:, :] - a_p[:-2, :]) / 2.0
    if metric is not None:
        g_east = g_east * metric
    return g_east.astype(a.dtype), g_north.astype(a.dtype)


def _geostrophic_wind(
    pressure: ArrayF32,
    coriolis_f: ArrayF32,
    metric: ArrayF32,
    coriolis_min: float,
):
    dP_east, dP_north = _gradient_east_north(pressure, metric)
    f_sign = np.where(coriolis_f >= 0, 1.0, -1.0).astype(DTYPE)
    f_safe = f_sign * np.maximum(np.abs(coriolis_f), coriolis_min)
    u_g = (-dP_north / f_safe).astype(DTYPE)
    v_g = (dP_east / f_safe).astype(DTYPE)
    return u_g, v_g


def _ageostrophic_turn(u: ArrayF32, v: ArrayF32, turn_deg: ArrayF32, strength: float):
    theta = np.radians(turn_deg)
    cs, sn = np.cos(theta), np.sin(theta)
    u_t = u * cs - v * sn
    v_t = u * sn + v * cs
    return (
        ((1 - strength) * u + strength * u_t).astype(DTYPE),
        ((1 - strength) * v + strength * v_t).astype(DTYPE),
    )


def apply_lapse_rate(
    t_sea_level_c: ArrayF32,
    alt_above_sea_norm: ArrayF32,
    land_mask: ArrayB,
    params: Optional[ClimateParams] = None,
) -> Tuple[ArrayF32, ArrayF32]:
    """Compute surface temperature (C and normalized [0, 1]) from sea-level EBM temperature.

    Exposed separately so world-gen-2.py can re-run lapse adjustment after hydraulic
    erosion modifies altitude and recomputes alt_above_sea_norm / land_mask.
    """
    p = params or ClimateParams()
    if p.temp_norm_max_c <= p.temp_norm_min_c:
        raise ValueError("temp_norm_max_c must be greater than temp_norm_min_c")
    elevation_km = (alt_above_sea_norm * p.max_elev_km * land_mask).astype(DTYPE)
    temperature_c = (t_sea_level_c - p.lapse_rate_c_per_km * elevation_km).astype(DTYPE)
    temperature_norm = np.clip(
        (temperature_c - p.temp_norm_min_c) / (p.temp_norm_max_c - p.temp_norm_min_c),
        0,
        1,
    ).astype(DTYPE)
    return temperature_c, temperature_norm


def make_stommel_solver(
    mask: ArrayB,
    lat_rows: np.ndarray,
    friction: float = 0.04,
    max_width: int = 512,
):
    H, W = mask.shape
    s_ = max(1, int(np.ceil(W / max_width)))
    Hc, Wc = max(4, H // s_), max(4, W // s_)
    rows = np.minimum(((np.arange(Hc) + 0.5) * H / Hc).astype(int), H - 1)
    cols = np.minimum(((np.arange(Wc) + 0.5) * W / Wc).astype(int), W - 1)
    m_c = box_blur(mask.astype(DTYPE), max(1, s_ // 2))[rows][:, cols] > 0.5
    dphi, dlam = np.pi / Hc, 2.0 * np.pi / Wc
    phi = np.pi / 2 - (np.arange(Hc) + 0.5) * dphi
    c_i = np.cos(phi)
    c_half = np.sin((np.arange(Hc + 1)) * dphi)
    idx = -np.ones((Hc, Wc), dtype=np.int64)
    n = int(m_c.sum())
    idx[m_c] = np.arange(n)
    I, J, V = [], [], []
    ii, jj = np.nonzero(m_c)
    me = idx[ii, jj]
    ci = c_i[ii]
    I.append(me)
    J.append(me)
    V.append(np.zeros(n))
    diag = np.zeros(n)

    def add(nb_i, nb_j, coef):
        ok = (nb_i >= 0) & (nb_i < Hc)
        nbv = np.where(ok, idx[np.clip(nb_i, 0, Hc - 1), nb_j % Wc], -1)
        good = nbv >= 0
        I.append(me[good])
        J.append(nbv[good])
        V.append(coef[good])

    zon = friction / (ci * dlam ** 2)
    adv = ci / (2.0 * dlam)
    add(ii, jj + 1, zon + adv)
    add(ii, jj - 1, zon - adv)
    diag -= 2 * zon
    cn, cs = c_half[ii], c_half[ii + 1]
    add(ii - 1, jj, friction * cn / dphi ** 2)
    add(ii + 1, jj, friction * cs / dphi ** 2)
    diag -= friction * (cn + cs) / dphi ** 2
    V[0] = diag
    A = sparse.csc_matrix(
        (np.concatenate(V), (np.concatenate(I), np.concatenate(J))),
        shape=(n, n),
    )
    lu = splu(A) if n else None
    yy = (np.arange(H) + 0.5) * Hc / H - 0.5 + 1.0
    xx = (np.arange(W) + 0.5) * Wc / W - 0.5
    coords = np.stack(np.meshgrid(yy, xx, indexing="ij"))
    box = max(1, s_)

    def solve(forcing: ArrayF32) -> ArrayF32:
        psi = np.zeros(mask.shape, dtype=DTYPE)
        if n == 0:
            return psi
        f_c = box_blur(forcing.astype(DTYPE), box)[rows][:, cols]
        rhs = (c_i[ii] * f_c[ii, jj]).astype(np.float64)
        sol = lu.solve(rhs)
        grid = np.zeros((Hc, Wc))
        grid[ii, jj] = sol
        grid = _pole_pad(grid, 1)
        fine = map_coordinates(grid, coords, order=1, mode="grid-wrap")
        return (fine * mask).astype(DTYPE)

    return solve


def run_climate(inputs: ClimateInputs, params: Optional[ClimateParams] = None) -> ClimateOutputs:
    p = params or ClimateParams()
    n_passes = int(p.passes)
    n_inner = int(p.climate_inner_ebm_steps)
    if not (1 <= n_passes <= 100):
        raise ValueError("passes must be between 1 and 100")
    if n_inner < 1:
        raise ValueError("climate_inner_ebm_steps must be >= 1")
    if p.ice_transition_c <= 0.0:
        raise ValueError("ice_transition_c must be positive")
    if p.temp_norm_max_c <= p.temp_norm_min_c:
        raise ValueError("temp_norm_max_c must be greater than temp_norm_min_c")

    altitude = inputs["altitude"]
    alt_above_sea_norm = inputs["alt_above_sea_norm"]
    land_mask = inputs["land_mask"]
    ocean_mask = inputs["ocean_mask"]
    lat = inputs["lat_1d"].astype(np.float64)
    lat_grid = inputs["lat_grid"]
    metric_rows = inputs["metric_rows"]
    coriolis_f = inputs["coriolis_f"]
    insolation = inputs["insolation"]
    px, py, pz = inputs["px"], inputs["py"], inputs["pz"]
    fbm_fn = inputs["fbm_fn"]

    H, W = altitude.shape
    absorbed_forcing = np.clip(insolation, 0, None) * p.solar_constant

    hemisphere_sign = np.tanh(lat_grid / np.radians(p.hemisphere_smooth_deg)).astype(DTYPE)
    base_u = (-p.wind_base_zonal * np.cos(4 * lat_grid)).astype(DTYPE)
    base_v = (
        -p.wind_base_meridional
        * np.tanh(lat_grid / np.radians(p.hemisphere_smooth_deg))
        * np.cos(4 * lat_grid)
    ).astype(DTYPE)

    grad_east, grad_north = _gradient_east_north(altitude, metric_rows)
    slope_mag = np.sqrt(grad_east ** 2 + grad_north ** 2)
    slope_norm = np.clip(slope_mag / (np.percentile(slope_mag, 95) + 1e-9), 0, 1).astype(DTYPE)
    terrain_factor = alt_above_sea_norm * slope_norm

    # Wrap longitude periodically without bleeding across north/south poles.
    land_smooth = gaussian_filter(
        land_mask.astype(DTYPE), sigma=p.coast_smooth_sigma, mode=("nearest", "wrap")
    )
    coast_n_east, coast_n_north = _gradient_east_north(land_smooth, metric_rows)
    coast_n_mag = np.sqrt(coast_n_east ** 2 + coast_n_north ** 2) + 1e-9
    coast_n_east_hat = (coast_n_east / coast_n_mag).astype(DTYPE)
    coast_n_north_hat = (coast_n_north / coast_n_mag).astype(DTYPE)
    coast_w = np.clip(coast_n_mag / 0.02, 0.0, 1.0).astype(DTYPE)

    T_c = ((absorbed_forcing * (1 - p.land_albedo) - p.olr_a) / p.olr_b).astype(DTYPE)

    u = np.zeros((H, W), dtype=DTYPE)
    v = np.zeros((H, W), dtype=DTYPE)
    current_u = np.zeros((H, W), dtype=DTYPE)
    current_v = np.zeros((H, W), dtype=DTYPE)
    psi = np.zeros((H, W), dtype=DTYPE)

    stommel_solve = make_stommel_solver(
        ocean_mask,
        lat,
        friction=p.stommel_friction_rad,
        max_width=p.stommel_max_coarse_width,
    )

    _cos_z = np.maximum(np.cos(lat), 1e-3)
    _m_zonal = np.fft.rfftfreq(W, d=1.0 / W)
    _dphi = np.pi / H
    _c_i = np.cos(lat)
    _c_half = np.sin(np.arange(H + 1) * _dphi)

    def _merid_bands(kappa: float):
        lo = -kappa * _c_half[:-1] / (_c_i * _dphi ** 2)
        up = -kappa * _c_half[1:] / (_c_i * _dphi ** 2)
        ab = np.zeros((3, H))
        ab[1] = 1.0 - lo - up
        ab[0, 1:] = up[:-1]
        ab[2, :-1] = lo[1:]
        return ab

    def _diffuse_one(T: ArrayF32, sg: float, kappa: float, ab: np.ndarray) -> ArrayF32:
        A = np.fft.rfft(T, axis=1)
        A *= np.exp(-0.5 * (_m_zonal[None, :] * sg / _cos_z[:, None]) ** 2)
        z = np.fft.irfft(A, n=W, axis=1)
        return solve_banded((1, 1), ab, z).astype(DTYPE)

    _eps = p.climate_pseudo_step
    _kappa = p.climate_diffusivity * _eps
    _sigma = float(np.sqrt(2 * _kappa))
    _ab = _merid_bands(_kappa)
    implicit_den = np.float32(1.0 + _eps * p.olr_b)
    albedo_base = np.where(ocean_mask, p.ocean_albedo, p.land_albedo).astype(DTYPE)

    _lat_deg = np.degrees(lat)[:, None] * np.ones((1, W))
    _t = np.clip((np.abs(_lat_deg) - p.eq_trade_band_deg) / p.eq_trade_blend_deg, 0.0, 1.0)
    eq_weight = (1.0 - _t * _t * (3.0 - 2.0 * _t)).astype(DTYPE)
    trade_u = (-p.trade_wind_speed * np.ones((H, W))).astype(DTYPE)
    trade_v = (-0.15 * p.trade_wind_speed * np.sign(_lat_deg)).astype(DTYPE)
    outside_eq = np.abs(_lat_deg) > (p.eq_trade_band_deg + p.eq_trade_blend_deg)

    wind_noise = fbm_fn(
        px * 1.7, py * 1.7, pz * 1.7,
        p.wind_noise_freq, p.wind_noise_octaves, p.wind_noise_persistence, p.wind_noise_lacunarity,
    )
    wind_noise_v = fbm_fn(
        px * 1.7 + 7.3, py * 1.7 - 3.1, pz * 1.7 + 5.9,
        p.wind_noise_freq, p.wind_noise_octaves, p.wind_noise_persistence, p.wind_noise_lacunarity,
    )
    _g_mag = np.sqrt(grad_east ** 2 + grad_north ** 2) + 1e-9
    slope_dir_e = (grad_east / _g_mag).astype(DTYPE)
    slope_dir_n = (grad_north / _g_mag).astype(DTYPE)

    ebm_last_max_delta_c = 0.0
    for _outer in range(n_passes):
        is_last_outer = _outer == n_passes - 1
        for _inner in range(n_inner):
            is_final_step = is_last_outer and (_inner == n_inner - 1)
            t_prev = T_c if is_final_step else None
            f_ice = np.clip((p.ice_onset_c - T_c) / p.ice_transition_c, 0.0, 1.0).astype(DTYPE)
            albedo = ((1.0 - f_ice) * albedo_base + f_ice * p.ice_albedo).astype(DTYPE)
            dT_east, dT_north = _gradient_east_north(T_c, metric_rows)
            advect_atmos = -(u * dT_east + v * dT_north) * p.advection_coupling_atmos
            advect_ocean = -(current_u * dT_east + current_v * dT_north) * p.advection_coupling_ocean
            advect_ocean = (advect_ocean * ocean_mask).astype(DTYPE)
            F = absorbed_forcing * (1 - albedo) - p.olr_a + advect_atmos + advect_ocean
            T_c = ((T_c + _eps * F) / implicit_den).astype(DTYPE)
            T_c = _diffuse_one(T_c, _sigma, _kappa, _ab)
            if is_final_step:
                ebm_last_max_delta_c = float(np.max(np.abs(T_c - t_prev)))
                del t_prev

        pressure = box_blur((-p.pressure_coupling * (T_c - T_c.mean())).astype(DTYPE), 3)
        u_g, v_g = _geostrophic_wind(pressure, coriolis_f, metric_rows, p.coriolis_min)
        u, v = _ageostrophic_turn(u_g, v_g, p.friction_turn_deg * hemisphere_sign, p.friction_strength)
        wind_mag = np.sqrt(u * u + v * v)
        wind_scale = np.percentile(wind_mag[outside_eq], 98) + 1e-9
        u, v = (u / wind_scale).astype(DTYPE), (v / wind_scale).astype(DTYPE)
        u = np.clip(u, -3.0, 3.0)
        v = np.clip(v, -3.0, 3.0)
        u = (p.wind_pressure_weight * u + base_u).astype(DTYPE)
        v = (p.wind_pressure_weight * v + base_v).astype(DTYPE)
        u = ((1 - eq_weight) * u + eq_weight * trade_u).astype(DTYPE)
        v = ((1 - eq_weight) * v + eq_weight * trade_v).astype(DTYPE)

        u = u + p.wind_turbulence_amp * wind_noise
        v = v + p.wind_turbulence_amp * wind_noise_v

        upslope = np.clip(u * slope_dir_e + v * slope_dir_n, 0, None)
        block = p.orographic_blocking * terrain_factor
        orographic_turn = p.orographic_deflection * terrain_factor
        u = u - block * upslope * slope_dir_e + orographic_turn * upslope * (-slope_dir_n) * hemisphere_sign
        v = v - block * upslope * slope_dir_n + orographic_turn * upslope * (slope_dir_e) * hemisphere_sign
        u = box_blur(u, p.wind_orographic_smooth_radius)
        v = box_blur(v, p.wind_orographic_smooth_radius)

        wind_mag = np.sqrt(u * u + v * v)
        tau_u = (p.air_density * p.wind_stress_cd * wind_mag * u * ocean_mask).astype(DTYPE)
        tau_v = (p.air_density * p.wind_stress_cd * wind_mag * v * ocean_mask).astype(DTYPE)

        ek_angle = np.radians(p.ekman_deflection_deg) * hemisphere_sign
        cs, sn = np.cos(ek_angle), np.sin(ek_angle)
        ekman_u = (tau_u * cs + tau_v * sn) * ocean_mask
        ekman_v = (-tau_u * sn + tau_v * cs) * ocean_mask

        _, dtau_u_n = _gradient_east_north(tau_u, metric_rows)
        dtau_v_e, _ = _gradient_east_north(tau_v, metric_rows)
        curl_tau = (dtau_v_e - dtau_u_n).astype(DTYPE)
        sverdrup_forcing = (curl_tau * ocean_mask).astype(DTYPE)
        if ocean_mask.any():
            lo, hi = np.percentile(sverdrup_forcing[ocean_mask], [1, 99])
            sverdrup_forcing = np.clip(sverdrup_forcing, lo, hi)
        psi = stommel_solve(sverdrup_forcing)
        dpsi_e, dpsi_n = _gradient_east_north(psi, metric_rows)
        gyre_u = (-dpsi_n * ocean_mask).astype(DTYPE)
        gyre_v = (dpsi_e * ocean_mask).astype(DTYPE)

        current_u = (p.current_wind_coupling * ekman_u + p.current_gyre_coupling * gyre_u).astype(DTYPE)
        current_v = (p.current_wind_coupling * ekman_v + p.current_gyre_coupling * gyre_v).astype(DTYPE)

        for _ in range(max(1, p.current_relax_iterations // n_passes)):
            into_land = np.clip(current_u * coast_n_east_hat + current_v * coast_n_north_hat, 0, None) * coast_w
            tangent_east = -coast_n_north_hat * hemisphere_sign
            tangent_north = coast_n_east_hat * hemisphere_sign
            current_u = np.where(
                ocean_mask,
                current_u - into_land * coast_n_east_hat + into_land * tangent_east,
                0.0,
            ).astype(DTYPE)
            current_v = np.where(
                ocean_mask,
                current_v - into_land * coast_n_north_hat + into_land * tangent_north,
                0.0,
            ).astype(DTYPE)
        current_u = box_blur(current_u, 2)
        current_v = box_blur(current_v, 2)

        if ocean_mask.any():
            cmag = np.sqrt(current_u ** 2 + current_v ** 2)
            ccap = np.percentile(cmag[ocean_mask], 98) + 1e-9
            current_u = (current_u / ccap).astype(DTYPE)
            current_v = (current_v / ccap).astype(DTYPE)

    t_sea_level_c = T_c.astype(DTYPE)

    # Precipitation with wrapped coastal proximity and true upwind sampling
    P_lat = 0.5 + 0.5 * np.cos(6 * lat_grid)
    coast_prox = gaussian_filter(
        ocean_mask.astype(DTYPE), sigma=p.coast_prox_sigma, mode=("nearest", "wrap")
    ).astype(DTYPE)

    wind_mag_raw = np.sqrt(u * u + v * v)
    wind_mag = wind_mag_raw + 1e-9
    u_hat = u / wind_mag
    v_hat = v / wind_mag

    upwind_ocean = np.zeros((H, W), dtype=DTYPE)
    upwind_alt = np.zeros((H, W), dtype=DTYPE)
    cols_base = np.arange(W, dtype=np.int32)[None, :]
    rows_base = np.arange(H, dtype=np.int32)[:, None]
    for d in (15, 30, 50, 75):
        # Trace back along wind vector: eastward (+u) comes from west (-col),
        # northward (+v) comes from south (+row).
        di = -np.round(u_hat * d).astype(np.int32)
        dj = np.round(v_hat * d).astype(np.int32)
        ii = (cols_base + di) % W
        jj = np.clip(rows_base + dj, 0, H - 1)
        upwind_ocean += ocean_mask[jj, ii].astype(DTYPE)
        upwind_alt += alt_above_sea_norm[jj, ii]
    upwind_ocean /= 4.0
    upwind_alt /= 4.0

    windward_lift = np.clip(u_hat * grad_east + v_hat * grad_north, 0, None) * alt_above_sea_norm
    precipitation = P_lat * (0.3 + 0.4 * coast_prox + 0.3 * upwind_ocean)
    rain_shadow = np.clip(1.0 - 1.4 * upwind_alt, 0.15, 1.0)
    precipitation = np.clip(precipitation * rain_shadow + 0.5 * windward_lift, 0, 1).astype(DTYPE)

    # Temperature (elevation lapse rate)
    temperature_c, temperature_norm = apply_lapse_rate(
        t_sea_level_c, alt_above_sea_norm, land_mask, p
    )

    wind_u_out = u.astype(DTYPE)
    wind_v_out = v.astype(DTYPE)
    current_u_out = current_u.astype(DTYPE)
    current_v_out = current_v.astype(DTYPE)
    psi_out = psi.astype(DTYPE)
    coast_prox_out = coast_prox.astype(DTYPE)

    curr_mag = np.sqrt(current_u_out * current_u_out + current_v_out * current_v_out)
    f_ice_final = np.clip((p.ice_onset_c - t_sea_level_c) / p.ice_transition_c, 0.0, 1.0).astype(DTYPE)

    diagnostics: Dict[str, DiagnosticValue] = {
        "passes": n_passes,
        "ocean_fraction": float(ocean_mask.mean()),
        "t_sea_level_min_c": float(t_sea_level_c.min()),
        "t_sea_level_max_c": float(t_sea_level_c.max()),
        "t_sea_level_mean_c": float(t_sea_level_c.mean()),
        "temp_min_c": float(temperature_c.min()),
        "temp_max_c": float(temperature_c.max()),
        "temp_mean_c": float(temperature_c.mean()),
        "temp_nan_count": int(np.isnan(temperature_norm).sum()),
        "temp_inf_count": int(np.isinf(temperature_norm).sum()),
        "precip_min": float(precipitation.min()),
        "precip_max": float(precipitation.max()),
        "precip_mean": float(precipitation.mean()),
        "precip_nan_count": int(np.isnan(precipitation).sum()),
        "precip_inf_count": int(np.isinf(precipitation).sum()),
        "wind_mean_mag": float(wind_mag_raw.mean()),
        "wind_max_mag": float(wind_mag_raw.max()),
        "wind_nan_count": int(np.isnan(wind_u_out).sum() + np.isnan(wind_v_out).sum()),
        "wind_inf_count": int(np.isinf(wind_u_out).sum() + np.isinf(wind_v_out).sum()),
        "current_mean_mag": float(curr_mag.mean()),
        "current_max_mag": float(curr_mag.max()),
        "current_nan_count": int(np.isnan(current_u_out).sum() + np.isnan(current_v_out).sum()),
        "current_inf_count": int(np.isinf(current_u_out).sum() + np.isinf(current_v_out).sum()),
        "psi_min": float(psi_out.min()),
        "psi_max": float(psi_out.max()),
        "psi_nan_count": int(np.isnan(psi_out).sum()),
        "coast_prox_min": float(coast_prox_out.min()),
        "coast_prox_max": float(coast_prox_out.max()),
        "ice_fraction_mean": float(f_ice_final.mean()),
        "ice_fraction_area_weighted": float(
            np.sum(f_ice_final * _c_i[:, None]) / (np.sum(_c_i) * W)
        ),
        "ebm_last_max_delta_c": ebm_last_max_delta_c,
    }

    return {
        "t_sea_level_c": t_sea_level_c,
        "temperature_c": temperature_c,
        "temperature_norm": temperature_norm,
        "precipitation": precipitation,
        "wind_u": wind_u_out,
        "wind_v": wind_v_out,
        "current_u": current_u_out,
        "current_v": current_v_out,
        "coast_prox": coast_prox_out,
        "psi": psi_out,
        "diagnostics": diagnostics,
    }
