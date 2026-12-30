import datetime
import numpy as np
from PIL import Image

R_PLANET = 6.371e6
OMEGA = 7.292115e-5
G_PRIME = 0.08           # reduced gravity (m/s^2)
H_EQUIV = 1.5e4          # equivalent scale height (m) -> c_g ~ 34.6 m/s
C_LAND_DIURNAL = 3.3e5   # J / m^2 / K (~15 cm diurnal soil skin depth)
C_OCEAN_DIURNAL = 3.3e6  # J / m^2 / K (10x land thermal inertia)
L_VAP = 2.5e6            # J / kg
SECONDS_PER_HOUR = 3600.0
TAU_DRAG_LAND_H = 18.0       # continental boundary-layer friction timescale (hours)
TAU_DRAG_OCEAN_H = 72.0      # marine boundary-layer friction timescale (hours)
TAU_THERMAL_RELAX_H = 36.0   # geopotential-to-thermal-equilibrium relaxation (hours)
TAU_CLOUD_RAINOUT_H = 5.0    # cloud condensate precipitation e-folding lifetime (hours)
TAU_EDDY_TURNOVER_H = 18.0   # convective cell tracer turnover timescale (hours)


def parse_day_of_year(date_str) -> float:
    """Accepts day-of-year ('172') or calendar 'MM-DD' ('06-21')."""
    if date_str is None:
        return 81.0
    s = str(date_str).strip()
    if "-" in s:
        month, day = map(int, s.split("-", 1))
        return float(datetime.date(2001, month, day).timetuple().tm_yday)
    return float(s)


def solar_geometry(lat, lon, day_of_year, hour_utc, axial_tilt_deg=23.44):
    """Returns cos(zenith) mu >= 0, solar elevation (rad), and local (east, north) sun unit vector."""
    tilt = np.radians(axial_tilt_deg)
    decl = np.arcsin(np.sin(tilt) * np.sin(2.0 * np.pi * (day_of_year - 81.0) / 365.0))
    subsolar_lon = np.pi * (1.0 - hour_utc / 12.0)
    ha = lon - subsolar_lon

    sin_el = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    mu = np.clip(sin_el, 0.0, 1.0).astype(np.float32)
    elev = np.arcsin(np.clip(sin_el, -1.0, 1.0)).astype(np.float32)

    sun_east = (-np.cos(decl) * np.sin(ha)).astype(np.float32)
    sun_north = (np.cos(lat) * np.sin(decl) - np.sin(lat) * np.cos(decl) * np.cos(ha)).astype(np.float32)
    norm = np.hypot(sun_east, sun_north) + 1e-6
    return mu, elev, sun_east / norm, sun_north / norm


def _bilinear_downsample(arr, out_h, out_w):
    in_h, in_w = arr.shape
    yi = np.linspace(0, in_h - 1, out_h)
    xi = np.linspace(0, in_w - 1, out_w)
    y0 = np.floor(yi).astype(np.int32)
    x0 = np.floor(xi).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = (x0 + 1) % in_w
    wy = (yi - y0)[:, None].astype(np.float32)
    wx = (xi - x0)[None, :].astype(np.float32)
    return (
        arr[y0][:, x0] * (1.0 - wy) * (1.0 - wx)
        + arr[y0][:, x1] * (1.0 - wy) * wx
        + arr[y1][:, x0] * wy * (1.0 - wx)
        + arr[y1][:, x1] * wy * wx
    ).astype(np.float32)


def _advect_semi_lagrangian(field, u, v, dt, cos_lat, dlon, dlat):
    """Unconditionally stable periodic-lon, clamped-lat semi-Lagrangian advection."""
    H, W = field.shape
    x_grid, y_grid = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    dx_grid = (u * dt) / (R_PLANET * cos_lat * dlon)
    dy_grid = -(v * dt) / (R_PLANET * dlat)

    xd = (x_grid - dx_grid) % W
    yd = np.clip(y_grid - dy_grid, 0.0, H - 1.0001)
    x0 = np.floor(xd).astype(np.int32) % W
    y0 = np.clip(np.floor(yd).astype(np.int32), 0, H - 1)
    x1 = (x0 + 1) % W
    y1 = np.minimum(y0 + 1, H - 1)
    wx = xd - np.floor(xd)
    wy = yd - y0

    return (
        field[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + field[y0, x1] * (1.0 - wy) * wx
        + field[y1, x0] * wy * (1.0 - wx)
        + field[y1, x1] * wy * wx
    ).astype(np.float32)


def _diffuse_sphere(field, alpha=0.06):
    """Gentle 5-point spherical smoothing to prevent semi-Lagrangian grid-scale streaking."""
    east = np.roll(field, -1, axis=1)
    west = np.roll(field, 1, axis=1)
    north = np.vstack([field[:1], field[:-1]])
    south = np.vstack([field[1:], field[-1:]])
    return ((1.0 - 4.0 * alpha) * field + alpha * (east + west + north + south)).astype(np.float32)


def _polar_filter(field, cos_lat):
    out = field.copy()
    for j in range(field.shape[0]):
        if cos_lat[j, 0] < 0.25:
            k = max(3, int(round(0.35 / max(cos_lat[j, 0], 0.04))) | 1)
            padded = np.pad(out[j], k // 2, mode="wrap")
            out[j] = np.convolve(padded, np.ones(k, dtype=np.float32) / k, mode="valid")
    return out


def _value_noise_3d(x, y, z, seed=0):
    """Fast vectorized 3D value noise on unit-sphere coordinates (zero polar seams)."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    fx = (x - ix).astype(np.float32)
    fy = (y - iy).astype(np.float32)
    fz = (z - iz).astype(np.float32)
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    s = int(seed)

    def h(dx, dy, dz):
        # 1597334677 replaces 2147483647 (which equals -1 mod 2^31 under & 0x7FFFFFFF).
        n = ((ix + dx) * 374761393 + (iy + dy) * 668265263 + (iz + dz) * 1597334677 + s * 1274126177) & 0x7FFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0x7FFFFFFF
        n = (n ^ (n >> 16)) & 0x7FFFFFFF
        return n.astype(np.float32) * (1.0 / 2147483647.0)

    c000 = h(0, 0, 0); c100 = h(1, 0, 0)
    c010 = h(0, 1, 0); c110 = h(1, 1, 0)
    c001 = h(0, 0, 1); c101 = h(1, 0, 1)
    c011 = h(0, 1, 1); c111 = h(1, 1, 1)

    c00 = c000 + ux * (c100 - c000)
    c10 = c010 + ux * (c110 - c010)
    c01 = c001 + ux * (c101 - c001)
    c11 = c011 + ux * (c111 - c011)

    c0 = c00 + uy * (c10 - c00)
    c1 = c01 + uy * (c11 - c01)
    return c0 + uz * (c1 - c0)


def _fbm_sphere(px, py, pz, base_freq=7.0, octaves=4, seed=0):
    total = np.zeros_like(px, dtype=np.float32)
    amp, freq, norm = 1.0, float(base_freq), 0.0
    for o in range(octaves):
        total += amp * _value_noise_3d(px * freq, py * freq, pz * freq, seed=seed + o * 101)
        norm += amp
        amp *= 0.52
        freq *= 2.07
    return (total / norm).astype(np.float32)


class DiurnalWeatherSolver:
    def __init__(self, alt_above_sea_norm, land_mask, temp_norm, precip_norm,
                 u_init, v_init, max_elev_km=8.0, axial_tilt_deg=23.44,
                 solar_const=1361.0, atm_w=1024, seed=0, cloud_cover=1.0):
        self.atm_w = atm_w
        self.atm_h = atm_w // 2
        self.tilt = axial_tilt_deg
        self.S0 = solar_const
        self.cloud_cover = float(cloud_cover)
        self.seed = int(seed)

        H, W = self.atm_h, self.atm_w
        self.dlon = np.float32(2.0 * np.pi / W)
        self.dlat = np.float32(np.pi / H)

        lat_1d = np.linspace(np.pi / 2 - self.dlat / 2, -np.pi / 2 + self.dlat / 2, H, dtype=np.float32)
        lon_1d = np.linspace(-np.pi + self.dlon / 2, np.pi - self.dlon / 2, W, dtype=np.float32)
        self.lon, self.lat = np.meshgrid(lon_1d, lat_1d)
        self.cos_lat = np.maximum(np.cos(self.lat), 0.05).astype(np.float32)
        self.f_cor = (2.0 * OMEGA * np.sin(self.lat)).astype(np.float32)

        # Unit-sphere coordinates & advected Lagrangian cloud-cell tracers
        self.px = (np.cos(self.lat) * np.cos(self.lon)).astype(np.float32)
        self.py = (np.cos(self.lat) * np.sin(self.lon)).astype(np.float32)
        self.pz = np.sin(self.lat).astype(np.float32)
        self.tx = self.px.copy()
        self.ty = self.py.copy()
        self.tz = self.pz.copy()

        self.z_km = np.maximum(0.0, _bilinear_downsample(alt_above_sea_norm, H, W)) * max_elev_km
        land_f = _bilinear_downsample(land_mask.astype(np.float32), H, W)
        self.land = land_f > 0.5
        precip_c = np.clip(_bilinear_downsample(precip_norm, H, W), 0.0, 1.0)

        # Smooth coastal moisture transition so clouds don't form hard cutouts at shorelines
        land_soft = _diffuse_sphere(_diffuse_sphere(land_f, 0.15), 0.15)
        self.albedo = (0.07 + land_soft * (0.21 - 0.12 * precip_c)).astype(np.float32)
        self.evap_avail = ((1.0 - land_soft) * 0.95 + land_soft * (0.20 + 0.50 * precip_c)).astype(np.float32)
        self.C_grid = np.where(self.land, C_LAND_DIURNAL, C_OCEAN_DIURNAL).astype(np.float32)

        T_in = _bilinear_downsample(temp_norm, H, W)
        self.T = (-28.0 + 68.0 * T_in).astype(np.float32) if T_in.max() <= 1.5 else T_in.copy()

        # Base winds + seeded baroclinic Rossby waves & cyclone vortices so jets meander and swirl
        self.u = _bilinear_downsample(u_init, H, W) * 14.0
        self.v = _bilinear_downsample(v_init, H, W) * 14.0

        rng = np.random.default_rng(self.seed + 4242)
        midlat_env = np.sin(2.0 * self.lat) ** 2  # peaks around +/-45 deg storm tracks
        eta_wave = np.zeros((H, W), dtype=np.float32)
        for m in (3, 4, 5, 6):
            phase_n = rng.uniform(0, 2 * np.pi)
            phase_s = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(140.0, 240.0)
            wave_n = np.where(self.lat > 0, np.cos(m * self.lon + phase_n), 0.0)
            wave_s = np.where(self.lat < 0, np.cos(m * self.lon + phase_s), 0.0)
            eta_wave += (amp * midlat_env * (wave_n + wave_s)).astype(np.float32)

        # Add localized synoptic low/high eddies across storm tracks
        for _ in range(18):
            c_lon = rng.uniform(-np.pi, np.pi)
            c_lat = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.05)
            d_lon = np.arctan2(np.sin(self.lon - c_lon), np.cos(self.lon - c_lon))
            d_lat = self.lat - c_lat
            r2 = (d_lon * self.cos_lat) ** 2 + d_lat ** 2
            sign = rng.choice([-1.2, -1.0, 0.9])  # slightly favor cyclonic lows
            eta_wave += (sign * rng.uniform(220.0, 380.0) * np.exp(-r2 / 0.045)).astype(np.float32)

        self.eta = eta_wave
        f_safe = np.where(np.abs(self.f_cor) < 2.5e-5, np.sign(self.f_cor + 1e-9) * 2.5e-5, self.f_cor)
        dphi_dx, dphi_dy = self._grad(G_PRIME * self.eta)
        self.u += np.clip(-dphi_dy / f_safe, -16.0, 16.0)
        self.v += np.clip(dphi_dx / f_safe, -16.0, 16.0)

        # Sub-saturated initial humidity + cellular synoptic cloud field
        T_air = self.T - 6.5 * self.z_km
        T_clip = np.clip(T_air, -50.0, 45.0)
        q_sat = 12.0 * np.exp(17.67 * T_clip / (T_clip + 243.5))
        rel_hum = (0.48 + 0.22 * precip_c + 0.08 * (1.0 - land_soft)).astype(np.float32)
        self.q = (rel_hum * q_sat).astype(np.float32)

        cells = _fbm_sphere(self.px, self.py, self.pz, base_freq=8.0, octaves=4, seed=self.seed)
        cyclone_lift = np.clip(-self.eta / 420.0, 0.0, 0.85)
        wet_zones = np.clip((precip_c - 0.35) / 0.65, 0.0, 1.0)
        self.c = np.clip(
            (0.30 * wet_zones + 0.55 * cyclone_lift) * np.maximum(0.0, (cells - 0.32) * 1.6),
            0.0, 1.3
        ).astype(np.float32)
        self._cached_cells = cells

        self.dz_dx = (np.roll(self.z_km, -1, axis=1) - np.roll(self.z_km, 1, axis=1)) * 1000.0 / (2 * R_PLANET * self.cos_lat * self.dlon)
        self.dz_dy = -(np.roll(self.z_km, -1, axis=0) - np.roll(self.z_km, 1, axis=0)) * 1000.0 / (2 * R_PLANET * self.dlat)
        self.dz_dy[0] = self.dz_dy[-1] = 0.0

    def _grad(self, f):
        df_dx = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * R_PLANET * self.cos_lat * self.dlon)
        df_dy = -(np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2.0 * R_PLANET * self.dlat)
        df_dy[0] = df_dy[-1] = 0.0
        return df_dx, df_dy

    def _div(self, u, v):
        du_dx = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2.0 * R_PLANET * self.cos_lat * self.dlon)
        v_cos = v * self.cos_lat
        dv_dy = -(np.roll(v_cos, -1, axis=0) - np.roll(v_cos, 1, axis=0)) / (2.0 * R_PLANET * self.cos_lat * self.dlat)
        dv_dy[0] = dv_dy[-1] = 0.0
        return du_dx + dv_dy

    def step(self, day_of_year, hour_utc, dt=900.0, gw_substeps=None):
        if gw_substeps is None:
            gw_substeps = max(5, int(np.ceil(5.0 * (self.atm_w / 1024.0))))

        # 1. Simultaneous semi-Lagrangian advection using pre-step velocity (u0, v0)
        u0, v0 = self.u, self.v
        self.u = _advect_semi_lagrangian(u0, u0, v0, dt, self.cos_lat, self.dlon, self.dlat)
        self.v = _advect_semi_lagrangian(v0, u0, v0, dt, self.cos_lat, self.dlon, self.dlat)
        self.eta = _advect_semi_lagrangian(self.eta, u0, v0, dt, self.cos_lat, self.dlon, self.dlat)
        self.q = _advect_semi_lagrangian(self.q, u0, v0, dt, self.cos_lat, self.dlon, self.dlat)
        self.c = _advect_semi_lagrangian(self.c, u0 * 1.1, v0 * 1.1, dt, self.cos_lat, self.dlon, self.dlat)

        # Advect unit-sphere noise tracers with convective turnover relaxation
        relax_t = np.float32(dt / (TAU_EDDY_TURNOVER_H * SECONDS_PER_HOUR))
        self.tx = _advect_semi_lagrangian(self.tx, u0 * 1.1, v0 * 1.1, dt, self.cos_lat, self.dlon, self.dlat)
        self.ty = _advect_semi_lagrangian(self.ty, u0 * 1.1, v0 * 1.1, dt, self.cos_lat, self.dlon, self.dlat)
        self.tz = _advect_semi_lagrangian(self.tz, u0 * 1.1, v0 * 1.1, dt, self.cos_lat, self.dlon, self.dlat)
        self.tx += relax_t * (self.px - self.tx)
        self.ty += relax_t * (self.py - self.ty)
        self.tz += relax_t * (self.pz - self.tz)
        inv_r = np.float32(1.0) / np.sqrt(self.tx ** 2 + self.ty ** 2 + self.tz ** 2 + np.float32(1e-8))
        self.tx *= inv_r
        self.ty *= inv_r
        self.tz *= inv_r

        # 2. Split-explicit shallow-water gravity-inertia sub-steps (cyclones + sea/land breezes)
        T_zonal = self.T.mean(axis=1, keepdims=True)
        eta_thermal = -12.0 * (self.T - T_zonal)
        drag = np.where(
            self.land,
            1.0 / (TAU_DRAG_LAND_H * SECONDS_PER_HOUR),
            1.0 / (TAU_DRAG_OCEAN_H * SECONDS_PER_HOUR),
        ).astype(np.float32)
        dt_gw = dt / gw_substeps

        for _ in range(gw_substeps):
            div_uv = self._div(self.u, self.v)
            # Gentle thermal relaxation preserves propagating Rossby waves & cyclones
            self.eta += dt_gw * (
                -H_EQUIV * div_uv - (self.eta - eta_thermal) / (TAU_THERMAL_RELAX_H * SECONDS_PER_HOUR)
            )
            d_phi_dx, d_phi_dy = self._grad(G_PRIME * (self.eta + 28.0 * self.z_km))
            u_star = (self.u + dt_gw * (self.f_cor * self.v - d_phi_dx)) / (1.0 + dt_gw * drag)
            v_star = (self.v + dt_gw * (-self.f_cor * u_star - d_phi_dy)) / (1.0 + dt_gw * drag)
            self.u = np.clip(u_star, -40.0, 40.0)
            self.v = np.clip(v_star, -40.0, 40.0)

        self.u = _polar_filter(_diffuse_sphere(self.u, 0.04), self.cos_lat)
        self.v = _polar_filter(_diffuse_sphere(self.v, 0.04), self.cos_lat)
        self.eta = _polar_filter(_diffuse_sphere(self.eta, 0.04), self.cos_lat)

        # 3. Evaporation, subsidence drying, and cellular/orographic condensation
        T_air = self.T - 6.5 * self.z_km
        T_clip = np.clip(T_air, -50.0, 45.0)
        q_sat = 12.0 * np.exp(17.67 * T_clip / (T_clip + 243.5))

        speed = np.hypot(self.u, self.v) + 1.5
        self.q += 1.4e-5 * self.evap_avail * speed * np.maximum(0.0, 0.80 * q_sat - self.q) * dt
        self.q = _diffuse_sphere(self.q, 0.05)

        cells = _fbm_sphere(self.tx, self.ty, self.tz, base_freq=9.5, octaves=4, seed=self.seed)
        self._cached_cells = cells

        div_uv = self._div(self.u, self.v)
        conv_uplift = np.maximum(0.0, -3200.0 * div_uv)
        subsidence = np.maximum(0.0, 2200.0 * div_uv)
        oro_uplift = np.maximum(0.0, 24.0 * (self.u * self.dz_dx + self.v * self.dz_dy))

        # Cellular turbulence modulates real uplift & forms scattered fair-weather cumulus peaks
        cell_fluct = (cells - 0.45) * 0.85
        uplift = np.clip(
            (conv_uplift + oro_uplift) * (0.5 + 1.1 * cells) + np.maximum(0.0, cell_fluct) * 0.55 - subsidence,
            -0.25, 0.55
        )

        q_sat_eff = q_sat * np.exp(-uplift)
        condense = np.maximum(0.0, self.q - q_sat_eff) * 0.42
        self.q -= condense

        decay = np.exp(-dt * (1.0 / (TAU_CLOUD_RAINOUT_H * SECONDS_PER_HOUR) + 1.5 * subsidence / SECONDS_PER_HOUR))
        self.c = _diffuse_sphere(self.c * decay + condense, 0.04)

        # 4. Two-way radiative + latent-heat EBM temperature step
        raw_cloud = self.c * (0.35 + 1.25 * cells) * self.cloud_cover
        cloud_frac = (np.clip((raw_cloud - 0.16) / 1.15, 0.0, 1.0) ** 1.25) * 0.92
        cloud_frac = cloud_frac.astype(np.float32)

        mu, _, _, _ = solar_geometry(self.lat, self.lon, day_of_year, hour_utc, self.tilt)
        alpha_eff = self.albedo * (1.0 - cloud_frac) + 0.52 * cloud_frac
        sw_in = self.S0 * mu * (1.0 - alpha_eff) * 0.72
        olr = (205.0 + 2.15 * self.T) * (1.0 - 0.34 * cloud_frac)
        latent_w = (condense * L_VAP) / dt

        self.T += (dt / self.C_grid) * (sw_in - olr + latent_w)
        return cloud_frac


def render_satellite_frame(base_rgb_u8, alt_above_sea_norm, day_of_year, hour_utc,
                           cloud_frac_coarse, max_elev_km=8.0, axial_tilt_deg=23.44,
                           chunk_rows=256):
    """Composites day/night terminator, directional terrain hillshade, and cloud drop shadows."""
    H, W, _ = base_rgb_u8.shape
    out = np.empty_like(base_rgb_u8)
    cloud_hi = np.asarray(
        Image.fromarray((cloud_frac_coarse * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Cell-centered longitude grid matching equirectangular inputs without duplicating seam.
    lon_1d = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=np.float32)
    col_idx = np.arange(W, dtype=np.int32)[None, :]
    dx = 2.0 * np.pi * R_PLANET / W
    dy = np.pi * R_PLANET / H
    elev_scale = np.float32(max_elev_km * 1000.0)

    for r0 in range(0, H, chunk_rows):
        r1 = min(r0 + chunk_rows, H)
        lat_1d = (np.pi / 2.0 - (np.arange(r0, r1, dtype=np.float32) + 0.5) * (np.pi / H)).astype(np.float32)
        lon, lat = np.meshgrid(lon_1d, lat_1d)
        mu, elev, se, sn = solar_geometry(lat, lon, day_of_year, hour_utc, axial_tilt_deg)

        # Halo rows prevent horizontal hillshade seams at chunk boundaries.
        z_chunk = np.maximum(0.0, alt_above_sea_norm[r0:r1]) * elev_scale
        z_north = np.maximum(0.0, alt_above_sea_norm[r0 - 1:r0]) * elev_scale if r0 > 0 else z_chunk[:1]
        z_south = np.maximum(0.0, alt_above_sea_norm[r1:r1 + 1]) * elev_scale if r1 < H else z_chunk[-1:]
        z_ext = np.vstack([z_north, z_chunk, z_south])

        dz_dx = (np.roll(z_chunk, -1, axis=1) - np.roll(z_chunk, 1, axis=1)) / (2.0 * dx * np.maximum(np.cos(lat), 0.1))
        dz_dy = -(z_ext[2:] - z_ext[:-2]) / (2.0 * dy)
        slope_dot = np.clip(1.0 + 3.5 * (dz_dx * se + dz_dy * sn), 0.45, 1.45)

        twilight = np.clip((elev + np.radians(14.0)) / np.radians(18.0), 0.0, 1.0)
        day_light = (0.10 + 0.90 * (mu ** 0.65) * twilight * slope_dot)[..., None]

        terminator = np.exp(-((elev - np.radians(2.0)) / np.radians(6.0)) ** 2)[..., None]
        rgb = base_rgb_u8[r0:r1].astype(np.float32) * day_light
        rgb[..., 0] += 42.0 * terminator[..., 0] * twilight
        rgb[..., 1] += 18.0 * terminator[..., 0] * twilight

        cf = cloud_hi[r0:r1]
        # Per-pixel shadow lookup directed toward local sun azimuth (east sun -> shadow west).
        src_col = (col_idx + np.round(6.0 * se).astype(np.int32)) % W
        cf_shadow = np.take_along_axis(cf, src_col, axis=1)
        rgb *= (1.0 - 0.55 * cf_shadow * np.clip(mu * 3.0, 0.0, 1.0))[..., None]

        cloud_shade = np.clip(0.14 + 0.92 * (mu ** 0.55) * twilight, 0.12, 1.05)[..., None]
        cloud_rgb = np.full_like(rgb, 248.0) * cloud_shade
        cloud_rgb[..., 0] += 55.0 * terminator[..., 0] * twilight
        cloud_rgb[..., 1] += 22.0 * terminator[..., 0] * twilight

        alpha = (cf ** 0.78)[..., None]
        out[r0:r1] = np.clip(rgb * (1.0 - alpha) + cloud_rgb * alpha, 0, 255).astype(np.uint8)

    return out
