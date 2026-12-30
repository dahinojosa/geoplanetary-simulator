#!/usr/bin/env python3
"""
Geophysical, climate-parity, and regression tests for `geotime.py`, `climate.py`, and `world-gen-2.py`.

Run from the repository root with:
    python3 -m unittest test_world_gen.py
"""
import contextlib
import dataclasses
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageFilter
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter

import climate
import geotime
from wg_common import DTYPE, box_blur


def _sphere_grid(H=64, W=128):
    lon = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=DTYPE)
    lat = (np.pi / 2.0 - (np.arange(H) + 0.5) * (np.pi / H)).astype(DTYPE)
    lon_g, lat_g = np.meshgrid(lon, lat)
    cl, sl, co, so = np.cos(lat_g), np.sin(lat_g), np.cos(lon_g), np.sin(lon_g)
    px, py, pz = (cl * co), (cl * so), sl
    east_x, east_y = -so, co
    north_x, north_y, north_z = -sl * co, -sl * so, cl
    return px, py, pz, east_x, east_y, north_x, north_y, north_z


def _simple_wave_fbm(x, y, z, freq=1.0):
    f = np.float32(freq)
    return (np.float32(0.5) * np.sin(x * f + np.float32(0.7))
            + np.float32(0.35) * np.cos(y * f - np.float32(1.1))
            + np.float32(0.15) * np.sin(z * f + np.float32(0.3))).astype(DTYPE)


class _DummyProgress:
    def stage(self, *_args, **_kwargs):
        return contextlib.nullcontext()

    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None


def _load_world_gen():
    path = Path(__file__).with_name("world-gen-2.py")
    spec = importlib.util.spec_from_file_location("world_gen_2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_image_array(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return np.asarray(im, dtype=np.float32)
    except ImportError:
        import matplotlib.image as mpimg
        return np.asarray(mpimg.imread(path), dtype=np.float32)


class TestGeophysics(unittest.TestCase):
    def test_velocities_remain_tangent_on_warped_plates(self):
        rng = np.random.default_rng(42)
        seeds = rng.standard_normal((8, 3))
        seeds /= np.linalg.norm(seeds, axis=1, keepdims=True)
        poles = rng.standard_normal((8, 3))
        poles /= np.linalg.norm(poles, axis=1, keepdims=True)
        speeds = rng.uniform(0.4, 1.2, size=8)

        px, py, pz, *_ = _sphere_grid(64, 128)
        warp = geotime.compute_plate_warp(px, py, pz, _simple_wave_fbm)
        pid_unwarped = geotime.assign_plates(px, py, pz, seeds, warp_xyz=None)
        pid_warped = geotime.assign_plates(px, py, pz, seeds, warp_xyz=warp)

        # Domain warp must curve sutures away from straight Voronoi arcs
        self.assertGreater(float(np.mean(pid_warped != pid_unwarped)), 0.005)

        # Velocities are evaluated on the unwarped sphere, so v . r == 0 everywhere
        vx, vy, vz = geotime.plate_velocities(px, py, pz, pid_warped, poles, speeds)
        radial_dot = np.abs(px * vx + py * vy + pz * vz)
        self.assertLess(float(radial_dot.max()), 1e-5)

    def test_subduction_polarity_favors_overriding_plate(self):
        # Two hemispheres converging along the meridian x = 0, y > 0:
        # Plate 0 (x > 0, continental) vs Plate 1 (x < 0, oceanic).
        seeds = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        speeds = np.array([1.0, 1.0], dtype=np.float64)

        px, py, pz, ex, ey, nx, ny, nz = _sphere_grid(64, 128)
        pid = geotime.assign_plates(px, py, pz, seeds, warp_xyz=None)
        vx, vy, vz = geotime.plate_velocities(px, py, pz, pid, poles, speeds)

        crust_buoy = np.where(px > 0.0, np.float32(0.35), np.float32(-0.35)).astype(DTYPE)
        stress, arc = geotime.boundary_kinematics(
            pid, vx, vy, vz, ex, ey, nx, ny, nz,
            crust_buoyancy=crust_buoy, sea_thresh=0.0,
            blur_radius=4, blur_passes=3)

        # Positive convergence occurs on the y > 0 suture
        self.assertGreater(float(stress[py > 0.2].max()), 0.1)
        # Arc volcanism concentrates on the buoyant overriding continent (px > 0)
        arc_cont = float(arc[(px > 0.0) & (py > 0.2)].sum())
        arc_ocean = float(arc[(px < 0.0) & (py > 0.2)].sum())
        self.assertGreater(arc_cont, 2.0 * arc_ocean)

    def test_seafloor_thermal_subsidence_follows_sqrt_age(self):
        ocean_buoy = np.array([-0.40], dtype=DTYPE)
        cont_buoy = np.array([0.30], dtype=DTYPE)

        r0 = float(geotime.thermal_subsidence_relief(np.array([0.0], dtype=DTYPE), ocean_buoy, 0.0)[0])
        r20 = float(geotime.thermal_subsidence_relief(np.array([20.0], dtype=DTYPE), ocean_buoy, 0.0)[0])
        r80 = float(geotime.thermal_subsidence_relief(np.array([80.0], dtype=DTYPE), ocean_buoy, 0.0)[0])
        r120 = float(geotime.thermal_subsidence_relief(np.array([120.0], dtype=DTYPE), ocean_buoy, 0.0)[0])
        r_cont = float(geotime.thermal_subsidence_relief(np.array([0.0], dtype=DTYPE), cont_buoy, 0.0)[0])

        self.assertAlmostEqual(r0, geotime.RIDGE_CREST_UPLIFT, places=5)
        self.assertGreater(r0, r20)
        self.assertGreater(r20, r80)
        self.assertAlmostEqual(r80, 0.0, places=5)
        self.assertAlmostEqual(r120, 0.0, places=5)
        self.assertAlmostEqual(r_cont, 0.0, places=5)

    def test_lithosphere_zero_continuity_and_collision_thickening(self):
        # Two continental plates colliding head-on along x = 0, y > 0
        seeds0 = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        speeds = np.array([1.0, 1.0], dtype=np.float64)
        plate_base = np.array([0.2, 0.2], dtype=np.float64)

        cont_fn = lambda x, y, z: np.full_like(x, np.float32(0.35), dtype=DTYPE)
        warp_fn = lambda x, y, z, f: np.zeros_like(x, dtype=DTYPE)

        res_none = geotime.evolve_lithosphere(
            seeds0, poles, speeds, plate_base, None, 64, 128, cont_fn, warp_fn, 4, 3)
        res_zero = geotime.evolve_lithosphere(
            seeds0, poles, speeds, plate_base, 0.0, 64, 128, cont_fn, warp_fn, 4, 3)

        self.assertIsNone(res_none["mat_disp"])
        self.assertIsNone(res_zero["mat_disp"])
        np.testing.assert_allclose(res_none["tectonic_delta"], res_zero["tectonic_delta"], atol=1e-6)

        res_future = geotime.evolve_lithosphere(
            seeds0, poles, speeds, plate_base, 120.0, 64, 128, cont_fn, warp_fn, 4, 3)
        res_past = geotime.evolve_lithosphere(
            seeds0, poles, speeds, plate_base, -120.0, 64, 128, cont_fn, warp_fn, 4, 3)

        self.assertIsNotNone(res_future["mat_disp"])
        px, py, *_ = _sphere_grid(64, 128)
        suture_zone = (np.abs(px) < 0.25) & (py > 0.3)

        # Colliding continents thicken relative to the unthickened t=0 baseline
        zero_uplift = float(res_zero["tectonic_delta"][suture_zone].mean())
        future_uplift = float(res_future["tectonic_delta"][suture_zone].mean())
        self.assertGreater(future_uplift, 0.045)
        self.assertGreater(future_uplift, zero_uplift)  

        # Lagrangian displacement field stays smooth across a 96-deg head-on collision
        dx = res_future["mat_disp"][0]
        max_step = float(np.abs(np.diff(dx, axis=1)).max())
        self.assertLess(max_step, 0.35)


class TestWorldGenIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wg = _load_world_gen()

    def _run_planet(self, workdir, seed=8, geo_age_myr=None, width=256, height=128, **extra_kwargs):
        field_names = {f.name for f in dataclasses.fields(self.wg.PlanetConfig)}
        kwargs = {"seed": seed}
        for k, v in extra_kwargs.items():
            if k in field_names:
                kwargs[k] = v
        if "geo_age_myr" in field_names:
            kwargs["geo_age_myr"] = geo_age_myr
        for w_name, h_name in (("width", "height"), ("W", "H"), ("map_width", "map_height")):
            if w_name in field_names and h_name in field_names:
                kwargs[w_name] = width
                kwargs[h_name] = height
                break
        for dir_name in ("output_dir", "out_dir", "outdir", "save_dir"):
            if dir_name in field_names:
                kwargs[dir_name] = str(workdir)
                break

        cfg = self.wg.PlanetConfig(**kwargs)
        prev_cwd = os.getcwd()
        os.chdir(workdir)
        try:
            return self.wg.generate_planet(cfg, _DummyProgress())
        finally:
            os.chdir(prev_cwd)

    @staticmethod
    def _first_written_png(result, workdir):
        written = result["written"]
        entries = list(written.values()) if isinstance(written, dict) else list(written)
        pngs = [Path(p) if Path(p).is_absolute() else Path(workdir) / p
                for p in entries if str(p).lower().endswith(".png")]
        if not pngs:
            pngs = sorted(Path(workdir).glob("*.png"))
        if not pngs:
            raise FileNotFoundError(f"No PNG outputs found in {entries}")
        return _load_image_array(pngs[0])

    def test_seed_determinism_and_high_frequency_relief(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "none"
            dir_b = Path(tmp) / "zero"
            dir_a.mkdir()
            dir_b.mkdir()

            res_a = self._run_planet(dir_a, seed=8, geo_age_myr=None)
            res_b = self._run_planet(dir_b, seed=8, geo_age_myr=0.0)

            self.assertEqual(res_a["geo_ledger"], res_b["geo_ledger"])
            img_a = self._first_written_png(res_a, dir_a)
            img_b = self._first_written_png(res_b, dir_b)

            # Present (age=0) and default (age=None) render bit-for-bit identically
            np.testing.assert_array_equal(img_a, img_b)

            # High-frequency coastal & alpine detail is preserved in rendered output
            grad_energy = float(np.mean(np.abs(np.diff(img_a, axis=1))))
            self.assertGreater(grad_energy, 1.0)

    def test_nonzero_age_evolves_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_0 = Path(tmp) / "t0"
            dir_f = Path(tmp) / "t90"
            dir_0.mkdir()
            dir_f.mkdir()

            res_0 = self._run_planet(dir_0, seed=8, geo_age_myr=0.0)
            res_f = self._run_planet(dir_f, seed=8, geo_age_myr=90.0)

            self.assertEqual(res_f["geologic_age_myr"], 90.0)
            img_0 = self._first_written_png(res_0, dir_0)
            img_f = self._first_written_png(res_f, dir_f)

            self.assertTrue(np.isfinite(img_f).all())
            self.assertEqual(img_f.shape[:2], (128, 256))
            self.assertFalse(np.array_equal(img_0, img_f))


    def test_climate_wiring_diagnostics_and_tuning_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_base = Path(tmp) / "base"
            dir_hot = Path(tmp) / "hot"
            dir_base.mkdir()
            dir_hot.mkdir()

            try:
                self.wg.reset_tuning_defaults()
                res_base = self._run_planet(
                    dir_base,
                    seed=8,
                    geo_age_myr=0.0,
                    gen_fauna=False,
                    enable_geopolitics=False,
                )
                self.assertIn("climate_diagnostics", res_base)
                diag = res_base["climate_diagnostics"]
                expected_keys = {
                    "passes",
                    "ocean_fraction",
                    "t_sea_level_min_c",
                    "t_sea_level_max_c",
                    "t_sea_level_mean_c",
                    "temp_min_c",
                    "temp_max_c",
                    "temp_mean_c",
                    "temp_nan_count",
                    "temp_inf_count",
                    "precip_min",
                    "precip_max",
                    "precip_mean",
                    "precip_nan_count",
                    "precip_inf_count",
                    "wind_mean_mag",
                    "wind_max_mag",
                    "wind_nan_count",
                    "wind_inf_count",
                    "current_mean_mag",
                    "current_max_mag",
                    "current_nan_count",
                    "current_inf_count",
                    "psi_min",
                    "psi_max",
                    "psi_nan_count",
                    "coast_prox_min",
                    "coast_prox_max",
                    "ice_fraction_mean",
                    "ice_fraction_area_weighted",
                    "ebm_last_max_delta_c",
                }
                self.assertEqual(set(diag.keys()), expected_keys)
                for k, v in diag.items():
                    self.assertTrue(np.isfinite(v), msg=f"Non-finite {k}={v}")
                for k in (
                    "temp_nan_count",
                    "temp_inf_count",
                    "precip_nan_count",
                    "precip_inf_count",
                    "wind_nan_count",
                    "wind_inf_count",
                    "current_nan_count",
                    "current_inf_count",
                    "psi_nan_count",
                ):
                    self.assertEqual(diag[k], 0, msg=f"Non-zero {k}")

                res_hot = self._run_planet(
                    dir_hot,
                    seed=8,
                    geo_age_myr=0.0,
                    gen_fauna=False,
                    enable_geopolitics=False,
                    dev_tuning_overrides={"SOLAR_CONSTANT": 1500.0},
                )
                self.assertGreater(
                    res_hot["climate_diagnostics"]["t_sea_level_mean_c"],
                    diag["t_sea_level_mean_c"],
                )
            finally:
                self.wg.reset_tuning_defaults()


def _climate_sphere_grid(H=64, W=128):
    lon = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=DTYPE)
    lat = (np.pi / 2.0 - (np.arange(H) + 0.5) * (np.pi / H)).astype(DTYPE)
    lon_g, lat_g = np.meshgrid(lon, lat)
    cl, sl, co, so = np.cos(lat_g), np.sin(lat_g), np.cos(lon_g), np.sin(lon_g)
    px, py, pz = (cl * co), (cl * so), sl
    return lon, lat, lon_g, lat_g, px, py, pz


def _climate_wave_fbm(x, y, z, freq=1.0, octaves=2, persistence=0.5, lacunarity=2.0):
    total = np.zeros_like(x, dtype=DTYPE)
    amp, f, norm = 1.0, float(freq), 0.0
    for _ in range(octaves):
        f32 = np.float32(f)
        val = (
            np.float32(0.5) * np.sin(x * f32 + np.float32(0.7))
            + np.float32(0.35) * np.cos(y * f32 - np.float32(1.1))
            + np.float32(0.15) * np.sin(z * f32 + np.float32(0.3))
        ).astype(DTYPE)
        total += np.float32(amp) * val
        norm += amp
        amp *= persistence
        f *= lacunarity
    return (total / np.float32(norm)).astype(DTYPE)


def _build_synthetic_inputs(wg, H=64, W=128, land_threshold=0.0):
    _, lat, _, lat_grid, px, py, pz = _climate_sphere_grid(H, W)
    metric_rows = wg.lon_metric(H, W, lat.astype(np.float64))
    coriolis_f = (2 * wg.OMEGA * np.sin(lat_grid).astype(np.float64)).astype(DTYPE)

    # Smooth synthetic topography with twin continents and meridional mountain ridges
    altitude = (
        np.float32(0.45) * np.cos(px * np.float32(2.6) - np.float32(0.3))
        + np.float32(0.35) * np.sin(py * np.float32(3.1) + np.float32(0.4))
        + np.float32(0.25) * np.cos(pz * np.float32(4.0))
        + np.float32(0.15) * _climate_wave_fbm(px, py, pz, freq=2.5, octaves=3)
    ).astype(DTYPE)
    land_mask = altitude > land_threshold
    ocean_mask = ~land_mask
    alt_above_sea = np.maximum(altitude - land_threshold, 0.0)
    max_above = float(alt_above_sea[land_mask].max()) if land_mask.any() else 1.0
    alt_above_sea_norm = (alt_above_sea / (max_above + 1e-9)).astype(DTYPE)

    # Equinox daily-average insolation matching world-gen-2.py
    decl = 0.0
    tan_decl = 1e-12
    lat64 = lat_grid.astype(np.float64)
    H_ang = np.arccos(np.clip(-np.tan(lat64) * tan_decl, -1, 1))
    insolation = (
        (H_ang * np.sin(lat64) * np.sin(decl) + np.cos(lat64) * np.cos(decl) * np.sin(H_ang)) / np.pi
    ).astype(DTYPE)

    return {
        "altitude": altitude,
        "alt_above_sea_norm": alt_above_sea_norm,
        "land_mask": land_mask,
        "ocean_mask": ocean_mask,
        "lat_1d": lat,
        "lat_grid": lat_grid,
        "metric_rows": metric_rows,
        "coriolis_f": coriolis_f,
        "insolation": insolation,
        "px": px,
        "py": py,
        "pz": pz,
        "fbm_fn": _climate_wave_fbm,
    }


def _reference_climate_from_wg(wg, inputs, climate_passes=5, coastal_mode="gaussian"):
    """Reference implementation mirroring world-gen-2.py lines 1480-1661 and 1781-1783."""
    altitude = inputs["altitude"]
    alt_above_sea_norm = inputs["alt_above_sea_norm"]
    land_mask = inputs["land_mask"]
    ocean_mask = inputs["ocean_mask"]
    lat = inputs["lat_1d"]
    lat_grid = inputs["lat_grid"]
    metric_rows = inputs["metric_rows"]
    coriolis_f = inputs["coriolis_f"]
    insolation = inputs["insolation"]
    px, py, pz = inputs["px"], inputs["py"], inputs["pz"]
    fbm_array = inputs["fbm_fn"]

    H, W = altitude.shape
    grad_en = lambda a: wg.gradient_east_north(a, metric_rows)
    absorbed_forcing = np.clip(insolation, 0, None) * wg.SOLAR_CONSTANT

    hemisphere_sign = np.tanh(np.sign(1.0) * lat_grid / np.radians(wg.HEMISPHERE_SMOOTH_DEG)).astype(DTYPE)
    base_u = (-wg.WIND_BASE_ZONAL * np.cos(4 * lat_grid)).astype(DTYPE)
    base_v = (-wg.WIND_BASE_MERIDIONAL * np.tanh(lat_grid / np.radians(wg.HEMISPHERE_SMOOTH_DEG)) * np.cos(4 * lat_grid)).astype(DTYPE)

    grad_east, grad_north = grad_en(altitude)
    slope_mag = np.sqrt(grad_east**2 + grad_north**2)
    slope_norm = np.clip(slope_mag / (np.percentile(slope_mag, 95) + 1e-9), 0, 1).astype(DTYPE)
    terrain_factor = alt_above_sea_norm * slope_norm

    if coastal_mode == "gaussian":
        land_smooth = gaussian_filter(land_mask.astype(DTYPE), sigma=10, mode=("nearest", "wrap"))
    else:
        land_smooth = box_blur(land_mask.astype(DTYPE), 10)
    coast_n_east, coast_n_north = grad_en(land_smooth)
    coast_n_mag = np.sqrt(coast_n_east**2 + coast_n_north**2) + 1e-9
    coast_n_east_hat = (coast_n_east / coast_n_mag).astype(DTYPE)
    coast_n_north_hat = (coast_n_north / coast_n_mag).astype(DTYPE)
    coast_w = np.clip(coast_n_mag / 0.02, 0.0, 1.0).astype(DTYPE)

    T_c = ((absorbed_forcing * (1 - wg.LAND_ALBEDO) - wg.OLR_A) / wg.OLR_B).astype(DTYPE)
    u = np.zeros((H, W), dtype=DTYPE)
    v = np.zeros((H, W), dtype=DTYPE)
    current_u = np.zeros((H, W), dtype=DTYPE)
    current_v = np.zeros((H, W), dtype=DTYPE)
    psi = np.zeros((H, W), dtype=DTYPE)

    stommel_solve = wg.make_stommel_solver(ocean_mask, lat.astype(np.float64))

    _cos_z = np.maximum(np.cos(lat.astype(np.float64)), 1e-3)
    _m_zonal = np.fft.rfftfreq(W, d=1.0 / W)
    _dphi = np.pi / H
    _c_i = np.cos(lat.astype(np.float64))
    _c_half = np.sin(np.arange(H + 1) * _dphi)

    def _merid_bands(kappa):
        lo = -kappa * _c_half[:-1] / (_c_i * _dphi ** 2)
        up = -kappa * _c_half[1:] / (_c_i * _dphi ** 2)
        ab = np.zeros((3, H))
        ab[1] = 1.0 - lo - up
        ab[0, 1:] = up[:-1]
        ab[2, :-1] = lo[1:]
        return ab

    def _diffuse_one(T, sg, kappa, ab):
        A = np.fft.rfft(T, axis=1)
        A *= np.exp(-0.5 * (_m_zonal[None, :] * sg / _cos_z[:, None]) ** 2)
        z = np.fft.irfft(A, n=W, axis=1)
        return solve_banded((1, 1), ab, z).astype(DTYPE)

    _eps = wg.CLIMATE_PSEUDO_STEP
    _kappa = wg.CLIMATE_DIFFUSIVITY * _eps
    _sigma = float(np.sqrt(2 * _kappa))
    _ab = _merid_bands(_kappa)
    implicit_den = np.float32(1.0 + _eps * wg.OLR_B)
    albedo_base = np.where(ocean_mask, wg.OCEAN_ALBEDO, wg.LAND_ALBEDO).astype(DTYPE)

    _lat_deg = np.degrees(lat.astype(np.float64))[:, None] * np.ones((1, W))
    _t = np.clip((np.abs(_lat_deg) - wg.EQ_TRADE_BAND_DEG) / wg.EQ_TRADE_BLEND_DEG, 0.0, 1.0)
    eq_weight = (1.0 - _t * _t * (3.0 - 2.0 * _t)).astype(DTYPE)
    trade_u = (-wg.TRADE_WIND_SPEED * np.ones((H, W))).astype(DTYPE)
    trade_v = (-0.15 * wg.TRADE_WIND_SPEED * np.sign(_lat_deg)).astype(DTYPE)
    outside_eq = np.abs(_lat_deg) > (wg.EQ_TRADE_BAND_DEG + wg.EQ_TRADE_BLEND_DEG)

    wind_noise = fbm_array(px * 1.7, py * 1.7, pz * 1.7, wg.WIND_NOISE_FREQ, wg.WIND_NOISE_OCTAVES,
                           wg.WIND_NOISE_PERSISTENCE, wg.WIND_NOISE_LACUNARITY)
    wind_noise_v = fbm_array(px * 1.7 + 7.3, py * 1.7 - 3.1, pz * 1.7 + 5.9, wg.WIND_NOISE_FREQ, wg.WIND_NOISE_OCTAVES,
                             wg.WIND_NOISE_PERSISTENCE, wg.WIND_NOISE_LACUNARITY)
    _g_mag = np.sqrt(grad_east**2 + grad_north**2) + 1e-9
    slope_dir_e = (grad_east / _g_mag).astype(DTYPE)
    slope_dir_n = (grad_north / _g_mag).astype(DTYPE)

    for _outer in range(climate_passes):
        for _inner in range(wg.CLIMATE_INNER_EBM_STEPS):
            f_ice = np.clip((wg.ICE_ONSET_C - T_c) / wg.ICE_TRANSITION_C, 0.0, 1.0).astype(DTYPE)
            albedo = ((1.0 - f_ice) * albedo_base + f_ice * wg.ICE_ALBEDO).astype(DTYPE)
            dT_east, dT_north = grad_en(T_c)
            advect_atmos = -(u * dT_east + v * dT_north) * wg.ADVECTION_COUPLING_ATMOS
            advect_ocean = -(current_u * dT_east + current_v * dT_north) * wg.ADVECTION_COUPLING_OCEAN
            advect_ocean = (advect_ocean * ocean_mask).astype(DTYPE)
            F = absorbed_forcing * (1 - albedo) - wg.OLR_A + advect_atmos + advect_ocean
            T_c = ((T_c + _eps * F) / implicit_den).astype(DTYPE)
            T_c = _diffuse_one(T_c, _sigma, _kappa, _ab)

        pressure = box_blur((-wg.PRESSURE_COUPLING * (T_c - T_c.mean())).astype(DTYPE), 3)
        u_g, v_g = wg.geostrophic_wind(pressure, coriolis_f, metric_rows)
        u, v = wg.ageostrophic_turn(u_g, v_g, wg.FRICTION_TURN_DEG * hemisphere_sign, wg.FRICTION_STRENGTH)
        wind_mag = np.sqrt(u * u + v * v)
        wind_scale = np.percentile(wind_mag[outside_eq], 98) + 1e-9
        u, v = (u / wind_scale).astype(DTYPE), (v / wind_scale).astype(DTYPE)
        u = np.clip(u, -3.0, 3.0)
        v = np.clip(v, -3.0, 3.0)
        u = (wg.WIND_PRESSURE_WEIGHT * u + base_u).astype(DTYPE)
        v = (wg.WIND_PRESSURE_WEIGHT * v + base_v).astype(DTYPE)
        u = ((1 - eq_weight) * u + eq_weight * trade_u).astype(DTYPE)
        v = ((1 - eq_weight) * v + eq_weight * trade_v).astype(DTYPE)

        u = u + wg.WIND_TURBULENCE_AMP * wind_noise
        v = v + wg.WIND_TURBULENCE_AMP * wind_noise_v

        upslope = np.clip(u * slope_dir_e + v * slope_dir_n, 0, None)
        block = wg.OROGRAPHIC_BLOCKING * terrain_factor
        orographic_turn = wg.OROGRAPHIC_DEFLECTION * terrain_factor
        u = u - block * upslope * slope_dir_e + orographic_turn * upslope * (-slope_dir_n) * hemisphere_sign
        v = v - block * upslope * slope_dir_n + orographic_turn * upslope * slope_dir_e * hemisphere_sign
        u = box_blur(u, wg.WIND_OROGRAPHIC_SMOOTH_RADIUS)
        v = box_blur(v, wg.WIND_OROGRAPHIC_SMOOTH_RADIUS)

        wind_mag = np.sqrt(u * u + v * v)
        tau_u = (wg.AIR_DENSITY * wg.WIND_STRESS_CD * wind_mag * u * ocean_mask).astype(DTYPE)
        tau_v = (wg.AIR_DENSITY * wg.WIND_STRESS_CD * wind_mag * v * ocean_mask).astype(DTYPE)

        ek_angle = np.radians(wg.EKMAN_DEFLECTION_DEG) * hemisphere_sign
        cs, sn = np.cos(ek_angle), np.sin(ek_angle)
        ekman_u = (tau_u * cs + tau_v * sn) * ocean_mask
        ekman_v = (-tau_u * sn + tau_v * cs) * ocean_mask

        _, dtau_u_n = grad_en(tau_u)
        dtau_v_e, _ = grad_en(tau_v)
        curl_tau = (dtau_v_e - dtau_u_n).astype(DTYPE)
        sverdrup_forcing = (curl_tau * ocean_mask).astype(DTYPE)
        if ocean_mask.any():
            lo, hi = np.percentile(sverdrup_forcing[ocean_mask], [1, 99])
            sverdrup_forcing = np.clip(sverdrup_forcing, lo, hi)
        psi = stommel_solve(sverdrup_forcing)
        dpsi_e, dpsi_n = grad_en(psi)
        gyre_u = (-dpsi_n * ocean_mask).astype(DTYPE)
        gyre_v = (dpsi_e * ocean_mask).astype(DTYPE)

        current_u = (wg.CURRENT_WIND_COUPLING * ekman_u + wg.CURRENT_GYRE_COUPLING * gyre_u).astype(DTYPE)
        current_v = (wg.CURRENT_WIND_COUPLING * ekman_v + wg.CURRENT_GYRE_COUPLING * gyre_v).astype(DTYPE)

        for _ in range(max(1, wg.CURRENT_RELAX_ITERATIONS // climate_passes)):
            into_land = np.clip(current_u * coast_n_east_hat + current_v * coast_n_north_hat, 0, None) * coast_w
            tangent_east = -coast_n_north_hat * hemisphere_sign
            tangent_north = coast_n_east_hat * hemisphere_sign
            current_u = np.where(ocean_mask, current_u - into_land * coast_n_east_hat + into_land * tangent_east, 0.0).astype(DTYPE)
            current_v = np.where(ocean_mask, current_v - into_land * coast_n_north_hat + into_land * tangent_north, 0.0).astype(DTYPE)
        current_u = box_blur(current_u, 2)
        current_v = box_blur(current_v, 2)

        if ocean_mask.any():
            cmag = np.sqrt(current_u**2 + current_v**2)
            ccap = np.percentile(cmag[ocean_mask], 98) + 1e-9
            current_u = (current_u / ccap).astype(DTYPE)
            current_v = (current_v / ccap).astype(DTYPE)

    T_sea_level_c = T_c

    P_lat = 0.5 + 0.5 * np.cos(6 * lat_grid)
    coast_prox = gaussian_filter(ocean_mask.astype(DTYPE), sigma=25.0, mode=("nearest", "wrap")).astype(DTYPE)

    wind_mag = np.sqrt(u * u + v * v) + 1e-9
    u_hat = u / wind_mag
    v_hat = v / wind_mag
    upwind_ocean = np.zeros((H, W), dtype=DTYPE)
    upwind_alt = np.zeros((H, W), dtype=DTYPE)
    for d in (15, 30, 50, 75):
        di = -np.round(u_hat * d).astype(np.int32)
        dj = np.round(v_hat * d).astype(np.int32)
        ii = (np.arange(W, dtype=np.int32)[None, :] + di) % W
        jj = np.clip(np.arange(H, dtype=np.int32)[:, None] + dj, 0, H - 1)
        upwind_ocean += ocean_mask[jj, ii].astype(DTYPE)
        upwind_alt += alt_above_sea_norm[jj, ii]
    upwind_ocean /= 4.0
    upwind_alt /= 4.0

    windward_lift = np.clip(u_hat * grad_east + v_hat * grad_north, 0, None) * alt_above_sea_norm
    rain_shadow = np.clip(1.0 - 1.4 * upwind_alt, 0.15, 1.0)
    precipitation = np.clip(
        P_lat * (0.3 + 0.4 * coast_prox + 0.3 * upwind_ocean) * rain_shadow + 0.5 * windward_lift,
        0,
        1,
    ).astype(DTYPE)

    elevation_km = (alt_above_sea_norm * wg.MAX_ELEV_KM * land_mask).astype(DTYPE)
    temperature_c = (T_sea_level_c - wg.LAPSE_RATE_C_PER_KM * elevation_km).astype(DTYPE)
    temperature_norm = np.clip(
        (temperature_c - wg.TEMP_NORM_MIN_C) / (wg.TEMP_NORM_MAX_C - wg.TEMP_NORM_MIN_C),
        0,
        1,
    ).astype(DTYPE)

    return {
        "t_sea_level_c": T_sea_level_c,
        "temperature_c": temperature_c,
        "temperature_norm": temperature_norm,
        "precipitation": precipitation,
        "wind_u": u,
        "wind_v": v,
        "current_u": current_u,
        "current_v": current_v,
        "coast_prox": coast_prox,
        "psi": psi,
    }


class TestClimateParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wg = _load_world_gen()

    def test_default_params_match_world_gen_constants(self):
        p = climate.ClimateParams()
        wg = self.wg
        mapping = {
            "passes": wg.CLIMATE_OUTER_ITERATIONS,
            "omega": wg.OMEGA,
            "coriolis_min": wg.CORIOLIS_MIN,
            "cos_lat_min": wg.COS_LAT_MIN,
            "solar_constant": wg.SOLAR_CONSTANT,
            "olr_a": wg.OLR_A,
            "olr_b": wg.OLR_B,
            "ocean_albedo": wg.OCEAN_ALBEDO,
            "land_albedo": wg.LAND_ALBEDO,
            "ice_albedo": wg.ICE_ALBEDO,
            "ice_onset_c": wg.ICE_ONSET_C,
            "ice_transition_c": wg.ICE_TRANSITION_C,
            "climate_diffusivity": wg.CLIMATE_DIFFUSIVITY,
            "climate_pseudo_step": wg.CLIMATE_PSEUDO_STEP,
            "climate_inner_ebm_steps": wg.CLIMATE_INNER_EBM_STEPS,
            "lapse_rate_c_per_km": wg.LAPSE_RATE_C_PER_KM,
            "max_elev_km": wg.MAX_ELEV_KM,
            "temp_norm_min_c": wg.TEMP_NORM_MIN_C,
            "temp_norm_max_c": wg.TEMP_NORM_MAX_C,
            "advection_coupling_atmos": wg.ADVECTION_COUPLING_ATMOS,
            "advection_coupling_ocean": wg.ADVECTION_COUPLING_OCEAN,
            "eq_trade_band_deg": wg.EQ_TRADE_BAND_DEG,
            "eq_trade_blend_deg": wg.EQ_TRADE_BLEND_DEG,
            "trade_wind_speed": wg.TRADE_WIND_SPEED,
            "wind_base_zonal": wg.WIND_BASE_ZONAL,
            "wind_base_meridional": wg.WIND_BASE_MERIDIONAL,
            "wind_pressure_weight": wg.WIND_PRESSURE_WEIGHT,
            "wind_turbulence_amp": wg.WIND_TURBULENCE_AMP,
            "wind_noise_freq": wg.WIND_NOISE_FREQ,
            "wind_noise_octaves": wg.WIND_NOISE_OCTAVES,
            "wind_noise_persistence": wg.WIND_NOISE_PERSISTENCE,
            "wind_noise_lacunarity": wg.WIND_NOISE_LACUNARITY,
            "hemisphere_smooth_deg": wg.HEMISPHERE_SMOOTH_DEG,
            "pressure_coupling": wg.PRESSURE_COUPLING,
            "friction_turn_deg": wg.FRICTION_TURN_DEG,
            "friction_strength": wg.FRICTION_STRENGTH,
            "orographic_blocking": wg.OROGRAPHIC_BLOCKING,
            "orographic_deflection": wg.OROGRAPHIC_DEFLECTION,
            "wind_orographic_smooth_radius": wg.WIND_OROGRAPHIC_SMOOTH_RADIUS,
            "air_density": wg.AIR_DENSITY,
            "wind_stress_cd": wg.WIND_STRESS_CD,
            "ekman_deflection_deg": wg.EKMAN_DEFLECTION_DEG,
            "stommel_friction_rad": wg.STOMMEL_FRICTION_RAD,
            "stommel_max_coarse_width": wg.STOMMEL_MAX_COARSE_WIDTH,
            "current_wind_coupling": wg.CURRENT_WIND_COUPLING,
            "current_gyre_coupling": wg.CURRENT_GYRE_COUPLING,
            "current_relax_iterations": wg.CURRENT_RELAX_ITERATIONS,
        }
        for field_name, wg_val in mapping.items():
            self.assertEqual(getattr(p, field_name), wg_val, msg=f"Mismatch for {field_name}")

    def test_exact_parity_against_world_gen_reference(self):
        inputs = _build_synthetic_inputs(self.wg, H=64, W=128)
        out = climate.run_climate(inputs, climate.ClimateParams(passes=5))
        ref = _reference_climate_from_wg(self.wg, inputs, climate_passes=5, coastal_mode="gaussian")

        for key in (
            "t_sea_level_c",
            "temperature_c",
            "temperature_norm",
            "precipitation",
            "wind_u",
            "wind_v",
            "current_u",
            "current_v",
            "coast_prox",
            "psi",
        ):
            np.testing.assert_allclose(out[key], ref[key], rtol=0.0, atol=0.0, err_msg=f"Drift in {key}")
            self.assertEqual(out[key].dtype, DTYPE, msg=f"Unexpected dtype for {key}")

    def test_gaussian_coastal_smoothing_differs_from_box_blur(self):
        inputs = _build_synthetic_inputs(self.wg, H=64, W=128)
        out = climate.run_climate(inputs, climate.ClimateParams(passes=5))
        ref_box = _reference_climate_from_wg(self.wg, inputs, climate_passes=5, coastal_mode="box")

        max_diff_u = float(np.max(np.abs(out["current_u"] - ref_box["current_u"])))
        max_diff_v = float(np.max(np.abs(out["current_v"] - ref_box["current_v"])))
        self.assertGreater(max(max_diff_u, max_diff_v), 1e-4)

    def test_apply_lapse_rate_matches_post_erosion_update(self):
        inputs = _build_synthetic_inputs(self.wg, H=64, W=128)
        params = climate.ClimateParams()
        out = climate.run_climate(inputs, params)

        # Simulate hydraulic erosion reducing peak elevation by 20% and raising sea threshold slightly
        eroded_alt = (inputs["alt_above_sea_norm"] * np.float32(0.8)).astype(DTYPE)
        eroded_land = inputs["land_mask"] & (eroded_alt > np.float32(0.02))
        t_c, t_norm = climate.apply_lapse_rate(out["t_sea_level_c"], eroded_alt, eroded_land, params)

        expected_km = (eroded_alt * self.wg.MAX_ELEV_KM * eroded_land).astype(DTYPE)
        expected_c = (out["t_sea_level_c"] - self.wg.LAPSE_RATE_C_PER_KM * expected_km).astype(DTYPE)
        expected_norm = np.clip(
            (expected_c - self.wg.TEMP_NORM_MIN_C) / (self.wg.TEMP_NORM_MAX_C - self.wg.TEMP_NORM_MIN_C),
            0,
            1,
        ).astype(DTYPE)

        np.testing.assert_array_equal(t_c, expected_c)
        np.testing.assert_array_equal(t_norm, expected_norm)
        # Lowered peaks must be warmer or equal everywhere
        self.assertTrue(np.all(t_c >= out["temperature_c"]))

    def test_diagnostics_complete_and_finite(self):
        inputs = _build_synthetic_inputs(self.wg, H=64, W=128)
        out = climate.run_climate(inputs, climate.ClimateParams(passes=5))
        diag = out["diagnostics"]

        expected_keys = {
            "passes",
            "ocean_fraction",
            "t_sea_level_min_c",
            "t_sea_level_max_c",
            "t_sea_level_mean_c",
            "temp_min_c",
            "temp_max_c",
            "temp_mean_c",
            "temp_nan_count",
            "temp_inf_count",
            "precip_min",
            "precip_max",
            "precip_mean",
            "precip_nan_count",
            "precip_inf_count",
            "wind_mean_mag",
            "wind_max_mag",
            "wind_nan_count",
            "wind_inf_count",
            "current_mean_mag",
            "current_max_mag",
            "current_nan_count",
            "current_inf_count",
            "psi_min",
            "psi_max",
            "psi_nan_count",
            "coast_prox_min",
            "coast_prox_max",
            "ice_fraction_mean",
            "ice_fraction_area_weighted",
            "ebm_last_max_delta_c",
        }
        self.assertEqual(set(diag.keys()), expected_keys)
        self.assertEqual(diag["passes"], 5)
        for k in (
            "temp_nan_count",
            "temp_inf_count",
            "precip_nan_count",
            "precip_inf_count",
            "wind_nan_count",
            "wind_inf_count",
            "current_nan_count",
            "current_inf_count",
            "psi_nan_count",
        ):
            self.assertEqual(diag[k], 0, msg=f"Non-zero {k}")
        for k, v in diag.items():
            self.assertTrue(np.isfinite(v), msg=f"Non-finite diagnostic {k}={v}")
        self.assertGreaterEqual(diag["t_sea_level_max_c"], diag["t_sea_level_mean_c"])
        self.assertGreaterEqual(diag["t_sea_level_mean_c"], diag["t_sea_level_min_c"])
        self.assertGreaterEqual(diag["ice_fraction_mean"], 0.0)
        self.assertLessEqual(diag["ice_fraction_mean"], 1.0)
        self.assertGreaterEqual(diag["ice_fraction_area_weighted"], 0.0)
        self.assertLessEqual(diag["ice_fraction_area_weighted"], 1.0)
        self.assertGreaterEqual(diag["ebm_last_max_delta_c"], 0.0)

    def test_edge_cases_and_validation(self):
        # All ocean
        all_ocean = _build_synthetic_inputs(self.wg, H=32, W=64, land_threshold=10.0)
        out_o = climate.run_climate(all_ocean, climate.ClimateParams(passes=2))
        self.assertEqual(out_o["diagnostics"]["ocean_fraction"], 1.0)
        self.assertEqual(out_o["diagnostics"]["temp_nan_count"], 0)
        self.assertEqual(out_o["diagnostics"]["current_nan_count"], 0)
        np.testing.assert_array_equal(out_o["t_sea_level_c"], out_o["temperature_c"])

        # All land
        all_land = _build_synthetic_inputs(self.wg, H=32, W=64, land_threshold=-10.0)
        out_l = climate.run_climate(all_land, climate.ClimateParams(passes=2))
        self.assertEqual(out_l["diagnostics"]["ocean_fraction"], 0.0)
        self.assertEqual(float(np.abs(out_l["psi"]).max()), 0.0)
        self.assertEqual(float(np.abs(out_l["current_u"]).max()), 0.0)
        self.assertEqual(float(np.abs(out_l["current_v"]).max()), 0.0)
        self.assertEqual(float(out_l["coast_prox"].max()), 0.0)

        # Invalid parameters
        with self.assertRaises(ValueError):
            climate.run_climate(all_ocean, climate.ClimateParams(passes=0))
        with self.assertRaises(ValueError):
            climate.run_climate(all_ocean, climate.ClimateParams(passes=101))
        with self.assertRaises(ValueError):
            climate.run_climate(all_ocean, climate.ClimateParams(climate_inner_ebm_steps=0))
        with self.assertRaises(ValueError):
            climate.run_climate(all_ocean, climate.ClimateParams(ice_transition_c=0.0))
        with self.assertRaises(ValueError):
            climate.run_climate(all_ocean, climate.ClimateParams(temp_norm_min_c=30.0, temp_norm_max_c=30.0))

if __name__ == "__main__":
    unittest.main()