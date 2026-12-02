#!/usr/bin/env python3
"""
Geophysical and regression tests for `geotime.py` and `world-gen-2.py`.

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

import geotime
from wg_common import DTYPE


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

        # Colliding continents thicken in the future and are thinner before collision
        future_uplift = float(res_future["tectonic_delta"][suture_zone].mean())
        past_uplift = float(res_past["tectonic_delta"][suture_zone].mean())
        self.assertGreater(future_uplift, 0.05)
        self.assertGreater(future_uplift, past_uplift)

        # Lagrangian displacement field stays smooth across a 96-deg head-on collision
        dx = res_future["mat_disp"][0]
        max_step = float(np.abs(np.diff(dx, axis=1)).max())
        self.assertLess(max_step, 0.35)


class TestWorldGenIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wg = _load_world_gen()

    def _run_planet(self, workdir, seed=8, geo_age_myr=None, width=256, height=128):
        field_names = {f.name for f in dataclasses.fields(self.wg.PlanetConfig)}
        kwargs = {"seed": seed}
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


if __name__ == "__main__":
    unittest.main()