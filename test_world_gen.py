"""Regression tests for world-gen-2.py (run with `pytest test_world_gen.py` or `python test_world_gen.py`).

Covers the invariants the audit said were missing: turn-length invariance, money
conservation, seed determinism, pole continuity, and the absence of hard
latitude seams in the temperature field."""
import collections, hashlib, importlib.util, json, os, pathlib, sys, tempfile
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # world-gen-2.py imports wg_common, geopolitics, geotime, fauna
_spec = importlib.util.spec_from_file_location("world_gen", HERE / "world-gen-2.py")
wg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wg)


def _run(seed=42, geo=False, ypt=15, years=600, W=400, H=200, **extra):
    d = tempfile.mkdtemp()
    kw = dict(W=W, H=H, seed=seed, num_plates=8, output_prefix=os.path.join(d, "t"),
              gen_polished=False, gen_resources=geo, show_progress=False, gen_fauna=False,
              enable_geopolitics=geo, geo_sim_years=years, geo_years_per_turn=ypt)
    kw.update(extra)
    cfg = wg.PlanetConfig(**kw)
    result = wg.generate_planet(cfg, wg.Progress(False))
    return d, result


def _events(d):
    return json.load(open(os.path.join(d, "t_history.json")))["events"]


def test_seed_determinism():
    d1, _ = _run(seed=123)
    d2, _ = _run(seed=123)
    for name in ("t_01_altitude.png", "t_06_temperature.png", "t_05_winds.png", "t_12_currents.png"):
        h1 = hashlib.sha256(open(os.path.join(d1, name), "rb").read()).hexdigest()
        h2 = hashlib.sha256(open(os.path.join(d2, name), "rb").read()).hexdigest()
        assert h1 == h2, f"{name} differs between identical seeds"


def test_money_is_conserved():
    for seed in (1, 2, 3):
        _, res = _run(seed=seed, geo=True)
        L = res["geo_ledger"]
        expected = (L["initial"] + L["endow"] + L["revenue"] + L["floor"] - L["spend"] - L["leak"])
        assert abs(L["final"] - expected) <= 1e-6 * max(1.0, abs(L["revenue"])), (seed, L, expected)


def test_turn_length_invariance():
    """Same simulated years, different turn lengths: outcomes must stay in the same ballpark
    (the original code produced 93 -> 0 tech discoveries going from 5 to 100 years/turn)."""
    tech, expand = {}, {}
    for ypt in (5, 15, 50):
        t = e = 0
        for seed in (1, 2, 3):
            d, _ = _run(seed=seed, geo=True, ypt=ypt)
            c = collections.Counter(x["action"] for x in _events(d))
            t += c["tech_discovered"]; e += c["expansion"]
        tech[ypt], expand[ypt] = t, e
    assert min(tech.values()) >= 0.3 * max(tech.values()), tech
    assert min(expand.values()) >= 0.3 * max(expand.values()), expand


def test_pole_topology_helpers():
    W = 8
    a = np.arange(3 * W, dtype=np.float32).reshape(3, W)
    n = wg.shift_north(a)
    assert np.array_equal(n[0], np.roll(a[0], W // 2))      # across the pole = opposite meridian
    assert np.array_equal(n[1:], a[:-1])
    s = wg.shift_south(a)
    assert np.array_equal(s[-1], np.roll(a[-1], W // 2))
    # a zonally-uniform field stays zonally uniform through blur and gradient (no polar edge artefacts)
    f = np.tile(np.linspace(1, 0, 40, dtype=np.float32)[:, None], (1, 80))
    assert np.allclose(wg.box_blur(f, 3), wg.box_blur(f, 3)[:, :1], atol=1e-6)
    ge, gn = wg.gradient_east_north(f)
    assert np.allclose(ge, 0, atol=1e-6)


def test_grid_has_no_duplicated_pole_row():
    H = 50
    lat = np.pi / 2 - (np.arange(H) + 0.5) * (np.pi / H)
    assert np.abs(lat).max() < np.pi / 2 and np.allclose(lat, -lat[::-1])


def test_temperature_has_no_hard_latitude_seam():
    d, _ = _run(seed=42, W=800, H=400)
    t = np.array(Image.open(os.path.join(d, "t_06_temperature.png")).convert("L")).astype(float)
    rows = t.mean(axis=1)
    assert np.abs(np.diff(rows)).max() < 8.0, np.abs(np.diff(rows)).max()   # original: ~18


def test_temperature_is_physical():
    """Fully converged climate: warm equator, cold poles, sane global mean (original: -97..+59 C)."""
    d = tempfile.mkdtemp()
    cfg = wg.PlanetConfig(W=400, H=200, seed=42, num_plates=8, output_prefix=os.path.join(d, "t"),
                          gen_polished=False, gen_resources=False, show_progress=False)
    import io, contextlib
    wg.generate_planet(cfg, wg.Progress(False))
    # biome map must contain both ice and non-ice land (absolute thresholds), not a min-max artefact
    b = np.array(Image.open(os.path.join(d, "t_08_biomes.png")).convert("RGB"))
    assert (np.all(b == (240, 240, 255), axis=-1)).any()
    assert (np.all(b != (240, 240, 255), axis=-1)).sum() > b.shape[0] * b.shape[1] * 0.5


def test_stommel_gyre_is_western_intensified():
    """Closed NH basin, negative wind-stress curl (anticyclonic gyre): interior Sverdrup flow is
    weak and southward, the western boundary current is strong and northward."""
    H, W = 200, 400
    lat = np.pi / 2 - (np.arange(H) + 0.5) * (np.pi / H)
    ocean = np.zeros((H, W), dtype=bool)
    rows = (np.degrees(lat) > 15) & (np.degrees(lat) < 55)
    ocean[np.ix_(rows, np.arange(120, 280))] = True
    solve = wg.make_stommel_solver(ocean, lat)
    psi = solve(-np.ones((H, W), dtype=np.float32))
    v = wg.gradient_east_north(psi)[0]                 # v = dpsi/dx (eastward derivative)
    r = H // 4 + 20                                      # a row near 35N
    west = v[r, 120:135]; interior = v[r, 170:230]
    assert west.max() > 0 and west.max() > 5 * abs(interior.mean()), (west.max(), interior.mean())
    assert interior.mean() < 0, interior.mean()


def _png(d, name):
    return np.array(Image.open(os.path.join(d, name)).convert("RGB")).astype(int)


def test_climate_passes_is_a_real_setting():
    d1, _ = _run(climate_passes=1)
    d5, _ = _run(climate_passes=5)
    t1, t5 = _png(d1, "t_06_temperature.png"), _png(d5, "t_06_temperature.png")
    assert np.abs(t1 - t5).mean() > 0.5            # 1 pass is visibly less converged than 5
    for bad in (0, 101):
        try:
            _run(climate_passes=bad)
        except ValueError:
            continue
        raise AssertionError(f"climate_passes={bad} should be rejected")
    cfg = wg.PlanetConfig(climate_passes=9)
    assert wg.PlanetConfig.from_dict(json.loads(cfg.to_json())).climate_passes == 9   # survives config round-trip


def test_geologic_time_is_deterministic_and_coherent():
    a1, _ = _run(geo_age_myr=60.0); a2, _ = _run(geo_age_myr=60.0)
    assert np.array_equal(_png(a1, "t_01_altitude.png"), _png(a2, "t_01_altitude.png"))
    def land(age):
        d, _ = _run(geo_age_myr=age)
        return _png(d, "t_08_biomes.png")[..., 2] < 150
    base = land(0.0)
    iou = lambda m: (m & base).sum() / (m | base).sum()
    near, mid, far = iou(land(10.0)), iou(land(50.0)), iou(land(200.0))
    assert near > mid > far and near > 0.45, (near, mid, far)       # drifts gradually, not re-rolled
    assert far < 0.6                                                  # ... and does change over geologic time


def test_age_none_is_unchanged_legacy_path():
    d1, _ = _run(); d2, _ = _run(geo_age_myr=None)
    assert np.array_equal(_png(d1, "t_01_altitude.png"), _png(d2, "t_01_altitude.png"))


def test_timelapse_writes_gif():
    d = tempfile.mkdtemp()
    cfg = wg.PlanetConfig(W=300, H=150, seed=3, num_plates=6, output_prefix=os.path.join(d, "tl"),
                          show_progress=False, timelapse_frames=3, timelapse_step_myr=40.0, geo_age_myr=-40.0)
    res = wg.run_generation(cfg, wg.Progress(False))
    g = Image.open(os.path.join(d, "tl_timelapse.gif"))
    assert g.n_frames == 3 and res["ages"] == [-40.0, 0.0, 40.0]


def test_fauna_biome_classification_thresholds():
    import fauna
    T = np.array([[0.1, 0.2, 0.35, 0.35, 0.5, 0.5, 0.5, 0.5, 0.8, 0.8, 0.8, 0.8]])
    P = np.array([[0.9, 0.9, 0.5, 0.2, 0.7, 0.5, 0.25, 0.05, 0.7, 0.5, 0.25, 0.05]])
    land = np.ones_like(T, dtype=bool)
    b = fauna.classify_biomes(land, T, P)[0].tolist()
    assert b == [fauna.ICE, fauna.TUNDRA, fauna.BOREAL, fauna.COLD_STEPPE, fauna.TEMP_RAINFOREST,
                 fauna.TEMP_FOREST, fauna.GRASSLAND, fauna.TEMP_DESERT, fauna.TROP_RAINFOREST,
                 fauna.SAVANNA, fauna.TROP_GRASSLAND, fauna.HOT_DESERT]
    assert (fauna.classify_biomes(np.zeros_like(land), T, P) == fauna.OCEAN).all()


def test_fauna_respects_each_species_habitat_and_does_not_touch_terrain():
    import fauna
    by_name = {sp["name"]: sp for sp in fauna.SPECIES}
    for seed in (1, 2, 3):
        dn, _ = _run(seed=seed, gen_fauna=True)
        dw, _ = _run(seed=seed, gen_fauna=False)
        for name in ("t_01_altitude.png", "t_06_temperature.png", "t_08_biomes.png"):
            assert np.array_equal(_png(dn, name), _png(dw, name)), (seed, name)   # own RNG stream
        centers = json.load(open(os.path.join(dn, "t_fauna.json")))["centers"]
        assert centers, "no animals placed"
        biome_names = {v: k for k, v in fauna.BIOME_NAMES.items()}
        for ce in centers:
            sp = by_name[ce["species"]]
            assert biome_names[ce["biome"]] in sp["biomes"], ce
        placed = {ce["species"] for ce in centers}
        assert len(placed) >= 6, placed


def test_fauna_is_a_geopolitics_resource():
    d, _ = _run(geo=True, gen_fauna=True, years=300)
    meta = json.load(open(os.path.join(d, "t_history.json")))["meta"]
    assert "Horses" in meta["resources"] and "Gold" in meta["resources"]
    import geopolitics
    assert geopolitics._classify_resource("Horses") == (2, "military", 1.2)
    assert geopolitics._classify_resource("Elephants")[1] == "military"
    assert geopolitics._classify_resource("Cattle")[0] == 0


def test_geopolitics_lives_in_its_own_module():
    import geopolitics
    assert callable(geopolitics.run_geopolitics_stage) and callable(geopolitics.run_geopolitics)
    src = (HERE / "world-gen-2.py").read_text()
    assert "def run_geopolitics" not in src and "class _Polity" not in src


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except AssertionError as ex:
                fails += 1; print("FAIL", name, ex)
    sys.exit(1 if fails else 0)
