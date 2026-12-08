# Geoplanetary Simulator

A procedural planet generator featuring plate tectonics, coupled atmosphere/ocean climate modeling, prognostic diurnal weather and cloud dynamics, hydrology, biomes, mineral deposits, tameable fauna, geologic deep-time drift, and an agent-based geopolitical history simulator.

Includes both an **interactive Terminal User Interface (TUI)** and a **scriptable Command-Line Interface (CLI)**, along with support for 8 map projections, graticule overlays, 3D `.glb` mesh export, multi-frame geologic/diurnal time-lapse GIFs, and automated regression tests.

---

## Features

* **Tectonics & Terrain (`world-gen-2.py`, `geotime.py`):** Domain-warped lithospheric plates with Euler-pole rotation, convergent mountain belts, divergent rifts, subduction-polarity arc volcanism on overriding plates, hotspot island chains, Airy isostatic crustal compensation, Parsons–Sclater seafloor thermal cooling, full-resolution 3D simplex fBm noise, and thermal + hydraulic erosion.
* **Geologic Deep Time (`geotime.py`):** View any seed at past or future ages (in millions of years). Continents drift on smooth Lagrangian material coordinates—thickening isostatically during collisions, rifting apart into new ocean basins, and aging oceanic lithosphere as mountain belts form, advect, and erode over time. Supports multi-frame animated `.gif` time-lapses.
* **Coupled Climate Solver (`world-gen-2.py`):** Iterative Budyko–Sellers energy-balance temperature model coupled with geostrophic/ageostrophic winds, Ekman transport, and a sparse-LU Stommel ocean gyre solver (producing western-intensified boundary currents).
* **Civil-Time Diurnal Cycle & Prognostic Weather (`diurnal_weather.py`):** Split-explicit shallow-water gravity-inertia solver coupled with semi-Lagrangian advection, Lagrangian cloud-cell tracers, orographic/convective uplift, latent heat release, and a two-way radiative energy-balance model. Renders day/night terminators, directional terrain hillshading, cloud drop shadows, and 24-hour animated diurnal `.gif` loops.
* **Hydrology & Biomes (`world-gen-2.py`):** Spherical steepest-descent flow routing across poles, endorheic lake filling, orographic rain shadows, and Whittaker biome classification.
* **Resources & Tameable Fauna (`world-gen-2.py`, `fauna.py`):** Generates deposit maps for 7 minerals (Gold, Silver, Platinum, Iron, Coal, Oil/Gas, Bauxite) and seeds 12 domesticable animal species (Horses, Cattle, Sheep & Goats, Pigs, Camels, Reindeer, Llamas & Alpacas, Yaks, Water Buffalo, Elephants, Donkeys, Fowl) in biome-appropriate founding centers using an independent RNG stream.
* **Agent-Based Geopolitics (`geopolitics.py`):** Partitions landmasses into Lloyd-relaxed provinces and simulates polities over centuries—covering tax/draft/subsidy/ration/propaganda policies, tech trees, gravity-model resource trade, alliances, wars, cultural diffusion, plagues, famines, exceptional historical figures, and secessions.
* **Projections & 3D Export (`world-gen-2.py`):** Reprojects outputs into Equirectangular, Mercator, Mollweide, Robinson, Lambert, Gall–Peters, Equal Earth, or Orthographic views, or exports a terrain-displaced 3D sphere in `.glb` format.

---

## Repository Structure

```text
├── world-gen-2.py              # Main entrypoint (TUI, CLI, terrain, climate, rendering, GLB export)
├── wg_common.py                # Shared spherical grid helpers, cross-pole padding, and image utilities
├── geotime.py                  # Domain-warped plates, Airy isostasy, seafloor cooling, and deep-time evolution
├── diurnal_weather.py          # Split-explicit shallow-water weather solver & satellite day/night renderer
├── fauna.py                    # Biome classification and domesticable animal placement/rendering
├── geopolitics.py              # Province partitioning and agent-based historical simulation
├── test_world_gen.py           # Regression test suite (determinism, physics invariants)
├── geoplanetary-simulator.spec # PyInstaller build specification
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md                   # This file
```

---

## Installation

### Prerequisites
* **Python 3.9+** is recommended.
* **Fonts (Optional):** For crisp labels on polished maps and graticules, the renderer looks for `DejaVuSans.ttf` / `DejaVuSans-Bold.ttf` (installed by default on most Linux distributions; falls back gracefully on Windows/macOS).

### Setup

1. Clone or download the repository and navigate into the project directory:
   ```bash
   cd geoplanetary-simulator
   ```

2. (Recommended) Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: `trimesh` is only strictly required if you use `--glb` 3D mesh export, and `pytest` is only needed for running the test suite with pytest.)*

---

## Execution

### 1. Interactive TUI Mode
Run the main script with no arguments in a terminal to launch the menu-driven interface:
```bash
python3 world-gen-2.py
```
From the TUI you can apply resolution presets (`tiny` through `epic`), tweak physical/simulation settings, save or load `.json` configurations, and inspect per-stage runtime breakdowns.

### 2. Command-Line Interface (CLI) Mode
Passing any flag bypasses the TUI and runs directly (add `-y` / `--yes` to skip confirmation prompts in scripts):

```bash
# Fast test run using the 'quick' preset (700x350)
python3 world-gen-2.py --quick --yes

# High-resolution planet with a fixed seed and custom land fraction
python3 world-gen-2.py -W 2000 -H 1000 --seed 42 --land-fraction 0.35 --yes

# Reproject all maps to Robinson with a 30-degree lat/lon graticule
python3 world-gen-2.py --seed 42 --projection robinson --graticule 30 --yes

# Orthographic globe centered on 25°N, 40°W, plus a 3D .glb mesh
python3 world-gen-2.py --seed 42 --projection orthographic --ortho-center 25,-40 --glb --yes

# Geologic deep time: view seed 42 at 120 million years in the past
python3 world-gen-2.py --seed 42 --age -120 --yes

# Render an 8-frame geologic time-lapse GIF stepping 50 Myr per frame
python3 world-gen-2.py --seed 42 --timelapse 8 --age -150 --age-step 50 --yes

# Prognostic weather & satellite snapshot at June 21, 15:00 UTC (with 48h spin-up)
python3 world-gen-2.py --seed 42 --weather --date 06-21 --hour 15.0 --weather-spinup 48 --yes

# Render a 12-frame 24-hour diurnal cycle GIF with live clouds and day/night terminator
python3 world-gen-2.py --seed 42 --diurnal-timelapse 12 --date 172 --yes

# Run the geopolitical agent-based history simulation for 1,200 years
python3 world-gen-2.py --seed 42 --geopolitics --polities 18 --provinces 250 --history-years 1200 --yes
```

#### Useful Utility Flags
* `--list-presets` — Show available resolution presets (`tiny`, `quick`, `small`, `medium`, `large`, `huge`, `epic`).
* `--list-projections` — Show all supported map projections and aspect ratios.
* `--write-default-config > config.json` — Export the default `PlanetConfig` to a JSON file.
* `--config config.json --yes` — Run using a saved JSON configuration.
* `--no-fauna` — Skip the tameable-animal resource layer.
* `--no-resources` — Skip mineral resource generation.

### 3. Running Tests
Verify physical invariants, seed determinism, and deep-time evolution:
```bash
python3 -m unittest test_world_gen.py
# Or using pytest:
pytest test_world_gen.py
```

---

## Output Files

All generated files are prefixed with `planet` by default (override with `--prefix NAME`):

| Filename Pattern | Description |
| :--- | :--- |
| `{prefix}_00_land_mask.png` | Binary land mask (`--land-mask`, nearest-neighbor projected) |
| `{prefix}_00_ocean_mask.png` | Binary ocean mask (`--ocean-mask`, nearest-neighbor projected) |
| `{prefix}_01_altitude.png` | Grayscale elevation heightmap |
| `{prefix}_02_plates.png` | Tectonic plate ID map |
| `{prefix}_03_plate_motion.png` | RGB-encoded plate velocity vectors |
| `{prefix}_04_light.png` | Daily-average top-of-atmosphere insolation |
| `{prefix}_05_winds.png` | RGB-encoded surface wind vectors |
| `{prefix}_06_temperature.png` | Surface temperature (after elevation lapse rate) |
| `{prefix}_07_precipitation.png` | Rainfall & orographic rain shadow |
| `{prefix}_08_biomes.png` | Whittaker biome classification + rivers & lakes |
| `{prefix}_09_combined.png` | Shaded relief + biome composite |
| `{prefix}_10_erosion.png` | Hydraulic erosion delta map |
| `{prefix}_11_hydrology.png` | Isolated river networks and endorheic lakes |
| `{prefix}_12_currents.png` | RGB-encoded ocean surface currents (Ekman + Stommel gyres) |
| `{prefix}_13_volcanism.png` | Hotspot chains and subduction arc volcanism |
| `{prefix}_14_polished_map.png` | Presentation map with biome legend and scale bar |
| `{prefix}_15..21_*.png` | Individual mineral deposit probability maps |
| `{prefix}_22_resources.png` | Combined mineral resource overlay with legend |
| `{prefix}_23_clouds.png` | Prognostic cloud fraction map (`--weather` / `--diurnal-timelapse`) |
| `{prefix}_24_satellite.png` | Single civil-time satellite render (`--weather` / `--date` / `--hour`) |
| `{prefix}_24_diurnal_XX.png` | Diurnal cycle frames + `{prefix}_diurnal.gif` (`--diurnal-timelapse`) |
| `{prefix}_23_political.png` | Final polity borders & occupied territories (`--geopolitics`) |
| `{prefix}_24_cultures.png` | Blended cultural distribution map (`--geopolitics`) |
| `{prefix}_25_population.png` | Log-scaled population density (`--geopolitics`) |
| `{prefix}_26_fauna.png` | Tameable animal ranges & founding centers (`+ _fauna.json`) |
| `{prefix}_history.txt / .json` | Chronological event log, war records, and polity stats (`--geopolitics`) |
| `{prefix}.glb` | Textured, elevation-displaced 3D sphere mesh (`--glb`) |
| `{prefix}_latlon.npz` | NumPy archive of `lon`, `lat`, and `valid` masks (`--output-latlon`) |
| `{prefix}_timelapse.gif` | Animated geologic biome evolution GIF (`--timelapse`) |

---

## Modifying & Extending the Simulator

The codebase is modularized so you can tune physics parameters, add species/resources, or expand historical mechanics without rewriting the core pipeline:

### 1. Tuning Physics, Climate, and Weather Constants
* **Tectonics & Erosion (`world-gen-2.py`):** Under **`TUNING CONSTANTS`**, adjust `MOUNTAIN_WEIGHT`, `RIFT_WEIGHT`, `NUM_HOTSPOTS`, `THERMAL_EROSION_ITERATIONS`, or `HYDRAULIC_EROSION_STRENGTH` to create sharper alpine ranges or flatter eroded continents.
* **Climate & Atmosphere (`world-gen-2.py`):** Modify `SOLAR_CONSTANT`, `OCEAN_ALBEDO`, `ICE_ALBEDO`, `LAPSE_RATE_C_PER_KM`, or `CLIMATE_DIFFUSIVITY` to simulate snowball worlds, hothouse planets, or tidally thick atmospheres.
* **Diurnal Weather (`diurnal_weather.py`):** Tune boundary-layer friction timescales (`TAU_DRAG_LAND_H`, `TAU_DRAG_OCEAN_H`), cloud condensate rainout lifetimes (`TAU_CLOUD_RAINOUT_H`), convective turnover (`TAU_EDDY_TURNOVER_H`), or diurnal thermal inertia (`C_LAND_DIURNAL`, `C_OCEAN_DIURNAL`).
* **Biomes (`world-gen-2.py` & `fauna.py`):** Edit the temperature (`T`) and precipitation (`P`) thresholds and RGB tuples in the `# ── Biomes ──` stage of `generate_planet()` and mirror any threshold changes in `fauna.py:classify_biomes()`.
* **Lithosphere & Deep Time (`geotime.py`):** Adjust crustal and mantle densities (`RHO_MANTLE`, `RHO_CONT`, `RHO_OCEAN`), seafloor thermal cooling (`OCEAN_THERMAL_PLATE_AGE_MYR`, `RIDGE_CREST_UPLIFT`), or suture warping (`PLATE_WARP_FREQ`, `PLATE_WARP_AMP`).

### 2. Adding or Editing Tameable Animals (`fauna.py`)
* Add a dictionary entry to the `SPECIES` list in `fauna.py` specifying `name`, `temp` range, RGB `color`, allowed `biomes` set, normalized `alt` band, `river`/`coast` proximity weights, number of founding `centers`, `radius`, and minimum separation `sep`.
* To give the new animal economic or military value in the geopolitics simulation, add a matching keyword entry to `_GEO_RESOURCE_TABLE` and `_GEO_ANIMAL_KEYS` in `geopolitics.py` (assigning role `"military"` or `"wealth"` and an unlock tech tier).

### 3. Adding Mineral Resources (`world-gen-2.py` & `geopolitics.py`)
* In `world-gen-2.py` under `# ── Mineral resources ──`, compute a `[0, 1]` score array from existing geological layers (`convergent`, `volcanic_pos`, `flatness`, `coast_norm`, etc.), call `pick_deposits()`, and append `(Name, RGB_Tuple, deposit_mask)` to `resource_layers`.
* Register the lowercase resource name in `_GEO_RESOURCE_TABLE` in `geopolitics.py` to set its tech unlock tier (`0`–`5`), role (`"wealth"`, `"military"`, or `"industry"`), and trade value.

### 4. Customizing Geopolitical Rules & Tech Trees (`geopolitics.py`)
* **Simulation Constants:** Top-level `GEO_*` constants in `geopolitics.py` control population growth (`GEO_POP_GROWTH_RATE`), supply decay (`GEO_SUPPLY_RANGE_HOPS`), trade gravity (`GEO_TRADE_K`), cultural assimilation (`GEO_CULTURE_ASSIMILATION`), and plague frequency (`GEO_PLAGUE_CHANCE`).
* **Technologies:** Add or rebalance entries in `_GEO_TECHS` (format: `(name, tier, cost_mult, prereqs, tags, effects_dict, unlocked_resource_tier)`).
* **Polity Naming:** Customize `_GEO_SUFFIXES` or modify `make_name_generator()` to change procedural phonotactics.

### 5. Adding Map Projections (`world-gen-2.py`)
* Implement an inverse projection function `_grid_myproj(W, H, **kwargs) -> (lon_g, lat_g, valid)` returning coordinates in radians and a boolean validity mask, then register it in the `PROJECTIONS` dictionary with its target `aspect` ratio and description. It will automatically become available in both the CLI (`--projection`) and TUI.

# AI-assistance disclosure. This project was built with substantial AI assistance (used for code generation, refactoring, and debugging). I designed the architecture, specified the physics and numerical methods, chose the scope, and was responsible for integration, testing, validation, and all debugging. AI wrote a large fraction of the code; I specified what it should do and verified that it did.