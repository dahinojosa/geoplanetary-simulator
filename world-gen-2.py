#!/usr/bin/env python3
"""
Procedural Planet Generator — TUI Edition
==========================================

Generates realistic procedural planets with plate tectonics, hydrology,
biomes, and mineral resources, then renders a suite of output maps.

Interactive usage (TUI):
    python planet.py

Non-interactive usage (CLI):
    python planet.py --quick                     # tiny/fast preset
    python planet.py --preset medium             # a named preset
    python planet.py -W 2000 -H 1000 --seed 42 --land-fraction 0.4
    python planet.py --projection mercator --graticule 30
    python planet.py --projection mollweide --output-latlon
    python planet.py --land-mask --ocean-mask
    python planet.py --list-projections
    python planet.py --config my_planet.json --yes
    python planet.py --list-presets
    python planet.py --write-default-config      # dump default cfg to stdout
    python planet.py --no-color                  # disable ANSI colors
    python planet.py --seed 42 --age -120        # the same seed 120 Myr ago
    python planet.py --seed 42 --timelapse 12 --age-step 40   # 12 frames + GIF
    python planet.py --climate-passes 10         # tighter climate convergence
    python planet.py --no-fauna                  # skip tameable animals
    python planet.py --dev-mode                  # launch with developer mode ON

The interactive TUI is entered automatically when the script is run with
no arguments from a TTY. Any arguments, or a non-TTY stdin, fall through
to the CLI path so this is safe to use from scripts and CI.
"""

import argparse
import json
import os
import sys
import time
import random
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, asdict, fields
from typing import Optional, List, Dict, Any

import numpy as np
from PIL import Image
from collections import deque
from scipy.ndimage import gaussian_filter

try:
    import trimesh
    _HAVE_TRIMESH = True
except ImportError:          # only needed for --glb; checked up-front in generate_planet
    trimesh = None
    _HAVE_TRIMESH = False


# ═══════════════════════════════════════════════════════════════════════
# ANSI COLOR / TTY HELPERS
# ═══════════════════════════════════════════════════════════════════════

class Color:
    """ANSI codes that auto-disable when piped or when NO_COLOR is set."""
    _enabled = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None

    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN    = "\033[36m"
    WHITE   = "\033[37m"
    GREY    = "\033[90m"
    BR_CYAN = "\033[96m"

    @classmethod
    def disable(cls):
        cls._enabled = False


def c(text, *codes):
    if not Color._enabled:
        return str(text)
    return "".join(codes) + str(text) + Color.RESET


def hr(char="─", width=66):
    return c(char * width, Color.GREY)


def clear_screen():
    if sys.stdout.isatty():
        os.system("cls" if os.name == "nt" else "clear")


def is_interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def _terminal_launch_command(cmd):
    """Return an argv that runs `cmd` inside the first available terminal."""
    candidates = [
        ("ptyxis", ["--"]),
        ("gnome-terminal", ["--"]),
        ("kgx", ["--"]),
        ("konsole", ["-e"]),
        ("xfce4-terminal", ["-x"]),
        ("tilix", ["-e"]),
        ("kitty", []),
        ("alacritty", ["-e"]),
        ("foot", []),
        ("wezterm", ["start", "--"]),
        ("xterm", ["-e"]),
        ("x-terminal-emulator", ["-e"]),
    ]
    for name, sep in candidates:
        path = shutil.which(name)
        if path:
            return [path, *sep, *cmd]
    return None


def relaunch_in_terminal():
    """Open this program in a terminal emulator when it was started without one
    (e.g. double-clicked from a file manager). Returns True if launched."""
    if os.environ.get("GEO_TUI_LAUNCHED") or is_interactive():
        return False
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    if getattr(sys, "frozen", False):
        cmd = [sys.executable]
    else:
        cmd = [sys.executable, os.path.abspath(__file__)]
    launcher = _terminal_launch_command(cmd)
    if not launcher:
        return False
    env = dict(os.environ, GEO_TUI_LAUNCHED="1")
    try:
        subprocess.Popen(launcher, env=env, cwd=os.getcwd(),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        return True
    except OSError:
        return False


# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

PRESETS: Dict[str, Dict[str, Any]] = {
    "tiny":   {"W":  400, "H":  200, "num_plates":  8,
               "description": "Blazing fast — good for testing settings"},
    "quick":  {"W":  700, "H":  350, "num_plates": 10,
               "description": "Under a second — great for iteration"},
    "small":  {"W": 1000, "H":  500, "num_plates": 10,
               "description": "Rough draft quality"},
    "medium": {"W": 1500, "H":  750, "num_plates": 12,
               "description": "Default — balanced quality/speed"},
    "large":  {"W": 2000, "H": 1000, "num_plates": 12,
               "description": "Detailed — a few seconds"},
    "huge":   {"W": 4000, "H": 2000, "num_plates": 12,
               "description": "High quality — more memory"},
    "epic":   {"W": 8000, "H": 4000, "num_plates": 12,
               "description": "Print-worthy — lots of RAM/time (~15 GB RAM)"},
}


# ═══════════════════════════════════════════════════════════════════════
# TUNING CONSTANTS (defaults; editable live in Developer Mode)
# ═══════════════════════════════════════════════════════════════════════

OMEGA = 0.0000727220521664

PLATE_BASE_WEIGHT   = 0.25
MOUNTAIN_WEIGHT     = 0.65
RIFT_WEIGHT         = 0.45
FINAL_SMOOTH_RADIUS = 5

CONTINENT_FREQ         = 0.8
CONTINENT_OCTAVES      = 3
CONTINENT_PERSISTENCE  = 0.5
CONTINENT_LACUNARITY   = 2.0
CONTINENT_NOISE_WEIGHT = 1.5

DETAIL_FREQ            = 6.0
DETAIL_OCTAVES         = 3
DETAIL_PERSISTENCE     = 0.5
DETAIL_LACUNARITY      = 2.0
DETAIL_NOISE_WEIGHT    = 0.35

MOUNTAIN_BELT_BLUR_RADIUS = 8
MOUNTAIN_BELT_BLUR_PASSES = 3

WIND_NOISE_FREQ = 4.0
WIND_NOISE_OCTAVES = 2
WIND_NOISE_PERSISTENCE = 0.5
WIND_NOISE_LACUNARITY = 2.0

NUM_HOTSPOTS          = 4
HOTSPOT_CHAIN_LENGTH  = 7
HOTSPOT_STEP_ANGLE    = 0.045
HOTSPOT_PEAK_HEIGHT   = 1.1
HOTSPOT_AGE_DECAY     = 0.72
HOTSPOT_RADIUS        = 0.035
ARC_VOLCANO_WEIGHT    = 0.9
ARC_VOLCANO_PERCENTILE = 97
ARC_VOLCANO_SPARSITY  = 0.85

THERMAL_EROSION_ITERATIONS = 6
THERMAL_TALUS_ANGLE        = 0.05
THERMAL_EROSION_RATE       = 0.5
HYDRAULIC_EROSION_STRENGTH = 0.55

OROGRAPHIC_BLOCKING   = 0.6
OROGRAPHIC_DEFLECTION = 0.5
WIND_OROGRAPHIC_SMOOTH_RADIUS = 2

CURRENT_WIND_COUPLING    = 0.8
CURRENT_GYRE_COUPLING    = 0.9
CURRENT_RELAX_ITERATIONS = 30
CURRENT_RELAX_ALPHA      = 0.75

# ── Coupled climate model ──────────────────────────────────────────────
SOLAR_CONSTANT          = 1361.0
OLR_A                   = 203.3
OLR_B                   = 2.09
OCEAN_ALBEDO            = 0.26
LAND_ALBEDO             = 0.30
ICE_ALBEDO              = 0.62
ICE_ONSET_C             = 0.0
ICE_TRANSITION_C        = 10.0
HEAT_CAPACITY_LAND      = 0.22e8
HEAT_CAPACITY_OCEAN     = 2.2e8
CLIMATE_DIFFUSIVITY     = 0.6
CLIMATE_PSEUDO_STEP     = 0.1
CLIMATE_OUTER_ITERATIONS = 5
CLIMATE_INNER_EBM_STEPS  = 14
LAPSE_RATE_C_PER_KM     = 6.5
MAX_ELEV_KM             = 8.0
CORIOLIS_MIN            = 1e-5
EQ_TRADE_BAND_DEG       = 5.0
EQ_TRADE_BLEND_DEG      = 10.0
TRADE_WIND_SPEED        = 0.6
WIND_BASE_ZONAL         = 0.7
WIND_BASE_MERIDIONAL    = 0.25
WIND_PRESSURE_WEIGHT    = 0.5
WIND_TURBULENCE_AMP     = 0.08
HEMISPHERE_SMOOTH_DEG   = 8.0
COS_LAT_MIN             = 0.3
PRESSURE_COUPLING       = 6.0
FRICTION_TURN_DEG       = 25.0
FRICTION_STRENGTH       = 0.5
AIR_DENSITY             = 1.2
WIND_STRESS_CD          = 0.0013
EKMAN_DEFLECTION_DEG    = 45.0
STOMMEL_FRICTION_RAD    = 0.04
STOMMEL_MAX_COARSE_WIDTH = 512
TEMP_NORM_MIN_C         = -25.0
TEMP_NORM_MAX_C         = 41.0
ARC_VOLCANO_BLUR_SIGMA  = 3.0
ADVECTION_COUPLING_ATMOS = 0.35
ADVECTION_COUPLING_OCEAN = 0.55

RIVER_PERCENTILE   = 98.2
MAX_LAKES          = 10
LAKE_MIN_ACCUM_PERCENTILE = 90
LAKE_BASE_DEPTH    = 0.015
LAKE_ACCUM_SCALE   = 0.008
LAKE_MAX_CELLS     = 900

MAP_CIRCUMFERENCE_KM = 40000.0
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD    = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# Snapshot of original module-level tuning constants for Developer Mode reset/diff
_DEFAULT_TUNING: Dict[str, Any] = {
    "OMEGA": OMEGA,
    "PLATE_BASE_WEIGHT": PLATE_BASE_WEIGHT,
    "MOUNTAIN_WEIGHT": MOUNTAIN_WEIGHT,
    "RIFT_WEIGHT": RIFT_WEIGHT,
    "FINAL_SMOOTH_RADIUS": FINAL_SMOOTH_RADIUS,
    "CONTINENT_FREQ": CONTINENT_FREQ,
    "CONTINENT_OCTAVES": CONTINENT_OCTAVES,
    "CONTINENT_PERSISTENCE": CONTINENT_PERSISTENCE,
    "CONTINENT_LACUNARITY": CONTINENT_LACUNARITY,
    "CONTINENT_NOISE_WEIGHT": CONTINENT_NOISE_WEIGHT,
    "DETAIL_FREQ": DETAIL_FREQ,
    "DETAIL_OCTAVES": DETAIL_OCTAVES,
    "DETAIL_PERSISTENCE": DETAIL_PERSISTENCE,
    "DETAIL_LACUNARITY": DETAIL_LACUNARITY,
    "DETAIL_NOISE_WEIGHT": DETAIL_NOISE_WEIGHT,
    "MOUNTAIN_BELT_BLUR_RADIUS": MOUNTAIN_BELT_BLUR_RADIUS,
    "MOUNTAIN_BELT_BLUR_PASSES": MOUNTAIN_BELT_BLUR_PASSES,
    "WIND_NOISE_FREQ": WIND_NOISE_FREQ,
    "WIND_NOISE_OCTAVES": WIND_NOISE_OCTAVES,
    "WIND_NOISE_PERSISTENCE": WIND_NOISE_PERSISTENCE,
    "WIND_NOISE_LACUNARITY": WIND_NOISE_LACUNARITY,
    "NUM_HOTSPOTS": NUM_HOTSPOTS,
    "HOTSPOT_CHAIN_LENGTH": HOTSPOT_CHAIN_LENGTH,
    "HOTSPOT_STEP_ANGLE": HOTSPOT_STEP_ANGLE,
    "HOTSPOT_PEAK_HEIGHT": HOTSPOT_PEAK_HEIGHT,
    "HOTSPOT_AGE_DECAY": HOTSPOT_AGE_DECAY,
    "HOTSPOT_RADIUS": HOTSPOT_RADIUS,
    "ARC_VOLCANO_WEIGHT": ARC_VOLCANO_WEIGHT,
    "ARC_VOLCANO_PERCENTILE": ARC_VOLCANO_PERCENTILE,
    "ARC_VOLCANO_SPARSITY": ARC_VOLCANO_SPARSITY,
    "ARC_VOLCANO_BLUR_SIGMA": ARC_VOLCANO_BLUR_SIGMA,
    "THERMAL_EROSION_ITERATIONS": THERMAL_EROSION_ITERATIONS,
    "THERMAL_TALUS_ANGLE": THERMAL_TALUS_ANGLE,
    "THERMAL_EROSION_RATE": THERMAL_EROSION_RATE,
    "HYDRAULIC_EROSION_STRENGTH": HYDRAULIC_EROSION_STRENGTH,
    "OROGRAPHIC_BLOCKING": OROGRAPHIC_BLOCKING,
    "OROGRAPHIC_DEFLECTION": OROGRAPHIC_DEFLECTION,
    "WIND_OROGRAPHIC_SMOOTH_RADIUS": WIND_OROGRAPHIC_SMOOTH_RADIUS,
    "CURRENT_WIND_COUPLING": CURRENT_WIND_COUPLING,
    "CURRENT_GYRE_COUPLING": CURRENT_GYRE_COUPLING,
    "CURRENT_RELAX_ITERATIONS": CURRENT_RELAX_ITERATIONS,
    "CURRENT_RELAX_ALPHA": CURRENT_RELAX_ALPHA,
    "SOLAR_CONSTANT": SOLAR_CONSTANT,
    "OLR_A": OLR_A,
    "OLR_B": OLR_B,
    "OCEAN_ALBEDO": OCEAN_ALBEDO,
    "LAND_ALBEDO": LAND_ALBEDO,
    "ICE_ALBEDO": ICE_ALBEDO,
    "ICE_ONSET_C": ICE_ONSET_C,
    "ICE_TRANSITION_C": ICE_TRANSITION_C,
    "CLIMATE_DIFFUSIVITY": CLIMATE_DIFFUSIVITY,
    "CLIMATE_PSEUDO_STEP": CLIMATE_PSEUDO_STEP,
    "CLIMATE_INNER_EBM_STEPS": CLIMATE_INNER_EBM_STEPS,
    "LAPSE_RATE_C_PER_KM": LAPSE_RATE_C_PER_KM,
    "MAX_ELEV_KM": MAX_ELEV_KM,
    "EQ_TRADE_BAND_DEG": EQ_TRADE_BAND_DEG,
    "EQ_TRADE_BLEND_DEG": EQ_TRADE_BLEND_DEG,
    "TRADE_WIND_SPEED": TRADE_WIND_SPEED,
    "WIND_BASE_ZONAL": WIND_BASE_ZONAL,
    "WIND_BASE_MERIDIONAL": WIND_BASE_MERIDIONAL,
    "WIND_PRESSURE_WEIGHT": WIND_PRESSURE_WEIGHT,
    "WIND_TURBULENCE_AMP": WIND_TURBULENCE_AMP,
    "HEMISPHERE_SMOOTH_DEG": HEMISPHERE_SMOOTH_DEG,
    "PRESSURE_COUPLING": PRESSURE_COUPLING,
    "FRICTION_TURN_DEG": FRICTION_TURN_DEG,
    "FRICTION_STRENGTH": FRICTION_STRENGTH,
    "AIR_DENSITY": AIR_DENSITY,
    "WIND_STRESS_CD": WIND_STRESS_CD,
    "EKMAN_DEFLECTION_DEG": EKMAN_DEFLECTION_DEG,
    "STOMMEL_FRICTION_RAD": STOMMEL_FRICTION_RAD,
    "STOMMEL_MAX_COARSE_WIDTH": STOMMEL_MAX_COARSE_WIDTH,
    "TEMP_NORM_MIN_C": TEMP_NORM_MIN_C,
    "TEMP_NORM_MAX_C": TEMP_NORM_MAX_C,
    "ADVECTION_COUPLING_ATMOS": ADVECTION_COUPLING_ATMOS,
    "ADVECTION_COUPLING_OCEAN": ADVECTION_COUPLING_OCEAN,
    "RIVER_PERCENTILE": RIVER_PERCENTILE,
    "MAX_LAKES": MAX_LAKES,
    "LAKE_MIN_ACCUM_PERCENTILE": LAKE_MIN_ACCUM_PERCENTILE,
    "LAKE_BASE_DEPTH": LAKE_BASE_DEPTH,
    "LAKE_ACCUM_SCALE": LAKE_ACCUM_SCALE,
    "LAKE_MAX_CELLS": LAKE_MAX_CELLS,
    "MAP_CIRCUMFERENCE_KM": MAP_CIRCUMFERENCE_KM,
}

_TUNING_GROUPS: Dict[str, List[str]] = {
    "Tectonics & Noise": [
        "PLATE_BASE_WEIGHT", "MOUNTAIN_WEIGHT", "RIFT_WEIGHT", "FINAL_SMOOTH_RADIUS",
        "CONTINENT_FREQ", "CONTINENT_OCTAVES", "CONTINENT_PERSISTENCE", "CONTINENT_LACUNARITY",
        "CONTINENT_NOISE_WEIGHT", "DETAIL_FREQ", "DETAIL_OCTAVES", "DETAIL_PERSISTENCE",
        "DETAIL_LACUNARITY", "DETAIL_NOISE_WEIGHT", "MOUNTAIN_BELT_BLUR_RADIUS",
        "MOUNTAIN_BELT_BLUR_PASSES",
    ],
    "Volcanism & Hotspots": [
        "NUM_HOTSPOTS", "HOTSPOT_CHAIN_LENGTH", "HOTSPOT_STEP_ANGLE", "HOTSPOT_PEAK_HEIGHT",
        "HOTSPOT_AGE_DECAY", "HOTSPOT_RADIUS", "ARC_VOLCANO_WEIGHT", "ARC_VOLCANO_PERCENTILE",
        "ARC_VOLCANO_SPARSITY", "ARC_VOLCANO_BLUR_SIGMA",
    ],
    "Erosion & Hydrology": [
        "THERMAL_EROSION_ITERATIONS", "THERMAL_TALUS_ANGLE", "THERMAL_EROSION_RATE",
        "HYDRAULIC_EROSION_STRENGTH", "RIVER_PERCENTILE", "MAX_LAKES",
        "LAKE_MIN_ACCUM_PERCENTILE", "LAKE_BASE_DEPTH", "LAKE_ACCUM_SCALE", "LAKE_MAX_CELLS",
    ],
    "Climate & Radiation": [
        "SOLAR_CONSTANT", "OLR_A", "OLR_B", "OCEAN_ALBEDO", "LAND_ALBEDO", "ICE_ALBEDO",
        "ICE_ONSET_C", "ICE_TRANSITION_C", "CLIMATE_DIFFUSIVITY", "CLIMATE_PSEUDO_STEP",
        "CLIMATE_INNER_EBM_STEPS", "LAPSE_RATE_C_PER_KM", "MAX_ELEV_KM",
        "TEMP_NORM_MIN_C", "TEMP_NORM_MAX_C", "ADVECTION_COUPLING_ATMOS", "ADVECTION_COUPLING_OCEAN",
    ],
    "Winds & Ocean Gyres": [
        "OMEGA", "EQ_TRADE_BAND_DEG", "EQ_TRADE_BLEND_DEG", "TRADE_WIND_SPEED",
        "WIND_BASE_ZONAL", "WIND_BASE_MERIDIONAL", "WIND_PRESSURE_WEIGHT",
        "WIND_TURBULENCE_AMP", "WIND_NOISE_FREQ", "WIND_NOISE_OCTAVES",
        "WIND_NOISE_PERSISTENCE", "WIND_NOISE_LACUNARITY", "HEMISPHERE_SMOOTH_DEG",
        "PRESSURE_COUPLING", "FRICTION_TURN_DEG", "FRICTION_STRENGTH",
        "OROGRAPHIC_BLOCKING", "OROGRAPHIC_DEFLECTION", "WIND_OROGRAPHIC_SMOOTH_RADIUS",
        "AIR_DENSITY", "WIND_STRESS_CD", "EKMAN_DEFLECTION_DEG",
        "CURRENT_WIND_COUPLING", "CURRENT_GYRE_COUPLING", "CURRENT_RELAX_ITERATIONS",
        "CURRENT_RELAX_ALPHA", "STOMMEL_FRICTION_RAD", "STOMMEL_MAX_COARSE_WIDTH",
    ],
    "World Scale": [
        "MAP_CIRCUMFERENCE_KM",
    ],
}


def get_tuning_overrides() -> Dict[str, Any]:
    """Return any module-level tuning constants that differ from defaults."""
    out = {}
    g = globals()
    for k, default in _DEFAULT_TUNING.items():
        if g.get(k) != default:
            out[k] = g[k]
    return out


def apply_tuning_overrides(overrides: Dict[str, Any]) -> None:
    """Apply a dict of tuning-constant overrides into module globals."""
    g = globals()
    for k, v in overrides.items():
        if k in _DEFAULT_TUNING:
            target_type = type(_DEFAULT_TUNING[k])
            try:
                g[k] = target_type(v)
            except (ValueError, TypeError):
                pass


def reset_tuning_defaults() -> None:
    """Restore every module-level tuning constant to its original value."""
    g = globals()
    for k, v in _DEFAULT_TUNING.items():
        g[k] = v


@dataclass
class PlanetConfig:
    """All user-facing parameters. Everything else is a tuning constant."""
    W: int = 1500
    H: int = 750
    seed: Optional[int] = None          # None → random
    num_plates: int = 12
    tilt_deg: float = 23.0
    season: str = "equinox"             # equinox | summer_solstice | winter_solstice
    land_fraction: float = 0.30
    output_prefix: str = "planet"
    gen_polished: bool = True           # render the legend/scale-bar map
    gen_resources: bool = True          # compute + render mineral deposits
    show_progress: bool = True
    # ── projection options ──
    projection: str = "equirectangular"
    graticule_deg: float = 0.0          # 0 = off, otherwise degrees between lines
    output_latlon: bool = False
    ortho_center_lat: float = 20.0
    ortho_center_lon: float = 0.0
    # ── mask outputs ──
    output_land_mask: bool = False
    output_ocean_mask: bool = False
    # ── 3D export ──
    output_glb: bool = False
    glb_lon_segments: int = 360
    glb_lat_segments: int = 180
    glb_relief_scale: float = 0.045   # peak terrain relief as a fraction of the sphere radius
    # ── climate solver ──
    climate_passes: int = 5             # coupled temperature/wind/current iterations
    # ── geologic time (see geotime.py) ──
    geo_age_myr: Optional[float] = None # None = off; else planet age in Myr
    geo_epoch_start_myr: Optional[float] = None
    timelapse_frames: int = 0           # >0: render N frames stepping through geologic time + GIF
    timelapse_step_myr: float = 50.0
    # ── civil time & diurnal weather (see diurnal_weather.py) ──
    civil_date: Optional[str] = None      # 'MM-DD' or day-of-year '1'..'365'
    civil_hour: Optional[float] = None    # prime-meridian solar hour (0.0–24.0)
    diurnal_frames: int = 0               # >0: render N frames across 24h + animated GIF
    enable_weather: bool = False          # run prognostic shallow-water weather & clouds
    weather_width: int = 1024             # atmospheric solver width in px (0 = full map width W)
    weather_spinup_hours: float = 48.0    # simulated hours of spin-up before rendering
    # ── tameable animals (see fauna.py) ──
    gen_fauna: bool = True
    # ── geopolitical agent-based layer (see geopolitics.py) ──
    enable_geopolitics: bool = False
    geo_num_provinces: int = 220
    geo_num_polities: int = 16
    geo_sim_years: int = 900
    geo_years_per_turn: int = 15
    # ── developer mode ──
    dev_mode: bool = False
    dev_keep_intermediates: bool = False  # don't delete temp frames in timelapses
    dev_print_mem: bool = False           # print peak/current RSS per stage (Linux/POSIX)
    dev_dump_config: bool = False         # automatically write {prefix}_config.json after run
    dev_skip_gc: bool = False             # skip explicit gc.collect() before reprojection
    dev_tuning_overrides: Optional[Dict[str, Any]] = None  # persisted tuning constant overrides

    def resolved_seed(self) -> int:
        return random.randint(0, 2**32 - 1) if self.seed is None else int(self.seed)

    def to_json(self) -> str:
        data = asdict(self)
        ov = get_tuning_overrides()
        data["dev_tuning_overrides"] = ov if ov else None
        return json.dumps(data, indent=2)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlanetConfig":
        valid = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in valid})
        if cfg.dev_tuning_overrides:
            apply_tuning_overrides(cfg.dev_tuning_overrides)
        return cfg

    def summary_lines(self) -> List[str]:
        seed_disp = "(random)" if self.seed is None else str(self.seed)
        gr_disp = "off" if self.graticule_deg <= 0 else f"every {self.graticule_deg:g}\u00b0"
        mask_disp = []
        if self.output_land_mask:  mask_disp.append("land")
        if self.output_ocean_mask: mask_disp.append("ocean")
        mask_str = ", ".join(mask_disp) if mask_disp else "no"
        lines = [
            f"  {'Resolution':<18} {self.W} x {self.H}",
            f"  {'Seed':<18} {seed_disp}",
            f"  {'Tectonic plates':<18} {self.num_plates}",
            f"  {'Axial tilt':<18} {self.tilt_deg:g}\u00b0",
            f"  {'Season':<18} {self.season}",
            f"  {'Land fraction':<18} {self.land_fraction*100:.0f}%",
            f"  {'Climate passes':<18} {self.climate_passes}",
            f"  {'Geologic time':<18} " + (
                "off" if self.geo_age_myr is None and self.timelapse_frames <= 0 else
                (f"age {self.geo_age_myr or 0:g} Myr" if self.timelapse_frames <= 0 else
                 f"time-lapse: {self.timelapse_frames} frames from {self.geo_age_myr or 0:g} Myr, "
                 f"step {self.timelapse_step_myr:g} Myr")),
            f"  {'Tameable animals':<18} {'yes' if self.gen_fauna else 'no'}",
            f"  {'Output prefix':<18} {self.output_prefix}",
            f"  {'Projection':<18} {self.projection}",
            f"  {'Graticule':<18} {gr_disp}",
            f"  {'Mask outputs':<18} {mask_str}",
            f"  {'Lat/lon .npz':<18} {'yes' if self.output_latlon else 'no'}",
        ]
        if self.projection == "orthographic":
            lines.append(f"  {'Ortho center':<18} "
                         f"{self.ortho_center_lat:g}\u00b0, "
                         f"{self.ortho_center_lon:g}\u00b0")
        lines += [
            f"  {'Polished map':<18} {'yes' if self.gen_polished else 'no'}",
            f"  {'Mineral resources':<18} {'yes' if self.gen_resources else 'no'}",
            f"  {'GLB export':<18} "
            f"{('yes (' + str(self.glb_lon_segments) + 'x' + str(self.glb_lat_segments) + ' segments)')if self.output_glb else 'no'}",
            f"  {'Geopolitics':<18} "
            f"{(str(self.geo_num_provinces) + ' provinces, ' + str(self.geo_num_polities) + ' polities, ' + str(self.geo_sim_years) + ' yrs') if self.enable_geopolitics else 'no'}",
        ]
        dw_on = (self.enable_weather or self.diurnal_frames > 0
                 or self.civil_date is not None or self.civil_hour is not None)
        if dw_on or self.dev_mode:
            if dw_on:
                w_lbl = "full W" if self.weather_width <= 0 else f"{self.weather_width}px"
                d_lbl = self.civil_date or "auto"
                h_lbl = "12.0" if self.civil_hour is None else f"{self.civil_hour:g}"
                f_lbl = f"{self.diurnal_frames} frames+GIF" if self.diurnal_frames > 0 else "snapshot"
                dw_str = f"yes ({d_lbl} @{h_lbl}h, {f_lbl}, {w_lbl}, spinup {self.weather_spinup_hours:g}h)"
            else:
                dw_str = "no"
            lines.append(f"  {'Diurnal weather':<18} {dw_str}")
        if self.dev_mode:
            ov_count = len(get_tuning_overrides())
            flags = []
            if self.dev_print_mem: flags.append("mem")
            if self.dev_dump_config: flags.append("dump-cfg")
            if self.dev_keep_intermediates: flags.append("keep-tmp")
            if self.dev_skip_gc: flags.append("no-gc")
            flag_str = ", ".join(flags) if flags else "none"
            lines.append(f"  {'Developer mode':<18} " + c(f"ON ({ov_count} tuning overrides; flags: {flag_str})", Color.YELLOW))
        return lines


# ═══════════════════════════════════════════════════════════════════════
# PROGRESS REPORTER
# ═══════════════════════════════════════════════════════════════════════

def _rss_mb() -> Optional[float]:
    """Best-effort current resident set size in MB (no external deps)."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0
    except Exception:
        return None


class Progress:
    """Prints an aligned, timestamped stage-by-stage progress log."""

    STAGES = [
        "Spherical grid",
        "Tectonic plates",
        "Boundary stress",
        "Geologic history",
        "Volcanism & hotspots",
        "Continental noise",
        "Altitude assembly",
        "Thermal erosion",
        "Insolation",
        "Climate solve (coupled)",
        "Temperature (lapse)",
        "Flow routing",
        "Lakes",
        "Hydraulic erosion",
        "Biomes",
        "Render outputs",
        "GLB export",
        "Mineral resources",
        "Resource overlay",
        "Tameable fauna",
        "Geopolitics: provinces",
        "Geopolitics: simulation",
        "Geopolitics: render",
        "Diurnal weather",
        "Reprojection",
        "Lat/lon grid",
        "Polished map",
    ]

    def __init__(self, enabled: bool = True, print_mem: bool = False,
                 extra_stages: Optional[List[str]] = None):
        self.enabled = enabled
        self.print_mem = print_mem
        self.stages: List[str] = list(self.STAGES)
        if extra_stages:
            self.stages.extend(extra_stages)
        self.total = len(self.stages)
        self.n = 0
        self.t_start = time.time()
        self.timings: List[tuple] = []
        self._skipped = 0

    @contextmanager
    def stage(self, name: str):
        self.n += 1
        t0 = time.time()
        if self.enabled:
            prefix = f"[{self.n:2d}/{self.total}]"
            print(f"  {c(prefix, Color.GREY)} {name:<24}", end="", flush=True)
        try:
            yield
        finally:
            dt = time.time() - t0
            self.timings.append((name, dt))
            if self.enabled:
                mem_str = ""
                if self.print_mem:
                    mb = _rss_mb()
                    if mb is not None:
                        mem_str = f"  {c(f'[{mb:>7.1f} MB]', Color.YELLOW)}"
                print(f" {c(f'{dt:>7.2f}s', Color.GREY)}{mem_str}")

    def skip(self):
        """Manually advance the counter (for optional stages we didn't run)."""
        self.n += 1

    def finish(self) -> float:
        dt = time.time() - self.t_start
        if self.enabled:
            print()
            print(c("  Complete in %.2f s" % dt, Color.BOLD, Color.GREEN))
        return dt


# ═══════════════════════════════════════════════════════════════════════
# SHARED NUMERIC HELPERS (module-level, no state)
# ═══════════════════════════════════════════════════════════════════════

from wg_common import (DTYPE, CHUNK_ROWS, _pole_pad, shift_north, shift_south, box_blur,
                       save_gray, norm01)

_F3 = np.float32(1.0 / 3.0)
_G3 = np.float32(1.0 / 6.0)

_grad3 = np.array([
    [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
    [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
    [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]
], dtype=DTYPE)


class VectorizedSimplexNoise:
    """Seeded 3D simplex noise that operates on full numpy arrays at once."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        perm = np.arange(256, dtype=np.int32)
        rng.shuffle(perm)
        self.perm = np.tile(perm, 2)
        self.perm_mod12 = (self.perm % 12).astype(np.int32)

    def noise3(self, x, y, z):
        perm = self.perm
        perm_mod12 = self.perm_mod12

        s = (x + y + z) * _F3
        i = np.floor(x + s).astype(np.int32)
        j = np.floor(y + s).astype(np.int32)
        k = np.floor(z + s).astype(np.int32)

        i_f, j_f, k_f = i.astype(DTYPE), j.astype(DTYPE), k.astype(DTYPE)
        t = (i_f + j_f + k_f) * _G3
        X0, Y0, Z0 = i_f - t, j_f - t, k_f - t
        del i_f, j_f, k_f, t
        x0, y0, z0 = x - X0, y - Y0, z - Z0
        del X0, Y0, Z0

        A = x0 >= y0
        B = y0 >= z0
        C = x0 >= z0

        case1 = A & B
        case2 = A & ~B & C
        case3 = A & ~B & ~C
        case4 = ~A & ~B
        case5 = ~A & B & ~C
        case6 = ~A & B & C
        del A, B, C

        zeros = np.zeros_like(x0, dtype=np.int32)
        ones = np.ones_like(x0, dtype=np.int32)

        def pick(v1, v2, v3, v4, v5, v6):
            out = zeros.copy()
            out = np.where(case1, v1, out)
            out = np.where(case2, v2, out)
            out = np.where(case3, v3, out)
            out = np.where(case4, v4, out)
            out = np.where(case5, v5, out)
            out = np.where(case6, v6, out)
            return out

        i1 = pick(ones, ones, zeros, zeros, zeros, zeros)
        j1 = pick(zeros, zeros, zeros, zeros, ones, ones)
        k1 = pick(zeros, zeros, ones, ones, zeros, zeros)
        i2 = pick(ones, ones, ones, zeros, zeros, ones)
        j2 = pick(ones, zeros, zeros, ones, ones, ones)
        k2 = pick(zeros, ones, ones, ones, ones, zeros)
        del case1, case2, case3, case4, case5, case6, zeros, ones

        x1 = x0 - i1.astype(DTYPE) + _G3
        y1 = y0 - j1.astype(DTYPE) + _G3
        z1 = z0 - k1.astype(DTYPE) + _G3
        x2 = x0 - i2.astype(DTYPE) + 2.0 * _G3
        y2 = y0 - j2.astype(DTYPE) + 2.0 * _G3
        z2 = z0 - k2.astype(DTYPE) + 2.0 * _G3
        x3 = x0 - 1.0 + 3.0 * _G3
        y3 = y0 - 1.0 + 3.0 * _G3
        z3 = z0 - 1.0 + 3.0 * _G3

        ii = np.mod(i, 256)
        jj = np.mod(j, 256)
        kk = np.mod(k, 256)
        del i, j, k

        def grad_index(di, dj, dk):
            a = perm[np.mod(kk + dk, 256)]
            b = perm[np.mod(jj + dj + a, 256)]
            cc = perm_mod12[np.mod(ii + di + b, 256)]
            return cc

        gi0 = grad_index(0, 0, 0)
        gi1 = grad_index(i1, j1, k1)
        gi2 = grad_index(i2, j2, k2)
        gi3 = grad_index(1, 1, 1)
        del ii, jj, kk, i1, j1, k1, i2, j2, k2

        def contribution(gi, xx, yy, zz):
            t = np.float32(0.5) - xx * xx - yy * yy - zz * zz
            t = np.maximum(t, 0.0)
            g = _grad3[gi]
            dot = g[..., 0] * xx + g[..., 1] * yy + g[..., 2] * zz
            return (t ** 4) * dot

        n0 = contribution(gi0, x0, y0, z0); del gi0, x0, y0, z0
        n1 = contribution(gi1, x1, y1, z1); del gi1, x1, y1, z1
        n2 = contribution(gi2, x2, y2, z2); del gi2, x2, y2, z2
        n3 = contribution(gi3, x3, y3, z3); del gi3, x3, y3, z3

        return np.float32(76.0) * (n0 + n1 + n2 + n3)


def rotate_vector(v, axis, angle):
    axis = axis / np.linalg.norm(axis)
    return (v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) +
            axis * np.dot(axis, v) * (1 - np.cos(angle)))


def lon_metric(H, W, lat_rows):
    return ((W / (2.0 * H)) / np.maximum(np.cos(lat_rows), COS_LAT_MIN))[:, None].astype(DTYPE)


def gradient_east_north(a, metric=None):
    a_wrap = np.pad(a, ((0, 0), (1, 1)), mode='wrap')
    g_east = (a_wrap[:, 2:] - a_wrap[:, :-2]) / 2.0
    a_p = _pole_pad(a, 1)
    g_north = -(a_p[2:, :] - a_p[:-2, :]) / 2.0
    if metric is not None:
        g_east = g_east * metric
    return g_east.astype(a.dtype), g_north.astype(a.dtype)


def save_vector_field(u_field, v_field, path, mask=None):
    H, W = u_field.shape
    u_ref = np.percentile(np.abs(u_field), 97) + 1e-9
    v_ref = np.percentile(np.abs(v_field), 97) + 1e-9
    u_n = np.clip(u_field / u_ref, -1, 1)
    v_n = np.clip(v_field / v_ref, -1, 1)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[..., 0] = np.clip(127 + 127 * u_n, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(127 + 127 * v_n, 0, 255).astype(np.uint8)
    img[..., 2] = 180
    if mask is not None:
        img[~mask] = (20, 20, 20)
    Image.fromarray(img).save(path)


def geostrophic_wind(pressure, coriolis_f, metric=None):
    dP_east, dP_north = gradient_east_north(pressure, metric)
    f_sign = np.where(coriolis_f >= 0, 1.0, -1.0).astype(DTYPE)
    f_safe = f_sign * np.maximum(np.abs(coriolis_f), CORIOLIS_MIN)
    u_g = (-dP_north / f_safe).astype(DTYPE)
    v_g = (dP_east / f_safe).astype(DTYPE)
    return u_g, v_g


def ageostrophic_turn(u, v, turn_deg, strength):
    theta = np.radians(turn_deg)
    cs, sn = np.cos(theta), np.sin(theta)
    u_t = u * cs - v * sn
    v_t = u * sn + v * cs
    return ((1 - strength) * u + strength * u_t).astype(DTYPE), \
           ((1 - strength) * v + strength * v_t).astype(DTYPE)


def make_stommel_solver(mask, lat_rows, friction=None, max_width=None):
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from scipy.ndimage import map_coordinates
    friction = STOMMEL_FRICTION_RAD if friction is None else friction
    max_width = STOMMEL_MAX_COARSE_WIDTH if max_width is None else max_width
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
    I.append(me); J.append(me); V.append(np.zeros(n))
    diag = np.zeros(n)

    def add(nb_i, nb_j, coef):
        ok = (nb_i >= 0) & (nb_i < Hc)
        nbv = np.where(ok, idx[np.clip(nb_i, 0, Hc - 1), nb_j % Wc], -1)
        good = nbv >= 0
        I.append(me[good]); J.append(nbv[good]); V.append(coef[good])

    zon = friction / (ci * dlam ** 2)
    adv = ci / (2.0 * dlam)
    add(ii, jj + 1, zon + adv); add(ii, jj - 1, zon - adv)
    diag -= 2 * zon
    cn, cs = c_half[ii], c_half[ii + 1]
    add(ii - 1, jj, friction * cn / dphi ** 2); add(ii + 1, jj, friction * cs / dphi ** 2)
    diag -= friction * (cn + cs) / dphi ** 2
    V[0] = diag
    A = sparse.csc_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    lu = splu(A) if n else None
    yy = (np.arange(H) + 0.5) * Hc / H - 0.5 + 1.0
    xx = (np.arange(W) + 0.5) * Wc / W - 0.5
    coords = np.stack(np.meshgrid(yy, xx, indexing='ij'))
    box = max(1, s_)

    def solve(forcing):
        psi = np.zeros(mask.shape, dtype=DTYPE)
        if n == 0:
            return psi
        f_c = box_blur(forcing.astype(DTYPE), box)[rows][:, cols]
        rhs = (c_i[ii] * f_c[ii, jj]).astype(np.float64)
        sol = lu.solve(rhs)
        grid = np.zeros((Hc, Wc))
        grid[ii, jj] = sol
        grid = np.concatenate([grid[:1], grid, grid[-1:]], axis=0)
        fine = map_coordinates(grid, coords, order=1, mode='grid-wrap')
        return (fine * mask).astype(DTYPE)

    return solve


def pick_deposits(score, mask, pct, smooth_radius=None, dilate_radius=1):
    if not mask.any():
        return np.zeros(score.shape, dtype=bool)
    if smooth_radius is None:
        smooth_radius = max(6, score.shape[1] // 250)
    s = box_blur(score.astype(DTYPE), smooth_radius)
    thresh = np.percentile(s[mask], pct)
    picked = mask & (s > thresh)
    if dilate_radius > 0:
        picked = box_blur(picked.astype(DTYPE), dilate_radius) > 0.0
    return picked


# ═══════════════════════════════════════════════════════════════════════
# MAP PROJECTIONS
# ═══════════════════════════════════════════════════════════════════════

_ROB_LATS_DEG = np.arange(0, 91, 5, dtype=np.float64)
_ROB_X = np.array([1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730,
                   0.9600, 0.9427, 0.9216, 0.8962, 0.8679, 0.8350,
                   0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722,
                   0.5322], dtype=np.float64)
_ROB_Y = np.array([0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100,
                   0.3720, 0.4340, 0.4958, 0.5571, 0.6176, 0.6769,
                   0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761,
                   1.0000], dtype=np.float64)

_EE_A1, _EE_A2, _EE_A3, _EE_A4 = 1.340264, -0.081106, 0.000893, 0.003796
_EE_M = np.sqrt(3.0) / 2.0


def _grid_equirect(W, H, **_):
    lon = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=np.float32)
    lat = np.linspace(np.pi/2, -np.pi/2, H, dtype=np.float32)
    lon_g, lat_g = np.meshgrid(lon, lat)
    return lon_g, lat_g, np.ones((H, W), dtype=bool)


def _grid_mercator(W, H, lat_max_deg=85.05112878, **_):
    lat_max = np.radians(lat_max_deg)
    y_max = np.log(np.tan(np.pi/4 + lat_max/2))
    lon = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=np.float32)
    y = np.linspace(y_max, -y_max, H, dtype=np.float32)
    lon_g, y_g = np.meshgrid(lon, y)
    lat_g = (2.0 * np.arctan(np.exp(y_g)) - np.pi/2).astype(np.float32)
    return lon_g, lat_g, np.ones((H, W), dtype=bool)


def _grid_mollweide(W, H, **_):
    s2 = np.sqrt(2.0)
    x = np.linspace(-2*s2, 2*s2, W, dtype=np.float32)
    y = np.linspace(s2, -s2, H, dtype=np.float32)
    xg, yg = np.meshgrid(x, y)
    theta = np.arcsin(np.clip(yg / s2, -1.0, 1.0))
    lat = np.arcsin(np.clip((2*theta + np.sin(2*theta)) / np.pi, -1.0, 1.0))
    cos_t = np.cos(theta)
    safe = np.abs(cos_t) > 1e-6
    lon = np.where(safe, np.pi * xg / (2*s2 * np.where(safe, cos_t, 1.0)), 0.0)
    valid = safe | (np.abs(xg) < 1e-3)
    valid &= (np.abs(xg) <= 2*s2 + 1e-4) & (np.abs(yg) <= s2 + 1e-4)
    lon = np.clip(lon, -np.pi, np.pi)
    return lon.astype(np.float32), lat.astype(np.float32), valid


def _grid_robinson(W, H, **_):
    x_max = 0.8487 * np.pi
    y_max = 1.3523
    x = np.linspace(-x_max, x_max, W, dtype=np.float32)
    y = np.linspace(y_max, -y_max, H, dtype=np.float32)
    xg, yg = np.meshgrid(x, y)
    y_target = np.clip(np.abs(yg) / y_max, 0.0, 1.0)
    phi_deg = np.interp(y_target, _ROB_Y, _ROB_LATS_DEG)
    phi = np.radians(phi_deg)
    lat = np.sign(yg) * phi
    x_coef = np.interp(phi_deg, _ROB_LATS_DEG, _ROB_X)
    with np.errstate(divide='ignore', invalid='ignore'):
        lon = xg / (0.8487 * x_coef)
    valid = (np.abs(xg) <= 0.8487 * x_coef * np.pi + 1e-4)
    lon = np.clip(lon, -np.pi, np.pi)
    return lon.astype(np.float32), lat.astype(np.float32), valid


def _grid_lambert(W, H, **_):
    lon = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=np.float32)
    y = np.linspace(1.0, -1.0, H, dtype=np.float32)
    lon_g, y_g = np.meshgrid(lon, y)
    lat_g = np.arcsin(np.clip(y_g, -1.0, 1.0)).astype(np.float32)
    return lon_g, lat_g, np.ones((H, W), dtype=bool)


def _grid_gall_peters(W, H, **_):
    c45 = np.cos(np.radians(45.0))
    x_max = np.pi * c45
    y_max = 1.0 / c45
    x = np.linspace(-x_max, x_max, W, dtype=np.float32)
    y = np.linspace(y_max, -y_max, H, dtype=np.float32)
    xg, yg = np.meshgrid(x, y)
    lon = xg / c45
    lat = np.arcsin(np.clip(yg * c45, -1.0, 1.0))
    return lon.astype(np.float32), lat.astype(np.float32), np.ones((H, W), dtype=bool)


def _grid_equal_earth(W, H, **_):
    x_max = np.pi / (_EE_M * _EE_A1)
    th_p = np.pi / 3.0
    y_max = th_p * (_EE_A1 + _EE_A2*th_p**2 + th_p**6 * (_EE_A3 + _EE_A4*th_p**2))
    x = np.linspace(-x_max, x_max, W, dtype=np.float32)
    y = np.linspace(y_max, -y_max, H, dtype=np.float32)
    xg, yg = np.meshgrid(x, y)
    theta = yg / _EE_A1
    for _ in range(15):
        t2 = theta * theta
        t6 = t2 * t2 * t2
        f = theta * (_EE_A1 + _EE_A2*t2 + t6*(_EE_A3 + _EE_A4*t2)) - yg
        fp = _EE_A1 + 3*_EE_A2*t2 + t6*(7*_EE_A3 + 9*_EE_A4*t2)
        theta = theta - f / (fp + 1e-12)
    t2 = theta * theta
    t6 = t2 * t2 * t2
    denom = _EE_M * (_EE_A1 + 3*_EE_A2*t2 + t6*(7*_EE_A3 + 9*_EE_A4*t2))
    cos_t = np.cos(theta)
    with np.errstate(divide='ignore', invalid='ignore'):
        lon = xg * denom / (cos_t + 1e-12)
    lat = np.arcsin(np.clip(2.0 * np.sin(theta) / np.sqrt(3.0), -1.0, 1.0))
    valid = np.abs(lat) <= np.pi/2 + 1e-4
    lon = np.clip(lon, -np.pi, np.pi)
    return lon.astype(np.float32), lat.astype(np.float32), valid


def _grid_orthographic(W, H, center_lat=20.0, center_lon=0.0, **_):
    lat0 = np.radians(center_lat)
    lon0 = np.radians(center_lon)
    x = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    y = np.linspace(1.0, -1.0, H, dtype=np.float32)
    xg, yg = np.meshgrid(x, y)
    rho = np.sqrt(xg*xg + yg*yg)
    valid = rho <= 1.0
    rho_c = np.clip(rho, 0.0, 1.0)
    cc = np.arcsin(rho_c)
    sinc, cosc = np.sin(cc), np.cos(cc)
    safe = rho > 1e-6
    rho_safe = np.where(safe, rho, 1.0)
    lat = np.where(
        safe,
        np.arcsin(np.clip(cosc * np.sin(lat0) +
                          yg * sinc * np.cos(lat0) / rho_safe, -1.0, 1.0)),
        lat0)
    lon = np.where(
        safe,
        lon0 + np.arctan2(xg * sinc,
                          rho_safe * np.cos(lat0) * cosc -
                          yg * np.sin(lat0) * sinc),
        lon0)
    lon = (lon + np.pi) % (2*np.pi) - np.pi
    return lon.astype(np.float32), lat.astype(np.float32), valid


PROJECTIONS: Dict[str, Dict[str, Any]] = {
    "equirectangular": {
        "func": _grid_equirect, "aspect": 2.0,
        "desc": "Plate carrée — simple lon/lat grid (native format)",
    },
    "mercator": {
        "func": _grid_mercator, "aspect": 1.0,
        "desc": "Mercator — conformal, Web Mercator limits (±85.05°)",
    },
    "mollweide": {
        "func": _grid_mollweide, "aspect": 2.0,
        "desc": "Mollweide — equal-area pseudocylindrical",
    },
    "robinson": {
        "func": _grid_robinson, "aspect": 1.9716,
        "desc": "Robinson — compromise, aesthetically pleasing",
    },
    "lambert": {
        "func": _grid_lambert, "aspect": float(np.pi),
        "desc": "Lambert cylindrical equal-area",
    },
    "gall_peters": {
        "func": _grid_gall_peters, "aspect": float(np.pi / 2),
        "desc": "Gall–Peters — equal-area, 45° standard parallel",
    },
    "equal_earth": {
        "func": _grid_equal_earth, "aspect": 2.054,
        "desc": "Equal Earth — modern equal-area pseudocylindrical",
    },
    "orthographic": {
        "func": _grid_orthographic, "aspect": 1.0,
        "desc": "Orthographic — globe as seen from space",
    },
}


def precompute_reprojection(proj_name, W_src, H_src, out_w,
                            nearest=False, **proj_kwargs):
    entry = PROJECTIONS[proj_name]
    out_h = max(1, int(round(out_w / entry["aspect"])))
    lon_g, lat_g, valid = entry["func"](out_w, out_h, **proj_kwargs)
    x = np.mod((lon_g / (2*np.pi) + 0.5) * W_src, W_src)
    y = np.clip((0.5 - lat_g / np.pi) * H_src - 0.5, 0, H_src - 1)
    if nearest:
        xi = np.round(x).astype(np.int32) % W_src
        yi = np.clip(np.round(y).astype(np.int32), 0, H_src - 1)
        return dict(out_h=out_h, valid=valid, lon_g=lon_g, lat_g=lat_g,
                    nearest=True, xi=xi, yi=yi)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = (x0 + 1) % W_src
    y1 = np.minimum(y0 + 1, H_src - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    w00 = ((1 - fx) * (1 - fy)).astype(np.float32)
    w10 = (fx       * (1 - fy)).astype(np.float32)
    w01 = ((1 - fx) * fy      ).astype(np.float32)
    w11 = (fx       * fy      ).astype(np.float32)
    return dict(out_h=out_h, valid=valid, lon_g=lon_g, lat_g=lat_g,
                nearest=False,
                x0=x0, x1=x1, y0=y0, y1=y1,
                w00=w00, w10=w10, w01=w01, w11=w11)


def apply_reprojection(src, pre):
    if pre.get("nearest", False):
        out = src[pre["yi"], pre["xi"]]
    else:
        sf = src.astype(np.float32)
        x0, x1, y0, y1 = pre["x0"], pre["x1"], pre["y0"], pre["y1"]
        w00, w10 = pre["w00"], pre["w10"]
        w01, w11 = pre["w01"], pre["w11"]
        if src.ndim == 3:
            w00 = w00[..., None]; w10 = w10[..., None]
            w01 = w01[..., None]; w11 = w11[..., None]
        out = (sf[y0, x0] * w00 + sf[y0, x1] * w10 +
               sf[y1, x0] * w01 + sf[y1, x1] * w11)
        if src.dtype == np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        else:
            out = out.astype(src.dtype)
    if not pre["valid"].all():
        out[~pre["valid"]] = 0
    return out


def precompute_graticule(lon_g, lat_g, valid, spacing_deg):
    sp = np.radians(spacing_deg)
    lat_vals = np.arange(-np.pi/2 + sp, np.pi/2 - 1e-6, sp)
    lon_vals = np.arange(-np.pi,       np.pi - 1e-6, sp)
    masks = np.zeros(lon_g.shape, dtype=bool)
    labels = []

    def _crossings(d):
        prod_h = d[:, :-1] * d[:, 1:]
        prod_v = d[:-1, :] * d[1:, :]
        m = np.zeros_like(d, dtype=bool)
        m[:, :-1] |= prod_h < 0
        m[:, 1:]  |= prod_h < 0
        m[:-1, :] |= prod_v < 0
        m[1:, :]  |= prod_v < 0
        return m

    for v in lat_vals:
        m = _crossings(lat_g - v) & valid
        masks |= m
        if m.any():
            rr, cc = np.where(m)
            i = int(np.argmin(cc))
            labels.append((int(rr[i]), int(cc[i]),
                           f"{int(round(np.degrees(v)))}\u00b0"))
    for v in lon_vals:
        d = np.mod(lon_g - v + np.pi, 2*np.pi) - np.pi
        m = _crossings(d) & valid
        masks |= m
        if m.any():
            rr, cc = np.where(m)
            i = int(np.argmin(rr))
            labels.append((int(rr[i]), int(cc[i]),
                           f"{int(round(np.degrees(v)))}\u00b0"))
    return masks, labels


def overlay_graticule(pil_img, mask, labels,
                      line_color=(255, 255, 255), line_alpha=110):
    from PIL import ImageDraw, ImageFont
    if pil_img.mode not in ("RGB", "RGBA"):
        pil_img = pil_img.convert("RGB")
    arr = np.array(pil_img)
    a = line_alpha / 255.0
    rgb = np.array(line_color, dtype=np.float32)
    arr[mask] = (arr[mask].astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)
    out = Image.fromarray(arr)
    draw = ImageDraw.Draw(out)
    try:
        fsize = max(10, arr.shape[1] // 90)
        font = _font(FONT_REGULAR, fsize)
    except OSError:
        font = ImageFont.load_default()
    for r, cc, txt in labels:
        try:
            draw.text((cc + 3, r + 3), txt, font=font,
                      fill=(255, 255, 255, 255),
                      stroke_width=2, stroke_fill=(0, 0, 0, 200))
        except TypeError:
            draw.text((cc + 3, r + 3), txt, font=font,
                      fill=(255, 255, 255, 255))
    return out


def save_latlon_npz(path, proj_name, out_w, **proj_kwargs):
    entry = PROJECTIONS[proj_name]
    out_h = max(1, int(round(out_w / entry["aspect"])))
    lon_g, lat_g, valid = entry["func"](out_w, out_h, **proj_kwargs)
    np.savez(path, lon=lon_g, lat=lat_g, valid=valid,
             projection=np.array(proj_name),
             lon_units=np.array("radians"), lat_units=np.array("radians"))


def _font(path, size):
    from PIL import ImageFont
    for cand in (path, os.path.basename(path)):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


# ═══════════════════════════════════════════════════════════════════════
# THE PIPELINE
# ═══════════════════════════════════════════════════════════════════════

def generate_planet(cfg: PlanetConfig, progress: Progress) -> Dict[str, Any]:
    if cfg.output_glb and not _HAVE_TRIMESH:
        raise RuntimeError("GLB export needs the 'trimesh' package (pip install trimesh). "
                           "Install it or disable GLB export.")
    if cfg.dev_tuning_overrides:
        apply_tuning_overrides(cfg.dev_tuning_overrides)

    W, H = cfg.W, cfg.H
    seed = cfg.resolved_seed()
    climate_passes = int(cfg.climate_passes)
    if not (1 <= climate_passes <= 100):
        raise ValueError("climate_passes must be between 1 and 100")
    num_plates = cfg.num_plates
    tilt_deg = cfg.tilt_deg
    season = cfg.season
    land_fraction = cfg.land_fraction
    output_prefix = cfg.output_prefix

    if progress.enabled:
        print()
        print(c("  Generating planet", Color.BOLD, Color.BR_CYAN))
        print(c(f"  seed = {seed}", Color.GREY))
        if cfg.dev_mode:
            ov = len(get_tuning_overrides())
            print(c(f"  dev mode = ON ({ov} tuning override{'s' if ov != 1 else ''})", Color.YELLOW))
        print()

    rng = np.random.default_rng(seed)
    geo_ledger = None
    written = []
    binary_outputs = set()

    # ── Spherical grid ───────────────────────────────────────────────
    with progress.stage("Spherical grid"):
        lon = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=DTYPE)
        lat = (np.pi/2 - (np.arange(H) + 0.5) * (np.pi / H)).astype(DTYPE)
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        metric_rows = lon_metric(H, W, lat.astype(np.float64))
        grad_en = lambda a: gradient_east_north(a, metric_rows)

        cos_lat = np.cos(lat_grid); sin_lat = np.sin(lat_grid)
        cos_lon = np.cos(lon_grid); sin_lon = np.sin(lon_grid)

        px = cos_lat * cos_lon
        py = cos_lat * sin_lon
        pz = sin_lat

        east_x, east_y = -sin_lon, cos_lon
        north_x = -sin_lat * cos_lon
        north_y = -sin_lat * sin_lon
        north_z = cos_lat

        coriolis_f = (2 * OMEGA * sin_lat.astype(np.float64)).astype(DTYPE)

    noise_gen = VectorizedSimplexNoise(seed=seed)

    def fbm_array(x, y, z, freq, octaves, persistence, lacunarity, chunk_rows=CHUNK_ROWS):
        H_, W_ = x.shape
        out = np.empty((H_, W_), dtype=DTYPE)
        for row_start in range(0, H_, chunk_rows):
            row_end = min(row_start + chunk_rows, H_)
            xc, yc, zc = x[row_start:row_end], y[row_start:row_end], z[row_start:row_end]
            total = np.zeros_like(xc, dtype=DTYPE)
            amp, f, norm = 1.0, freq, 0.0
            for _ in range(octaves):
                total += noise_gen.noise3(xc * f, yc * f, zc * f) * amp
                norm += amp
                amp *= persistence
                f *= lacunarity
            out[row_start:row_end] = total / norm
        return out

    # ── Tectonic plates ──────────────────────────────────────────────
    with progress.stage("Tectonic plates"):
        import geotime

        def random_unit_vectors(n, rng):
            v = rng.standard_normal((n, 3))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            return v

        plate_seeds0 = random_unit_vectors(num_plates, rng)
        euler_poles = random_unit_vectors(num_plates, rng)
        angular_speeds = rng.uniform(0.4, 1.2, size=num_plates)
        plate_base = rng.uniform(-0.6, 0.6, size=num_plates)
        age_myr = cfg.geo_age_myr
        if age_myr is None or abs(age_myr) < 1e-9:
            plate_seeds = plate_seeds0
        else:
            plate_seeds = geotime.seeds_at(plate_seeds0, euler_poles, angular_speeds, age_myr)

        warp_fbm_fn = lambda x, y, z, f: fbm_array(x, y, z, f, 2, 0.5, 2.0)
        warp_xyz = geotime.compute_plate_warp(px, py, pz, warp_fbm_fn)
        plate_id = geotime.assign_plates(px, py, pz, plate_seeds, warp_xyz=warp_xyz, chunk_rows=CHUNK_ROWS)

        vel_x, vel_y, vel_z = geotime.plate_velocities(
            px, py, pz, plate_id, euler_poles, angular_speeds)

    # ── Boundary stress ──────────────────────────────────────────────
    with progress.stage("Boundary stress"):
        stress_smooth, _ = geotime.boundary_kinematics(
            plate_id, vel_x, vel_y, vel_z,
            east_x, east_y, north_x, north_y, north_z,
            crust_buoyancy=None,
            blur_radius=MOUNTAIN_BELT_BLUR_RADIUS,
            blur_passes=MOUNTAIN_BELT_BLUR_PASSES)

    # ── Geologic history & lithospheric evolution ────────────────────
    with progress.stage("Geologic history"):
        continent_fbm_fn = lambda x, y, z: fbm_array(
            x, y, z, CONTINENT_FREQ, CONTINENT_OCTAVES,
            CONTINENT_PERSISTENCE, CONTINENT_LACUNARITY)
        litho = geotime.evolve_lithosphere(
            plate_seeds0, euler_poles, angular_speeds, plate_base,
            age_myr, H, W, continent_fbm_fn, warp_fbm_fn,
            MOUNTAIN_BELT_BLUR_RADIUS, MOUNTAIN_BELT_BLUR_PASSES,
            reference_stress=stress_smooth,
            land_fraction=cfg.land_fraction)
        stress_smooth = litho["orogeny"]
        tectonic_delta = litho["tectonic_delta"]
        arc_potential = litho["arc_potential"]
        mat_disp = litho["mat_disp"]
        del litho

        if mat_disp is None:
            qx, qy, qz = px, py, pz
            mat_plate_id = plate_id
        else:
            qx = px + mat_disp[0]
            qy = py + mat_disp[1]
            qz = pz + mat_disp[2]
            inv_q = np.float32(1.0) / np.sqrt(qx * qx + qy * qy + qz * qz + np.float32(1e-12))
            qx, qy, qz = qx * inv_q, qy * inv_q, qz * inv_q
            mat_warp = geotime.compute_plate_warp(qx, qy, qz, warp_fbm_fn)
            mat_plate_id = geotime.assign_plates(
                qx, qy, qz, plate_seeds0, warp_xyz=mat_warp, chunk_rows=CHUNK_ROWS)
            del mat_warp, mat_disp
        del warp_xyz

    # ── Volcanism & hotspots ─────────────────────────────────────────
    with progress.stage("Volcanism & hotspots"):
        volcanic_field = np.zeros((H, W), dtype=DTYPE)
        hotspot_seeds = random_unit_vectors(NUM_HOTSPOTS, rng)
        for h in range(NUM_HOTSPOTS):
            p0 = hotspot_seeds[h]
            host_plate = int(np.argmax(plate_seeds @ p0))
            pole = euler_poles[host_plate]
            speed = angular_speeds[host_plate]
            for age in range(HOTSPOT_CHAIN_LENGTH):
                angle = age * HOTSPOT_STEP_ANGLE * np.sign(speed if speed != 0 else 1.0)
                point = rotate_vector(p0, pole, angle)
                amplitude = HOTSPOT_PEAK_HEIGHT * (HOTSPOT_AGE_DECAY ** age)
                pt0, pt1, pt2 = float(point[0]), float(point[1]), float(point[2])
                for row_start in range(0, H, CHUNK_ROWS):
                    row_end = min(row_start + CHUNK_ROWS, H)
                    px_c, py_c, pz_c = px[row_start:row_end], py[row_start:row_end], pz[row_start:row_end]
                    cos_dist = np.clip(pt0*px_c + pt1*py_c + pt2*pz_c, -1, 1)
                    ang_dist = np.arccos(cos_dist)
                    volcanic_field[row_start:row_end] += (amplitude * np.exp(-(ang_dist / HOTSPOT_RADIUS) ** 2)).astype(DTYPE)

        arc_stress = arc_potential if (arc_potential > 0).any() else np.maximum(stress_smooth, 0.0)
        arc_thresh = np.percentile(arc_stress, ARC_VOLCANO_PERCENTILE)
        arc_candidates = arc_stress > arc_thresh
        sparsity_roll = np.float32(0.5) + np.float32(0.9) * noise_gen.noise3(
            qx * np.float32(180.0), qy * np.float32(180.0), qz * np.float32(180.0))
        arc_mask = arc_candidates & (sparsity_roll > ARC_VOLCANO_SPARSITY)
        arc_norm = np.clip(arc_stress / (arc_stress.max() + 1e-9), 0, 1)
        arc_field = np.where(arc_mask, ARC_VOLCANO_WEIGHT * arc_norm, 0.0).astype(DTYPE)
        volcanic_field += gaussian_filter(arc_field, sigma=ARC_VOLCANO_BLUR_SIGMA, mode='wrap').astype(DTYPE) * ARC_VOLCANO_BLUR_SIGMA
        del arc_field
        volcanic_field = gaussian_filter(volcanic_field, sigma=0.8, mode='wrap').astype(DTYPE)
        del arc_stress, arc_potential, arc_candidates, arc_mask, sparsity_roll, arc_norm

    # ── Continental + detail noise ───────────────────────────────────
    with progress.stage("Continental noise"):
        continent_field = fbm_array(qx, qy, qz, CONTINENT_FREQ, CONTINENT_OCTAVES,
                                    CONTINENT_PERSISTENCE, CONTINENT_LACUNARITY)
        detail_field = fbm_array(qx, qy, qz, DETAIL_FREQ, DETAIL_OCTAVES,
                                 DETAIL_PERSISTENCE, DETAIL_LACUNARITY)
        del qx, qy, qz

    # ── Altitude assembly ────────────────────────────────────────────
    with progress.stage("Altitude assembly"):
        plate_base_field = (PLATE_BASE_WEIGHT * plate_base[mat_plate_id]).astype(DTYPE)
        # Smooth out the hard Voronoi plate step so plates blend gently
        plate_base_field = box_blur(plate_base_field, 18)

        altitude  = plate_base_field
        altitude += tectonic_delta
        altitude += MOUNTAIN_WEIGHT * np.maximum(  stress_smooth, 0)
        altitude -= RIFT_WEIGHT     * np.maximum(- stress_smooth, 0)
        altitude += CONTINENT_NOISE_WEIGHT * continent_field
        altitude += DETAIL_NOISE_WEIGHT * detail_field
        altitude += volcanic_field
        altitude  = box_blur(altitude, FINAL_SMOOTH_RADIUS)
        altitude_pre_erosion = altitude.copy()
        del plate_base_field, continent_field, detail_field, tectonic_delta, mat_plate_id

    # ── Thermal erosion ──────────────────────────────────────────────
    with progress.stage("Thermal erosion"):
        def thermal_erode(a, iterations, talus, rate):
            a = a.copy()
            for _ in range(iterations):
                ae = np.roll(a, -1, axis=1); aw = np.roll(a, 1, axis=1)
                an = shift_north(a);         asf = shift_south(a)
                excess = (np.maximum(a - ae - talus, 0) + np.maximum(a - aw - talus, 0) +
                          np.maximum(a - an - talus, 0) + np.maximum(a - asf - talus, 0))
                a = a - rate * 0.25 * excess
            return a

        altitude = thermal_erode(altitude, THERMAL_EROSION_ITERATIONS,
                                 THERMAL_TALUS_ANGLE, THERMAL_EROSION_RATE)

        sea_level  = float(np.percentile(altitude, 100 * (1 - land_fraction)))
        land_mask  = altitude > sea_level
        ocean_mask = ~land_mask

        land_alts = altitude[land_mask]
        max_land_alt = land_alts.max() if len(land_alts) else sea_level + 1.0
        alt_above_sea = np.maximum(altitude - sea_level, 0)
        alt_above_sea_norm = (alt_above_sea / (max_land_alt - sea_level + 1e-9)).astype(DTYPE)

    # ── Insolation ───────────────────────────────────────────────────
    with progress.stage("Insolation"):
        tilt = np.radians(tilt_deg)
        decl = {"summer_solstice": tilt, "winter_solstice": -tilt}.get(season, 0.0)

        def daily_insolation(lat_arr, decl):
            tan_decl = np.tan(decl) if abs(decl) > 1e-9 else 1e-12
            x = np.clip(-np.tan(lat_arr) * tan_decl, -1, 1)
            H_ang = np.arccos(x)
            return (H_ang * np.sin(lat_arr) * np.sin(decl) +
                    np.cos(lat_arr) * np.cos(decl) * np.sin(H_ang)) / np.pi

        insolation = daily_insolation(lat_grid.astype(np.float64), decl).astype(DTYPE)

    # ── Climate solve & precipitation (coupled) ──────────────────────
    with progress.stage("Climate solve (coupled)"):
        import climate

        climate_params = climate.ClimateParams(
            passes=climate_passes,
            omega=OMEGA,
            coriolis_min=CORIOLIS_MIN,
            cos_lat_min=COS_LAT_MIN,
            solar_constant=SOLAR_CONSTANT,
            olr_a=OLR_A,
            olr_b=OLR_B,
            ocean_albedo=OCEAN_ALBEDO,
            land_albedo=LAND_ALBEDO,
            ice_albedo=ICE_ALBEDO,
            ice_onset_c=ICE_ONSET_C,
            ice_transition_c=ICE_TRANSITION_C,
            climate_diffusivity=CLIMATE_DIFFUSIVITY,
            climate_pseudo_step=CLIMATE_PSEUDO_STEP,
            climate_inner_ebm_steps=CLIMATE_INNER_EBM_STEPS,
            lapse_rate_c_per_km=LAPSE_RATE_C_PER_KM,
            max_elev_km=MAX_ELEV_KM,
            temp_norm_min_c=TEMP_NORM_MIN_C,
            temp_norm_max_c=TEMP_NORM_MAX_C,
            advection_coupling_atmos=ADVECTION_COUPLING_ATMOS,
            advection_coupling_ocean=ADVECTION_COUPLING_OCEAN,
            eq_trade_band_deg=EQ_TRADE_BAND_DEG,
            eq_trade_blend_deg=EQ_TRADE_BLEND_DEG,
            trade_wind_speed=TRADE_WIND_SPEED,
            wind_base_zonal=WIND_BASE_ZONAL,
            wind_base_meridional=WIND_BASE_MERIDIONAL,
            wind_pressure_weight=WIND_PRESSURE_WEIGHT,
            wind_turbulence_amp=WIND_TURBULENCE_AMP,
            wind_noise_freq=WIND_NOISE_FREQ,
            wind_noise_octaves=WIND_NOISE_OCTAVES,
            wind_noise_persistence=WIND_NOISE_PERSISTENCE,
            wind_noise_lacunarity=WIND_NOISE_LACUNARITY,
            hemisphere_smooth_deg=HEMISPHERE_SMOOTH_DEG,
            pressure_coupling=PRESSURE_COUPLING,
            friction_turn_deg=FRICTION_TURN_DEG,
            friction_strength=FRICTION_STRENGTH,
            orographic_blocking=OROGRAPHIC_BLOCKING,
            orographic_deflection=OROGRAPHIC_DEFLECTION,
            wind_orographic_smooth_radius=WIND_OROGRAPHIC_SMOOTH_RADIUS,
            coast_smooth_sigma=10.0,
            air_density=AIR_DENSITY,
            wind_stress_cd=WIND_STRESS_CD,
            ekman_deflection_deg=EKMAN_DEFLECTION_DEG,
            stommel_friction_rad=STOMMEL_FRICTION_RAD,
            stommel_max_coarse_width=STOMMEL_MAX_COARSE_WIDTH,
            current_wind_coupling=CURRENT_WIND_COUPLING,
            current_gyre_coupling=CURRENT_GYRE_COUPLING,
            current_relax_iterations=CURRENT_RELAX_ITERATIONS,
        )
        climate_out = climate.run_climate(
            {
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
                "fbm_fn": fbm_array,
            },
            climate_params,
        )
        T_sea_level_c = climate_out["t_sea_level_c"]
        precipitation = climate_out["precipitation"]
        u, v = climate_out["wind_u"], climate_out["wind_v"]
        current_u, current_v = climate_out["current_u"], climate_out["current_v"]
        coast_prox = climate_out["coast_prox"]
        psi = climate_out["psi"]
        climate_diagnostics = climate_out["diagnostics"]
        del climate_out

    # ── Flow routing ─────────────────────────────────────────────────
    with progress.stage("Flow routing"):
        N = H * W
        rows2d, cols2d = np.indices((H, W), dtype=np.int32)
        cols_e = (cols2d + 1) % W
        cols_w = (cols2d - 1) % W
        half_ = W // 2
        rows_n = np.where(rows2d == 0, 0, rows2d - 1)
        sh_n = np.where(rows2d == 0, half_, 0)
        rows_s = np.where(rows2d == H - 1, H - 1, rows2d + 1)
        sh_s = np.where(rows2d == H - 1, half_, 0)
        cols_n, cols_ne, cols_nw = (cols2d + sh_n) % W, (cols_e + sh_n) % W, (cols_w + sh_n) % W
        cols_s, cols_se, cols_sw = (cols2d + sh_s) % W, (cols_e + sh_s) % W, (cols_w + sh_s) % W

        d_ew = (np.maximum(np.cos(lat.astype(np.float64)), COS_LAT_MIN) * (2 * np.pi / W))[:, None]
        d_ns = np.pi / H
        d_diag = np.sqrt(d_ew ** 2 + d_ns ** 2)
        directions = [
            (rows2d, cols_e, d_ew), (rows2d, cols_w, d_ew),
            (rows_n, cols_n, d_ns), (rows_s, cols_s, d_ns),
            (rows_n, cols_ne, d_diag), (rows_n, cols_nw, d_diag),
            (rows_s, cols_se, d_diag), (rows_s, cols_sw, d_diag),
        ]

        best_slope = np.zeros((H, W), dtype=np.float64)
        best_row = rows2d.copy()
        best_col = cols2d.copy()
        for rr, cc, dist in directions:
            slope = (altitude - altitude[rr, cc]) / dist
            better = slope > best_slope
            best_slope = np.where(better, slope, best_slope)
            best_row = np.where(better, rr, best_row).astype(np.int32)
            best_col = np.where(better, cc, best_col).astype(np.int32)

        target_2d = best_row * W + best_col
        flat_self = rows2d * W + cols2d
        target_2d[ocean_mask] = flat_self[ocean_mask]
        del best_slope, best_row, best_col, rows_n, rows_s, cols_e, cols_w, cols_n, cols_ne, cols_nw, cols_s, cols_se, cols_sw, sh_n, sh_s

        alt_flat = altitude.ravel()
        land_flat = land_mask.ravel()
        precip_flat = precipitation.ravel()
        target = target_2d.ravel()
        flat_ids = flat_self.ravel()
        del rows2d, cols2d, flat_self

        accum = (precip_flat * land_flat).astype(DTYPE)
        order = np.argsort(-alt_flat).astype(np.int32)
        tgt = target
        acc = accum
        for idx in order:
            t = tgt[idx]
            if t != idx:
                acc[t] += acc[idx]
        del order

        accum_2d = acc.reshape(H, W).astype(DTYPE)
        river_thresh = np.percentile(acc[land_flat], RIVER_PERCENTILE) if land_flat.any() else np.inf
        river_mask = land_mask & (accum_2d > river_thresh)

    # ── Lakes ────────────────────────────────────────────────────────
    with progress.stage("Lakes"):
        sink_mask_flat = land_flat & (tgt == flat_ids)
        sink_indices = np.flatnonzero(sink_mask_flat)
        lake_mask = np.zeros(N, dtype=bool)
        if len(sink_indices) > 0:
            sink_accum = acc[sink_indices]
            lake_accum_thresh = np.percentile(acc[land_flat], LAKE_MIN_ACCUM_PERCENTILE)
            qualifying = sink_indices[sink_accum > lake_accum_thresh]
            qualifying = qualifying[np.argsort(-acc[qualifying])][:MAX_LAKES]
            for seed_idx in qualifying:
                level = alt_flat[seed_idx] + LAKE_BASE_DEPTH + LAKE_ACCUM_SCALE * np.log1p(acc[seed_idx])
                visited = {int(seed_idx)}
                queue = deque([int(seed_idx)])
                touches_coast = False
                while queue and len(visited) < LAKE_MAX_CELLS:
                    cur = queue.popleft()
                    r, cc_ = divmod(cur, W)
                    nbs = [r*W + (cc_-1) % W, r*W + (cc_+1) % W]
                    if r > 0: nbs.append((r-1)*W + cc_)
                    if r < H-1: nbs.append((r+1)*W + cc_)
                    for nb in nbs:
                        if not land_flat[nb]:
                            touches_coast = True
                            continue
                        if nb not in visited and alt_flat[nb] <= level:
                            visited.add(nb)
                            queue.append(nb)
                    if touches_coast:
                        break
                if not touches_coast:
                    for i in visited:
                        lake_mask[i] = True
        lake_mask = lake_mask.reshape(H, W)
        river_mask = river_mask & ~lake_mask

    # ── Hydraulic erosion ────────────────────────────────────────────
    with progress.stage("Hydraulic erosion"):
        erosion_amount = HYDRAULIC_EROSION_STRENGTH * np.log1p(accum_2d) / np.log1p(accum_2d.max() + 1e-9)
        altitude = (altitude - erosion_amount * land_mask).astype(DTYPE)
        erosion_delta = altitude_pre_erosion - altitude

        sea_level  = float(np.percentile(altitude, 100 * (1 - land_fraction)))
        land_mask  = altitude > sea_level
        ocean_mask = ~land_mask
        lake_mask = lake_mask & land_mask
        river_mask = river_mask & land_mask

        land_alts = altitude[land_mask]
        max_land_alt = land_alts.max() if len(land_alts) else sea_level + 1.0
        alt_above_sea = np.maximum(altitude - sea_level, 0)
        alt_above_sea_norm = (alt_above_sea / (max_land_alt - sea_level + 1e-9)).astype(DTYPE)

    # ── Temperature (lapse) ──────────────────────────────────────────
    with progress.stage("Temperature (lapse)"):
        temperature_c, temperature = climate.apply_lapse_rate(
            T_sea_level_c, alt_above_sea_norm, land_mask, climate_params
        )
        del temperature_c

    # ── Biomes ───────────────────────────────────────────────────────
    with progress.stage("Biomes"):
        biome_img = np.zeros((H, W, 3), dtype=np.uint8)
        depth = np.clip((sea_level - altitude) / (sea_level - altitude.min() + 1e-9), 0, 1)
        biome_img[..., 0] = np.where(ocean_mask, (5  * (1 - depth)).astype(np.uint8), 0)
        biome_img[..., 1] = np.where(ocean_mask, (40 * (1 - depth)).astype(np.uint8), 0)
        biome_img[..., 2] = np.where(ocean_mask, (90 + 140 * (1 - depth)).astype(np.uint8), 0)

        land = land_mask
        T = temperature
        P = precipitation

        biome_img[land] = (230, 200, 130)
        m = land & (T < 0.15);                        biome_img[m] = (240, 240, 255)
        m = land & (T >= 0.15) & (T < 0.30);          biome_img[m] = (170, 170, 150)

        m = land & (T >= 0.30) & (T < 0.45)
        biome_img[m & (P >  0.4)] = ( 30,  80,  50)
        biome_img[m & (P <= 0.4)] = (140, 130, 110)

        m = land & (T >= 0.45) & (T < 0.65)
        biome_img[m & (P >  0.6)] = ( 30, 110,  70)
        biome_img[m & (P >  0.35) & (P <= 0.6)] = ( 70, 130,  60)
        biome_img[m & (P >  0.15) & (P <= 0.35)] = (150, 180,  80)
        biome_img[m & (P <= 0.15)] = (200, 180, 120)

        m = land & (T >= 0.65)
        biome_img[m & (P >  0.6)] = ( 20, 130,  40)
        biome_img[m & (P >  0.35) & (P <= 0.6)] = (180, 160,  70)
        biome_img[m & (P >  0.15) & (P <= 0.35)] = (200, 190, 100)

        biome_img[lake_mask] = (40, 110, 190)
        river_strength = np.clip(np.log1p(accum_2d) / np.log1p(accum_2d.max() + 1e-9), 0, 1)
        river_color = np.array([30, 90, 170])
        blend = (river_strength[..., None] * 0.6 + 0.4)
        biome_img[river_mask] = (biome_img[river_mask] * (1 - blend[river_mask]) +
                                 river_color * blend[river_mask]).astype(np.uint8)

    # ── Render outputs ───────────────────────────────────────────────
    with progress.stage("Render outputs"):
        p = output_prefix

        def emit(path):
            written.append(path)

        if cfg.output_land_mask:
            lm_path = f"{p}_00_land_mask.png"
            Image.fromarray(np.where(land_mask, 255, 0).astype(np.uint8)).save(lm_path)
            emit(lm_path)
            binary_outputs.add(lm_path)

        if cfg.output_ocean_mask:
            om_path = f"{p}_00_ocean_mask.png"
            Image.fromarray(np.where(ocean_mask, 255, 0).astype(np.uint8)).save(om_path)
            emit(om_path)
            binary_outputs.add(om_path)

        save_gray(altitude, f"{p}_01_altitude.png"); emit(f"{p}_01_altitude.png")

        plate_colors = rng.integers(60, 240, size=(num_plates, 3)).astype(np.uint8)
        Image.fromarray(plate_colors[plate_id]).save(f"{p}_02_plates.png")
        emit(f"{p}_02_plates.png")

        vel_east  = vel_x*east_x + vel_y*east_y
        vel_north = vel_x*north_x + vel_y*north_y + vel_z*north_z
        save_vector_field(vel_east, vel_north, f"{p}_03_plate_motion.png")
        emit(f"{p}_03_plate_motion.png")
        del vel_x, vel_y, vel_z, vel_east, vel_north

        save_gray(insolation, f"{p}_04_light.png"); emit(f"{p}_04_light.png")
        save_vector_field(u, v, f"{p}_05_winds.png"); emit(f"{p}_05_winds.png")
        save_gray(temperature,   f"{p}_06_temperature.png"); emit(f"{p}_06_temperature.png")
        save_gray(precipitation, f"{p}_07_precipitation.png"); emit(f"{p}_07_precipitation.png")
        Image.fromarray(biome_img).save(f"{p}_08_biomes.png"); emit(f"{p}_08_biomes.png")

        alt_norm = (altitude - altitude.min()) / (altitude.max() - altitude.min() + 1e-9)
        shade = 0.65 + 0.35 * alt_norm
        combined = np.clip(biome_img.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
        Image.fromarray(combined).save(f"{p}_09_combined.png"); emit(f"{p}_09_combined.png")

        save_gray(erosion_delta, f"{p}_10_erosion.png"); emit(f"{p}_10_erosion.png")

        hydro_img = np.zeros((H, W, 3), dtype=np.uint8)
        hydro_img[ocean_mask] = (15, 25, 60)
        hydro_img[land_mask] = (60, 55, 45)
        hydro_img[river_mask] = (60, 140, 230)
        hydro_img[lake_mask] = (40, 110, 190)
        Image.fromarray(hydro_img).save(f"{p}_11_hydrology.png"); emit(f"{p}_11_hydrology.png")

        save_vector_field(current_u, current_v, f"{p}_12_currents.png", mask=ocean_mask)
        emit(f"{p}_12_currents.png")

        volcanic_display = np.clip(volcanic_field, 0, None)
        volcanic_display = (volcanic_display / (volcanic_display.max() + 1e-9)) ** 0.4
        Image.fromarray((volcanic_display * 255).astype(np.uint8)).save(f"{p}_13_volcanism.png")
        emit(f"{p}_13_volcanism.png")

    # ── GLB export (optional) ────────────────────────────────────────
    if cfg.output_glb:
        with progress.stage("GLB export"):
            depth_norm = np.clip((sea_level - altitude) / (sea_level - altitude.min() + 1e-9), 0, 1)
            relief_norm = np.where(land_mask, alt_above_sea_norm, -depth_norm).astype(DTYPE)
            glb_path = f"{output_prefix}.glb"
            export_glb(relief_norm, combined, glb_path,
                       lon_segments=cfg.glb_lon_segments,
                       lat_segments=cfg.glb_lat_segments,
                       relief_scale=cfg.glb_relief_scale)
            written.append(glb_path)
            del depth_norm, relief_norm
    else:
        progress.skip()

    # ── Mineral resources (optional) ─────────────────────────────────
    resource_layers = []
    if cfg.gen_resources:
        with progress.stage("Mineral resources"):
            _smooth_alt_for_slope = box_blur(altitude, 8)
            _ge, _gn = grad_en(_smooth_alt_for_slope)
            slope_smooth = np.sqrt(_ge**2 + _gn**2)
            del _smooth_alt_for_slope, _ge, _gn

            slope_flat   = norm01(slope_smooth)
            flatness     = (1.0 - slope_flat).astype(DTYPE)
            convergent   = np.clip(stress_smooth, 0, None).astype(DTYPE)
            volcanic_pos = norm01(np.clip(volcanic_field, 0, None))
            accum_log    = norm01(np.log1p(accum_2d))
            erosion_pos  = norm01(np.clip(erosion_delta, 0, None))
            coast_norm   = norm01(coast_prox)
            stable_int   = norm01(-np.abs(stress_smooth))
            low_elev     = (1.0 - alt_above_sea_norm).astype(DTYPE)
            del slope_smooth

            p = output_prefix

            gold_vein   = norm01(convergent * (0.5 + 0.5 * volcanic_pos))
            gold_placer = norm01(accum_log * erosion_pos)
            gold_score  = np.clip(0.70 * gold_vein + 0.55 * gold_placer, 0, 1) * land_mask
            gold_deposits = pick_deposits(gold_score, land_mask, 99.0)
            save_gray(gold_score, f"{p}_15_gold.png"); written.append(f"{p}_15_gold.png")
            del gold_placer, gold_vein, gold_score

            silver_score = np.clip(0.85 * norm01(convergent) + 0.35 * volcanic_pos, 0, 1) * land_mask
            silver_deposits = pick_deposits(silver_score, land_mask, 97.0)
            save_gray(silver_score, f"{p}_16_silver.png"); written.append(f"{p}_16_silver.png")
            del silver_score

            platinum_score = (volcanic_pos * (0.4 + 0.6 * stable_int)).astype(DTYPE) * land_mask
            platinum_deposits = pick_deposits(platinum_score, land_mask, 99.5)
            save_gray(platinum_score, f"{p}_17_platinum.png"); written.append(f"{p}_17_platinum.png")
            del platinum_score

            iron_bif      = flatness * stable_int * land_mask
            iron_magmatic = 0.60 * volcanic_pos * land_mask
            iron_score    = np.clip(iron_bif + iron_magmatic, 0, 1) * land_mask
            iron_deposits = pick_deposits(iron_score, land_mask, 95.0)
            save_gray(iron_score, f"{p}_18_iron.png"); written.append(f"{p}_18_iron.png")
            del iron_bif, iron_magmatic, iron_score

            temp_band  = np.clip(1.0 - np.abs(temperature - 0.45) * 2.2, 0, 1).astype(DTYPE)
            coal_score = (temp_band * norm01(precipitation) * flatness * low_elev) * land_mask
            coal_deposits = pick_deposits(coal_score, land_mask, 97.0)
            save_gray(coal_score, f"{p}_19_coal.png"); written.append(f"{p}_19_coal.png")
            del temp_band, coal_score

            oil_onshore  = coast_norm * flatness * stable_int * land_mask
            oil_offshore = coast_norm * flatness * ocean_mask * 0.70
            oil_score    = np.clip(oil_onshore + oil_offshore, 0, 1)
            any_surface  = ocean_mask | land_mask
            oil_deposits = pick_deposits(oil_score, any_surface, 97.0)
            save_gray(oil_score, f"{p}_20_oil_gas.png"); written.append(f"{p}_20_oil_gas.png")
            del oil_onshore, oil_offshore, oil_score

            tropical = np.clip((temperature - 0.65) / 0.35, 0, 1).astype(DTYPE)
            wet      = np.clip((precipitation - 0.6) / 0.4, 0, 1).astype(DTYPE)
            bauxite_score = (tropical * wet * flatness) * land_mask
            bauxite_deposits = pick_deposits(bauxite_score, land_mask, 96.0)
            save_gray(bauxite_score, f"{p}_21_bauxite.png"); written.append(f"{p}_21_bauxite.png")
            del tropical, wet, bauxite_score

            resource_layers = [
                ("Gold",     (255, 200,  40), gold_deposits),
                ("Silver",   (200, 200, 215), silver_deposits),
                ("Platinum", (215, 220, 235), platinum_deposits),
                ("Iron",     (185,  75,  50), iron_deposits),
                ("Coal",     ( 55,  50,  50), coal_deposits),
                ("Oil/Gas",  ( 95,  65,  35), oil_deposits),
                ("Bauxite",  (230, 130,  65), bauxite_deposits),
            ]
            del slope_flat, flatness, convergent, volcanic_pos, accum_log
            del erosion_pos, coast_norm, stable_int, low_elev

        with progress.stage("Resource overlay"):
            resource_img = (combined.astype(np.float32) * 0.55).astype(np.uint8)
            for _name, _color, _mask in resource_layers:
                resource_img[_mask] = _color
            add_resource_legend(resource_img,
                                [(n, col) for n, col, _ in resource_layers],
                                f"{output_prefix}_22_resources.png")
            written.append(f"{output_prefix}_22_resources.png")
    else:
        progress.skip()
        progress.skip()

    # ── Tameable animals (optional; lives in fauna.py) ───────────────
    fauna_centers = []
    if cfg.gen_fauna:
        with progress.stage("Tameable fauna"):
            import fauna
            biome_id = fauna.classify_biomes(land_mask, temperature, precipitation)
            river_near = np.clip(box_blur(river_mask.astype(DTYPE), 4) * 9.0, 0, 1)
            fauna_layers, fauna_centers = fauna.place_domesticates(
                seed, px, py, pz, biome_id, temperature, alt_above_sea_norm, river_near,
                np.clip(coast_prox, 0, 1), land_mask)
            if fauna_layers:
                fauna_img = fauna.render_overlay(biome_img, fauna_layers, fauna_centers)
                add_resource_legend(fauna_img, [(n, col) for n, col, _ in fauna_layers],
                                    f"{output_prefix}_26_fauna.png", title="Tameable animals")
                written.append(f"{output_prefix}_26_fauna.png")
                fj = f"{output_prefix}_fauna.json"
                with open(fj, "w") as f:
                    json.dump(dict(seed=int(seed), centers=fauna_centers), f, indent=1)
                written.append(fj)
                resource_layers = list(resource_layers) + fauna_layers
            del biome_id, river_near
    else:
        progress.skip()

    # ── Geopolitical agent-based layer (optional; lives in geopolitics.py) ──
    if cfg.enable_geopolitics:
        import types
        import geopolitics
        _ctx = types.SimpleNamespace(
            W=W, H=H, px=px, py=py, pz=pz, rng=rng, seed=seed, output_prefix=output_prefix,
            written=written, land_mask=land_mask, ocean_mask=ocean_mask, temperature=temperature,
            precipitation=precipitation, alt_above_sea_norm=alt_above_sea_norm,
            river_mask=river_mask, coast_prox=coast_prox, resource_layers=resource_layers)
        geo_ledger = geopolitics.run_geopolitics_stage(cfg, progress, _ctx)
    else:
        progress.skip()
        progress.skip()
        progress.skip()

    # ── Civil-time diurnal cycle & prognostic weather (optional) ─────
    diurnal_n = cfg.diurnal_frames
    run_weather = (cfg.enable_weather or cfg.civil_date is not None
                   or cfg.civil_hour is not None or diurnal_n > 0)
    diurnal_pngs = []

    if run_weather:
        with progress.stage("Diurnal weather"):
            import diurnal_weather as dw
            doy = dw.parse_day_of_year(cfg.civil_date)
            target_hour = 12.0 if cfg.civil_hour is None else float(cfg.civil_hour)

            atm_w = W if cfg.weather_width <= 0 else min(W, int(cfg.weather_width))
            solver = dw.DiurnalWeatherSolver(
                alt_above_sea_norm, land_mask, temperature, precipitation,
                u, v, max_elev_km=MAX_ELEV_KM, axial_tilt_deg=tilt_deg, atm_w=atm_w
            )

            spinup_steps = max(1, int(round(max(0.0, float(cfg.weather_spinup_hours)) * 4.0)))
            cloud_frac = np.zeros((solver.atm_h, solver.atm_w), dtype=np.float32)
            for step_i in range(spinup_steps):
                h_sim = (target_hour - (spinup_steps - step_i) * 0.25) % 24.0
                cloud_frac = solver.step(doy, h_sim, dt=900.0)

            cloud_hi_u8 = np.asarray(
                Image.fromarray((cloud_frac * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR)
            )
            cloud_path = f"{output_prefix}_23_clouds.png"
            Image.fromarray(cloud_hi_u8).save(cloud_path)
            written.append(cloud_path)
            del cloud_hi_u8

            if diurnal_n > 0:
                substeps_per_frame = max(1, int(round(96 / diurnal_n)))
                for f_idx in range(diurnal_n):
                    h_frame = (target_hour + f_idx * (24.0 / diurnal_n)) % 24.0
                    for s_i in range(substeps_per_frame):
                        cloud_frac = solver.step(doy, (h_frame + s_i * 0.25) % 24.0, dt=900.0)
                    sat_rgb = dw.render_satellite_frame(
                        combined, alt_above_sea_norm, doy, h_frame, cloud_frac,
                        max_elev_km=MAX_ELEV_KM, axial_tilt_deg=tilt_deg
                    )
                    frame_path = f"{output_prefix}_24_diurnal_{f_idx:02d}.png"
                    Image.fromarray(sat_rgb).save(frame_path)
                    written.append(frame_path)
                    diurnal_pngs.append(frame_path)
                    del sat_rgb
            else:
                sat_rgb = dw.render_satellite_frame(
                    combined, alt_above_sea_norm, doy, target_hour, cloud_frac,
                    max_elev_km=MAX_ELEV_KM, axial_tilt_deg=tilt_deg
                )
                sat_path = f"{output_prefix}_24_satellite.png"
                Image.fromarray(sat_rgb).save(sat_path)
                written.append(sat_path)
                del sat_rgb
    else:
        progress.skip()

    # ── Free heavy physics arrays before reprojection ────────────────
    import gc
    del (altitude, altitude_pre_erosion, alt_above_sea, alt_above_sea_norm, alt_norm, shade,
         plate_id, px, py, pz, east_x, east_y, north_x, north_y, north_z,
         cos_lat, sin_lat, cos_lon, sin_lon, lon_grid, lat_grid, coriolis_f,
         temperature, T_sea_level_c, precipitation, insolation,
         u, v, current_u, current_v, psi,
         erosion_amount, erosion_delta, volcanic_field, stress_smooth,
         accum_2d, accum, target_2d, target, alt_flat, land_flat, precip_flat, flat_ids,
         coast_prox, river_mask, lake_mask, land_mask, ocean_mask,
         biome_img, combined, hydro_img, volcanic_display, depth, river_strength, blend)
    if not cfg.dev_skip_gc:
        gc.collect()

    # ── Projection args ──────────────────────────────────────────────
    proj_kwargs: Dict[str, Any] = {}
    if cfg.projection == "orthographic":
        proj_kwargs["center_lat"] = cfg.ortho_center_lat
        proj_kwargs["center_lon"] = cfg.ortho_center_lon

    # ── Reprojection / graticule ─────────────────────────────────────
    needs_reprojection = (cfg.projection != "equirectangular")
    needs_graticule    = (cfg.graticule_deg > 0)

    if needs_reprojection or needs_graticule:
        stage_name = (f"Reproject → {cfg.projection}" if needs_reprojection
                      else f"Graticule ({cfg.graticule_deg:g}\u00b0)")
        with progress.stage(stage_name):
            if needs_reprojection:
                pre_bilinear = precompute_reprojection(
                    cfg.projection, W, H, W, nearest=False, **proj_kwargs)
                pre_nearest = (precompute_reprojection(
                    cfg.projection, W, H, W, nearest=True, **proj_kwargs)
                               if binary_outputs else None)
                lon_g = pre_bilinear["lon_g"]
                lat_g = pre_bilinear["lat_g"]
                valid = pre_bilinear["valid"]
            else:
                pre_bilinear = pre_nearest = None
                lon_g, lat_g, valid = _grid_equirect(W, H)

            if needs_graticule:
                grat_mask, grat_labels = precompute_graticule(
                    lon_g, lat_g, valid, cfg.graticule_deg)
            else:
                grat_mask = grat_labels = None

            for path in list(written):
                if not os.path.isfile(path) or not path.lower().endswith(".png"):
                    continue
                is_binary = path in binary_outputs
                if needs_reprojection:
                    img = np.array(Image.open(path))
                    pre_use = (pre_nearest if (is_binary and pre_nearest is not None)
                               else pre_bilinear)
                    out = apply_reprojection(img, pre_use)
                    out_img = Image.fromarray(out)
                else:
                    out_img = Image.open(path)
                if grat_mask is not None:
                    out_img = overlay_graticule(out_img, grat_mask, grat_labels)
                out_img.save(path)

            del lon_g, lat_g, valid
    else:
        progress.skip()

    # ── Lat/lon grid output ──────────────────────────────────────────
    if cfg.output_latlon:
        with progress.stage("Lat/lon grid"):
            latlon_path = f"{output_prefix}_latlon.npz"
            save_latlon_npz(latlon_path, cfg.projection, W, **proj_kwargs)
            written.append(latlon_path)
    else:
        progress.skip()

    # ── Polished map ─────────────────────────────────────────────────
    if cfg.gen_polished:
        with progress.stage("Polished map"):
            combined_path = f"{output_prefix}_09_combined.png"
            combined_proj = np.array(Image.open(combined_path))
            out_path = f"{output_prefix}_14_polished_map.png"
            make_polished_map(combined_proj, out_path, projection=cfg.projection)
            written.append(out_path)
    else:
        progress.skip()

    if diurnal_pngs:
        gif_frames = []
        for fp in diurnal_pngs:
            im = Image.open(fp)
            scale = min(1.0, 1200.0 / max(im.width, im.height))
            if scale < 1.0:
                im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
            gif_frames.append(im.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
        gif_path = f"{output_prefix}_diurnal.gif"
        gif_frames[0].save(
            gif_path, save_all=True, append_images=gif_frames[1:],
            duration=120, loop=0, optimize=True
        )
        written.append(gif_path)

    if cfg.dev_dump_config:
        cfg_path = f"{output_prefix}_config.json"
        with open(cfg_path, "w") as f:
            f.write(cfg.to_json())
        written.append(cfg_path)

    progress.finish()
    return {
        "seed": seed,
        "geo_ledger": geo_ledger,
        "climate_diagnostics": climate_diagnostics,
        "geologic_age_myr": age_myr,
        "fauna_centers": fauna_centers,
        "runtime": progress.timings,
        "written": written,
        "W": W, "H": H,
        "projection": cfg.projection,
    }


# ═══════════════════════════════════════════════════════════════════════
# POLISHED MAP RENDERER
# ═══════════════════════════════════════════════════════════════════════

def make_polished_map(combined_rgb, path, projection="equirectangular"):
    from PIL import ImageDraw, ImageFont
    import math

    base = Image.fromarray(combined_rgb).convert("RGBA")
    Wp, Hp = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    s = max(1.0, Wp / 1024.0)
    font_size, title_size = int(13*s), int(15*s)
    try:
        font = _font(FONT_REGULAR, font_size)
        font_bold = _font(FONT_BOLD, title_size)
    except OSError:
        font = ImageFont.load_default()
        font_bold = font

    pad, swatch, line_h = int(10*s), int(14*s), int(18*s)

    legend_entries = [
        ("Ice",                  (240, 240, 255)),
        ("Tundra",               (170, 170, 150)),
        ("Boreal forest",        ( 30,  80,  50)),
        ("Cold desert",          (140, 130, 110)),
        ("Temperate rainforest", ( 30, 110,  70)),
        ("Temperate forest",     ( 70, 130,  60)),
        ("Grassland",            (150, 180,  80)),
        ("Temperate desert",     (200, 180, 120)),
        ("Tropical rainforest",  ( 20, 130,  40)),
        ("Savanna",              (180, 160,  70)),
        ("Tropical grassland",   (200, 190, 100)),
        ("Hot desert",           (230, 200, 130)),
        ("Ocean",                (  3,  20, 160)),
        ("Lake",                 ( 40, 110, 190)),
        ("River",                ( 30,  90, 170)),
    ]

    label_w = max(draw.textlength(t, font=font) for t, _ in legend_entries)
    panel_w = int(pad*3 + swatch + label_w)
    panel_h = int(pad*2 + title_size + 6 + line_h*len(legend_entries))
    px0, py0 = pad, Hp - panel_h - pad
    draw.rounded_rectangle([px0, py0, px0+panel_w, py0+panel_h],
                           radius=int(8*s), fill=(15, 15, 20, 190))

    ty = py0 + pad
    draw.text((px0+pad, ty), "Biomes", font=font_bold, fill=(255, 255, 255, 255))
    ty += title_size + 8
    for label, color in legend_entries:
        draw.rectangle([px0+pad, ty, px0+pad+swatch, ty+swatch],
                       fill=(*color, 255), outline=(255, 255, 255, 120))
        draw.text((px0+pad*2+swatch, ty-int(2*s)), label, font=font, fill=(235, 235, 235, 255))
        ty += line_h

    km_per_px = MAP_CIRCUMFERENCE_KM / Wp
    target_km = 0.12 * MAP_CIRCUMFERENCE_KM
    magnitude = 10 ** math.floor(math.log10(target_km))
    scale_km = next((m*magnitude for m in (1, 2, 5, 10) if m*magnitude >= target_km),
                    10*magnitude)
    bar_px = scale_km / km_per_px

    bar_h = int(6*s)
    label = f"{int(scale_km):,} km"

    if projection == "equirectangular":
        caveat = "equatorial scale — shrinks toward the poles"
    elif projection == "mercator":
        caveat = "equatorial scale — expands toward the poles"
    elif projection == "orthographic":
        caveat = "globe view — scale varies across the disc"
    else:
        caveat = f"{projection} projection — scale varies across the map"

    label_h = int(font_size*1.3)
    caveat_h = int(font_size*1.3)

    sb_w = int(bar_px + pad*2)
    sb_w = max(sb_w, int(draw.textlength(caveat, font=font)) + pad*2)
    sb_h = int(pad*2 + bar_h + 4*s + label_h + caveat_h)
    sx0 = Wp - sb_w - pad
    sy0 = Hp - sb_h - pad
    draw.rounded_rectangle([sx0, sy0, sx0+sb_w, sy0+sb_h], radius=int(8*s), fill=(15, 15, 20, 190))

    bar_x0 = sx0 + (sb_w - bar_px) / 2
    bar_y0 = sy0 + pad
    draw.rectangle([bar_x0, bar_y0, bar_x0+bar_px, bar_y0+bar_h], fill=(255, 255, 255, 230))
    for frac in (0.0, 0.5, 1.0):
        tx = bar_x0 + bar_px*frac
        draw.line([tx, bar_y0-int(3*s), tx, bar_y0+bar_h+int(3*s)],
                  fill=(255, 255, 255, 230), width=max(1, int(s)))

    lw = draw.textlength(label, font=font)
    draw.text((sx0 + sb_w/2 - lw/2, bar_y0+bar_h+int(4*s)), label, font=font, fill=(235, 235, 235, 255))
    cw = draw.textlength(caveat, font=font)
    draw.text((sx0 + sb_w/2 - cw/2, bar_y0+bar_h+int(4*s)+label_h), caveat, font=font, fill=(180, 180, 185, 255))

    Image.alpha_composite(base, overlay).convert("RGB").save(path)


def add_resource_legend(img_rgb, entries, path, title="Mineral resources"):
    from PIL import ImageDraw, ImageFont
    base = Image.fromarray(img_rgb).convert("RGBA")
    Wp, Hp = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    s = max(1.0, Wp / 1024.0) * 1.4
    font_size, title_size = int(13 * s), int(15 * s)
    try:
        font = _font(FONT_REGULAR, font_size)
        font_bold = _font(FONT_BOLD, title_size)
    except OSError:
        font = ImageFont.load_default()
        font_bold = font

    pad, swatch, line_h = int(14 * s), int(16 * s), int(22 * s)
    label_w = max(draw.textlength(t, font=font) for t, _ in entries)
    panel_w = int(pad * 3 + swatch + label_w)
    panel_h = int(pad * 2 + title_size + 6 + line_h * len(entries))

    px0, py0 = Wp - panel_w - pad, pad
    draw.rounded_rectangle([px0, py0, px0 + panel_w, py0 + panel_h],
                           radius=int(8 * s), fill=(15, 15, 20, 215))

    ty = py0 + pad
    draw.text((px0 + pad, ty), title,
              font=font_bold, fill=(255, 255, 255, 255))
    ty += title_size + 8
    for label, color in entries:
        draw.rectangle([px0 + pad, ty, px0 + pad + swatch, ty + swatch],
                       fill=(*color, 255), outline=(255, 255, 255, 130))
        draw.text((px0 + pad * 2 + swatch, ty - int(2 * s)),
                  label, font=font, fill=(235, 235, 235, 255))
        ty += line_h

    Image.alpha_composite(base, overlay).convert("RGB").save(path)


# ═══════════════════════════════════════════════════════════════════════
# GLB (3D MESH) EXPORT
# ═══════════════════════════════════════════════════════════════════════

def export_glb(relief_norm, texture_rgb, out_path,
               lon_segments=360, lat_segments=180, relief_scale=0.045):
    H_src, W_src = relief_norm.shape
    n_lat, n_lon = lat_segments, lon_segments
    lat = np.linspace(np.pi/2, -np.pi/2, n_lat + 1)
    lon = np.linspace(-np.pi, np.pi, n_lon + 1)
    lat_g, lon_g = np.meshgrid(lat, lon, indexing='ij')

    fx = (lon_g + np.pi) / (2 * np.pi) * W_src
    fy = np.clip((np.pi/2 - lat_g) / np.pi * H_src - 0.5, 0, H_src - 1)
    x0 = np.floor(fx).astype(np.int32) % W_src
    x1 = (x0 + 1) % W_src
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, H_src - 1)
    y1 = np.clip(y0 + 1, 0, H_src - 1)
    tx = (fx - np.floor(fx)).astype(np.float32)
    ty = (fy - np.floor(fy)).astype(np.float32)
    r00, r10 = relief_norm[y0, x0], relief_norm[y0, x1]
    r01, r11 = relief_norm[y1, x0], relief_norm[y1, x1]
    relief = (r00*(1-tx)*(1-ty) + r10*tx*(1-ty) +
              r01*(1-tx)*ty + r11*tx*ty).astype(np.float32)

    relief[0, :] = relief[0, :].mean()
    relief[-1, :] = relief[-1, :].mean()
    radius = 1.0 + relief * relief_scale
    cos_lat, sin_lat = np.cos(lat_g), np.sin(lat_g)
    x = radius * cos_lat * np.cos(lon_g)
    y = radius * cos_lat * np.sin(lon_g)
    z = radius * sin_lat
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)

    u = (lon_g / (2*np.pi) + 0.5).reshape(-1).astype(np.float32)
    v = (0.5 - lat_g / np.pi).reshape(-1).astype(np.float32)
    uv = np.column_stack([u, v])

    ii = np.arange(n_lat)[:, None]
    jj = np.arange(n_lon)[None, :]
    a = (ii * (n_lon + 1) + jj).ravel()
    b = a + 1
    c = a + (n_lon + 1)
    d = c + 1
    faces = np.empty((n_lat * n_lon * 2, 3), dtype=np.int64)
    faces[0::2] = np.stack([a, c, b], axis=-1)
    faces[1::2] = np.stack([b, c, d], axis=-1)
    keep = np.ones(len(faces), dtype=bool)
    keep[0:2 * n_lon:2] = False
    keep[2 * n_lon * (n_lat - 1) + 1::2] = False
    faces = faces[keep]

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    tex_img = Image.fromarray(texture_rgb).convert("RGB")
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=tex_img, metallicFactor=0.0, roughnessFactor=0.95)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh.export(out_path)
    return out_path


# ═══════════════════════════════════════════════════════════════════════
# INTERACTIVE TUI
# ═══════════════════════════════════════════════════════════════════════

class PlanetTUI:
    """Menu-driven interactive front-end for the planet generator."""

    def __init__(self, cfg: Optional[PlanetConfig] = None):
        self.cfg = cfg or PlanetConfig()
        self.running = True

    # -- small input helpers --------------------------------------------
    def _prompt(self, label, default=None, cast=str, validator=None):
        suffix = f" [{default}]" if default is not None else ""
        while True:
            raw = input(f"  {label}{suffix}: ").strip()
            if raw == "" and default is not None:
                return default
            if raw == "":
                print(c("  ✗ value required", Color.RED)); continue
            try:
                v = cast(raw)
            except (ValueError, TypeError):
                print(c(f"  ✗ expected {cast.__name__}", Color.RED)); continue
            if validator and not validator(v):
                print(c("  ✗ invalid value", Color.RED)); continue
            return v

    def _yesno(self, label, default=True):
        d = "Y/n" if default else "y/N"
        raw = input(f"  {label} [{d}]: ").strip().lower()
        if raw == "":
            return default
        return raw in ("y", "yes")

    def _pause(self):
        try:
            input(c("  Press Enter to continue...", Color.GREY))
        except EOFError:
            pass

    # -- screens ---------------------------------------------------------
    def banner(self):
        print()
        print(c("╔══════════════════════════════════════════════════════════════╗", Color.BR_CYAN))
        print(c("║", Color.BR_CYAN) + c("            P R O C E D U R A L   P L A N E T               ", Color.BOLD, Color.WHITE) + c("║", Color.BR_CYAN))
        if self.cfg.dev_mode:
            print(c("║", Color.BR_CYAN) + c("              Generator  ·  TUI  ", Color.GREY) + c("[DEV MODE]", Color.BOLD, Color.YELLOW) + c("                  ", Color.GREY) + c("║", Color.BR_CYAN))
        else:
            print(c("║", Color.BR_CYAN) + c("                     Generator  ·  TUI                        ", Color.GREY) + c("║", Color.BR_CYAN))
        print(c("╚══════════════════════════════════════════════════════════════╝", Color.BR_CYAN))
        print()

    def show_config(self):
        print(c("  Current configuration", Color.BOLD))
        for line in self.cfg.summary_lines():
            print(line)
        print()

    def main_menu(self) -> str:
        print(c("  Main menu", Color.BOLD))
        print(f"   {c('[G]', Color.GREEN)} Generate planet with current settings")
        print(f"   {c('[E]', Color.CYAN)} Edit configuration")
        print(f"   {c('[P]', Color.CYAN)} Choose preset")
        if self.cfg.dev_mode:
            ov = len(get_tuning_overrides())
            tag = f" ({ov} overrides)" if ov else ""
            print(f"   {c('[D]', Color.YELLOW)} Developer workbench{c(tag, Color.GREY)}")
        else:
            print(f"   {c('[D]', Color.GREY)} Toggle developer mode (currently off)")
        print(f"   {c('[L]', Color.CYAN)} Load configuration from JSON")
        print(f"   {c('[S]', Color.CYAN)} Save configuration to JSON")
        print(f"   {c('[H]', Color.CYAN)} Help")
        print(f"   {c('[Q]', Color.RED)} Quit")
        print()
        try:
            return input(c("  > ", Color.BOLD)).strip().lower()
        except EOFError:
            return "q"

    def edit_menu(self):
        while True:
            clear_screen()
            self.banner()
            print(c("  Edit configuration", Color.BOLD, Color.CYAN))
            print()
            print(f"   1. Resolution (W x H)        : {self.cfg.W} x {self.cfg.H}")
            seed_disp = "(random)" if self.cfg.seed is None else str(self.cfg.seed)
            print(f"   2. Random seed               : {seed_disp}")
            print(f"   3. Number of tectonic plates : {self.cfg.num_plates}")
            print(f"   4. Axial tilt (degrees)      : {self.cfg.tilt_deg:g}")
            print(f"   5. Season                    : {self.cfg.season}")
            print(f"   6. Land fraction             : {self.cfg.land_fraction:.2f}")
            print(f"   7. Output prefix             : {self.cfg.output_prefix}")
            print(f"   8. Generate polished map     : {'yes' if self.cfg.gen_polished else 'no'}")
            print(f"   9. Generate mineral resources: {'yes' if self.cfg.gen_resources else 'no'}")
            print(f"  10. Map projection            : {self.cfg.projection}")
            gr_disp = ("off" if self.cfg.graticule_deg <= 0
                       else f"every {self.cfg.graticule_deg:g}\u00b0")
            print(f"  11. Lat/lon graticule         : {gr_disp}")
            print(f"  12. Write lat/lon .npz        : {'yes' if self.cfg.output_latlon else 'no'}")
            print(f"  13. Land mask output          : {'yes' if self.cfg.output_land_mask else 'no'}")
            print(f"  14. Ocean mask output         : {'yes' if self.cfg.output_ocean_mask else 'no'}")
            glb_disp = (f"yes ({self.cfg.glb_lon_segments}x{self.cfg.glb_lat_segments} segments, "
                        f"relief {self.cfg.glb_relief_scale:g})") if self.cfg.output_glb else "no"
            print(f"  15. GLB (3D mesh) export      : {glb_disp}")
            geo_disp = (f"yes ({self.cfg.geo_num_provinces} provinces, "
                        f"{self.cfg.geo_num_polities} polities, {self.cfg.geo_sim_years} yrs)"
                        if self.cfg.enable_geopolitics else "no")
            print(f"  16. Geopolitical simulation   : {geo_disp}")
            print(f"  17. Climate passes            : {self.cfg.climate_passes}")
            if self.cfg.timelapse_frames > 0:
                gt_disp = (f"time-lapse, {self.cfg.timelapse_frames} frames from "
                           f"{self.cfg.geo_age_myr or 0:g} Myr, step {self.cfg.timelapse_step_myr:g} Myr")
            elif self.cfg.geo_age_myr is not None:
                gt_disp = f"age {self.cfg.geo_age_myr:g} Myr"
            else:
                gt_disp = "off (the seed's present)"
            print(f"  18. Geologic time             : {gt_disp}")
            print(f"  19. Tameable animals          : {'yes' if self.cfg.gen_fauna else 'no'}")
            dev_state = c("ON", Color.YELLOW, Color.BOLD) if self.cfg.dev_mode else c("off", Color.GREY)
            print(f"  20. Developer mode            : {dev_state}")
            if self.cfg.dev_mode:
                dw_on = (self.cfg.enable_weather or self.cfg.diurnal_frames > 0
                         or self.cfg.civil_date is not None or self.cfg.civil_hour is not None)
                if dw_on:
                    w_lbl = "full W" if self.cfg.weather_width <= 0 else f"{self.cfg.weather_width}px"
                    dw_disp = (f"yes (date={self.cfg.civil_date or 'auto'}, "
                               f"hr={12.0 if self.cfg.civil_hour is None else self.cfg.civil_hour:g}, "
                               f"frames={self.cfg.diurnal_frames}, {w_lbl}, "
                               f"spinup={self.cfg.weather_spinup_hours:g}h)")
                else:
                    dw_disp = "no"
                print(f"  21. {c('[DEV]', Color.YELLOW)} Diurnal weather     : {dw_disp}")
                print(f"  22. {c('[DEV]', Color.YELLOW)} Open Developer Workbench")
                print(f"  23. Back to main menu")
            else:
                print(f"  21. Back to main menu")
            print()
            choice = input(c("  > ", Color.BOLD)).strip().lower()
            try:
                self._edit_choice(choice)
            except (EOFError, KeyboardInterrupt):
                return
            if self.cfg.dev_mode and choice in ("23", "b", "back", ""):
                return
            if not self.cfg.dev_mode and choice in ("21", "b", "back", ""):
                return

    def _edit_choice(self, choice):
        c_ = self.cfg
        if choice == "1":
            print(c("  Preset resolutions:", Color.GREY))
            for name, p in PRESETS.items():
                marker = " " if (p["W"], p["H"]) != (c_.W, c_.H) else c("●", Color.GREEN)
                print(f"    {marker} {name:<7} {p['W']:>5} x {p['H']:<5}  {c(p['description'], Color.GREY)}")
            print()
            w = self._prompt("Width  (pixels)", default=c_.W, cast=int,
                             validator=lambda v: (128 <= v <= 16384) if c_.dev_mode else (128 <= v <= 8192))
            h = self._prompt("Height (pixels)", default=c_.H, cast=int,
                             validator=lambda v: (64 <= v <= 8192) if c_.dev_mode else (64 <= v <= 4096))
            c_.W, c_.H = w, h
        elif choice == "2":
            raw = input(f"  Seed (blank = random) [{'' if c_.seed is None else c_.seed}]: ").strip()
            c_.seed = None if raw == "" else int(raw)
        elif choice == "3":
            c_.num_plates = self._prompt("Number of plates", default=c_.num_plates,
                                         cast=int, validator=lambda v: 2 <= v <= (120 if c_.dev_mode else 40))
        elif choice == "4":
            c_.tilt_deg = self._prompt("Axial tilt (0–90°)", default=c_.tilt_deg,
                                       cast=float, validator=lambda v: 0 <= v <= 90)
        elif choice == "5":
            print("    Options: equinox / summer_solstice / winter_solstice")
            s = self._prompt("Season", default=c_.season)
            if s in ("equinox", "summer_solstice", "winter_solstice"):
                c_.season = s
            else:
                print(c("  ✗ unknown season, leaving unchanged", Color.RED))
        elif choice == "6":
            c_.land_fraction = self._prompt("Land fraction (0.05–0.95)",
                                            default=c_.land_fraction, cast=float,
                                            validator=lambda v: 0.05 <= v <= 0.95)
        elif choice == "7":
            c_.output_prefix = self._prompt("Output prefix", default=c_.output_prefix)
        elif choice == "8":
            c_.gen_polished = self._yesno("Generate polished map?", default=c_.gen_polished)
        elif choice == "9":
            c_.gen_resources = self._yesno("Generate mineral resources?", default=c_.gen_resources)
        elif choice == "10":
            print("    Available projections:")
            for name, entry in PROJECTIONS.items():
                print(f"      {c(name, Color.CYAN):<20} {c(entry['desc'], Color.GREY)}")
            print()
            s = self._prompt("Projection", default=c_.projection)
            if s in PROJECTIONS:
                c_.projection = s
                if s == "orthographic":
                    c_.ortho_center_lat = self._prompt(
                        "Ortho center latitude", default=c_.ortho_center_lat,
                        cast=float, validator=lambda v: -90 <= v <= 90)
                    c_.ortho_center_lon = self._prompt(
                        "Ortho center longitude", default=c_.ortho_center_lon,
                        cast=float, validator=lambda v: -180 <= v <= 180)
            else:
                print(c("  ✗ unknown projection, leaving unchanged", Color.RED))
        elif choice == "11":
            c_.graticule_deg = self._prompt(
                "Graticule spacing in degrees (0=off)",
                default=c_.graticule_deg, cast=float,
                validator=lambda v: 0 <= v <= 90)
        elif choice == "12":
            c_.output_latlon = self._yesno("Write lat/lon .npz?", default=c_.output_latlon)
        elif choice == "13":
            c_.output_land_mask = self._yesno("Write land mask PNG?", default=c_.output_land_mask)
        elif choice == "14":
            c_.output_ocean_mask = self._yesno("Write ocean mask PNG?", default=c_.output_ocean_mask)
        elif choice == "15":
            c_.output_glb = self._yesno("Export a textured, elevation-displaced .glb mesh?",
                                        default=c_.output_glb)
            if c_.output_glb and not _HAVE_TRIMESH:
                print(c("  ! The 'trimesh' package isn't installed — generation will stop "
                        "immediately. Run: pip install trimesh", Color.YELLOW))
            if c_.output_glb:
                lon_seg = self._prompt("  Longitude segments", default=c_.glb_lon_segments,
                                       cast=int, validator=lambda v: 8 <= v <= 2000)
                lat_seg = self._prompt("  Latitude segments", default=c_.glb_lat_segments,
                                       cast=int, validator=lambda v: 4 <= v <= 1000)
                c_.glb_lon_segments, c_.glb_lat_segments = lon_seg, lat_seg
                c_.glb_relief_scale = self._prompt(
                    "  Peak relief (fraction of sphere radius)",
                    default=c_.glb_relief_scale, cast=float,
                    validator=lambda v: 0.0 < v <= 0.5)
        elif choice == "16":
            c_.enable_geopolitics = self._yesno(
                "Run the agent-based geopolitical simulation (polities, wars, trade, culture)?",
                default=c_.enable_geopolitics)
            if c_.enable_geopolitics:
                c_.geo_num_provinces = self._prompt(
                    "  Number of provinces", default=c_.geo_num_provinces,
                    cast=int, validator=lambda v: 4 <= v <= 4000)
                c_.geo_num_polities = self._prompt(
                    "  Number of starting polities", default=c_.geo_num_polities,
                    cast=int, validator=lambda v: 1 <= v <= 200)
                c_.geo_sim_years = self._prompt(
                    "  Simulated years of history", default=c_.geo_sim_years,
                    cast=int, validator=lambda v: 15 <= v <= 20000)
                c_.geo_years_per_turn = self._prompt(
                    "  Years per simulation turn", default=c_.geo_years_per_turn,
                    cast=int, validator=lambda v: 1 <= v <= 500)
        elif choice == "17":
            c_.climate_passes = self._prompt(
                "Climate passes (coupled temperature/wind/current iterations; 5 = default)",
                default=c_.climate_passes, cast=int, validator=lambda v: 1 <= v <= 100)
        elif choice == "18":
            print("    Geologic time shows this seed at another age, in million years")
            print("    (negative = the past, positive = the future; blank = off).")
            raw = input(f"  Age in Myr [{'' if c_.geo_age_myr is None else c_.geo_age_myr}]: ").strip()
            if raw != "":
                try:
                    c_.geo_age_myr = float(raw)
                except ValueError:
                    print(c("  ✗ expected a number", Color.RED))
            else:
                c_.geo_age_myr = None
            if self._yesno("Render a time-lapse (several frames + animated GIF)?",
                           default=c_.timelapse_frames > 0):
                c_.timelapse_frames = self._prompt("  Number of frames", default=c_.timelapse_frames or 8,
                                                   cast=int, validator=lambda v: 2 <= v <= 200)
                c_.timelapse_step_myr = self._prompt("  Myr between frames", default=c_.timelapse_step_myr,
                                                     cast=float, validator=lambda v: v != 0)
                if c_.geo_age_myr is None:
                    c_.geo_age_myr = 0.0
            else:
                c_.timelapse_frames = 0
        elif choice == "19":
            c_.gen_fauna = self._yesno("Seed tameable animals (horses, cattle, camels, ...) as a resource?",
                                       default=c_.gen_fauna)
        elif choice == "20":
            c_.dev_mode = not c_.dev_mode
            state = "enabled" if c_.dev_mode else "disabled"
            print(c(f"\n  ✓ Developer mode {state}", Color.YELLOW if c_.dev_mode else Color.GREY))
            time.sleep(0.5)
        elif choice == "21" and c_.dev_mode:
            self._edit_diurnal_weather()
        elif choice == "22" and c_.dev_mode:
            self.dev_menu()

    # -- developer mode screens -----------------------------------------
    def _edit_diurnal_weather(self):
        c_ = self.cfg
        clear_screen()
        self.banner()
        print(c("  [DEV] Diurnal Weather & Clouds", Color.BOLD, Color.YELLOW))
        print(c("  Configures diurnal_weather.py — runs after geopolitics/render.", Color.GREY))
        print()
        c_.enable_weather = self._yesno(
            "Enable prognostic diurnal weather & clouds?",
            default=c_.enable_weather)
        raw_date = input(
            f"  Calendar date MM-DD or DOY 1-365 (blank = auto) [{c_.civil_date or ''}]: "
        ).strip()
        if raw_date != "":
            c_.civil_date = raw_date
        else:
            c_.civil_date = None
        raw_hr = input(
            f"  Prime-meridian solar hour 0-24 (blank = 12.0) [{'' if c_.civil_hour is None else c_.civil_hour}]: "
        ).strip()
        if raw_hr == "":
            c_.civil_hour = None
        else:
            try:
                hr_val = float(raw_hr)
                if 0.0 <= hr_val <= 24.0:
                    c_.civil_hour = hr_val
                else:
                    print(c("  ✗ expected 0–24, leaving unchanged", Color.RED))
            except ValueError:
                print(c("  ✗ expected a number, leaving unchanged", Color.RED))
        c_.diurnal_frames = self._prompt(
            "  Diurnal timelapse frames across 24h (0 = single snapshot)",
            default=c_.diurnal_frames, cast=int,
            validator=lambda v: 0 <= v <= 200)
        c_.weather_width = self._prompt(
            "  Atmospheric solver width in px (0 = full map width W)",
            default=c_.weather_width, cast=int,
            validator=lambda v: v == 0 or 128 <= v <= 16384)
        c_.weather_spinup_hours = self._prompt(
            "  Spin-up duration in simulated hours before render",
            default=c_.weather_spinup_hours, cast=float,
            validator=lambda v: 0.0 <= v <= 720.0)
        print(c("\n  ✓ Diurnal weather settings updated", Color.GREEN))
        time.sleep(0.5)

    def _edit_tuning_group(self, group_name: str, keys: List[str]):
        g = globals()
        while True:
            clear_screen()
            self.banner()
            print(c(f"  [DEV] Tuning Constants — {group_name}", Color.BOLD, Color.YELLOW))
            print(c("  Enter a line number to edit, 'r' to reset group, or 'b' to go back.", Color.GREY))
            print()
            for i, k in enumerate(keys, 1):
                cur = g[k]
                default = _DEFAULT_TUNING[k]
                changed = cur != default
                mark = c("*", Color.YELLOW, Color.BOLD) if changed else " "
                val_str = c(f"{cur!r}", Color.YELLOW if changed else Color.WHITE)
                def_str = c(f"(default {default!r})", Color.GREY)
                print(f"  {i:2d}. {mark} {k:<30} = {val_str:<14} {def_str}")
            print()
            choice = input(c("  > ", Color.BOLD)).strip().lower()
            if choice in ("b", "back", ""):
                return
            if choice == "r":
                for k in keys:
                    g[k] = _DEFAULT_TUNING[k]
                self.cfg.dev_tuning_overrides = get_tuning_overrides() or None
                print(c("  ✓ Group reset to defaults", Color.GREEN))
                time.sleep(0.4)
                continue
            try:
                idx = int(choice) - 1
                if not (0 <= idx < len(keys)):
                    continue
            except ValueError:
                continue
            key = keys[idx]
            default = _DEFAULT_TUNING[key]
            target_type = type(default)
            raw = input(f"  New value for {key} [{g[key]!r}] (blank = keep, 'default' = reset): ").strip()
            if raw == "":
                continue
            if raw.lower() == "default":
                g[key] = default
            else:
                try:
                    g[key] = target_type(raw)
                except ValueError:
                    print(c(f"  ✗ expected {target_type.__name__}", Color.RED))
                    time.sleep(0.6)
                    continue
            self.cfg.dev_tuning_overrides = get_tuning_overrides() or None

    def _dev_set_any_constant(self):
        clear_screen()
        self.banner()
        print(c("  [DEV] Set Arbitrary Tuning Constant", Color.BOLD, Color.YELLOW))
        print(c("  Type KEY=VALUE (e.g. OLR_B=2.15 or MAX_LAKES=20). Blank to cancel.", Color.GREY))
        print()
        raw = input(c("  > ", Color.BOLD)).strip()
        if not raw or "=" not in raw:
            return
        k, v = [s.strip() for s in raw.split("=", 1)]
        if k not in _DEFAULT_TUNING:
            print(c(f"  ✗ unknown constant '{k}'", Color.RED))
            self._pause()
            return
        target_type = type(_DEFAULT_TUNING[k])
        try:
            globals()[k] = target_type(v)
            self.cfg.dev_tuning_overrides = get_tuning_overrides() or None
            print(c(f"  ✓ {k} = {globals()[k]!r}", Color.GREEN))
        except ValueError:
            print(c(f"  ✗ expected {target_type.__name__}", Color.RED))
        self._pause()

    def _dev_inspect_json(self):
        clear_screen()
        self.banner()
        print(c("  [DEV] Raw PlanetConfig JSON (+ tuning overrides)", Color.BOLD, Color.YELLOW))
        print()
        print(self.cfg.to_json())
        print()
        self._pause()

    def _dev_set_any_field(self):
        clear_screen()
        self.banner()
        print(c("  [DEV] Edit Any PlanetConfig Field", Color.BOLD, Color.YELLOW))
        print(c("  Enter FIELD=VALUE (JSON values allowed, e.g. dev_print_mem=true).", Color.GREY))
        print()
        valid = {f.name: f.type for f in fields(PlanetConfig)}
        for name in sorted(valid):
            print(f"    {c(name, Color.CYAN):<26} = {getattr(self.cfg, name)!r}")
        print()
        raw = input(c("  > ", Color.BOLD)).strip()
        if not raw or "=" not in raw:
            return
        k, v_str = [s.strip() for s in raw.split("=", 1)]
        if k not in valid:
            print(c(f"  ✗ unknown field '{k}'", Color.RED))
            self._pause()
            return
        try:
            val = json.loads(v_str)
        except json.JSONDecodeError:
            val = v_str
        setattr(self.cfg, k, val)
        if k == "dev_tuning_overrides" and isinstance(val, dict):
            apply_tuning_overrides(val)
        print(c(f"  ✓ cfg.{k} = {getattr(self.cfg, k)!r}", Color.GREEN))
        self._pause()

    def _dev_python_repl(self):
        """Drop into an interactive Python console with cfg, globals, and helpers bound."""
        import code
        clear_screen()
        print(c("  [DEV] Interactive Python REPL", Color.BOLD, Color.YELLOW))
        print(c("  Locals: cfg, PRESETS, PROJECTIONS, get_tuning_overrides, reset_tuning_defaults", Color.GREY))
        print(c("  Type exit() or Ctrl-D to return to the TUI.", Color.GREY))
        print()
        ns = {
            "cfg": self.cfg,
            "PRESETS": PRESETS,
            "PROJECTIONS": PROJECTIONS,
            "get_tuning_overrides": get_tuning_overrides,
            "apply_tuning_overrides": apply_tuning_overrides,
            "reset_tuning_defaults": reset_tuning_defaults,
            "np": np,
        }
        code.interact(banner="", local=ns)

    def _dev_env_check(self):
        clear_screen()
        self.banner()
        print(c("  [DEV] Module & Environment Check", Color.BOLD, Color.YELLOW))
        print()
        print(f"  Python         : {sys.version.split()[0]} ({sys.executable})")
        print(f"  Platform       : {sys.platform}")
        rss = _rss_mb()
        print(f"  Current RSS    : {f'{rss:.1f} MB' if rss is not None else 'n/a'}")
        print(f"  CWD            : {os.getcwd()}")
        print()
        print(c("  Optional / sibling modules:", Color.BOLD))
        for mod in ("numpy", "PIL", "scipy", "trimesh", "geotime", "climate", "fauna", "geopolitics", "diurnal_weather"):
            try:
                __import__(mod)
                status = c("OK", Color.GREEN)
            except Exception as e:
                status = c(f"MISSING ({type(e).__name__}: {e})", Color.RED)
            print(f"    {mod:<18} {status}")
        print()
        self._pause()

    def dev_menu(self):
        """Full open Developer Workbench preserving the TUI aesthetic."""
        self.cfg.dev_mode = True
        group_names = list(_TUNING_GROUPS.keys())
        while True:
            clear_screen()
            self.banner()
            ov = get_tuning_overrides()
            print(c("  Developer Workbench", Color.BOLD, Color.YELLOW))
            print(c(f"  Active tuning overrides: {len(ov)}", Color.GREY))
            print()
            print(c("  Experimental modules", Color.BOLD))
            dw_on = (self.cfg.enable_weather or self.cfg.diurnal_frames > 0
                     or self.cfg.civil_date is not None or self.cfg.civil_hour is not None)
            print(f"   1. Diurnal weather & clouds  : {'ON' if dw_on else 'off'} (frames={self.cfg.diurnal_frames}, w={self.cfg.weather_width})")
            print(f"   2. Geologic time             : {'off' if self.cfg.geo_age_myr is None and self.cfg.timelapse_frames <= 0 else f'age={self.cfg.geo_age_myr} Myr, tl={self.cfg.timelapse_frames}'}")
            print(f"   3. Geopolitical simulation   : {'ON' if self.cfg.enable_geopolitics else 'off'}")
            print()
            print(c("  Runtime / debug flags", Color.BOLD))
            print(f"   4. Print RSS memory/stage    : {'yes' if self.cfg.dev_print_mem else 'no'}")
            print(f"   5. Auto-dump config JSON     : {'yes' if self.cfg.dev_dump_config else 'no'}")
            print(f"   6. Keep timelapse frames     : {'yes' if self.cfg.dev_keep_intermediates else 'no'}")
            print(f"   7. Skip gc.collect()         : {'yes' if self.cfg.dev_skip_gc else 'no'}")
            print()
            print(c("  Physics & solver tuning constants", Color.BOLD))
            for idx, name in enumerate(group_names, 8):
                cnt = sum(1 for k in _TUNING_GROUPS[name] if k in ov)
                badge = c(f" ({cnt} modified)", Color.YELLOW) if cnt else ""
                print(f"  {idx:2d}. {name:<26}{badge}")
            print(f"  14. Set any constant (KEY=VAL)")
            print(f"  15. Reset ALL tuning constants to defaults")
            print()
            print(c("  Open inspection / power tools", Color.BOLD))
            print(f"  16. Inspect raw config JSON")
            print(f"  17. Edit any PlanetConfig field (FIELD=VAL)")
            print(f"  18. Module & environment check")
            print(f"  19. Open interactive Python REPL")
            print(f"  20. Turn developer mode OFF and return")
            print(f"   b. Back to main menu")
            print()
            choice = input(c("  > ", Color.BOLD)).strip().lower()
            try:
                if choice in ("b", "back", ""):
                    return
                elif choice == "1":
                    self._edit_diurnal_weather()
                elif choice == "2":
                    self._edit_choice("18")
                elif choice == "3":
                    self._edit_choice("16")
                elif choice == "4":
                    self.cfg.dev_print_mem = not self.cfg.dev_print_mem
                elif choice == "5":
                    self.cfg.dev_dump_config = not self.cfg.dev_dump_config
                elif choice == "6":
                    self.cfg.dev_keep_intermediates = not self.cfg.dev_keep_intermediates
                elif choice == "7":
                    self.cfg.dev_skip_gc = not self.cfg.dev_skip_gc
                elif choice.isdigit() and 8 <= int(choice) < 8 + len(group_names):
                    gname = group_names[int(choice) - 8]
                    self._edit_tuning_group(gname, _TUNING_GROUPS[gname])
                elif choice == "14":
                    self._dev_set_any_constant()
                elif choice == "15":
                    if self._yesno("Reset ALL tuning constants to defaults?", default=False):
                        reset_tuning_defaults()
                        self.cfg.dev_tuning_overrides = None
                        print(c("  ✓ All tuning constants reset", Color.GREEN))
                        time.sleep(0.5)
                elif choice == "16":
                    self._dev_inspect_json()
                elif choice == "17":
                    self._dev_set_any_field()
                elif choice == "18":
                    self._dev_env_check()
                elif choice == "19":
                    self._dev_python_repl()
                elif choice == "20":
                    self.cfg.dev_mode = False
                    return
            except (EOFError, KeyboardInterrupt):
                return

    def preset_menu(self):
        clear_screen()
        self.banner()
        print(c("  Choose a preset", Color.BOLD, Color.CYAN))
        print()
        names = list(PRESETS.keys())
        for i, name in enumerate(names, 1):
            p = PRESETS[name]
            print(f"   {i:2d}. {c(name, Color.BOLD, Color.CYAN):<20} "
                  f"{p['W']:>5} x {p['H']:<5}  {c(p['description'], Color.GREY)}")
        print(f"    b. Back")
        print()
        choice = input(c("  > ", Color.BOLD)).strip().lower()
        if choice in ("b", "back", ""):
            return
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(names):
                p = PRESETS[names[idx]]
                self.cfg.W = p["W"]
                self.cfg.H = p["H"]
                self.cfg.num_plates = p["num_plates"]
                print(c(f"\n  ✓ Applied preset '{names[idx]}'", Color.GREEN))
                time.sleep(0.6)
        except ValueError:
            pass

    def load_json(self):
        print()
        path = input("  Path to JSON config: ").strip()
        if not path or not os.path.isfile(path):
            print(c("  ✗ file not found", Color.RED)); self._pause(); return
        try:
            with open(path) as f:
                data = json.load(f)
            self.cfg = PlanetConfig.from_dict(data)
            print(c(f"  ✓ Loaded configuration from {path}", Color.GREEN))
        except (OSError, json.JSONDecodeError) as e:
            print(c(f"  ✗ {e}", Color.RED))
        self._pause()

    def save_json(self):
        print()
        default_name = f"{self.cfg.output_prefix}_config.json"
        path = input(f"  Save to [{default_name}]: ").strip() or default_name
        try:
            with open(path, "w") as f:
                f.write(self.cfg.to_json())
            print(c(f"  ✓ Wrote {path}", Color.GREEN))
        except OSError as e:
            print(c(f"  ✗ {e}", Color.RED))
        self._pause()

    def help_screen(self):
        clear_screen()
        self.banner()
        print(c("  Help", Color.BOLD, Color.CYAN))
        print()
        print("  This tool procedurally generates a planet from a tectonic")
        print("  simulation and renders a suite of output maps:")
        print()
        print(c("    _00_land_mask     binary land mask (white=land)", Color.GREY))
        print(c("    _00_ocean_mask    binary ocean mask (white=ocean)", Color.GREY))
        print(c("    _01_altitude      grayscale elevation", Color.GREY))
        print(c("    _02_plates        tectonic plate id map", Color.GREY))
        print(c("    _03_plate_motion  plate motion directions", Color.GREY))
        print(c("    _04_light         daily-average insolation", Color.GREY))
        print(c("    _05_winds         surface wind field", Color.GREY))
        print(c("    _06_temperature   surface temperature", Color.GREY))
        print(c("    _07_precipitation rainfall + orographic shadow", Color.GREY))
        print(c("    _08_biomes        Whittaker biome classification", Color.GREY))
        print(c("    _09_combined      biome map with terrain shading", Color.GREY))
        print(c("    _10_erosion       hydraulic erosion delta", Color.GREY))
        print(c("    _11_hydrology     rivers + lakes overlay", Color.GREY))
        print(c("    _12_currents      ocean surface currents", Color.GREY))
        print(c("    _13_volcanism     hotspot + arc volcanism", Color.GREY))
        print(c("    _14_polished_map  combined render + legend + scale bar", Color.GREY))
        print(c("    _15..21           mineral deposit scores", Color.GREY))
        print(c("    _22_resources     all deposits over faded terrain", Color.GREY))
        print(c("    _23_clouds        diurnal cloud cover (when weather enabled)", Color.GREY))
        print(c("    _24_satellite     diurnal satellite view / _24_diurnal_XX frames", Color.GREY))
        print(c("    _26_fauna         tameable-animal founding sites + ranges (+ _fauna.json)", Color.GREY))
        print(c("    _latlon.npz       lon/lat grid (when --output-latlon)", Color.GREY))
        print()
        print(c("  Developer Mode", Color.BOLD, Color.YELLOW))
        print("   Press [D] in the main menu (or item 20 in Edit Configuration)")
        print("   to unlock the Developer Workbench: diurnal weather controls,")
        print("   live physics/solver tuning constants, arbitrary KEY=VAL overrides,")
        print("   RSS memory profiling, raw JSON inspection, and an inline Python REPL.")
        print()
        print(c("  Projections", Color.BOLD))
        print("   Use menu 10 (or --projection NAME) to render all maps in a")
        print("   different projection. Available:")
        for name, entry in PROJECTIONS.items():
            print(f"     {c(name, Color.CYAN):<20} {c(entry['desc'], Color.GREY)}")
        self._pause()

    def run(self):
        while self.running:
            clear_screen()
            self.banner()
            self.show_config()
            choice = self.main_menu()

            if choice in ("g", "generate", "1", ""):
                self._do_generate()
            elif choice in ("e", "edit", "2"):
                self.edit_menu()
            elif choice in ("p", "preset", "3"):
                self.preset_menu()
            elif choice == "d":
                if self.cfg.dev_mode:
                    self.dev_menu()
                else:
                    self.cfg.dev_mode = True
                    self.dev_menu()
            elif choice in ("l", "load", "4"):
                self.load_json()
            elif choice in ("s", "save", "5"):
                self.save_json()
            elif choice in ("h", "help", "?", "6"):
                self.help_screen()
            elif choice in ("q", "quit", "exit", "7"):
                self.running = False
                print(c("\n  Goodbye.\n", Color.GREY))

    def _do_generate(self):
        clear_screen()
        self.banner()
        print(c("  About to generate with:", Color.BOLD))
        for line in self.cfg.summary_lines():
            print(line)
        print()
        if not self._yesno("Proceed?", default=True):
            return
        progress = Progress(enabled=self.cfg.show_progress,
                            print_mem=self.cfg.dev_print_mem)
        t0 = time.time()
        try:
            result = run_generation(self.cfg, progress)
        except KeyboardInterrupt:
            print(c("\n  ✗ Aborted by user.", Color.RED))
            self._pause()
            return
        except Exception as e:
            print(c(f"\n  ✗ Generation failed: {type(e).__name__}: {e}", Color.RED))
            import traceback
            traceback.print_exc()
            self._pause()
            return
        elapsed = time.time() - t0

        print()
        print(c("  ─── Summary ─────────────────────────────────────", Color.GREY))
        print(f"   Seed used       {c(str(result['seed']), Color.BOLD)}")
        print(f"   Resolution      {result['W']} x {result['H']}")
        print(f"   Projection      {result.get('projection', self.cfg.projection)}")
        print(f"   Runtime         {c(f'{elapsed:.2f}s', Color.BOLD, Color.GREEN)}")
        print(f"   Files written   {len(result['written'])}")
        print(f"   Prefix          {self.cfg.output_prefix}")
        print()

        if result["runtime"]:
            print(c("   Per-stage timings:", Color.GREY))
            slowest = max(t for _, t in result["runtime"])
            for name, t in result["runtime"]:
                bar_len = int(20 * t / (slowest + 1e-9))
                bar = c("█" * bar_len, Color.CYAN) + c("░" * (20 - bar_len), Color.GREY)
                print(f"     {name:<24} {bar}  {t:>6.2f}s")
            print()

        polished = os.path.join(os.getcwd(),
                                f"{self.cfg.output_prefix}_14_polished_map.png")
        if self.cfg.gen_polished and os.path.isfile(polished):
            print(c(f"   → {polished}", Color.BR_CYAN))
        self._pause()


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="planet",
        description="Procedural planet generator (TUI + CLI).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  planet.py                       launch the interactive TUI\n"
            "  planet.py --dev-mode            launch the TUI with Developer Mode ON\n"
            "  planet.py --preset medium       generate with a preset\n"
            "  planet.py --quick               fastest preset\n"
            "  planet.py -W 2000 -H 1000 --seed 42\n"
            "  planet.py --projection mercator --graticule 30\n"
            "  planet.py --projection mollweide --output-latlon\n"
            "  planet.py --land-mask --ocean-mask\n"
            "  planet.py --list-projections\n"
            "  planet.py --config my.json --yes\n"
            "  planet.py --list-presets\n"
            "  planet.py --write-default-config > my.json\n"
        ),
    )
    p.add_argument("--preset", choices=list(PRESETS.keys()),
                   help="Start from a named resolution preset.")
    p.add_argument("--quick", action="store_true",
                   help="Shorthand for --preset quick.")
    p.add_argument("--tiny", action="store_true",
                   help="Shorthand for --preset tiny.")
    p.add_argument("-W", "--width", type=int, help="Map width in pixels.")
    p.add_argument("-H", "--height", type=int, help="Map height in pixels.")
    p.add_argument("--seed", type=int, default=None,
                   help="RNG seed (default: random).")
    p.add_argument("--plates", type=int, default=None,
                   help="Number of tectonic plates.")
    p.add_argument("--tilt", type=float, default=None,
                   help="Axial tilt in degrees (0–90).")
    p.add_argument("--season", choices=["equinox", "summer_solstice", "winter_solstice"],
                   default=None, help="Season for insolation calculation.")
    p.add_argument("--land-fraction", type=float, default=None,
                   help="Fraction of surface that is land (0.05–0.95).")
    p.add_argument("--prefix", default=None,
                   help="Output filename prefix.")
    p.add_argument("--config", default=None,
                   help="Load configuration from a JSON file.")
    p.add_argument("--no-polished", action="store_true",
                   help="Skip the polished legend/scale-bar map.")
    p.add_argument("--no-resources", action="store_true",
                   help="Skip the mineral-resource section entirely.")
    p.add_argument("--no-color", action="store_true",
                   help="Disable ANSI colored output.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-stage progress output.")
    p.add_argument("-y", "--yes", action="store_true",
                   help="Skip confirmation prompts (non-interactive mode).")
    p.add_argument("--projection", choices=list(PROJECTIONS.keys()),
                   help="Output map projection (default: equirectangular).")
    p.add_argument("--graticule", type=float, default=None, metavar="DEG",
                   help="Overlay a lat/lon graticule every DEG degrees (0=off).")
    p.add_argument("--output-latlon", action="store_true",
                   help="Write {prefix}_latlon.npz with lon/lat/valid grids.")
    p.add_argument("--ortho-center", default=None, metavar="LAT,LON",
                   help="Center of the orthographic projection (default: 20,0).")
    p.add_argument("--land-mask", action="store_true",
                   help="Write {prefix}_00_land_mask.png (white=land, black=ocean).")
    p.add_argument("--ocean-mask", action="store_true",
                   help="Write {prefix}_00_ocean_mask.png (white=ocean, black=land).")
    p.add_argument("--glb", action="store_true",
                   help="Write {prefix}.glb — a textured, elevation-displaced 3D sphere mesh.")
    p.add_argument("--glb-segments", default=None, metavar="LONxLAT",
                   help="Mesh density for --glb, e.g. 360x180 (default).")
    p.add_argument("--glb-relief", type=float, default=None, metavar="FRAC",
                   help="Peak terrain relief as a fraction of the sphere radius (default 0.045).")
    p.add_argument("--geopolitics", action="store_true",
                   help="Run the agent-based geopolitical simulation.")
    p.add_argument("--provinces", type=int, default=None, metavar="N",
                   help="Number of provinces for --geopolitics (default 220).")
    p.add_argument("--polities", type=int, default=None, metavar="N",
                   help="Number of starting polities for --geopolitics (default 16).")
    p.add_argument("--history-years", type=int, default=None, metavar="N",
                   help="Simulated years of history for --geopolitics (default 900).")
    p.add_argument("--climate-passes", type=int, default=None, metavar="N",
                   help="Coupled climate iterations (default 5).")
    p.add_argument("--age", type=float, default=None, metavar="MYR",
                   help="Geologic time: age in million years relative to present.")
    p.add_argument("--timelapse", type=int, default=None, metavar="N",
                   help="Render N frames stepping through geologic time + GIF.")
    p.add_argument("--age-step", type=float, default=None, metavar="MYR",
                   help="Myr between --timelapse frames (default 50).")
    p.add_argument("--date", default=None, metavar="MM-DD|DOY",
                   help="Calendar date ('06-21') or day of year (1–365) for civil-time rendering.")
    p.add_argument("--hour", type=float, default=None, metavar="H",
                   help="Prime-meridian civil solar hour (0.0–24.0, default 12.0).")
    p.add_argument("--diurnal-timelapse", type=int, default=None, metavar="N",
                   help="Render N frames across a 24-hour day (plus an animated GIF).")
    p.add_argument("--weather", action="store_true",
                   help="Run prognostic shallow-water weather & cloud model.")
    p.add_argument("--weather-width", type=int, default=None, metavar="PX",
                   help="Atmospheric weather grid width in pixels (default 1024; 0 = full W).")
    p.add_argument("--weather-spinup", type=float, default=None, metavar="HOURS",
                   help="Simulated hours of weather/cyclone spin-up before rendering (default 48).")
    p.add_argument("--no-fauna", action="store_true",
                   help="Skip the tameable-animal resource layer.")
    p.add_argument("--dev-mode", action="store_true",
                   help="Enable developer mode (opens full tuning/debug workbench in TUI).")
    p.add_argument("--dev-print-mem", action="store_true",
                   help="Print current process RSS memory next to each stage timing.")
    p.add_argument("--dev-dump-config", action="store_true",
                   help="Automatically write {prefix}_config.json after generation.")
    p.add_argument("--dev-keep-intermediates", action="store_true",
                   help="Keep intermediate PNGs created during geologic timelapses.")
    p.add_argument("--dev-skip-gc", action="store_true",
                   help="Skip explicit gc.collect() before reprojection.")
    p.add_argument("--list-projections", action="store_true",
                   help="List available projections and exit.")
    p.add_argument("--list-presets", action="store_true",
                   help="Print available presets and exit.")
    p.add_argument("--write-default-config", action="store_true",
                   help="Print a default JSON config to stdout and exit.")
    return p


def cfg_from_args(args) -> PlanetConfig:
    cfg = PlanetConfig()

    if args.config:
        with open(args.config) as f:
            cfg = PlanetConfig.from_dict(json.load(f))

    preset_name = args.preset
    if args.quick: preset_name = "quick"
    if args.tiny:  preset_name = "tiny"
    if preset_name:
        pr = PRESETS[preset_name]
        cfg.W, cfg.H = pr["W"], pr["H"]
        cfg.num_plates = pr["num_plates"]

    if args.width  is not None: cfg.W = args.width
    if args.height is not None: cfg.H = args.height
    if args.seed   is not None: cfg.seed = args.seed
    if args.plates is not None: cfg.num_plates = args.plates
    if args.tilt   is not None: cfg.tilt_deg = args.tilt
    if args.season is not None: cfg.season = args.season
    if args.land_fraction is not None: cfg.land_fraction = args.land_fraction
    if args.prefix is not None: cfg.output_prefix = args.prefix
    if args.no_polished:  cfg.gen_polished = False
    if args.no_resources: cfg.gen_resources = False
    if args.quiet: cfg.show_progress = False
    if args.date is not None:              cfg.civil_date = args.date
    if args.hour is not None:              cfg.civil_hour = args.hour
    if args.diurnal_timelapse is not None: cfg.diurnal_frames = args.diurnal_timelapse
    if args.weather:                       cfg.enable_weather = True
    if args.weather_width is not None:     cfg.weather_width = args.weather_width
    if args.weather_spinup is not None:    cfg.weather_spinup_hours = args.weather_spinup

    if args.projection is not None: cfg.projection = args.projection
    if args.graticule  is not None: cfg.graticule_deg = args.graticule
    if args.output_latlon: cfg.output_latlon = True
    if args.land_mask:     cfg.output_land_mask = True
    if args.ocean_mask:    cfg.output_ocean_mask = True
    if args.glb:           cfg.output_glb = True
    if args.glb_relief is not None: cfg.glb_relief_scale = args.glb_relief
    if args.glb_segments:
        try:
            lon_s, lat_s = args.glb_segments.lower().split("x")
            cfg.glb_lon_segments = int(lon_s)
            cfg.glb_lat_segments = int(lat_s)
        except ValueError:
            raise ValueError("--glb-segments must be LONxLAT, e.g. 360x180")
    if args.geopolitics:       cfg.enable_geopolitics = True
    if args.provinces is not None:    cfg.geo_num_provinces = args.provinces
    if args.polities is not None:     cfg.geo_num_polities = args.polities
    if args.history_years is not None: cfg.geo_sim_years = args.history_years
    if args.climate_passes is not None: cfg.climate_passes = args.climate_passes
    if args.age is not None:            cfg.geo_age_myr = args.age
    if args.timelapse is not None:
        cfg.timelapse_frames = args.timelapse
        if cfg.geo_age_myr is None:
            cfg.geo_age_myr = 0.0
    if args.age_step is not None:       cfg.timelapse_step_myr = args.age_step
    if args.no_fauna:                   cfg.gen_fauna = False
    if args.dev_mode:                   cfg.dev_mode = True
    if args.dev_print_mem:              cfg.dev_print_mem = True
    if args.dev_dump_config:            cfg.dev_dump_config = True
    if args.dev_keep_intermediates:     cfg.dev_keep_intermediates = True
    if args.dev_skip_gc:                cfg.dev_skip_gc = True
    if args.ortho_center:
        try:
            lat_s, lon_s = args.ortho_center.split(",")
            cfg.ortho_center_lat = float(lat_s)
            cfg.ortho_center_lon = float(lon_s)
        except ValueError:
            raise ValueError("--ortho-center must be LAT,LON")

    return cfg


def run_timelapse(cfg: PlanetConfig, progress: Progress) -> Dict[str, Any]:
    import dataclasses
    from PIL import ImageDraw
    import geotime

    seed = cfg.resolved_seed()
    start = cfg.geo_age_myr or 0.0
    step = cfg.timelapse_step_myr
    n = cfg.timelapse_frames
    end = start + step * (n - 1)
    epoch_start = min(-240.0, min(start, end) - 120.0)
    out_dir = f"{cfg.output_prefix}_timelapse"
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, os.path.basename(cfg.output_prefix))
    if progress.enabled:
        print()
        print(c(f"  Time-lapse: seed {seed}, {n} frames, {start:g} -> {end:g} Myr", Color.BOLD, Color.BR_CYAN))
    written, frames, ages = [], [], []
    for i in range(n):
        age = start + i * step
        fcfg = dataclasses.replace(
            cfg, seed=seed, geo_age_myr=age, geo_epoch_start_myr=epoch_start, timelapse_frames=0,
            output_prefix=f"{base}_f{i:03d}", gen_polished=False, gen_resources=False,
            gen_fauna=False, enable_geopolitics=False, output_glb=False, output_latlon=False,
            output_land_mask=False, output_ocean_mask=False, show_progress=False)
        if progress.enabled:
            print(c(f"  frame {i + 1}/{n}: {geotime.describe_age(age)}", Color.GREY))
        res = generate_planet(fcfg, Progress(enabled=False))
        keep = {f"{fcfg.output_prefix}_01_altitude.png", f"{fcfg.output_prefix}_08_biomes.png"}
        for pth in res["written"]:
            if cfg.dev_keep_intermediates or pth in keep:
                written.append(pth)
            elif os.path.isfile(pth):
                os.remove(pth)
        biome = Image.open(f"{fcfg.output_prefix}_08_biomes.png").convert("RGB")
        d = ImageDraw.Draw(biome)
        label = f"{geotime.describe_age(age)}"
        font = _font(FONT_BOLD, max(14, biome.width // 45))
        tw = d.textlength(label, font=font)
        d.rectangle([8, 8, 20 + tw, 14 + font.size if hasattr(font, "size") else 40], fill=(0, 0, 0))
        d.text((14, 10), label, fill=(255, 255, 255), font=font)
        frames.append(biome)
        ages.append(age)
    gif_path = f"{cfg.output_prefix}_timelapse.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=450, loop=0, optimize=False)
    written.append(gif_path)
    if progress.enabled:
        print(c(f"  wrote {gif_path}", Color.GREEN))
    return {"seed": seed, "runtime": [], "written": written, "W": cfg.W, "H": cfg.H,
            "projection": cfg.projection, "geo_ledger": None, "ages": ages}


def run_generation(cfg: PlanetConfig, progress: Progress) -> Dict[str, Any]:
    if cfg.timelapse_frames > 0:
        return run_timelapse(cfg, progress)
    return generate_planet(cfg, progress)


def run_cli(cfg: PlanetConfig, assume_yes: bool) -> int:
    if not (0.05 <= cfg.land_fraction <= 0.95):
        print(c("error: --land-fraction must be between 0.05 and 0.95", Color.RED))
        return 2
    if not (2 <= cfg.num_plates <= (120 if cfg.dev_mode else 40)):
        print(c("error: --plates must be between 2 and 40 (or 120 in --dev-mode)", Color.RED))
        return 2
    if not (0.0 <= cfg.tilt_deg <= 90.0):
        print(c("error: --tilt must be between 0 and 90", Color.RED))
        return 2
    if cfg.projection not in PROJECTIONS:
        print(c(f"error: unknown projection '{cfg.projection}'", Color.RED))
        return 2
    if cfg.graticule_deg < 0 or cfg.graticule_deg > 90:
        print(c("error: --graticule must be between 0 and 90", Color.RED))
        return 2
    if not (1 <= cfg.climate_passes <= 100):
        print(c("error: --climate-passes must be between 1 and 100", Color.RED))
        return 2
    if cfg.timelapse_frames < 0 or cfg.timelapse_frames == 1 or cfg.timelapse_frames > 500:
        print(c("error: --timelapse needs between 2 and 500 frames", Color.RED))
        return 2

    if not assume_yes:
        print()
        print(c("About to generate:", Color.BOLD))
        for line in cfg.summary_lines():
            print(line)
        print()
        try:
            resp = input(c("Proceed? [Y/n]: ", Color.BOLD)).strip().lower()
        except EOFError:
            resp = "y"
        if resp not in ("", "y", "yes"):
            print("Aborted.")
            return 1

    progress = Progress(enabled=cfg.show_progress, print_mem=cfg.dev_print_mem)
    t0 = time.time()
    try:
        result = run_generation(cfg, progress)
    except KeyboardInterrupt:
        print(c("\nAborted by user.", Color.RED))
        return 130
    except Exception as e:
        print(c(f"\nGeneration failed: {type(e).__name__}: {e}", Color.RED))
        import traceback
        traceback.print_exc()
        return 1
    elapsed = time.time() - t0

    print()
    print(c("Done", Color.BOLD, Color.GREEN))
    print(f"  Seed:        {result['seed']}")
    print(f"  Resolution:  {result['W']} x {result['H']}")
    print(f"  Projection:  {result.get('projection', cfg.projection)}")
    print(f"  Files:       {len(result['written'])} written")
    print(f"  Prefix:      {cfg.output_prefix}")
    print(f"  Runtime:     {elapsed:.2f} s")
    return 0


# ═══════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════════

def main(argv=None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)

    if args.no_color or not sys.stdout.isatty():
        Color.disable()

    if args.list_presets:
        print(c("Available presets:", Color.BOLD))
        for name, p in PRESETS.items():
            print(f"  {c(name, Color.CYAN):<8} {p['W']:>5} x {p['H']:<5}  "
                  f"{p['num_plates']:>2} plates   {c(p['description'], Color.GREY)}")
        return 0

    if args.list_projections:
        print(c("Available projections:", Color.BOLD))
        for name, entry in PROJECTIONS.items():
            print(f"  {c(name, Color.CYAN):<20} aspect={entry['aspect']:.3f}  "
                  f"{c(entry['desc'], Color.GREY)}")
        return 0

    if args.write_default_config:
        print(PlanetConfig().to_json())
        return 0

    # No args at all (or only --dev-mode) + a TTY → interactive TUI.
    if (len(sys.argv) == 1 or (len(sys.argv) == 2 and sys.argv[1] == "--dev-mode")) and is_interactive():
        try:
            PlanetTUI(PlanetConfig(dev_mode=args.dev_mode)).run()
        except KeyboardInterrupt:
            print(c("\nInterrupted.", Color.GREY))
        return 0

    if len(sys.argv) == 1 and relaunch_in_terminal():
        return 0

    try:
        cfg = cfg_from_args(args)
    except (OSError, json.JSONDecodeError) as e:
        print(c(f"error loading config: {e}", Color.RED))
        return 2
    except ValueError as e:
        print(c(f"error: {e}", Color.RED))
        return 2
    return run_cli(cfg, assume_yes=args.yes)


if __name__ == "__main__":
    sys.exit(main())