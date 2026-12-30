#!/usr/bin/env python3
"""
map_inspector.py — Spherical measurement, reprojection, geodesic flight path,
and climate/terrain-aware A* pathfinding GUI for equirectangular planetary maps
(PySide6).
"""

from __future__ import annotations

import heapq
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

Image.MAX_IMAGE_PIXELS = None  # allow 8000x4000+ without DecompressionBombWarning

BLOCKED_COST = 1e6
MIN_EDGE_MULT = 0.25  # floor so tailwind/current discounts stay positive & well-behaved

VECTOR_ENCODINGS = [
    "uv_rg",
    "xyz_rgb",
    "colormap_scalar",
    "magnitude_only",
    "hsv_dir_mag",
    "gradient_fallback",
]


# ---------------------------------------------------------------------------
# Travel profiles & biome palette weights
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TravelProfile:
    name: str
    is_marine: bool
    ocean_cost: float
    land_base_cost: float
    coastal_bonus: float
    slope_climb_weight: float
    slope_descent_weight: float
    elev_tax_weight: float
    wind_weight: float
    current_weight: float
    cold_penalty_weight: float
    cold_threshold: float
    ice_block_threshold: float
    biome_weights: dict[tuple[int, int, int], float]


DEFAULT_BIOME_WEIGHTS: dict[tuple[int, int, int], float] = {
    (34, 139, 34): 1.0,     # temperate forest
    (124, 179, 66): 0.9,    # grassland / savanna
    (218, 192, 120): 1.15,  # desert / dunes
    (235, 242, 248): 2.6,   # ice / snowfield
    (85, 107, 47): 1.4,     # taiga / boreal
    (46, 125, 50): 1.7,     # jungle / rainforest
    (120, 120, 120): 2.2,   # alpine / rock
    (25, 75, 140): 1e7,     # deep ocean
    (60, 145, 195): 1e7,    # shallow sea
}

TRAVEL_PROFILES: dict[str, TravelProfile] = {
    "Caravan (Land Only)": TravelProfile(
        name="Caravan (Land Only)",
        is_marine=False,
        ocean_cost=1e7,
        land_base_cost=1.0,
        coastal_bonus=0.92,
        slope_climb_weight=28.0,
        slope_descent_weight=6.0,
        elev_tax_weight=1.4,
        wind_weight=0.0,
        current_weight=0.0,
        cold_penalty_weight=1.2,
        cold_threshold=0.22,
        ice_block_threshold=0.05,
        biome_weights=DEFAULT_BIOME_WEIGHTS,
    ),
    "Ship (Ocean Only)": TravelProfile(
        name="Ship (Ocean Only)",
        is_marine=True,
        ocean_cost=1.0,
        land_base_cost=1e7,
        coastal_bonus=1.0,
        slope_climb_weight=0.0,
        slope_descent_weight=0.0,
        elev_tax_weight=0.0,
        wind_weight=1.1,
        current_weight=1.3,
        cold_penalty_weight=1.8,
        cold_threshold=0.25,
        ice_block_threshold=0.08,
        biome_weights={},
    ),
    "Amphibious (Coastal/River)": TravelProfile(
        name="Amphibious (Coastal/River)",
        is_marine=True,
        ocean_cost=1.5,
        land_base_cost=1.35,
        coastal_bonus=0.75,
        slope_climb_weight=16.0,
        slope_descent_weight=4.0,
        elev_tax_weight=1.0,
        wind_weight=0.6,
        current_weight=0.7,
        cold_penalty_weight=1.3,
        cold_threshold=0.22,
        ice_block_threshold=0.05,
        biome_weights=DEFAULT_BIOME_WEIGHTS,
    ),
    "Alpine / Trail (Slope-Aware)": TravelProfile(
        name="Alpine / Trail (Slope-Aware)",
        is_marine=False,
        ocean_cost=1e7,
        land_base_cost=1.0,
        coastal_bonus=1.0,
        slope_climb_weight=45.0,
        slope_descent_weight=12.0,
        elev_tax_weight=2.2,
        wind_weight=0.0,
        current_weight=0.0,
        cold_penalty_weight=1.6,
        cold_threshold=0.25,
        ice_block_threshold=0.04,
        biome_weights=DEFAULT_BIOME_WEIGHTS,
    ),
}


# ---------------------------------------------------------------------------
# Spherical geometry utilities (radians internally, degrees at UI boundary)
# ---------------------------------------------------------------------------

def px_to_latlon(x: float, y: float, w: int, h: int) -> tuple[float, float]:
    lon = (x / w) * 360.0 - 180.0
    lat = 90.0 - (y / h) * 180.0
    return lat, lon


def latlon_to_px(lat_deg: float, lon_deg: float, w: int, h: int) -> tuple[float, float]:
    x = ((lon_deg + 180.0) % 360.0) / 360.0 * w
    y = (90.0 - lat_deg) / 180.0 * h
    return x, y


def latlon_to_vec(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    cl = math.cos(lat)
    return np.array([cl * math.cos(lon), cl * math.sin(lon), math.sin(lat)], dtype=np.float64)


def vec_to_latlon(v: np.ndarray) -> tuple[float, float]:
    n = np.linalg.norm(v)
    if n == 0.0:
        return 0.0, 0.0
    x, y, z = v / n
    lat = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    lon = math.degrees(math.atan2(y, x))
    return lat, lon


def great_circle_distance(lat1: float, lon1: float, lat2: float, lon2: float, radius_km: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * radius_km * math.asin(min(1.0, math.sqrt(a)))


def initial_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def slerp_geodesic(lat1: float, lon1: float, lat2: float, lon2: float, steps: int = 240) -> list[tuple[float, float]]:
    u = latlon_to_vec(lat1, lon1)
    v = latlon_to_vec(lat2, lon2)
    dot = max(-1.0, min(1.0, float(np.dot(u, v))))
    omega = math.acos(dot)
    if omega < 1e-9:
        return [(lat1, lon1), (lat2, lon2)]
    sin_o = math.sin(omega)
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        w = (math.sin((1.0 - t) * omega) * u + math.sin(t * omega) * v) / sin_o
        pts.append(vec_to_latlon(w))
    return pts


def spherical_polygon_area_km2(points_latlon: list[tuple[float, float]], radius_km: float) -> float:
    n = len(points_latlon)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        lat1, lon1 = points_latlon[i]
        lat2, lon2 = points_latlon[(i + 1) % n]
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dl = math.radians((lon2 - lon1 + 540.0) % 360.0 - 180.0)
        total += dl * (2.0 + math.sin(p1) + math.sin(p2))
    return abs(total) * 0.5 * (radius_km ** 2)


# ---------------------------------------------------------------------------
# Reprojection
# ---------------------------------------------------------------------------

ROBINSON_TABLE = np.array([
    (0.00, 1.0000, 0.0000),
    (5.00, 0.9986, 0.0620),
    (10.0, 0.9954, 0.1240),
    (15.0, 0.9900, 0.1860),
    (20.0, 0.9822, 0.2480),
    (25.0, 0.9730, 0.3100),
    (30.0, 0.9600, 0.3720),
    (35.0, 0.9427, 0.4340),
    (40.0, 0.9216, 0.4958),
    (45.0, 0.8962, 0.5571),
    (50.0, 0.8679, 0.6176),
    (55.0, 0.8350, 0.6769),
    (60.0, 0.7986, 0.7346),
    (65.0, 0.7597, 0.7903),
    (70.0, 0.7186, 0.8435),
    (75.0, 0.6732, 0.8936),
    (80.0, 0.6213, 0.9394),
    (85.0, 0.5722, 0.9761),
    (90.0, 0.5322, 1.0000),
], dtype=np.float64)


def reproject_equirectangular(
    img_rgb: np.ndarray,
    mode: str,
    out_w: int = 1600,
    out_h: int = 800,
    center_lat: float = 0.0,
    center_lon: float = 0.0,
) -> np.ndarray:
    src_h, src_w, _ = img_rgb.shape
    out = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    if mode == "equirectangular":
        if (out_w, out_h) == (src_w, src_h):
            return img_rgb.copy()
        return np.asarray(Image.fromarray(img_rgb).resize((out_w, out_h), Image.BILINEAR), dtype=np.uint8)

    if mode == "orthographic":
        size = min(out_w, out_h)
        yy, xx = np.mgrid[0:out_h, 0:out_w]
        x = (xx - out_w * 0.5) / (size * 0.48)
        y = -(yy - out_h * 0.5) / (size * 0.48)
        rho2 = x * x + y * y
        mask = rho2 <= 1.0
        rho = np.sqrt(np.clip(rho2, 0.0, 1.0))
        c = np.arcsin(rho)
        sin_c = np.sin(c)
        cos_c = np.cos(c)

        phi0 = math.radians(center_lat)
        lam0 = math.radians(center_lon)
        sin_p0, cos_p0 = math.sin(phi0), math.cos(phi0)

        with np.errstate(divide="ignore", invalid="ignore"):
            lat = np.where(rho > 1e-12, np.arcsin(np.clip(cos_c * sin_p0 + (y * sin_c * cos_p0) / rho, -1.0, 1.0)), phi0)
            lon = lam0 + np.arctan2(x * sin_c, rho * cos_p0 * cos_c - y * sin_p0 * sin_c)

        sx = (((np.degrees(lon) + 180.0) % 360.0) / 360.0 * (src_w - 1)).astype(np.int32)
        sy = (np.clip((90.0 - np.degrees(lat)) / 180.0, 0.0, 1.0) * (src_h - 1)).astype(np.int32)
        out[mask] = img_rgb[sy[mask], sx[mask]]
        return out

    if mode == "mollweide":
        yy, xx = np.mgrid[0:out_h, 0:out_w]
        x = (xx / (out_w - 1.0) * 2.0 - 1.0) * (2.0 * math.sqrt(2.0))
        y = (1.0 - yy / (out_h - 1.0) * 2.0) * math.sqrt(2.0)
        mask = (x * x) / 8.0 + (y * y) / 2.0 <= 1.0
        theta = np.arcsin(np.clip(y / math.sqrt(2.0), -1.0, 1.0))
        lat = np.arcsin(np.clip((2.0 * theta + np.sin(2.0 * theta)) / math.pi, -1.0, 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            lon = math.radians(center_lon) + (math.pi * x) / (2.0 * math.sqrt(2.0) * np.maximum(np.cos(theta), 1e-6))
        mask &= np.abs(lon - math.radians(center_lon)) <= math.pi

        sx = (((np.degrees(lon) + 180.0) % 360.0) / 360.0 * (src_w - 1)).astype(np.int32)
        sy = (np.clip((90.0 - np.degrees(lat)) / 180.0, 0.0, 1.0) * (src_h - 1)).astype(np.int32)
        out[mask] = img_rgb[sy[mask], sx[mask]]
        return out

    if mode in ("polar_north", "polar_south"):
        sign = 1.0 if mode == "polar_north" else -1.0
        size = min(out_w, out_h)
        yy, xx = np.mgrid[0:out_h, 0:out_w]
        x = (xx - out_w * 0.5) / (size * 0.48)
        y = -(yy - out_h * 0.5) / (size * 0.48)
        r = np.sqrt(x * x + y * y)
        mask = r <= 1.0
        lat = sign * (90.0 - r * 90.0)
        lon = np.degrees(np.arctan2(x, -sign * y)) + center_lon
        sx = (((lon + 180.0) % 360.0) / 360.0 * (src_w - 1)).astype(np.int32)
        sy = (np.clip((90.0 - lat) / 180.0, 0.0, 1.0) * (src_h - 1)).astype(np.int32)
        out[mask] = img_rgb[sy[mask], sx[mask]]
        return out

    if mode == "robinson":
        yy, xx = np.mgrid[0:out_h, 0:out_w]
        ny = 1.0 - yy / (out_h - 1.0) * 2.0
        abs_ny = np.abs(ny)
        lat_deg = np.sign(ny) * np.interp(abs_ny, ROBINSON_TABLE[:, 2], ROBINSON_TABLE[:, 0])
        plen = np.interp(np.abs(lat_deg), ROBINSON_TABLE[:, 0], ROBINSON_TABLE[:, 1])
        nx = (xx / (out_w - 1.0) * 2.0 - 1.0) / np.maximum(plen, 0.25)
        mask = np.abs(nx) <= 1.0
        lon_deg = nx * 180.0 + center_lon
        sx = (((lon_deg + 180.0) % 360.0) / 360.0 * (src_w - 1)).astype(np.int32)
        sy = (np.clip((90.0 - lat_deg) / 180.0, 0.0, 1.0) * (src_h - 1)).astype(np.int32)
        out[mask] = img_rgb[sy[mask], sx[mask]]
        return out

    if mode == "mercator":
        yy, xx = np.mgrid[0:out_h, 0:out_w]
        max_lat = 85.05112878
        y_norm = 1.0 - (yy / (out_h - 1.0)) * 2.0
        lat_deg = np.degrees(2.0 * np.arctan(np.exp(y_norm * math.radians(max_lat))) - math.pi * 0.5)
        lon_deg = (xx / (out_w - 1.0)) * 360.0 - 180.0 + center_lon
        sx = (((lon_deg + 180.0) % 360.0) / 360.0 * (src_w - 1)).astype(np.int32)
        sy = (np.clip((90.0 - lat_deg) / 180.0, 0.0, 1.0) * (src_h - 1)).astype(np.int32)
        return img_rgb[sy, sx]

    return img_rgb.copy()


# ---------------------------------------------------------------------------
# Climate / Terrain Cost Field & Vector Extraction
# ---------------------------------------------------------------------------

def _resize_rgb(arr: np.ndarray, grid_w: int, grid_h: int, resample: int) -> np.ndarray:
    return np.asarray(Image.fromarray(arr).resize((grid_w, grid_h), resample), dtype=np.float32)


def _extract_flow_and_intensity(
    vec_rgb: np.ndarray | None,
    grid_w: int,
    grid_h: int,
    encoding: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (u_east, v_north, scalar_intensity) at (grid_h, grid_w).
    - Directional encodings ('uv_rg', 'xyz_rgb', 'hsv_dir_mag', 'gradient_fallback')
      populate (u_east, v_north) for directional tailwind/current dot products.
    - Intensity-only encodings ('colormap_scalar', 'magnitude_only') zero out
      (u_east, v_north) and populate scalar_intensity in [0..1] (ignoring masked
      near-black pixels from world-gen-2.py's (20, 20, 20) land mask).
    """
    zeros = np.zeros((grid_h, grid_w), dtype=np.float32)
    if vec_rgb is None:
        return zeros.copy(), zeros.copy(), zeros.copy()

    small = _resize_rgb(vec_rgb, grid_w, grid_h, Image.BILINEAR)
    r = small[:, :, 0]
    g = small[:, :, 1]
    b = small[:, :, 2]
    masked_bg = (r <= 24.0) & (g <= 24.0) & (b <= 24.0)

    if encoding in ("colormap_scalar", "magnitude_only"):
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        if encoding == "colormap_scalar":
            active = ~masked_bg
            if np.any(active):
                lo = float(np.percentile(lum[active], 5.0))
                hi = float(np.percentile(lum[active], 98.0))
                denom = max(1e-4, hi - lo)
                intensity = np.clip((lum - lo) / denom, 0.0, 1.0)
            else:
                intensity = zeros.copy()
        else:
            intensity = np.clip(lum, 0.0, 1.0)
        intensity = np.where(masked_bg, 0.0, intensity)
        return zeros.copy(), zeros.copy(), intensity.astype(np.float32)

    if encoding == "xyz_rgb":
        vx = (r / 127.5) - 1.0
        vy = (g / 127.5) - 1.0
        vz = (b / 127.5) - 1.0
        norm = np.sqrt(vx * vx + vy * vy + vz * vz)
        vx = np.where(norm > 1e-4, vx / np.maximum(norm, 1e-4), 0.0)
        vy = np.where(norm > 1e-4, vy / np.maximum(norm, 1e-4), 0.0)
        vz = np.where(norm > 1e-4, vz / np.maximum(norm, 1e-4), 0.0)

        lon = np.linspace(-math.pi, math.pi, grid_w, endpoint=False, dtype=np.float32)[None, :]
        lat = (math.pi * 0.5 - (np.arange(grid_h, dtype=np.float32) + 0.5) * (math.pi / grid_h))[:, None]
        sin_lat, cos_lat = np.sin(lat), np.cos(lat)
        sin_lon, cos_lon = np.sin(lon), np.cos(lon)

        east_x, east_y = -sin_lon, cos_lon
        north_x = -sin_lat * cos_lon
        north_y = -sin_lat * sin_lon
        north_z = cos_lat

        u = vx * east_x + vy * east_y
        v = vx * north_x + vy * north_y + vz * north_z
        mag = np.clip(norm, 0.0, 1.5)
    elif encoding == "uv_rg":
        u = (r / 127.5) - 1.0
        v = (g / 127.5) - 1.0
        mag = np.sqrt(u * u + v * v)
    elif encoding == "hsv_dir_mag":
        mag = np.sqrt(r * r + g * g + b * b) / (255.0 * math.sqrt(3.0))
        angle = (r / 255.0) * (2.0 * math.pi)
        u = mag * np.cos(angle)
        v = mag * np.sin(angle)
    else:
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        gy, gx = np.gradient(lum)
        u = -gy
        v = gx
        mag = np.sqrt(u * u + v * v)

    scale = np.clip(mag, 0.0, 1.5)
    u_n = np.where((~masked_bg) & (mag > 1e-4), (u / np.maximum(mag, 1e-4)) * scale, 0.0)
    v_n = np.where((~masked_bg) & (mag > 1e-4), (v / np.maximum(mag, 1e-4)) * scale, 0.0)
    intensity = np.where(masked_bg, 0.0, np.clip(scale / 1.5, 0.0, 1.0))
    return u_n.astype(np.float32), v_n.astype(np.float32), intensity.astype(np.float32)


def _extract_temperature(temp_rgb: np.ndarray | None, grid_w: int, grid_h: int) -> np.ndarray:
    """Normalized temperature [0..1] (0 = coldest/ice, 1 = hottest)."""
    if temp_rgb is None:
        return np.full((grid_h, grid_w), 0.65, dtype=np.float32)
    small = _resize_rgb(temp_rgb, grid_w, grid_h, Image.BILINEAR)
    lum = (0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]) / 255.0
    return np.clip(lum, 0.0, 1.0).astype(np.float32)


@dataclass
class ClimateCostField:
    cost: np.ndarray
    elev: np.ndarray
    temp: np.ndarray
    wind_u: np.ndarray
    wind_v: np.ndarray
    wind_mag: np.ndarray
    curr_u: np.ndarray
    curr_v: np.ndarray
    curr_mag: np.ndarray
    ocean_mask: np.ndarray


def build_climate_cost_field(
    base_rgb: np.ndarray,
    altitude_rgb: np.ndarray | None,
    biome_rgb: np.ndarray | None,
    temp_rgb: np.ndarray | None,
    wind_rgb: np.ndarray | None,
    current_rgb: np.ndarray | None,
    grid_w: int,
    grid_h: int,
    profile: TravelProfile,
    sea_level: float = 0.5,
    wind_encoding: str = "colormap_scalar",
    current_encoding: str = "colormap_scalar",
) -> ClimateCostField:
    elev = np.zeros((grid_h, grid_w), dtype=np.float32)
    ocean_mask = np.zeros((grid_h, grid_w), dtype=bool)

    if altitude_rgb is not None:
        alt_smooth = _resize_rgb(altitude_rgb, grid_w, grid_h, Image.BILINEAR)
        elev = alt_smooth.mean(axis=2) / 255.0
        # Use NEAREST for the hard land/ocean barrier so bilinear smoothing
        # does not turn narrow capes or isthmuses into passable ocean cells.
        alt_nearest = _resize_rgb(altitude_rgb, grid_w, grid_h, Image.NEAREST).mean(axis=2) / 255.0
        ocean_mask = alt_nearest < sea_level
    else:
        base_small = _resize_rgb(base_rgb, grid_w, grid_h, Image.BILINEAR)
        elev = base_small.mean(axis=2) / 255.0
        r, g, b = base_small[:, :, 0], base_small[:, :, 1], base_small[:, :, 2]
        ocean_mask = (b > r + 18.0) & (b > g + 8.0)

    land_mask = ~ocean_mask
    if profile.is_marine and not profile.biome_weights:
        # Dilate land by 1 pixel on the A* grid for pure ocean ships so
        # diagonal corner-cutting never clips coastal peninsulas.
        l_u8 = land_mask.astype(np.uint8)
        land_barrier = (
            land_mask
            | np.roll(l_u8, 1, axis=1).astype(bool)
            | np.roll(l_u8, -1, axis=1).astype(bool)
            | np.vstack([l_u8[:1], l_u8[:-1]]).astype(bool)
            | np.vstack([l_u8[1:], l_u8[-1:]]).astype(bool)
        )
        cost = np.where(land_barrier, BLOCKED_COST * 10.0, profile.ocean_cost).astype(np.float32)
    else:
        cost = np.where(ocean_mask, profile.ocean_cost, profile.land_base_cost).astype(np.float32)

    # Elevation tax on land
    above = np.clip((elev - sea_level) / max(1e-4, 1.0 - sea_level), 0.0, 1.0)
    cost = np.where(land_mask & (cost < BLOCKED_COST), cost * (1.0 + profile.elev_tax_weight * above), cost)

    # Coastal adjacency
    o_u8 = ocean_mask.astype(np.uint8)
    l_u8 = land_mask.astype(np.uint8)
    touches_land = (
        np.roll(l_u8, 1, axis=1) | np.roll(l_u8, -1, axis=1)
        | np.vstack([l_u8[:1], l_u8[:-1]])
        | np.vstack([l_u8[1:], l_u8[-1:]])
    ).astype(bool)
    touches_ocean = (
        np.roll(o_u8, 1, axis=1) | np.roll(o_u8, -1, axis=1)
        | np.vstack([o_u8[:1], o_u8[:-1]])
        | np.vstack([o_u8[1:], o_u8[-1:]])
    ).astype(bool)
    coast_mask = (ocean_mask & touches_land) | (land_mask & touches_ocean)
    cost = np.where(coast_mask & (cost < BLOCKED_COST), cost * profile.coastal_bonus, cost)

    # Biome palette weighting (only applied when biome map is loaded)
    if biome_rgb is not None and profile.biome_weights:
        bio_small = np.asarray(
            Image.fromarray(biome_rgb).resize((grid_w, grid_h), Image.NEAREST),
            dtype=np.uint8,
        )
        palette = np.array(list(profile.biome_weights.keys()), dtype=np.float32)
        weights = np.array(list(profile.biome_weights.values()), dtype=np.float32)
        flat = bio_small.reshape(-1, 3).astype(np.float32)
        idx = np.empty(flat.shape[0], dtype=np.int32)
        chunk = 50000
        for s in range(0, flat.shape[0], chunk):
            e = min(flat.shape[0], s + chunk)
            d = np.linalg.norm(flat[s:e, None, :] - palette[None, :, :], axis=2)
            idx[s:e] = np.argmin(d, axis=1)
        bio_mult = weights[idx].reshape(grid_h, grid_w)
        cost = np.where(cost >= BLOCKED_COST, cost, cost * bio_mult)

    # Temperature / sea-ice penalty
    temp = _extract_temperature(temp_rgb, grid_w, grid_h)
    if temp_rgb is not None:
        cold_deficit = np.clip((profile.cold_threshold - temp) / max(1e-4, profile.cold_threshold), 0.0, 1.0)
        cold_mult = 1.0 + profile.cold_penalty_weight * (cold_deficit ** 1.5)
        cost = np.where(cost >= BLOCKED_COST, cost, cost * cold_mult)
        if profile.is_marine:
            cost = np.where(ocean_mask & (temp <= profile.ice_block_threshold), BLOCKED_COST * 10.0, cost)

    wind_u, wind_v, wind_mag = _extract_flow_and_intensity(wind_rgb, grid_w, grid_h, wind_encoding)
    curr_u, curr_v, curr_mag = _extract_flow_and_intensity(current_rgb, grid_w, grid_h, current_encoding)

    # Apply scalar intensity penalties for colormap/magnitude encodings
    passable = cost < BLOCKED_COST
    if wind_encoding in ("colormap_scalar", "magnitude_only") and profile.wind_weight > 0.0:
        cost = np.where(passable, cost * (1.0 + 0.35 * profile.wind_weight * wind_mag), cost)
    if current_encoding in ("colormap_scalar", "magnitude_only") and profile.current_weight > 0.0:
        cost = np.where(passable & ocean_mask, cost * (1.0 + 0.35 * profile.current_weight * curr_mag), cost)

    return ClimateCostField(
        cost=cost,
        elev=elev,
        temp=temp,
        wind_u=wind_u,
        wind_v=wind_v,
        wind_mag=wind_mag,
        curr_u=curr_u,
        curr_v=curr_v,
        curr_mag=curr_mag,
        ocean_mask=ocean_mask,
    )


def snap_to_passable(cost_grid: np.ndarray, cell: tuple[int, int], max_radius: int = 16) -> tuple[int, int] | None:
    gh, gw = cost_grid.shape
    sx, sy = cell
    if cost_grid[sy, sx] < BLOCKED_COST:
        return cell
    visited = {(sx, sy)}
    q = deque([(sx, sy, 0)])
    while q:
        x, y, dist = q.popleft()
        if dist > max_radius:
            break
        if cost_grid[y, x] < BLOCKED_COST:
            return (x, y)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx = (x + dx) % gw
            ny = y + dy
            if 0 <= ny < gh and (nx, ny) not in visited:
                visited.add((nx, ny))
                q.append((nx, ny, dist + 1))
    return None


def astar_climate_sphere(
    field: ClimateCostField,
    profile: TravelProfile,
    start_latlon: tuple[float, float],
    goal_latlon: tuple[float, float],
    radius_km: float,
    snap_blocked: bool = True,
) -> tuple[list[tuple[float, float]], tuple[float, float] | None, tuple[float, float] | None, float]:
    cost_grid = field.cost
    gh, gw = cost_grid.shape
    sx, sy = latlon_to_px(start_latlon[0], start_latlon[1], gw, gh)
    gx, gy = latlon_to_px(goal_latlon[0], goal_latlon[1], gw, gh)
    start = (int(sx) % gw, max(0, min(gh - 1, int(sy))))
    goal = (int(gx) % gw, max(0, min(gh - 1, int(gy))))

    snapped_start: tuple[float, float] | None = None
    snapped_goal: tuple[float, float] | None = None

    if cost_grid[start[1], start[0]] >= BLOCKED_COST:
        if not snap_blocked:
            return [], None, None, 0.0
        ns = snap_to_passable(cost_grid, start)
        if ns is None:
            return [], None, None, 0.0
        start = ns
        snapped_start = px_to_latlon(start[0] + 0.5, start[1] + 0.5, gw, gh)

    if cost_grid[goal[1], goal[0]] >= BLOCKED_COST:
        if not snap_blocked:
            return [], snapped_start, None, 0.0
        ng = snap_to_passable(cost_grid, goal)
        if ng is None:
            return [], snapped_start, None, 0.0
        goal = ng
        snapped_goal = px_to_latlon(goal[0] + 0.5, goal[1] + 0.5, gw, gh)

    glat, glon = px_to_latlon(goal[0] + 0.5, goal[1] + 0.5, gw, gh)
    dlat_km = (math.pi / gh) * radius_km
    dlon_km_row = [
        max(0.05, math.cos(math.radians(px_to_latlon(0, r + 0.5, gw, gh)[0])) * (2.0 * math.pi / gw) * radius_km)
        for r in range(gh)
    ]

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    pq: list[tuple[float, float, int, int]] = [(0.0, 0.0, start[0], start[1])]
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}

    visited = 0
    max_iters = gw * gh * 3
    while pq and visited < max_iters:
        _, g_curr, cx, cy = heapq.heappop(pq)
        visited += 1
        if (cx, cy) == goal:
            path: list[tuple[float, float]] = []
            cur = goal
            while cur in came_from:
                path.append(px_to_latlon(cur[0] + 0.5, cur[1] + 0.5, gw, gh))
                cur = came_from[cur]
            path.append(snapped_start or start_latlon)
            path.reverse()
            return path, snapped_start, snapped_goal, g_curr

        if g_curr > g_score.get((cx, cy), float("inf")):
            continue

        c_curr = float(cost_grid[cy, cx])
        e_curr = float(field.elev[cy, cx])

        for dx, dy in neighbors:
            nx = (cx + dx) % gw
            ny = cy + dy
            if ny < 0 or ny >= gh:
                continue
            c_next = float(cost_grid[ny, nx])
            if c_next >= BLOCKED_COST:
                continue

            # Prevent diagonal corner-cutting across blocked land/barrier cells.
            if dx != 0 and dy != 0:
                if cost_grid[cy, nx] >= BLOCKED_COST or cost_grid[ny, cx] >= BLOCKED_COST:
                    continue

            # Hard ocean barrier for pure ocean ships.
            if profile.is_marine and not profile.biome_weights and not field.ocean_mask[ny, nx]:
                continue

            step_x = dlon_km_row[ny] * dx
            step_y = -dlat_km * dy  # dy=+1 is south (-north)
            step_dist = math.hypot(step_x, step_y)
            if step_dist <= 1e-6:
                continue
            dir_u = step_x / step_dist
            dir_v = step_y / step_dist

            # Slope penalty (land/amphibious)
            e_next = float(field.elev[ny, nx])
            grade = (e_next - e_curr) / max(1e-3, step_dist)
            slope_mult = 1.0 + (
                profile.slope_climb_weight * max(0.0, grade)
                + profile.slope_descent_weight * max(0.0, -grade)
            )

            # Wind & current alignment (positive dot = tailwind / following current -> lower cost)
            flow_mult = 1.0
            if profile.wind_weight > 0.0:
                wu = 0.5 * (float(field.wind_u[cy, cx]) + float(field.wind_u[ny, nx]))
                wv = 0.5 * (float(field.wind_v[cy, cx]) + float(field.wind_v[ny, nx]))
                wind_dot = dir_u * wu + dir_v * wv
                flow_mult -= profile.wind_weight * 0.45 * wind_dot

            if profile.current_weight > 0.0:
                cu = 0.5 * (float(field.curr_u[cy, cx]) + float(field.curr_u[ny, nx]))
                cv = 0.5 * (float(field.curr_v[cy, cx]) + float(field.curr_v[ny, nx]))
                curr_dot = dir_u * cu + dir_v * cv
                flow_mult -= profile.current_weight * 0.55 * curr_dot

            flow_mult = max(MIN_EDGE_MULT, flow_mult)

            edge_cost = step_dist * 0.5 * (c_curr + c_next) * slope_mult * flow_mult
            tentative = g_curr + edge_cost
            if tentative < g_score.get((nx, ny), float("inf")):
                g_score[(nx, ny)] = tentative
                came_from[(nx, ny)] = (cx, cy)
                nlat, nlon = px_to_latlon(nx + 0.5, ny + 0.5, gw, gh)
                h = great_circle_distance(nlat, nlon, glat, glon, radius_km) * MIN_EDGE_MULT
                heapq.heappush(pq, (tentative + h, tentative, nx, ny))

    return [], snapped_start, snapped_goal, 0.0


# ---------------------------------------------------------------------------
# Interactive QGraphicsView
# ---------------------------------------------------------------------------

class MapView(QGraphicsView):
    hovered = Signal(float, float, int, int)
    clicked = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)

        self.pixmap_item = QGraphicsPixmapItem()
        self.scene_.addItem(self.pixmap_item)

        self.heatmap_item = QGraphicsPixmapItem()
        self.heatmap_item.setZValue(5)
        self.heatmap_item.setVisible(False)
        self.scene_.addItem(self.heatmap_item)

        self.quiver_item = QGraphicsPathItem()
        self.quiver_item.setZValue(7)
        self.quiver_item.setVisible(False)
        qpen = QPen(QColor(255, 255, 255, 175), 1.2)
        qpen.setCosmetic(True)
        self.quiver_item.setPen(qpen)
        self.scene_.addItem(self.quiver_item)

        self.overlay_items: list[QGraphicsPathItem] = []
        self.img_w = 0
        self.img_h = 0
        self.tool_mode = "pan"

    def set_image_rgb(self, arr: np.ndarray, fit: bool = False) -> None:
        h, w, _ = arr.shape
        self.img_w, self.img_h = w, h
        qimg = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888).copy()
        self.pixmap_item.setPixmap(QPixmap.fromImage(qimg))
        self.scene_.setSceneRect(0, 0, w, h)
        if fit:
            self.fitInView(self.pixmap_item, Qt.KeepAspectRatio)

    def set_heatmap_rgba(self, arr: np.ndarray | None, opacity: float = 0.45) -> None:
        if arr is None or self.img_w == 0 or self.img_h == 0:
            self.heatmap_item.setVisible(False)
            return
        h, w, _ = arr.shape
        qimg = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        pm = QPixmap.fromImage(qimg).scaled(self.img_w, self.img_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self.heatmap_item.setPixmap(pm)
        self.heatmap_item.setOpacity(opacity)
        self.heatmap_item.setVisible(True)

    def set_quiver_vectors(
        self,
        u: np.ndarray | None,
        v: np.ndarray | None,
        stride: int = 8,
        visible: bool = True,
    ) -> int:
        if not visible or u is None or v is None or self.img_w == 0 or self.img_h == 0:
            self.quiver_item.setVisible(False)
            return 0
        gh, gw = u.shape
        sx = self.img_w / gw
        sy = self.img_h / gh
        scale = min(sx, sy) * stride * 0.45
        path = QPainterPath()
        count = 0
        for r in range(stride // 2, gh, stride):
            for c in range(stride // 2, gw, stride):
                du = float(u[r, c])
                dv = float(v[r, c])
                mag = math.hypot(du, dv)
                if mag < 0.08:
                    continue
                x0 = (c + 0.5) * sx
                y0 = (r + 0.5) * sy
                x1 = x0 + du * scale
                y1 = y0 - dv * scale
                path.moveTo(QPointF(x0, y0))
                path.lineTo(QPointF(x1, y1))

                head_len = max(3.0, min(scale * 0.4, math.hypot(x1 - x0, y1 - y0) * 0.45))
                ang = math.atan2(y1 - y0, x1 - x0)
                for sign in (-1.0, 1.0):
                    ha = ang + math.pi + sign * math.radians(28.0)
                    hx = x1 + math.cos(ha) * head_len
                    hy = y1 + math.sin(ha) * head_len
                    path.moveTo(QPointF(x1, y1))
                    path.lineTo(QPointF(hx, hy))
                count += 1
        self.quiver_item.setPath(path)
        self.quiver_item.setVisible(count > 0)
        return count

    def clear_overlays(self) -> None:
        for item in self.overlay_items:
            self.scene_.removeItem(item)
        self.overlay_items.clear()

    def draw_latlon_polyline(
        self,
        pts_latlon: list[tuple[float, float]],
        color: QColor,
        width: float = 2.5,
        closed: bool = False,
    ) -> None:
        if not pts_latlon or self.img_w == 0:
            return
        seq = pts_latlon + ([pts_latlon[0]] if closed and len(pts_latlon) > 2 else [])
        path = QPainterPath()
        prev_x: float | None = None
        for i, (lat, lon) in enumerate(seq):
            x, y = latlon_to_px(lat, lon, self.img_w, self.img_h)
            if i == 0 or (prev_x is not None and abs(x - prev_x) > self.img_w * 0.5):
                path.moveTo(QPointF(x, y))
            else:
                path.lineTo(QPointF(x, y))
            prev_x = x
        item = QGraphicsPathItem(path)
        item.setZValue(10)
        pen = QPen(color, width)
        pen.setCosmetic(True)
        item.setPen(pen)
        self.scene_.addItem(item)
        self.overlay_items.append(item)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)

    def mouseMoveEvent(self, event):
        if self.img_w > 0:
            pt = self.mapToScene(event.position().toPoint())
            if 0 <= pt.x() < self.img_w and 0 <= pt.y() < self.img_h:
                lat, lon = px_to_latlon(pt.x(), pt.y(), self.img_w, self.img_h)
                self.hovered.emit(lat, lon, int(pt.x()), int(pt.y()))
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if self.tool_mode != "pan" and event.button() == Qt.LeftButton and self.img_w > 0:
            pt = self.mapToScene(event.position().toPoint())
            if 0 <= pt.x() < self.img_w and 0 <= pt.y() < self.img_h:
                lat, lon = px_to_latlon(pt.x(), pt.y(), self.img_w, self.img_h)
                self.clicked.emit(lat, lon)
                return
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class MapInspectorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Geoplanetary Map Inspector")
        self.resize(1460, 900)

        self.full_rgb: np.ndarray | None = None
        self.altitude_rgb: np.ndarray | None = None
        self.biome_rgb: np.ndarray | None = None
        self.temp_rgb: np.ndarray | None = None
        self.wind_rgb: np.ndarray | None = None
        self.current_rgb: np.ndarray | None = None
        self.points: list[tuple[float, float]] = []

        self.view = MapView(self)
        self.view.hovered.connect(self._on_hover)
        self.view.clicked.connect(self._on_click)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)
        sidebar = QWidget()
        side_layout = QVBoxLayout(sidebar)
        scroll.setWidget(sidebar)

        # Planet & Separate PNG Layers
        layer_box = QGroupBox("Layers & Planet")
        lf = QFormLayout(layer_box)
        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(100.0, 100000.0)
        self.radius_spin.setValue(6371.0)
        self.radius_spin.setSuffix(" km")
        self.sea_level_spin = QDoubleSpinBox()
        self.sea_level_spin.setRange(0.0, 1.0)
        self.sea_level_spin.setSingleStep(0.02)
        self.sea_level_spin.setValue(0.50)
        self.sea_level_spin.valueChanged.connect(self._update_overlays)

        self.alt_status = QLabel("Altitude: none")
        self.bio_status = QLabel("Biome: none")
        self.temp_status = QLabel("Temp: none")
        self.wind_status = QLabel("Wind: none")
        self.curr_status = QLabel("Current: none")

        self.load_alt_btn = QPushButton("Load Altitude PNG...")
        self.load_alt_btn.clicked.connect(lambda: self._load_layer("altitude"))
        self.load_bio_btn = QPushButton("Load Biome PNG...")
        self.load_bio_btn.clicked.connect(lambda: self._load_layer("biome"))
        self.load_temp_btn = QPushButton("Load Temperature PNG...")
        self.load_temp_btn.clicked.connect(lambda: self._load_layer("temp"))
        self.load_wind_btn = QPushButton("Load Wind PNG...")
        self.load_wind_btn.clicked.connect(lambda: self._load_layer("wind"))
        self.load_curr_btn = QPushButton("Load Currents PNG...")
        self.load_curr_btn.clicked.connect(lambda: self._load_layer("current"))

        lf.addRow("Radius:", self.radius_spin)
        lf.addRow("Sea Level:", self.sea_level_spin)
        lf.addRow(self.load_alt_btn, self.alt_status)
        lf.addRow(self.load_bio_btn, self.bio_status)
        lf.addRow(self.load_temp_btn, self.temp_status)
        lf.addRow(self.load_wind_btn, self.wind_status)
        lf.addRow(self.load_curr_btn, self.curr_status)
        side_layout.addWidget(layer_box)

        # Tool mode
        tool_box = QGroupBox("Tool Mode")
        tl = QVBoxLayout(tool_box)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Pan / Zoom",
            "Geodesic Distance / Flight Path",
            "Spherical Area Polygon",
            "A* Pathfind (2 clicks)",
        ])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        tl.addWidget(self.mode_combo)

        self.clear_btn = QPushButton("Clear Points & Overlays")
        self.clear_btn.clicked.connect(self._clear_all)
        tl.addWidget(self.clear_btn)

        self.result_label = QLabel("Load a base map PNG to begin.")
        self.result_label.setWordWrap(True)
        tl.addWidget(self.result_label)
        side_layout.addWidget(tool_box)

        # A* Climate / Terrain profile
        astar_box = QGroupBox("Climate & Terrain A*")
        af = QFormLayout(astar_box)
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(list(TRAVEL_PROFILES.keys()))
        self.profile_combo.currentIndexChanged.connect(self._update_overlays)

        self.wind_enc_combo = QComboBox()
        self.wind_enc_combo.addItems(VECTOR_ENCODINGS)
        self.wind_enc_combo.setCurrentText("colormap_scalar")
        self.curr_enc_combo = QComboBox()
        self.curr_enc_combo.addItems(VECTOR_ENCODINGS)
        self.curr_enc_combo.setCurrentText("colormap_scalar")
        self.wind_enc_combo.currentIndexChanged.connect(self._update_overlays)
        self.curr_enc_combo.currentIndexChanged.connect(self._update_overlays)

        self.astar_w_spin = QSpinBox()
        self.astar_w_spin.setRange(120, 2000)
        self.astar_w_spin.setValue(800)
        self.snap_chk = QCheckBox("Snap blocked start/goal")
        self.snap_chk.setChecked(True)
        self.heatmap_chk = QCheckBox("Show cost heatmap")
        self.heatmap_chk.toggled.connect(self._update_overlays)
        self.heatmap_slider = QSlider(Qt.Horizontal)
        self.heatmap_slider.setRange(10, 90)
        self.heatmap_slider.setValue(45)
        self.heatmap_slider.valueChanged.connect(self._update_overlays)

        self.quiver_combo = QComboBox()
        self.quiver_combo.addItems(["Off", "Wind Vectors", "Current Vectors"])
        self.quiver_combo.currentIndexChanged.connect(self._update_overlays)
        self.quiver_stride_spin = QSpinBox()
        self.quiver_stride_spin.setRange(2, 32)
        self.quiver_stride_spin.setValue(8)
        self.quiver_stride_spin.valueChanged.connect(self._update_overlays)
        self.quiver_status = QLabel("Quiver: off")

        af.addRow("Profile:", self.profile_combo)
        af.addRow("Wind Enc:", self.wind_enc_combo)
        af.addRow("Current Enc:", self.curr_enc_combo)
        af.addRow("Grid Width:", self.astar_w_spin)
        af.addRow(self.snap_chk)
        af.addRow(self.heatmap_chk)
        af.addRow("Heat Alpha:", self.heatmap_slider)
        af.addRow("Quiver:", self.quiver_combo)
        af.addRow("Quiver Stride:", self.quiver_stride_spin)
        af.addRow(self.quiver_status)
        side_layout.addWidget(astar_box)

        # Reprojection
        proj_box = QGroupBox("Reprojection")
        prl = QFormLayout(proj_box)
        self.proj_combo = QComboBox()
        self.proj_combo.addItems([
            "equirectangular",
            "orthographic",
            "mollweide",
            "robinson",
            "mercator",
            "polar_north",
            "polar_south",
        ])
        self.center_lat_spin = QDoubleSpinBox()
        self.center_lat_spin.setRange(-90.0, 90.0)
        self.center_lon_spin = QDoubleSpinBox()
        self.center_lon_spin.setRange(-180.0, 180.0)
        self.proj_btn = QPushButton("Preview Projection")
        self.proj_btn.clicked.connect(self._apply_projection)
        self.export_proj_btn = QPushButton("Export Reprojected PNG")
        self.export_proj_btn.clicked.connect(self._export_projection)
        prl.addRow("Projection:", self.proj_combo)
        prl.addRow("Center Lat:", self.center_lat_spin)
        prl.addRow("Center Lon:", self.center_lon_spin)
        prl.addRow(self.proj_btn)
        prl.addRow(self.export_proj_btn)
        side_layout.addWidget(proj_box)

        side_layout.addStretch(1)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.view, stretch=1)
        layout.addWidget(scroll)
        self.setCentralWidget(central)

        file_menu = self.menuBar().addMenu("&File")
        open_act = QAction("&Open Base Map PNG...", self)
        open_act.triggered.connect(self._open_map)
        file_menu.addAction(open_act)

        self.status = QStatusBar()
        self.setStatusBar(self.status)

    def _open_map(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Base Map PNG", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        self.full_rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        self.view.set_image_rgb(self.full_rgb, fit=True)
        self.points.clear()
        self.view.clear_overlays()
        self.proj_combo.setCurrentText("equirectangular")
        self.result_label.setText(f"Base: {Path(path).name} ({self.full_rgb.shape[1]}x{self.full_rgb.shape[0]})")
        self._update_overlays()

    def _load_layer(self, kind: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, f"Open {kind.title()} PNG", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        if self.full_rgb is not None and arr.shape[:2] != self.full_rgb.shape[:2]:
            QMessageBox.warning(
                self,
                "Resolution Mismatch",
                f"{kind} is {arr.shape[1]}x{arr.shape[0]} vs base {self.full_rgb.shape[1]}x{self.full_rgb.shape[0]}; resizing automatically during cost build.",
            )
        name = Path(path).name
        if kind == "altitude":
            self.altitude_rgb = arr
            self.alt_status.setText(f"Alt: {name[:18]}")
        elif kind == "biome":
            self.biome_rgb = arr
            self.bio_status.setText(f"Biome: {name[:18]}")
        elif kind == "temp":
            self.temp_rgb = arr
            self.temp_status.setText(f"Temp: {name[:18]}")
        elif kind == "wind":
            self.wind_rgb = arr
            self.wind_status.setText(f"Wind: {name[:18]}")
        elif kind == "current":
            self.current_rgb = arr
            self.curr_status.setText(f"Curr: {name[:18]}")
        self._update_overlays()

    def _current_profile(self) -> TravelProfile:
        return TRAVEL_PROFILES[self.profile_combo.currentText()]

    def _build_field(self, gw: int) -> ClimateCostField:
        gh = max(50, gw // 2)
        return build_climate_cost_field(
            base_rgb=self.full_rgb,
            altitude_rgb=self.altitude_rgb,
            biome_rgb=self.biome_rgb,
            temp_rgb=self.temp_rgb,
            wind_rgb=self.wind_rgb,
            current_rgb=self.current_rgb,
            grid_w=gw,
            grid_h=gh,
            profile=self._current_profile(),
            sea_level=self.sea_level_spin.value(),
            wind_encoding=self.wind_enc_combo.currentText(),
            current_encoding=self.curr_enc_combo.currentText(),
        )

    def _update_overlays(self) -> None:
        if self.full_rgb is None:
            self.view.set_heatmap_rgba(None)
            self.view.set_quiver_vectors(None, None, visible=False)
            self.quiver_status.setText("Quiver: off")
            return

        need_heat = self.heatmap_chk.isChecked()
        quiver_mode = self.quiver_combo.currentText()
        need_quiver = quiver_mode != "Off"

        if not need_heat and not need_quiver:
            self.view.set_heatmap_rgba(None)
            self.view.set_quiver_vectors(None, None, visible=False)
            self.quiver_status.setText("Quiver: off")
            return

        gw = min(800, self.astar_w_spin.value())
        field = self._build_field(gw)
        gh, gw = field.cost.shape

        if need_heat:
            blocked = field.cost >= BLOCKED_COST
            log_c = np.log1p(np.clip(field.cost, 0.0, 100.0))
            denom = max(1e-6, float(log_c[~blocked].max())) if np.any(~blocked) else 1.0
            norm = np.clip(log_c / denom, 0.0, 1.0)
            rgba = np.zeros((gh, gw, 4), dtype=np.uint8)
            rgba[:, :, 0] = (norm * 255).astype(np.uint8)
            rgba[:, :, 1] = ((1.0 - np.abs(norm - 0.5) * 2.0) * 180).astype(np.uint8)
            rgba[:, :, 2] = ((1.0 - norm) * 220).astype(np.uint8)
            rgba[:, :, 3] = 180
            rgba[blocked] = np.array([180, 20, 60, 200], dtype=np.uint8)
            self.view.set_heatmap_rgba(rgba, opacity=self.heatmap_slider.value() / 100.0)
        else:
            self.view.set_heatmap_rgba(None)

        if need_quiver:
            stride = self.quiver_stride_spin.value()
            if quiver_mode == "Wind Vectors":
                enc = self.wind_enc_combo.currentText()
                u, v = field.wind_u, field.wind_v
            else:
                enc = self.curr_enc_combo.currentText()
                u, v = field.curr_u, field.curr_v

            if enc in ("colormap_scalar", "magnitude_only"):
                self.view.set_quiver_vectors(None, None, visible=False)
                self.quiver_status.setText(f"Quiver: 0 ({enc} is scalar-only)")
            else:
                count = self.view.set_quiver_vectors(u, v, stride=stride, visible=True)
                self.quiver_status.setText(f"Quiver: {count} vectors ({enc})")
        else:
            self.view.set_quiver_vectors(None, None, visible=False)
            self.quiver_status.setText("Quiver: off")

    def _on_mode_changed(self, idx: int) -> None:
        modes = ["pan", "geodesic", "area", "astar"]
        self.view.tool_mode = modes[idx]
        self.view.setDragMode(QGraphicsView.ScrollHandDrag if idx == 0 else QGraphicsView.NoDrag)
        self.points.clear()
        self.view.clear_overlays()

    def _clear_all(self) -> None:
        self.points.clear()
        self.view.clear_overlays()
        self.result_label.setText("Cleared.")

    def _on_hover(self, lat: float, lon: float, px: int, py: int) -> None:
        self.status.showMessage(f"lat: {lat:+.3f}°   lon: {lon:+.3f}°   px: ({px}, {py})")

    def _on_click(self, lat: float, lon: float) -> None:
        if self.full_rgb is None:
            return
        r_km = self.radius_spin.value()
        mode = self.view.tool_mode

        if mode == "geodesic":
            if len(self.points) >= 2:
                self.points.clear()
                self.view.clear_overlays()
            self.points.append((lat, lon))
            if len(self.points) == 2:
                (la1, lo1), (la2, lo2) = self.points
                d = great_circle_distance(la1, lo1, la2, lo2, r_km)
                brg = initial_bearing(la1, lo1, la2, lo2)
                curve = slerp_geodesic(la1, lo1, la2, lo2, steps=240)
                self.view.draw_latlon_polyline(curve, QColor("#00e5ff"), width=2.5)
                self.result_label.setText(f"Distance: {d:,.2f} km\nInitial bearing: {brg:.1f}°")
            else:
                self.result_label.setText(f"Start: ({lat:+.2f}°, {lon:+.2f}°)\nClick destination...")

        elif mode == "area":
            self.points.append((lat, lon))
            self.view.clear_overlays()
            self.view.draw_latlon_polyline(self.points, QColor("#ffbe0b"), width=2.2, closed=len(self.points) >= 3)
            if len(self.points) >= 3:
                area = spherical_polygon_area_km2(self.points, r_km)
                self.result_label.setText(f"Vertices: {len(self.points)}\nSpherical Area: {area:,.1f} km²")
            else:
                self.result_label.setText(f"Vertices: {len(self.points)} (need ≥ 3)")

        elif mode == "astar":
            if len(self.points) >= 2:
                self.points.clear()
                self.view.clear_overlays()
            self.points.append((lat, lon))
            if len(self.points) == 2:
                self._run_astar(self.points[0], self.points[1], r_km)
            else:
                self.result_label.setText(f"A* Start: ({lat:+.2f}°, {lon:+.2f}°)\nClick goal...")

    def _run_astar(self, start: tuple[float, float], goal: tuple[float, float], r_km: float) -> None:
        if self.full_rgb is None:
            return
        profile = self._current_profile()
        field = self._build_field(self.astar_w_spin.value())
        path, snap_s, snap_g, total_cost = astar_climate_sphere(
            field,
            profile,
            start,
            goal,
            r_km,
            snap_blocked=self.snap_chk.isChecked(),
        )
        if not path:
            self.result_label.setText("No valid path found under this profile/layers.")
            return
        self.view.draw_latlon_polyline(path, QColor("#ff3b30"), width=2.6)
        dist = sum(
            great_circle_distance(path[i][0], path[i][1], path[i + 1][0], path[i + 1][1], r_km)
            for i in range(len(path) - 1)
        )
        notes = []
        if snap_s:
            notes.append(f"start snapped → ({snap_s[0]:+.1f}°, {snap_s[1]:+.1f}°)")
        if snap_g:
            notes.append(f"goal snapped → ({snap_g[0]:+.1f}°, {snap_g[1]:+.1f}°)")
        extra = ("\n" + "\n".join(notes)) if notes else ""
        self.result_label.setText(
            f"[{profile.name}]\nSteps: {len(path)} · Dist: {dist:,.2f} km\nEff. cost: {total_cost:,.1f}{extra}"
        )

    def _apply_projection(self) -> None:
        if self.full_rgb is None:
            return
        mode = self.proj_combo.currentText()
        out = reproject_equirectangular(
            self.full_rgb,
            mode=mode,
            out_w=1600,
            out_h=900,
            center_lat=self.center_lat_spin.value(),
            center_lon=self.center_lon_spin.value(),
        )
        self.view.set_image_rgb(out, fit=True)
        self.view.clear_overlays()
        self.view.set_heatmap_rgba(None)
        self.view.set_quiver_vectors(None, None, visible=False)
        self.quiver_status.setText("Quiver: off")

    def _export_projection(self) -> None:
        if self.full_rgb is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Reprojected PNG", "", "PNG (*.png)")
        if not path:
            return
        mode = self.proj_combo.currentText()
        out = reproject_equirectangular(
            self.full_rgb,
            mode=mode,
            out_w=3200,
            out_h=1600,
            center_lat=self.center_lat_spin.value(),
            center_lon=self.center_lon_spin.value(),
        )
        Image.fromarray(out).save(path)
        QMessageBox.information(self, "Exported", f"Saved {path}")


def main() -> int:
    app = QApplication(sys.argv)
    win = MapInspectorWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())