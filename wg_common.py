"""Shared low-level helpers for the planet generator (world-gen-2.py) and its
optional modules (geopolitics.py, fauna.py, geotime.py). Pure numpy, no state."""
import numpy as np
from PIL import Image

DTYPE = np.float32
CHUNK_ROWS = 256


def _pole_pad(a, r):
    """Pad `r` rows above and below by reflecting ACROSS the pole: the row
    beyond a pole is the mirror row on the opposite meridian (lon + 180 deg).
    This is the correct sphere topology for a cell-centred latitude grid
    (no row sits exactly on a pole), replacing the old mode='edge' pad that
    imposed a hard Neumann wall at both poles."""
    r = min(r, a.shape[0])
    half = a.shape[1] // 2
    top = np.roll(a[:r][::-1], half, axis=1)
    bot = np.roll(a[-r:][::-1], half, axis=1)
    return np.concatenate([top, a, bot], axis=0)


def shift_north(a):
    o = np.empty_like(a); o[1:] = a[:-1]; o[0] = np.roll(a[0], a.shape[1] // 2); return o


def shift_south(a):
    o = np.empty_like(a); o[:-1] = a[1:]; o[-1] = np.roll(a[-1], a.shape[1] // 2); return o


def box_blur(arr, radius):
    k = 2 * radius + 1
    p = np.pad(arr, ((0, 0), (radius, radius)), mode='wrap')
    cs = np.cumsum(p, axis=1)
    cs = np.concatenate([np.zeros((arr.shape[0], 1), dtype=arr.dtype), cs], axis=1)
    h = (cs[:, k:] - cs[:, :-k]) / k
    p = _pole_pad(h, radius)
    cs = np.cumsum(p, axis=0)
    cs = np.concatenate([np.zeros((1, h.shape[1]), dtype=arr.dtype), cs], axis=0)
    return ((cs[k:, :] - cs[:-k, :]) / k).astype(arr.dtype)


def save_gray(arr, path):
    a = arr.astype(np.float32)
    rng_ = float(a.max() - a.min())
    if rng_ < 1e-9:      # constant field: mid-grey, not a misleading all-black image
        a = np.full_like(a, 0.5)
    else:
        a = (a - a.min()) / rng_
    Image.fromarray((a * 255).astype(np.uint8)).save(path)


def norm01(a):
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / (hi - lo + 1e-9)).astype(DTYPE)
