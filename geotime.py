#!/usr/bin/env python3
"""
Geologic time for the planet generator.

Every seed defines a planet at age 0 ("the present" of that seed). This module
lets the same seed be viewed at any other age, in million years (negative =
the past, positive = the future):

  * Plates drift. Each plate's seed point rotates about its Euler pole at a
    rate proportional to its angular speed (`PLATE_DEG_PER_MYR_PER_UNIT`).
  * Crust rides with its plate. The continental/detail noise that makes a
    plate's continents is sampled at coordinates rotated back by the plate's
    accumulated motion, so continents drift, rift apart and collide instead of
    the terrain being re-rolled.
  * Mountains have memory. A short orogeny simulation (coarse grid) steps the
    plates through the preceding `OROGENY_HISTORY_MYR`, builds belts where
    plates converge and rifts where they diverge, advects the belts along with
    the plates, and lets them erode away with an e-folding time of
    `OROGENY_DECAY_MYR`. Old ranges therefore persist for a while after the
    collision that raised them and are carried away from the boundary.

Everything is a deterministic function of (seed, age): the same seed and age
always give the same planet, and frames at neighbouring ages are consistent.
"""
import numpy as np
from scipy.ndimage import map_coordinates

from wg_common import DTYPE, box_blur, shift_north, shift_south

PLATE_DEG_PER_MYR_PER_UNIT = 0.4   # plate angular speed units (0.4-1.2) -> degrees per million years
OROGENY_HISTORY_MYR = 240.0        # how far back the mountain-building memory reaches
OROGENY_STEP_MYR = 12.0            # integration step of the orogeny simulation
OROGENY_DECAY_MYR = 110.0          # e-folding time of mountain belts / rifts (erosion, thermal decay)
OROGENY_MAX_WIDTH = 400            # the orogeny simulation runs at most this wide, then is upsampled


def rotate_xyz(x, y, z, kx, ky, kz, ang):
    """Rodrigues rotation of the point(s) (x, y, z) about unit axis (kx, ky, kz)
    by `ang` radians. All arguments may be scalars or broadcastable arrays."""
    c, s = np.cos(ang), np.sin(ang)
    dot = kx * x + ky * y + kz * z
    cx, cy, cz = ky * z - kz * y, kz * x - kx * z, kx * y - ky * x
    f = 1.0 - c
    return (x * c + cx * s + kx * dot * f,
            y * c + cy * s + ky * dot * f,
            z * c + cz * s + kz * dot * f)


def plate_angles(speeds, age_myr):
    """Accumulated rotation (radians) of each plate after `age_myr`."""
    return np.radians(PLATE_DEG_PER_MYR_PER_UNIT * np.asarray(speeds, dtype=np.float64) * age_myr)


def seeds_at(seeds0, poles, speeds, age_myr):
    """Plate seed points at `age_myr`: each seed rotated about its Euler pole."""
    ang = plate_angles(speeds, age_myr)
    out = np.empty_like(seeds0, dtype=np.float64)
    for i in range(len(seeds0)):
        out[i] = rotate_xyz(seeds0[i, 0], seeds0[i, 1], seeds0[i, 2],
                            poles[i, 0], poles[i, 1], poles[i, 2], ang[i])
    return out


def back_rotated_coords(px, py, pz, plate_id, poles, speeds, age_myr):
    """Where each pixel's crust sat at age 0: the pixel position rotated back by
    its plate's accumulated motion. Sampling the terrain noise here makes the
    continents move with their plates."""
    ang = plate_angles(speeds, age_myr)[plate_id]
    k = poles[plate_id]
    qx, qy, qz = rotate_xyz(px.astype(np.float64), py.astype(np.float64), pz.astype(np.float64),
                            k[..., 0], k[..., 1], k[..., 2], -ang)
    return qx.astype(DTYPE), qy.astype(DTYPE), qz.astype(DTYPE)


def _nearest_plate(seeds, px, py, pz):
    best = np.full(px.shape, -np.inf, dtype=np.float32)
    pid = np.zeros(px.shape, dtype=np.int32)
    for i in range(len(seeds)):
        d = (seeds[i, 0] * px + seeds[i, 1] * py + seeds[i, 2] * pz).astype(np.float32)
        better = d > best
        best = np.where(better, d, best)
        pid = np.where(better, i, pid)
    return pid


def orogeny_field(seeds0, poles, speeds, age_myr, H, W, blur_radius, blur_passes,
                  reference=None, history_myr=None, step_myr=None, decay_myr=None):
    """Mountain-belt / rift field (positive = convergent uplift, negative =
    rifting) at `age_myr`, shape (H, W), built by stepping plate motion through
    the preceding history on a coarse grid. `blur_radius`/`blur_passes` are the
    full-resolution smoothing settings of the main generator (the radius is
    rescaled for the coarse grid). If `reference` (a full-resolution stress
    field) is given, the result is rescaled so its extremes match it, keeping
    terrain heights comparable with the age-less generator."""
    history_myr = OROGENY_HISTORY_MYR if history_myr is None else history_myr
    step_myr = OROGENY_STEP_MYR if step_myr is None else step_myr
    decay_myr = OROGENY_DECAY_MYR if decay_myr is None else decay_myr

    s = max(1, int(np.ceil(W / OROGENY_MAX_WIDTH)))
    Hc, Wc = max(24, H // s), max(48, W // s)
    lon = np.linspace(-np.pi, np.pi, Wc, endpoint=False)
    lat = np.pi / 2 - (np.arange(Hc) + 0.5) * (np.pi / Hc)
    lon_g, lat_g = np.meshgrid(lon, lat)
    cl, sl, co, so = np.cos(lat_g), np.sin(lat_g), np.cos(lon_g), np.sin(lon_g)
    px, py, pz = (cl * co), (cl * so), sl
    east = (-so, co, np.zeros_like(so))
    north = (-sl * co, -sl * so, cl)
    rb = max(1, int(round(blur_radius * Wc / W)))

    n_steps = max(1, int(np.ceil(history_myr / step_myr)))
    times = [age_myr - step_myr * (n_steps - 1 - k) for k in range(n_steps)]
    decay = float(np.exp(-step_myr / decay_myr))
    step_ang = plate_angles(speeds, step_myr)

    M = np.zeros((Hc, Wc), dtype=DTYPE)
    for k, t in enumerate(times):
        seeds = seeds_at(seeds0, poles, speeds, t)
        pid = _nearest_plate(seeds, px, py, pz)
        pole = poles[pid]
        w = np.asarray(speeds)[pid]
        # plate velocity = speed * (pole x position)
        vx = w * (pole[..., 1] * pz - pole[..., 2] * py)
        vy = w * (pole[..., 2] * px - pole[..., 0] * pz)
        vz = w * (pole[..., 0] * py - pole[..., 1] * px)

        stress = np.zeros((Hc, Wc), dtype=DTYPE)
        for shift_fn, nb_pid, axis, sign in (
                (lambda a: np.roll(a, -1, axis=1), np.roll(pid, -1, axis=1), east, +1),
                (lambda a: np.roll(a, 1, axis=1), np.roll(pid, 1, axis=1), east, -1),
                (shift_north, shift_north(pid), north, +1),
                (shift_south, shift_south(pid), north, -1)):
            dvx, dvy, dvz = shift_fn(vx) - vx, shift_fn(vy) - vy, shift_fn(vz) - vz
            conv = -sign * (dvx * axis[0] + dvy * axis[1] + dvz * axis[2])
            stress += np.where(nb_pid != pid, conv, 0.0).astype(DTYPE)
        for _ in range(blur_passes):
            stress = box_blur(stress, rb)

        if k > 0:   # carry the existing belts along with the plates (semi-Lagrangian)
            qx, qy, qz = rotate_xyz(px, py, pz, pole[..., 0], pole[..., 1], pole[..., 2], -step_ang[pid])
            row = (np.pi / 2 - np.arcsin(np.clip(qz, -1, 1))) / np.pi * Hc - 0.5
            col = (np.arctan2(qy, qx) + np.pi) / (2 * np.pi) * Wc - 0.5
            M = map_coordinates(M, [np.clip(row, 0, Hc - 1), col], order=1, mode='grid-wrap').astype(DTYPE)
        M = (decay * M + (1.0 - decay) * stress).astype(DTYPE)

    # upsample to the full grid (periodic in longitude)
    rows = (np.arange(H) + 0.5) * Hc / H - 0.5
    cols = (np.arange(W) + 0.5) * Wc / W - 0.5
    rr, cc = np.meshgrid(np.clip(rows, 0, Hc - 1), cols, indexing='ij')
    full = map_coordinates(M, [rr, cc], order=1, mode='grid-wrap').astype(DTYPE)

    if reference is not None:
        ref = float(np.percentile(np.abs(reference), 99.5))
        cur = float(np.percentile(np.abs(full), 99.5))
        if cur > 1e-12 and ref > 0:
            full = (full * (ref / cur)).astype(DTYPE)
    return full


def describe_age(age_myr):
    """Human-readable label, e.g. 'present', '120 Myr in the future', '65 Myr ago'."""
    if abs(age_myr) < 1e-9:
        return "present"
    return f"{abs(age_myr):g} Myr {'in the future' if age_myr > 0 else 'ago'}"
