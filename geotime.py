#!/usr/bin/env python3
"""
Geologic time and lithospheric geophysics for the planet generator.

Every seed defines a planet at age 0 ("the present" of that seed). This module
models lithospheric plates and crustal evolution at any age in million years
(negative = the past, 0 = present, positive = the future):

  * Organic plate boundaries (`assign_plates`). Unit-sphere coordinates are
    domain-warped by low-frequency 3D noise prior to Voronoi seed lookup so
    plate sutures form curved, jagged geological boundaries rather than
    straight great-circle arcs, while rigid-body Euler velocities
    v = omega_i x r are evaluated on the unwarped sphere so v . r = 0.
  * Subduction polarity & transform shear (`boundary_kinematics`). Across
    convergent sutures, denser oceanic lithosphere subducts beneath more
    buoyant continental lithosphere, identifying the overriding plate where
    slab dehydration generates arc volcanism.
  * Airy isostasy & crustal evolution (`evolve_lithosphere`). Continental
    crust (rho_c ~ 2700 kg/m^3) thickens isostatically during continent-
    continent collisions and stretches/thins during rifting until basaltic
    oceanic crust (rho_o ~ 2900 kg/m^3) upwells at spreading ridges.
  * Half-space thermal cooling of oceanic lithosphere. Newly upwelled oceanic
    crust starts warm at mid-ocean ridge depth (thermal age = 0) and
    subsides proportionally to sqrt(min(age, 80 Myr)) as it spreads away.
  * Smooth Lagrangian displacement field dX(x, t) for full-resolution surface
    noise. At age = 0 (or None), displacement is identically zero so
    full-resolution continental and detail FBM evaluate directly on the
    exact unit sphere with zero grid-interpolation artifacts.
"""
import numpy as np
from scipy.ndimage import map_coordinates

from wg_common import DTYPE, _pole_pad, box_blur, shift_north, shift_south

# ── Kinematics & time-stepping ──────────────────────────────────────────
PLATE_DEG_PER_MYR_PER_UNIT = 0.4   # plate angular speed units (0.4-1.2) -> deg / Myr
OROGENY_HISTORY_MYR = 240.0        # tectonic memory window (Myr)
OROGENY_STEP_MYR = 12.0            # integration step of the coarse lithospheric solver (Myr)
OROGENY_DECAY_MYR = 110.0          # e-folding denudation / relaxation time of mountain belts (Myr)
OROGENY_MAX_WIDTH = 480            # coarse lithospheric solver max width before upsampling

# ── Physical constants & Airy isostasy ──────────────────────────────────
RHO_MANTLE = 3300.0                # asthenospheric mantle density (kg/m^3)
RHO_CONT   = 2700.0                # continental crust density (kg/m^3)
RHO_OCEAN  = 2900.0                # oceanic crust density (kg/m^3)
RHO_WATER  = 1025.0                # seawater density (kg/m^3)

# Dimensionless Airy isostatic compensation ratios:
#   subaerial: (rho_m - rho_c) / rho_m  ~ 0.182
#   submarine: (rho_m - rho_c) / (rho_m - rho_w) ~ 0.264
ISOSTASY_SUBAERIAL = (RHO_MANTLE - RHO_CONT) / RHO_MANTLE
ISOSTASY_SUBMARINE = (RHO_MANTLE - RHO_CONT) / (RHO_MANTLE - RHO_WATER)

# ── Seafloor thermal cooling (Parsons-Sclater / half-space) ─────────────
OCEAN_THERMAL_PLATE_AGE_MYR = 80.0 # thermal age where oceanic cooling flattens (Myr)
RIDGE_CREST_UPLIFT = 0.18          # bathymetric elevation of zero-age ridge crest above abyssal plain

# ── Crustal thickening, rifting & warp scales ───────────────────────────
PLATE_WARP_FREQ = 4.5              # spatial frequency of plate-suture domain warp
PLATE_WARP_AMP  = 0.045            # angular warp amplitude on unit sphere (~2.6 deg)
COLLISION_THICKEN_RATE = 0.48      # continental crustal thickening rate at convergent sutures
RIFT_THIN_RATE = 0.44              # continental crustal thinning rate at divergent rifts


def rotate_xyz(x, y, z, kx, ky, kz, ang):
    """Rodrigues rotation of point(s) (x, y, z) about unit axis (kx, ky, kz)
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
    """Rigid per-plate back-rotation to age 0 (kept for API compatibility)."""
    ang = plate_angles(speeds, age_myr)[plate_id]
    k = poles[plate_id]
    qx, qy, qz = rotate_xyz(px.astype(np.float64), py.astype(np.float64), pz.astype(np.float64),
                            k[..., 0], k[..., 1], k[..., 2], -ang)
    return qx.astype(DTYPE), qy.astype(DTYPE), qz.astype(DTYPE)


def compute_plate_warp(px, py, pz, fbm_fn, freq=PLATE_WARP_FREQ):
    """Evaluate a 3-component domain-warp field on the unit sphere so plate
    boundaries form natural geological sutures instead of straight arcs."""
    wx = fbm_fn(px + np.float32(3.7), py - np.float32(1.9), pz + np.float32(5.1), freq)
    wy = fbm_fn(px - np.float32(6.2), py + np.float32(4.4), pz - np.float32(2.8), freq)
    wz = fbm_fn(px + np.float32(1.3), py + np.float32(7.1), pz - np.float32(4.6), freq)
    return wx.astype(DTYPE), wy.astype(DTYPE), wz.astype(DTYPE)


def assign_plates(px, py, pz, plate_seeds, warp_xyz=None, warp_amp=PLATE_WARP_AMP, chunk_rows=256):
    """Assign each grid cell to its nearest plate seed using domain-warped
    unit-sphere coordinates so sutures curve organically."""
    H, W = px.shape
    num_plates = len(plate_seeds)
    plate_id = np.zeros((H, W), dtype=np.int32)
    has_warp = warp_xyz is not None and warp_amp > 0.0

    for r0 in range(0, H, chunk_rows):
        r1 = min(r0 + chunk_rows, H)
        qx = px[r0:r1]
        qy = py[r0:r1]
        qz = pz[r0:r1]
        if has_warp:
            wx, wy, wz = warp_xyz[0][r0:r1], warp_xyz[1][r0:r1], warp_xyz[2][r0:r1]
            qx = qx + np.float32(warp_amp) * wx
            qy = qy + np.float32(warp_amp) * wy
            qz = qz + np.float32(warp_amp) * wz
            inv_n = np.float32(1.0) / np.sqrt(qx * qx + qy * qy + qz * qz + np.float32(1e-12))
            qx, qy, qz = qx * inv_n, qy * inv_n, qz * inv_n

        best_dot = np.full(qx.shape, -np.inf, dtype=DTYPE)
        pid_c = np.zeros(qx.shape, dtype=np.int32)
        for i in range(num_plates):
            sx, sy, sz = float(plate_seeds[i, 0]), float(plate_seeds[i, 1]), float(plate_seeds[i, 2])
            d = (sx * qx + sy * qy + sz * qz).astype(DTYPE)
            better = d > best_dot
            best_dot = np.where(better, d, best_dot)
            pid_c = np.where(better, i, pid_c)
        plate_id[r0:r1] = pid_c

    return plate_id


def plate_velocities(px, py, pz, plate_id, euler_poles, angular_speeds):
    """Tangent rigid-plate velocity v = omega_i x r on the unwarped unit sphere."""
    pole_x = euler_poles[plate_id, 0].astype(DTYPE)
    pole_y = euler_poles[plate_id, 1].astype(DTYPE)
    pole_z = euler_poles[plate_id, 2].astype(DTYPE)
    speed = angular_speeds[plate_id].astype(DTYPE)
    vel_x = speed * (pole_y * pz - pole_z * py)
    vel_y = speed * (pole_z * px - pole_x * pz)
    vel_z = speed * (pole_x * py - pole_y * px)
    return vel_x, vel_y, vel_z


def boundary_kinematics(plate_id, vel_x, vel_y, vel_z,
                        east_x, east_y, north_x, north_y, north_z,
                        crust_buoyancy=None, sea_thresh=0.0,
                        blur_radius=8, blur_passes=3):
    """Compute boundary convergence/divergence, transform shear, and overriding-plate
    subduction arc potential along warped plate sutures.

    Returns (stress_smooth, arc_potential) where:
      * stress_smooth > 0 at convergent boundaries, < 0 at divergent rifts.
      * arc_potential >= 0 on the overriding plate inboard of subduction zones.
    """
    plate_E = np.roll(plate_id, -1, axis=1)
    plate_W = np.roll(plate_id,  1, axis=1)
    plate_N = shift_north(plate_id)
    plate_S = shift_south(plate_id)

    stress = np.zeros_like(vel_x, dtype=DTYPE)
    arc_raw = np.zeros_like(vel_x, dtype=DTYPE)

    neighbors = (
        (lambda a: np.roll(a, -1, axis=1), plate_E, True,  +1),
        (lambda a: np.roll(a,  1, axis=1), plate_W, True,  -1),
        (shift_north,                      plate_N, False, +1),
        (shift_south,                      plate_S, False, -1),
    )

    for shift_fn, plate_nb, is_east, sign in neighbors:
        diff_plate = plate_nb != plate_id
        if not diff_plate.any():
            continue
        dvx = shift_fn(vel_x) - vel_x
        dvy = shift_fn(vel_y) - vel_y
        dvz = shift_fn(vel_z) - vel_z
        if is_east:
            conv = -sign * (dvx * east_x + dvy * east_y)
            shear = np.abs(dvx * north_x + dvy * north_y + dvz * north_z)
        else:
            conv = -sign * (dvx * north_x + dvy * north_y + dvz * north_z)
            shear = np.abs(dvx * east_x + dvy * east_y)

        # Transpressional component adds minor uplift on oblique boundaries
        boundary_stress = conv + np.float32(0.15) * shear * np.sign(conv)
        stress += np.where(diff_plate, boundary_stress, 0.0).astype(DTYPE)

        # Subduction polarity: denser/thinner crust (lower buoyancy) subducts beneath
        # more buoyant crust, generating arc volcanism on the overriding plate.
        conv_pos = np.maximum(conv, 0.0)
        if crust_buoyancy is not None:
            nb_buoy = shift_fn(crust_buoyancy)
            overriding = (diff_plate &
                          (crust_buoyancy >= nb_buoy) &
                          (nb_buoy < np.float32(sea_thresh + 0.15)))
            arc_raw += np.where(overriding, conv_pos, 0.0).astype(DTYPE)
        else:
            arc_raw += np.where(diff_plate, conv_pos, 0.0).astype(DTYPE)

    stress_smooth = stress
    arc_smooth = arc_raw
    for _ in range(blur_passes):
        stress_smooth = box_blur(stress_smooth, blur_radius)
        arc_smooth = box_blur(arc_smooth, blur_radius)

    stress_smooth = stress
    arc_smooth = arc_raw
    for _ in range(blur_passes):
        stress_smooth = box_blur(stress_smooth, blur_radius)
        arc_smooth = box_blur(arc_smooth, blur_radius)

    if crust_buoyancy is not None:
        ref_buoy = box_blur(crust_buoyancy, max(2, blur_radius * 2))
        overriding_mask = np.clip(
            np.float32(0.5) + (crust_buoyancy - ref_buoy) / np.float32(0.15),
            0.0, 1.0
        ).astype(DTYPE)
        arc_smooth = (arc_smooth * overriding_mask).astype(DTYPE)

    return stress_smooth, arc_smooth


def _sample_sphere(field, qx, qy, qz):
    """Bilinearly sample an (Hc, Wc) equirectangular field at unit vectors
    (qx, qy, qz) with periodic longitude and cross-pole continuity."""
    Hc, Wc = field.shape
    row = (np.pi / 2.0 - np.arcsin(np.clip(qz, -1.0, 1.0))) / np.pi * Hc - 0.5
    col = (np.arctan2(qy, qx) + np.pi) / (2.0 * np.pi) * Wc
    padded = _pole_pad(field, 1)
    row_p = np.clip(row + 1.0, 0.0, Hc + 1.0)
    return map_coordinates(padded, [row_p, col], order=1, mode='grid-wrap').astype(DTYPE)


def thermal_subsidence_relief(ocean_age_myr, crust_buoyancy, sea_thresh):
    """Parsons-Sclater / half-space thermal cooling relief for oceanic lithosphere.

    Applies strictly to deep oceanic crust (below sea_thresh - 0.04) so coastal
    shelves and shorelines retain full high-frequency fractal relief. Zero-age
    basalt at mid-ocean ridges stands at RIDGE_CREST_UPLIFT above old abyssal
    plains and subsides proportionally to sqrt(min(age, 80 Myr)).
    """
    ocean_depth_below_shelf = np.float32(sea_thresh - 0.04) - crust_buoyancy
    ocean_weight = np.clip(ocean_depth_below_shelf / np.float32(0.22), 0.0, 1.0).astype(DTYPE)
    eff_age = np.minimum(np.maximum(ocean_age_myr, 0.0), np.float32(OCEAN_THERMAL_PLATE_AGE_MYR))
    cooling_frac = np.sqrt(eff_age / np.float32(OCEAN_THERMAL_PLATE_AGE_MYR))
    ridge_relief = np.float32(RIDGE_CREST_UPLIFT) * (np.float32(1.0) - cooling_frac)
    return (ocean_weight * ridge_relief).astype(DTYPE)


def airy_isostatic_delta(crust_delta, crust_buoyancy, sea_thresh):
    """Convert tectonic crustal thickness anomaly `crust_delta` into Airy
    isostatic elevation delta, accounting for seawater loading below `sea_thresh`."""
    ratio = np.where(crust_buoyancy >= np.float32(sea_thresh),
                     np.float32(1.0),
                     np.float32(ISOSTASY_SUBMARINE / ISOSTASY_SUBAERIAL))
    return (crust_delta * ratio).astype(DTYPE)


def evolve_lithosphere(seeds0, poles, speeds, plate_base, age_myr, H, W,
                       continent_fbm_fn, warp_fbm_fn, blur_radius, blur_passes,
                       reference_stress=None, land_fraction=0.30):
    """Simulate coupled lithospheric evolution at `age_myr` (past, present, or future)
    while preserving full-(H, W) analytical noise detail.

    Returns a dict with full-(H, W) fields:
      * `tectonic_delta`: Airy isostatic crustal delta + oceanic ridge thermal
                          bathymetry (added on top of full-res continent_field)
      * `orogeny`:        mountain-belt / rift stress field
      * `arc_potential`:  overriding-plate subduction arc volcanism field
      * `mat_disp`:       smooth Lagrangian displacement (dx, dy, dz) in R^3
                          (identically zero when age_myr is None or 0)
    """
    s = max(1, int(np.ceil(W / OROGENY_MAX_WIDTH)))
    Hc, Wc = max(24, H // s), max(48, W // s)
    lon = np.linspace(-np.pi, np.pi, Wc, endpoint=False, dtype=DTYPE)
    lat = (np.pi / 2.0 - (np.arange(Hc) + 0.5) * (np.pi / Hc)).astype(DTYPE)
    lon_g, lat_g = np.meshgrid(lon, lat)
    cl, sl, co, so = np.cos(lat_g), np.sin(lat_g), np.cos(lon_g), np.sin(lon_g)
    px, py, pz = (cl * co), (cl * so), sl
    east_x, east_y = -so, co
    north_x, north_y, north_z = -sl * co, -sl * so, cl
    rb = max(1, int(round(blur_radius * Wc / W)))

    warp_c = compute_plate_warp(px, py, pz, warp_fbm_fn)
    C0 = continent_fbm_fn(px, py, pz).astype(DTYPE)
    sea_thresh = float(np.percentile(C0, (1.0 - land_fraction) * 100.0))

    # Canonical t = 0 state
    pid0 = assign_plates(px, py, pz, seeds0, warp_xyz=warp_c)
    pb0 = box_blur(np.asarray(plate_base, dtype=DTYPE)[pid0], max(2, Wc // 64))
    crust0 = (C0 + np.float32(0.15) * pb0).astype(DTYPE)

    t_target = 0.0 if age_myr is None else float(age_myr)

    # Fast path at t = 0: zero displacement, exact t = 0 kinematics + ridge bathymetry
    if abs(t_target) < 1e-9:
        vx0, vy0, vz0 = plate_velocities(px, py, pz, pid0, poles, speeds)
        stress0, arc0 = boundary_kinematics(
            pid0, vx0, vy0, vz0, east_x, east_y, north_x, north_y, north_z,
            crust_buoyancy=crust0, sea_thresh=sea_thresh,
            blur_radius=rb, blur_passes=blur_passes)
        div0 = np.maximum(-stress0, 0.0)
        ridge_prox = box_blur(div0, max(3, Wc // 24))
        ridge_prox = ridge_prox / (ridge_prox.max() + np.float32(1e-9))
        ocean_age0 = (np.float32(OCEAN_THERMAL_PLATE_AGE_MYR) *
                      (np.float32(1.0) - np.clip(ridge_prox * np.float32(2.2), 0.0, 1.0))).astype(DTYPE)
        tect0 = thermal_subsidence_relief(ocean_age0, crust0, sea_thresh)
        return _upsample_lithosphere(
            tect0, stress0, arc0, None,
            H, W, Hc, Wc, reference_stress=reference_stress)

    # 1. Causal mountain-belt & subduction-arc memory integrated forward up to t_target
    t_orog_start = t_target - OROGENY_HISTORY_MYR
    n_orog = max(1, int(np.ceil(OROGENY_HISTORY_MYR / OROGENY_STEP_MYR)))
    dt_o = OROGENY_HISTORY_MYR / n_orog
    decay_o = float(np.exp(-dt_o / OROGENY_DECAY_MYR))
    rad_o = np.float32(np.radians(PLATE_DEG_PER_MYR_PER_UNIT * dt_o))
    shear_blur_r = max(4, Wc // 18)

    M = np.zeros((Hc, Wc), dtype=DTYPE)
    arc_accum = np.zeros((Hc, Wc), dtype=DTYPE)
    C_track = crust0.copy()
    for k in range(n_orog):
        t_k = t_orog_start + (k + 1) * dt_o
        seeds_k = seeds_at(seeds0, poles, speeds, t_k)
        pid_k = assign_plates(px, py, pz, seeds_k, warp_xyz=warp_c)
        vx_k, vy_k, vz_k = plate_velocities(px, py, pz, pid_k, poles, speeds)
        stress_k, arc_k = boundary_kinematics(
            pid_k, vx_k, vy_k, vz_k, east_x, east_y, north_x, north_y, north_z,
            crust_buoyancy=C_track, sea_thresh=sea_thresh,
            blur_radius=rb, blur_passes=blur_passes)
        if k > 0:
            svx = box_blur(box_blur(vx_k, shear_blur_r), shear_blur_r)
            svy = box_blur(box_blur(vy_k, shear_blur_r), shear_blur_r)
            svz = box_blur(box_blur(vz_k, shear_blur_r), shear_blur_r)
            qx = px - rad_o * svx
            qy = py - rad_o * svy
            qz = pz - rad_o * svz
            inv_q = np.float32(1.0) / np.sqrt(qx * qx + qy * qy + qz * qz + np.float32(1e-12))
            qx, qy, qz = qx * inv_q, qy * inv_q, qz * inv_q
            M = _sample_sphere(M, qx, qy, qz)
            arc_accum = _sample_sphere(arc_accum, qx, qy, qz)
            C_track = _sample_sphere(C_track, qx, qy, qz)
        M = (np.float32(decay_o) * M + np.float32(1.0 - decay_o) * stress_k).astype(DTYPE)
        arc_accum = (np.float32(decay_o) * arc_accum + np.float32(1.0 - decay_o) * arc_k).astype(DTYPE)

    # 2. Time-reversible crustal thickening/rifting & Lagrangian material mapping
    #    starting from canonical t = 0 state so age -> 0 is strictly continuous.
    n_steps = max(1, int(np.ceil(abs(t_target) / OROGENY_STEP_MYR)))
    dt_signed = t_target / n_steps
    dt_norm = np.float32(dt_signed / 22.0)
    rad_step = np.float32(np.radians(PLATE_DEG_PER_MYR_PER_UNIT * dt_signed))

    C_delta = np.zeros((Hc, Wc), dtype=DTYPE)
    ocean_age = np.where(crust0 < np.float32(sea_thresh), np.float32(45.0), np.float32(0.0)).astype(DTYPE)
    mat_x, mat_y, mat_z = px.copy(), py.copy(), pz.copy()

    for k in range(n_steps):
        t_curr = (k + 1) * dt_signed
        seeds_curr = seeds_at(seeds0, poles, speeds, t_curr)
        pid = assign_plates(px, py, pz, seeds_curr, warp_xyz=warp_c)
        vx, vy, vz = plate_velocities(px, py, pz, pid, poles, speeds)

        C_curr = crust0 + C_delta
        stress, _ = boundary_kinematics(
            pid, vx, vy, vz, east_x, east_y, north_x, north_y, north_z,
            crust_buoyancy=C_curr, sea_thresh=sea_thresh,
            blur_radius=rb, blur_passes=blur_passes)

        # Wide ductile deformation zone prevents sharp velocity steps from
        # pinching or tearing Lagrangian material coordinates across sutures.
        svx = box_blur(box_blur(vx, shear_blur_r), shear_blur_r)
        svy = box_blur(box_blur(vy, shear_blur_r), shear_blur_r)
        svz = box_blur(box_blur(vz, shear_blur_r), shear_blur_r)
        qx = px - rad_step * svx
        qy = py - rad_step * svy
        qz = pz - rad_step * svz
        inv_q = np.float32(1.0) / np.sqrt(qx * qx + qy * qy + qz * qz + np.float32(1e-12))
        qx, qy, qz = qx * inv_q, qy * inv_q, qz * inv_q

        C_delta = _sample_sphere(C_delta, qx, qy, qz)
        ocean_age = _sample_sphere(ocean_age, qx, qy, qz)
        mat_x = _sample_sphere(mat_x, qx, qy, qz)
        mat_y = _sample_sphere(mat_y, qx, qy, qz)
        mat_z = _sample_sphere(mat_z, qx, qy, qz)
        inv_m = np.float32(1.0) / np.sqrt(mat_x * mat_x + mat_y * mat_y + mat_z * mat_z + np.float32(1e-12))
        mat_x, mat_y, mat_z = mat_x * inv_m, mat_y * inv_m, mat_z * inv_m

        # Evaluate t = 0 crust along advected material coordinates for accurate buoyancy
        C_mat = _sample_sphere(crust0, mat_x, mat_y, mat_z) + C_delta
        cont_frac = np.clip((C_mat - np.float32(sea_thresh - 0.15)) / np.float32(0.45), 0.0, 1.0).astype(DTYPE)

        conv_belt = np.maximum(stress, 0.0).astype(DTYPE)
        div_belt = np.maximum(-stress, 0.0).astype(DTYPE)

        C_delta = (C_delta
                   + dt_norm * np.float32(COLLISION_THICKEN_RATE) * conv_belt * cont_frac
                   - dt_norm * np.float32(RIFT_THIN_RATE) * div_belt * (np.float32(0.25) + cont_frac)).astype(DTYPE)
        C_delta = np.clip(C_delta, np.float32(-0.65), np.float32(0.85)).astype(DTYPE)

        active_ridge = (div_belt > np.float32(0.12)) & ((C_mat + C_delta) < np.float32(sea_thresh))
        ocean_age = np.where(
            (C_mat + C_delta) < np.float32(sea_thresh),
            np.where(active_ridge, np.float32(0.0), np.maximum(ocean_age + np.float32(dt_signed), 0.0)),
            np.float32(0.0)
        ).astype(DTYPE)

    C_final = _sample_sphere(crust0, mat_x, mat_y, mat_z) + C_delta
    tect_delta = (airy_isostatic_delta(C_delta, C_final, sea_thresh) +
                  thermal_subsidence_relief(ocean_age, C_final, sea_thresh)).astype(DTYPE)

    disp = (mat_x - px, mat_y - py, mat_z - pz)
    return _upsample_lithosphere(
        tect_delta, M, arc_accum, disp,
        H, W, Hc, Wc, reference_stress=reference_stress)


def _upsample_lithosphere(tect_delta, M, arc_field, disp_xyz, H, W, Hc, Wc, reference_stress=None):
    rows = (np.arange(H) + 0.5) * Hc / H - 0.5
    cols = np.arange(W, dtype=np.float64) * Wc / W
    rr, cc = np.meshgrid(rows, cols, indexing='ij')
    rr_pad = np.clip(rr + 1.0, 0.0, Hc + 1.0)

    def up(arr):
        return map_coordinates(_pole_pad(arr, 1), [rr_pad, cc], order=1, mode='grid-wrap').astype(DTYPE)

    tect_full = up(tect_delta)
    orog_full = up(M)
    arc_full = up(arc_field)

    if disp_xyz is None:
        mat_disp = None
    else:
        mat_disp = (up(disp_xyz[0]), up(disp_xyz[1]), up(disp_xyz[2]))

    if reference_stress is not None:
        ref = float(np.percentile(np.abs(reference_stress), 99.5))
        cur = float(np.percentile(np.abs(orog_full), 99.5))
        if cur > 1e-12 and ref > 0:
            orog_full = (orog_full * np.float32(ref / cur)).astype(DTYPE)

    return {
        "tectonic_delta": tect_full,
        "orogeny": orog_full,
        "arc_potential": arc_full,
        "mat_disp": mat_disp,
    }


def orogeny_field(seeds0, poles, speeds, age_myr, H, W, blur_radius, blur_passes,
                  reference=None, history_myr=None, step_myr=None, decay_myr=None):
    """Backward-compatible wrapper returning the mountain-belt / rift stress field."""
    history_myr = OROGENY_HISTORY_MYR if history_myr is None else history_myr
    step_myr = OROGENY_STEP_MYR if step_myr is None else step_myr
    decay_myr = OROGENY_DECAY_MYR if decay_myr is None else decay_myr

    s = max(1, int(np.ceil(W / OROGENY_MAX_WIDTH)))
    Hc, Wc = max(24, H // s), max(48, W // s)
    lon = np.linspace(-np.pi, np.pi, Wc, endpoint=False, dtype=DTYPE)
    lat = (np.pi / 2 - (np.arange(Hc) + 0.5) * (np.pi / Hc)).astype(DTYPE)
    lon_g, lat_g = np.meshgrid(lon, lat)
    cl, sl, co, so = np.cos(lat_g), np.sin(lat_g), np.cos(lon_g), np.sin(lon_g)
    px, py, pz = (cl * co), (cl * so), sl
    east_x, east_y = -so, co
    north_x, north_y, north_z = -sl * co, -sl * so, cl
    rb = max(1, int(round(blur_radius * Wc / W)))

    n_steps = max(1, int(np.ceil(history_myr / step_myr)))
    times = [age_myr - step_myr * (n_steps - 1 - k) for k in range(n_steps)]
    decay = float(np.exp(-step_myr / decay_myr))
    step_ang = plate_angles(speeds, step_myr)
    poles_f = np.asarray(poles, dtype=DTYPE)

    M = np.zeros((Hc, Wc), dtype=DTYPE)
    for k, t in enumerate(times):
        seeds = seeds_at(seeds0, poles, speeds, t)
        pid = assign_plates(px, py, pz, seeds, warp_xyz=None)
        vx, vy, vz = plate_velocities(px, py, pz, pid, poles_f, speeds)
        stress, _ = boundary_kinematics(
            pid, vx, vy, vz, east_x, east_y, north_x, north_y, north_z,
            crust_buoyancy=None, blur_radius=rb, blur_passes=blur_passes)
        if k > 0:
            pole = poles_f[pid]
            qx, qy, qz = rotate_xyz(px, py, pz, pole[..., 0], pole[..., 1], pole[..., 2], -step_ang[pid])
            M = _sample_sphere(M, qx, qy, qz)
        M = (np.float32(decay) * M + np.float32(1.0 - decay) * stress).astype(DTYPE)

    rows = (np.arange(H) + 0.5) * Hc / H - 0.5
    cols = np.arange(W, dtype=np.float64) * Wc / W
    rr, cc = np.meshgrid(rows, cols, indexing='ij')
    full = map_coordinates(_pole_pad(M, 1), [np.clip(rr + 1.0, 0.0, Hc + 1.0), cc],
                           order=1, mode='grid-wrap').astype(DTYPE)

    if reference is not None:
        ref = float(np.percentile(np.abs(reference), 99.5))
        cur = float(np.percentile(np.abs(full), 99.5))
        if cur > 1e-12 and ref > 0:
            full = (full * np.float32(ref / cur)).astype(DTYPE)
    return full


def describe_age(age_myr):
    """Human-readable label, e.g. 'present', '120 Myr in the future', '65 Myr ago'."""
    if abs(age_myr) < 1e-9:
        return "present"
    return f"{abs(age_myr):g} Myr {'in the future' if age_myr > 0 else 'ago'}"