#!/usr/bin/env python3
"""
Tameable animals for the planet generator.

Wild stocks of domesticable species are "seeded" at a few founding locations
(domestication centres) chosen from the biomes and terrain each species
actually needs. Each centre claims a small range around itself, clipped to the
suitable ground. The result is returned as resource layers in the same
(name, colour, mask) form the mineral deposits use, so animals behave as one
more resource: they show on their own map, are listed in a JSON report, and
feed the geopolitics layer (horses and elephants as military resources, the
rest as wealth/trade goods).

Placement is deterministic per seed (its own RNG stream, so enabling or
disabling animals never changes terrain, climate or minerals).
"""
import numpy as np

# Biome ids (mirrors the classification in world-gen-2.py's Biomes stage).
OCEAN, ICE, TUNDRA, BOREAL, COLD_STEPPE, TEMP_RAINFOREST, TEMP_FOREST, GRASSLAND, \
    TEMP_DESERT, TROP_RAINFOREST, SAVANNA, TROP_GRASSLAND, HOT_DESERT = range(13)

BIOME_NAMES = {
    OCEAN: "Ocean", ICE: "Ice", TUNDRA: "Tundra", BOREAL: "Boreal forest",
    COLD_STEPPE: "Cold steppe/desert", TEMP_RAINFOREST: "Temperate rainforest",
    TEMP_FOREST: "Temperate forest", GRASSLAND: "Grassland", TEMP_DESERT: "Temperate desert",
    TROP_RAINFOREST: "Tropical rainforest", SAVANNA: "Savanna",
    TROP_GRASSLAND: "Tropical grassland", HOT_DESERT: "Hot desert",
}


def classify_biomes(land_mask, T, P):
    """Integer biome id per pixel from normalised temperature T and precipitation P
    (same thresholds as the rendered biome map). 0 = ocean."""
    b = np.zeros(land_mask.shape, dtype=np.uint8)
    land = land_mask
    b[land] = HOT_DESERT                                   # default land colour: sand
    b[land & (T < 0.15)] = ICE
    b[land & (T >= 0.15) & (T < 0.30)] = TUNDRA
    m = land & (T >= 0.30) & (T < 0.45)
    b[m & (P > 0.4)] = BOREAL
    b[m & (P <= 0.4)] = COLD_STEPPE
    m = land & (T >= 0.45) & (T < 0.65)
    b[m & (P > 0.6)] = TEMP_RAINFOREST
    b[m & (P > 0.35) & (P <= 0.6)] = TEMP_FOREST
    b[m & (P > 0.15) & (P <= 0.35)] = GRASSLAND
    b[m & (P <= 0.15)] = TEMP_DESERT
    m = land & (T >= 0.65)
    b[m & (P > 0.6)] = TROP_RAINFOREST
    b[m & (P > 0.35) & (P <= 0.6)] = SAVANNA
    b[m & (P > 0.15) & (P <= 0.35)] = TROP_GRASSLAND
    return b


# name, map colour, biomes, temperature band (normalised: 0.15/0.30/0.45/0.65 = -15/-5/5/18 C),
# altitude band (normalised height above sea level),
# bonus weights for river/coast proximity, number of centres, range radius (rad),
# min separation between centres of the same species (rad)
SPECIES = [
    dict(name="Horses", temp=(0.25, 0.65),           color=(150, 95, 45),  biomes={COLD_STEPPE, GRASSLAND},
         alt=(0.0, 0.30), river=0.3, coast=0.0, centers=2, radius=0.11, sep=1.2),
    dict(name="Cattle", temp=(0.35, 0.75),           color=(235, 225, 200), biomes={TEMP_FOREST, GRASSLAND, TEMP_RAINFOREST},
         alt=(0.0, 0.25), river=0.8, coast=0.0, centers=2, radius=0.08, sep=1.2),
    dict(name="Sheep & Goats", temp=(0.25, 0.75),    color=(205, 190, 150), biomes={GRASSLAND, COLD_STEPPE, TEMP_DESERT, TEMP_FOREST},
         alt=(0.08, 0.60), river=0.0, coast=0.0, centers=2, radius=0.08, sep=1.2),
    dict(name="Pigs", temp=(0.3, 1.0),             color=(225, 150, 160), biomes={TEMP_FOREST, BOREAL, TROP_RAINFOREST, TEMP_RAINFOREST},
         alt=(0.0, 0.30), river=0.5, coast=0.0, centers=2, radius=0.07, sep=1.2),
    dict(name="Camels", temp=(0.35, 1.0),           color=(200, 160, 90),  biomes={TEMP_DESERT, HOT_DESERT, COLD_STEPPE},
         alt=(0.0, 0.45), river=0.0, coast=0.0, centers=1, radius=0.10, sep=1.0),
    dict(name="Reindeer", temp=(0.0, 0.42),         color=(170, 190, 205), biomes={TUNDRA, BOREAL},
         alt=(0.0, 0.50), river=0.0, coast=0.0, centers=1, radius=0.10, sep=1.0),
    dict(name="Llamas & Alpacas", temp=(0.25, 0.9), color=(240, 215, 120), biomes={GRASSLAND, COLD_STEPPE, TEMP_DESERT, SAVANNA, TROP_GRASSLAND, TUNDRA},
         alt=(0.30, 1.00), river=0.0, coast=0.0, centers=1, radius=0.08, sep=1.0),
    dict(name="Yaks", temp=(0.0, 0.5),             color=(110, 80, 60),   biomes={TUNDRA, COLD_STEPPE, BOREAL, GRASSLAND},
         alt=(0.30, 1.00), river=0.0, coast=0.0, centers=1, radius=0.08, sep=1.0),
    dict(name="Water Buffalo", temp=(0.6, 1.0),    color=(70, 90, 110),   biomes={TROP_RAINFOREST, SAVANNA, TEMP_RAINFOREST, TROP_GRASSLAND},
         alt=(0.0, 0.18), river=1.5, coast=0.3, centers=1, radius=0.07, sep=1.0),
    dict(name="Elephants", temp=(0.65, 1.0),        color=(130, 130, 140), biomes={TROP_RAINFOREST, SAVANNA},
         alt=(0.0, 0.30), river=0.5, coast=0.0, centers=1, radius=0.09, sep=1.0),
    dict(name="Donkeys", temp=(0.5, 1.0),          color=(160, 140, 130), biomes={SAVANNA, HOT_DESERT, TROP_GRASSLAND, TEMP_DESERT},
         alt=(0.0, 0.40), river=0.0, coast=0.0, centers=1, radius=0.09, sep=1.0),
    dict(name="Fowl", temp=(0.5, 1.0),             color=(220, 80, 60),   biomes={TROP_RAINFOREST, TEMP_RAINFOREST, TEMP_FOREST, SAVANNA},
         alt=(0.0, 0.30), river=0.3, coast=0.0, centers=1, radius=0.06, sep=1.0),
]


def _suitability(sp, biome_id, temperature, alt, river_near, coast):
    ok = np.isin(biome_id, list(sp["biomes"]))
    lo, hi = sp["alt"]
    ok &= (alt >= lo) & (alt <= hi)
    tlo, thi = sp["temp"]
    ok &= (temperature >= tlo) & (temperature <= thi)
    bonus = 1.0 + sp["river"] * river_near + sp["coast"] * coast
    return np.where(ok, bonus, 0.0)


def place_domesticates(seed, px, py, pz, biome_id, temperature, alt_norm, river_near, coast_prox, land_mask):
    """Seed founding populations. Returns (layers, centers):
      layers  - [(name, colour, bool mask)] one per species that found a home
      centers - JSON-able list of dicts (species, lat, lon, biome, radius_deg, pixels)."""
    H, W = land_mask.shape
    rng = np.random.default_rng(int(seed) ^ 0xFA11A5)
    layers, centers = [], []
    for sp in SPECIES:
        suit = _suitability(sp, biome_id, temperature, alt_norm, river_near, coast_prox) * land_mask
        cand = np.flatnonzero(suit.ravel() > 0)
        if cand.size == 0:
            continue
        chosen = []
        pool = cand
        for _ in range(sp["centers"]):
            if pool.size == 0:
                break
            w = suit.ravel()[pool].astype(np.float64)
            f = int(rng.choice(pool, p=w / w.sum()))
            chosen.append(f)
            cvec = np.array([px.ravel()[f], py.ravel()[f], pz.ravel()[f]], dtype=np.float64)
            dots = (px.ravel()[pool] * cvec[0] + py.ravel()[pool] * cvec[1] + pz.ravel()[pool] * cvec[2])
            pool = pool[dots < np.cos(sp["sep"])]          # keep later centres well away from this one
        mask = np.zeros((H, W), dtype=bool)
        for f in chosen:
            r_, c_ = divmod(f, W)
            cx, cy, cz = float(px[r_, c_]), float(py[r_, c_]), float(pz[r_, c_])
            near = (px * cx + py * cy + pz * cz) > np.cos(sp["radius"])
            reg = near & (suit > 0)
            reg[r_, c_] = True
            mask |= reg
            lat = 90.0 - (r_ + 0.5) * 180.0 / H
            lon = -180.0 + 360.0 * c_ / W
            centers.append(dict(species=sp["name"], row=int(r_), col=int(c_), lat=round(lat, 2),
                                lon=round(lon, 2), biome=BIOME_NAMES[int(biome_id[r_, c_])],
                                radius_deg=round(float(np.degrees(sp["radius"])), 1),
                                pixels=int(reg.sum())))
        layers.append((sp["name"], sp["color"], mask))
    return layers, centers


def render_overlay(base_rgb, layers, centers):
    """Dimmed base map with each species' range coloured and its founding centre
    marked with a ring."""
    img = (base_rgb.astype(np.float32) * 0.55).astype(np.uint8)
    colors = {n: col for n, col, _ in layers}
    for _n, col, mask in layers:
        img[mask] = col
    H, W = img.shape[:2]
    for ce in centers:
        r, c = ce["row"], ce["col"]
        rad = max(3, W // 220)
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                d2 = dr * dr + dc * dc
                if rad * rad * 0.45 <= d2 <= rad * rad:
                    rr, cc = r + dr, (c + dc) % W
                    if 0 <= rr < H:
                        img[rr, cc] = (255, 255, 255)
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                rr, cc = r + dr, (c + dc) % W
                if 0 <= rr < H:
                    img[rr, cc] = colors[ce["species"]]
    return img
