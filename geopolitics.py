#!/usr/bin/env python3
"""
Geopolitical agent-based layer for the planet generator.

Split out of world-gen-2.py. Given a finished planet (terrain, climate,
resources) it partitions the land into provinces, simulates polities
(economy, research, trade, alliances, wars, settlement, culture, unrest,
secession) over a span of years, and writes the political / culture /
population maps plus the history files.

Entry point used by the generator:  run_geopolitics_stage(cfg, progress, ctx)
"""
import json
from typing import Dict
from collections import deque

import numpy as np
from PIL import Image

from wg_common import DTYPE, CHUNK_ROWS, box_blur, shift_north, shift_south, save_gray


_GEO_CONSONANTS = list("bcdfghjklmnpqrstvwxyz")
_GEO_VOWELS = list("aeiou")

# ── Geopolitical agent-based model ───────────────────────────────────
# Polities are agents with a policy vector (tax / draft / subsidy /
# propaganda / rationing), a research allocation, war & alliance
# decisions, and exceptional people. Their economy is a real stock-and-flow
# model (output -> tax -> treasury -> spending), with no artificial caps.
PROVINCE_LLOYD_ITERATIONS   = 2
GEO_BASE_DENSITY            = 12.0     # people per province-area-unit at habitability=1
GEO_UNCLAIMED_DENSITY_FRAC  = 0.35
GEO_POP_GROWTH_RATE         = 0.09     # logistic r per 15-year turn
GEO_OUTPUT_PER_POP          = 0.01     # economic output per person per turn
GEO_SUPPLY_RANGE_HOPS       = 5.0      # hops at which supplied strength halves
GEO_DEFENSE_TERRAIN_WEIGHT  = 1.6
GEO_DEFENSE_RIVER_WEIGHT    = 1.25
GEO_COMBAT_VARIANCE         = 0.35
GEO_ANNEX_BASE_CHANCE       = 0.55     # frontier settlement resistance (NB: D_s = pop/this, so LOWER = harder)
# Peaceful-settlement rate (per 15-yr turn). Kept at the original 0.18, now a named knob. The audit proposed
# cutting it to 0.04 (or raising GEO_ANNEX_BASE_CHANCE, which actually makes settlement EASIER since
# D_s = pop / chance). Measured over 5 seeds x 900 yr: 0.04 gives ~0.4 wars won vs 17 at 0.18 -- fewer settled
# provinces means polities rarely touch, so wars VANISH rather than replace settlement.
GEO_SETTLE_RATE             = 0.18
GEO_TURN_REFERENCE_YEARS    = 15.0     # all per-turn constants above are expressed per this many years
GEO_FAMINE_DEBUFF_YEARS     = 45       # debuffs are stored in YEARS so they don't depend on turn length
GEO_PLAGUE_DEBUFF_YEARS     = 75
GEO_CAPITAL_TRAUMA_YEARS    = 75
GEO_TRADE_PRICE_FRAC        = 0.5      # importer pays this fraction of the flow value F to the exporter
GEO_IMPORT_OUTPUT_BONUS     = 0.05     # real output gain per imported resource (value-weighted)
GEO_UNREST_DISTANCE_SCALE   = 9.0      # hops at which distance-from-capital unrest saturates
GEO_MAX_POLITIES            = 60       # minimum capacity for polities ever created
GEO_TREASURY_LEAK           = 0.02     # corruption/depreciation of the treasury stock per turn
GEO_TRADE_K                 = 0.25     # gravity-model trade coefficient (fraction of mean output)
GEO_TRADE_DISTANCE_SCALE    = 6.0
GEO_TECH_COST_BASE          = 4.5      # tech cost unit, in multiples of the median starting output
GEO_WAR_ACTION_SCALE        = 0.30     # per-turn chance a contested border pair fights
GEO_WEARY_CASUALTY_K        = 75.0
GEO_WEARY_BASE_PER_TURN     = 0.12
GEO_TRUCE_YEARS             = 90
GEO_EMERGE_K                = 0.012    # exceptional-person emergence (scaled by pop / median start pop)
GEO_CULTURE_DIFFUSION       = 0.10     # neighbor-to-neighbor cultural adoption rate
GEO_CULTURE_ASSIMILATION    = 0.07     # pressure toward the ruling culture
GEO_PLAGUE_CHANCE           = 0.02     # per turn, world-wide


def make_name_generator(rng):
    """A real (if simple) procedural phonotactic name generator: each
    call gets its own randomly-drawn phoneme inventory, so every culture
    sounds distinct from every other, generated compositionally rather
    than picked from a fixed list of names."""
    cons = rng.choice(_GEO_CONSONANTS, size=int(rng.integers(7, 13)), replace=False).tolist()
    vow = rng.choice(_GEO_VOWELS, size=int(rng.integers(2, 5)), replace=False).tolist()
    use_end_cons = rng.random() < 0.5

    def gen(min_syl=2, max_syl=3):
        n = int(rng.integers(min_syl, max_syl + 1))
        s = ""
        for i in range(n):
            s += rng.choice(cons)
            s += rng.choice(vow)
            if use_end_cons and rng.random() < 0.35 and i < n - 1:
                s += rng.choice(cons)
        return s.capitalize()
    return gen


def bfs_hop_distances(adjacency, source, owner, province_id_owner_array):
    """Shortest-path hop count from `source` to every province owned by
    the same polity (`owner`), staying inside that polity's own
    territory. This is the real network distance used to decay military
    supply and administrative control with distance from the capital —
    the same principle behind the historical 'loss-of-strength gradient'
    — computed from the actual current borders, not assumed."""
    dist = {source: 0}
    frontier = deque([source])
    while frontier:
        cur = frontier.popleft()
        d = dist[cur]
        for nb in adjacency.get(cur, ()):
            if nb not in dist and province_id_owner_array[nb] == owner:
                dist[nb] = d + 1
                frontier.append(nb)
    return dist


# name, tier, cost multiplier, prerequisites, tags, effects, resource tier unlocked
_GEO_TECHS = [
    ("Agriculture",        1,  1.0, [],                                   ["growth"],             dict(carry=0.25), 0),
    ("Writing",            1,  1.0, [],                                   ["culture", "economy"], dict(tax_eff=0.15, prop_eff=0.2), 0),
    ("Prospecting",        1,  1.0, [],                                   ["resource"],           dict(), 1),
    ("Irrigation",         2,  2.0, ["Agriculture"],                      ["growth"],             dict(carry=0.25, growth=0.15), 0),
    ("Bronze Working",     2,  2.0, ["Prospecting"],                      ["military", "resource"], dict(military=0.20), 2),
    ("Currency",           2,  2.0, ["Writing"],                          ["economy"],            dict(trade=0.30, tax_eff=0.10), 0),
    ("Iron Working",       3,  4.0, ["Bronze Working"],                   ["military", "resource"], dict(military=0.30), 3),
    ("Philosophy",         3,  4.0, ["Writing"],                          ["science", "culture"], dict(research=0.25, prop_eff=0.15), 0),
    ("Banking",            3,  4.0, ["Currency"],                         ["economy"],            dict(output=0.12, tax_eff=0.10), 0),
    ("Medicine",           3,  4.0, ["Agriculture", "Philosophy"],        ["growth"],             dict(plague_res=0.4, growth=0.15), 0),
    ("Navigation",         3,  4.0, ["Currency"],                         ["economy"],            dict(trade=0.30), 0),
    ("Mining Engineering", 4,  8.0, ["Iron Working", "Prospecting"],      ["resource", "economy"], dict(output=0.10), 4),
    ("Printing",           4,  8.0, ["Philosophy"],                       ["culture", "science"], dict(prop_eff=0.30, cred_regen=0.5, research=0.15), 0),
    ("Steel",              4,  8.0, ["Iron Working"],                     ["military"],           dict(military=0.30), 0),
    ("Industrialization",  5, 16.0, ["Mining Engineering", "Banking"],    ["economy", "resource"], dict(output=0.50), 5),
]

# keyword -> (tier at which the deposit becomes visible/exploitable, role, base value)
_GEO_RESOURCE_TABLE = {
    "gold": (1, "wealth", 1.2), "silver": (2, "wealth", 1.0), "platinum": (4, "wealth", 1.4),
    "iron": (3, "military", 1.0), "coal": (4, "industry", 0.9),
    "oil": (5, "industry", 1.5), "bauxite": (5, "industry", 0.8),
    # tameable animals (fauna.py): tier = tech tier at which the stock can be put to use
    # (0 = domesticated before recorded history, usable from the start).
    # Horses and elephants are military (cavalry / war elephants); the rest are wealth
    # (draft, wool, milk, meat, transport, trade).
    "cattle": (0, "wealth", 0.9), "sheep": (0, "wealth", 0.8), "pig": (0, "wealth", 0.7),
    "reindeer": (0, "wealth", 0.6), "donkey": (0, "wealth", 0.7), "fowl": (0, "wealth", 0.5),
    "horse": (2, "military", 1.2), "camel": (2, "wealth", 1.0), "llama": (2, "wealth", 0.9),
    "yak": (2, "wealth", 0.7), "buffalo": (2, "wealth", 0.9), "elephant": (3, "military", 1.3),
}
_GEO_ANIMAL_KEYS = ("cattle", "sheep", "pig", "reindeer", "donkey", "fowl", "horse", "camel",
                    "llama", "yak", "buffalo", "elephant")


def _is_animal(name):
    low = name.lower()
    return any(k in low for k in _GEO_ANIMAL_KEYS)

_GEO_SUFFIXES = ["Realm", "Kingdom", "Dominion", "League", "Confederacy", "Sultanate",
                 "Khaganate", "Republic", "Commonwealth", "Empire", "Federation", "Hegemony"]
_GEO_PERSON_ROLES = ["religious", "philosophical", "military", "financier"]


def _classify_resource(name):
    low = name.lower()
    for key, meta in _GEO_RESOURCE_TABLE.items():
        if key in low:
            return meta
    return (3, "wealth", 0.8)


class _Polity:
    """One agent: state, policy vector, traits, knowledge and relations."""
    def __init__(self, pid, name, culture, capital, traits, year, known=()):
        self.id, self.name, self.culture, self.capital = pid, name, culture, capital
        self.traits = traits                    # militarism, greed, piety, scholarship in [0,1]
        self.alive = True
        self.founded = year
        self.treasury = 0.0
        self.known = set(known)
        self.research_target = None
        self.research_progress = {}
        self.research_frac = 0.12
        # policy vector
        self.tax, self.draft, self.subsidy, self.prop, self.ration = 0.14, 0.04, 0.0, 0.0, 0.0
        self.credibility = 1.0
        self.logged = dict(tax=0.15, draft=0.05, subsidy=0.0, prop=0.0, ration=0.0)
        self.last_logged_tick = dict(tax=-99, draft=-99, subsidy=-99, prop=-99, ration=-99)
        self.people = []
        self.allies = set()
        self.enemies = set()
        self.truce = {}
        self.m = {}
        self.vis_tier = 0
        self.mil_res = 0.0
        self.M = 1.0                             # military strength
        self.E = 1.0                             # economic output this turn
        self.E_prev = 1.0
        self.unrest_mean = 0.3
        self.food_stress = 0.8
        self.weary_avg = 0.0
        self.threat = 0.0
        self.trade_income = 0.0
        self.n_wars = 0
        self._spend_res = 0.0
        self.settled = 0
        self.last_famine_tick = -99
        self.famine_debuff = 0
        self.plague_debuff = 0
        self.capital_trauma = 0
        self.debt_crisis = False
        self.wars_fought = 0
        self.wars_won = 0
        self.prov_gained_war = 0
        self.prov_lost_war = 0
        self.prov_gained_settle = 0


def run_geopolitics(cfg, rng, name_rng, n, area, avg_habit, avg_elev, river_flag,
                    coastal_flag, adjacency, capital_xyz, res_amount, res_names):
    """Agent-based simulation over the province graph. Returns a dict with
    the final state plus a structured event list (every event has
    tick, year, action, actor, target, province, magnitude, cause, text)."""
    from scipy import sparse

    ypt = int(cfg.geo_years_per_turn)
    n_turns = max(1, int(cfg.geo_sim_years) // ypt)
    R = len(res_names)

    # ---- static tables --------------------------------------------------
    res_tier = np.zeros(R, dtype=np.int32)
    res_value = np.zeros(R)
    res_role = []
    for r, nm in enumerate(res_names):
        t, role, val = _classify_resource(nm)
        res_tier[r], res_value[r] = t, val
        res_role.append(role)
    res_military = np.array([ro == "military" for ro in res_role], dtype=bool)
    techs = {t[0]: dict(name=t[0], tier=t[1], cost=t[2], prereq=list(t[3]),
                        tags=list(t[4]), fx=dict(t[5]), unlock=t[6]) for t in _GEO_TECHS}

    eu_l, ev_l = [], []
    for a_, nbs in adjacency.items():
        for b_ in nbs:
            if b_ > a_:
                eu_l.append(a_); ev_l.append(b_)
    eu = np.array(eu_l, dtype=np.int64); ev = np.array(ev_l, dtype=np.int64)
    A_sp = sparse.coo_matrix((np.ones(2 * len(eu)), (np.r_[eu, ev], np.r_[ev, eu])),
                             shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(A_sp.sum(axis=1)).ravel(), 1.0)

    # ---- initial polities (well-spread, habitable capitals) -------------
    n_req = min(cfg.geo_num_polities, n)
    chosen = [int(np.argmax(avg_habit * np.sqrt(area)))]
    for _ in range(max(0, n_req - 1)):
        remaining = [i for i in range(n) if i not in chosen]
        if not remaining:
            break
        best_i, best_val = remaining[0], -1.0
        for i in remaining:
            dmin = min(1.0 - float(capital_xyz[i] @ capital_xyz[j]) for j in chosen)
            val = dmin * (0.3 + avg_habit[i])
            if val > best_val:
                best_val, best_i = val, i
        chosen.append(best_i)
    n_init = len(chosen)
    capacity = max(GEO_MAX_POLITIES, 3 * n_init)

    # ---- cultures: language vectors -> linguistic similarity -------------
    C = n_init
    lang_dim = 6
    cult_vecs = rng.random((C, lang_dim))
    lang_dist = np.sqrt(((cult_vecs[:, None, :] - cult_vecs[None, :, :]) ** 2).sum(-1)) / np.sqrt(lang_dim)
    Ls = np.exp(-lang_dist / 0.35)               # 1 on the diagonal, falls with linguistic distance
    cultures = []
    for k in range(C):
        gen = make_name_generator(name_rng)
        cultures.append(dict(name=gen(2, 3), gen=gen, vec=cult_vecs[k]))

    # ---- state arrays ---------------------------------------------------
    owner = np.full(n, -1, dtype=np.int32)
    controller = np.full(n, -1, dtype=np.int32)       # differs from owner while occupied
    pop = np.maximum(area * avg_habit * GEO_BASE_DENSITY * GEO_UNCLAIMED_DENSITY_FRAC, 1.0)
    unrest = np.zeros(n)
    S = np.zeros((n, C))                              # cultural composition of each province
    hop = np.full(n, 2 * GEO_UNREST_DISTANCE_SCALE)
    famine_ratio = np.zeros(n)

    polities = []
    events = []

    def pname(k):
        return polities[k].name if k is not None and k >= 0 else None

    def log(tick, action, actor=None, target=None, province=None, magnitude=None, cause=None, text=""):
        events.append(dict(tick=tick, year=tick * ypt, action=action,
                           actor=pname(actor), actor_id=actor, target=pname(target), target_id=target,
                           province=None if province is None else int(province),
                           magnitude=None if magnitude is None else float(magnitude),
                           cause=cause, text=f"Year {tick * ypt}: {text}"))

    def new_person_name(p):
        return cultures[p.culture]['gen'](2, 3)

    for k, prov in enumerate(chosen):
        owner[prov] = controller[prov] = k
        S[prov, k] = 1.0
        pop[prov] = area[prov] * avg_habit[prov] * GEO_BASE_DENSITY
        traits = dict(militarism=float(rng.random()), greed=float(rng.random()),
                      piety=float(rng.random()), scholarship=float(rng.random()))
        start_tech = [str(rng.choice(["Agriculture", "Writing", "Prospecting"]))]
        polities.append(_Polity(k, f"{cultures[k]['name']} {name_rng.choice(_GEO_SUFFIXES)}",
                                k, prov, traits, 0, start_tech))
        polities[-1].E = polities[-1].E_prev = float(pop[prov] * GEO_OUTPUT_PER_POP)
    pop_ref = float(np.median([pop[c] for c in chosen]))
    E_ref = float(np.median([pop[c] * GEO_OUTPUT_PER_POP for c in chosen]))
    tech_cost_unit = GEO_TECH_COST_BASE * E_ref
    for p in polities:
        p.treasury = 2.0 * E_ref

    # ---- turn-length invariance ----------------------------------------
    # Every rule is written as a rate per GEO_TURN_REFERENCE_YEARS and rescaled
    # by sf = years_per_turn / reference. Per-turn probabilities compound
    # (1-(1-p)^sf), stock fractions compound, flows multiply by sf, and
    # debuff timers are stored in years.
    sf = ypt / GEO_TURN_REFERENCE_YEARS
    def pt(p):
        return 1.0 - (1.0 - min(max(p, 0.0), 0.999999)) ** sf
    ledger = dict(initial=0.0, endow=0.0, revenue=0.0, spend=0.0, leak=0.0, floor=0.0)

    wars = []                       # active war objects
    ledger['initial'] = float(sum(p.treasury for p in polities))
    links = {}                      # (exporter, importer, resource) -> flow value
    established_pairs = set()       # frozenset({a,b}) ever logged as a trade partnership
    trade_debug = []
    counts = dict(discoveries=0)

    # ---- helpers --------------------------------------------------------
    def contest_prob(a_str, d_str, m=1.5):
        a_str = max(a_str, 1e-6); d_str = max(d_str, 1e-6)
        return (a_str ** m) / (a_str ** m + d_str ** m)

    def compute_mults(p):
        m = dict(carry=0.0, military=0.0, tax_eff=0.0, prop_eff=0.0, trade=0.0, research=0.0,
                 growth=0.0, output=0.0, plague_res=0.0, cred_regen=0.0,
                 unrest_relief=0.0, weary_relief=0.0)
        for tn in p.known:
            for key, v in techs[tn]['fx'].items():
                m[key] += v
        for person in p.people:
            role = person['role']
            if role == "religious":
                m['unrest_relief'] += 0.15; m['cred_regen'] += 0.5
            elif role == "philosophical":
                m['research'] += 0.25
            elif role == "military":
                m['military'] += 0.20; m['weary_relief'] += 0.30
            elif role == "financier":
                m['output'] += 0.10; m['trade'] += 0.20
        p.m = m
        p.vis_tier = max([techs[t]['unlock'] for t in p.known] + [0])

    def compute_hops():
        hop.fill(2 * GEO_UNREST_DISTANCE_SCALE)
        for p in polities:
            if p.alive and controller[p.capital] == p.id:
                for i, dv in bfs_hop_distances(adjacency, p.capital, p.id, controller).items():
                    hop[i] = dv

    def draft_eff(p):
        # a polity mid debt-crisis can't fully arm the men it conscripts
        return p.draft * (0.6 if p.debt_crisis else 1.0)

    def prov_strength(i, p):
        return (pop[i] * (1.0 + p.m['military'] + p.mil_res) * (0.3 + 2.0 * draft_eff(p))
                * 2.0 ** (-hop[i] / GEO_SUPPLY_RANGE_HOPS) * (1.0 - 0.25 * min(unrest[i], 2.0)))

    def relocate_capital_if_needed(p, tick):
        if not p.alive or controller[p.capital] == p.id:
            return
        mine = np.flatnonzero(controller == p.id)
        if mine.size == 0:
            return
        p.capital = int(mine[np.argmax(pop[mine])])
        log(tick, "capital_relocated", p.id, province=p.capital,
            text=f"{p.name} moved its seat of government after losing its capital.")
        # losing the capital is a real trauma: territory-wide unrest spike,
        # a credibility hit, and a heightened secession risk for a while
        idxp = np.flatnonzero(controller == p.id)
        if idxp.size:
            unrest[idxp] = np.minimum(unrest[idxp] + 0.15, 2.0)
        p.credibility *= 0.7
        p.capital_trauma = GEO_CAPITAL_TRAUMA_YEARS + ypt   # +ypt: this turn's decrement happens after it is set
        compute_hops()

    def extinct_check(p, tick, killer=None):
        if p.alive and not (owner == p.id).any() and not (controller == p.id).any():
            p.alive = False
            for q in polities:
                q.allies.discard(p.id); q.enemies.discard(p.id)
            wars[:] = [w for w in wars if p.id not in (w['a'], w['d'])]
            log(tick, "polity_fell", killer, p.id, cause="conquest",
                text=f"{p.name} ceased to exist" + (f", its last province taken by {pname(killer)}." if killer is not None else "."))
            return True
        return False

    def new_polity(tick, parent, provs, home_culture, cause, person=None):
        if len(polities) >= capacity:
            return None
        pid = len(polities)
        gen = make_name_generator(name_rng)
        traits = {k: float(np.clip(v + rng.normal(0, 0.20), 0, 1)) for k, v in parent.traits.items()}
        p = _Polity(pid, f"{gen(2, 3)} {name_rng.choice(_GEO_SUFFIXES)}", int(home_culture),
                    int(provs[0]), traits, tick * ypt, parent.known)
        p.treasury = 0.5 * E_ref
        ledger['endow'] += p.treasury
        # splinters inherit the parent's policy stance but drift from it immediately,
        # rather than being near-identical clones
        for lever in ("tax", "draft", "subsidy", "prop", "ration"):
            base = getattr(parent, lever)
            setattr(p, lever, float(np.clip(base + rng.uniform(-0.08, 0.08), 0.0, 1.0)))
        polities.append(p)
        for i in provs:
            owner[i] = controller[i] = pid
            unrest[i] = 0.3
        if person is not None:
            p.people.append(person)
        compute_mults(p)        # a polity founded mid-turn must not be read (e.g. by plague) before it has multipliers
        return p

    # ======================================================================
    # main loop
    # ======================================================================
    compute_hops()
    for turn in range(n_turns):
        year = turn * ypt
        # settle extinctions BEFORE anything reads the wars list (no stale wars)
        for p in [q for q in polities if q.alive]:
            extinct_check(p, turn)
        wars[:] = [w for w in wars if polities[w['a']].alive and polities[w['d']].alive]
        alive = [p for p in polities if p.alive]
        Pn = len(polities)

        # ---- 1. multipliers, capital sanity, distances, strengths --------
        for p in alive:
            compute_mults(p)
        for p in alive:
            relocate_capital_if_needed(p, turn)
        compute_hops()
        ctl_idx = {p.id: np.flatnonzero(controller == p.id) for p in alive}
        own_amount = {}
        for p in alive:
            idx = ctl_idx[p.id]
            own_amount[p.id] = res_amount[idx].sum(axis=0) if R else np.zeros(0)
        for p in alive:
            idx = ctl_idx[p.id]
            if idx.size:
                p.M = float(np.sum(pop[idx] * 2.0 ** (-hop[idx] / GEO_SUPPLY_RANGE_HOPS)
                                   * (1.0 - 0.25 * np.minimum(unrest[idx], 2.0)))
                            * (1.0 + p.m['military'] + p.mil_res) * (0.3 + 2.0 * draft_eff(p)))
            else:
                p.M = 0.0

        # neighbour relations from the border edge list
        nbrs = {p.id: set() for p in alive}
        if eu.size:
            ou, ov = owner[eu], owner[ev]
            bm = (ou >= 0) & (ov >= 0) & (ou != ov)
            for a_, b_ in zip(ou[bm].tolist(), ov[bm].tolist()):
                nbrs[a_].add(b_); nbrs[b_].add(a_)
        for p in alive:
            hostile = [q for q in nbrs[p.id] if q not in p.allies and polities[q].alive]
            p.threat = max([polities[q].M for q in hostile], default=0.0) / (p.M + 1.0)
            p.threat = float(min(p.threat, 3.0))
            p.n_wars = len(p.enemies)

        # ---- 2. policy decisions -----------------------------------------
        for p in alive:
            tr = p.traits
            Ecur = max(p.E_prev, 1.0)
            tr_ratio = p.treasury / Ecur
            at_war = p.n_wars > 0
            um = p.unrest_mean
            writing = 'Writing' in p.known
            tax_cap = 0.25 + (0.15 if writing else 0.0) + (0.15 if 'Currency' in p.known else 0.0)
            prop_cap = 0.05 + (0.35 if writing else 0.0) + (0.30 if 'Printing' in p.known else 0.0)
            tgt = dict(
                tax=0.14 + 0.10 * max(0.0, 1.0 - tr_ratio) + (0.06 if at_war else 0.0)
                    - 0.08 * max(0.0, um - 0.8) - 0.05 * max(0.0, tr_ratio - 4.0) + 0.06 * (tr['greed'] - 0.5),
                draft=0.04 + 0.30 * float(np.clip(p.threat - 0.6, 0.0, 1.2)) + (0.12 if at_war else 0.0)
                    + 0.10 * (tr['militarism'] - 0.5) - 0.12 * max(0.0, um - 1.0),
                subsidy=(0.30 * max(0.0, um - 0.45) if tr_ratio > 0.8 else 0.0),
                prop=(0.35 * max(0.0, um - 0.35) + 0.15 * p.weary_avg) * (1.0 if p.credibility > 0.25 else 0.3),
                ration=max(3.0 * (p.food_stress - 1.03),
                           0.35 if (at_war and tr_ratio < 0.5) else 0.0),
            )
            caps = dict(tax=tax_cap, draft=0.6, subsidy=0.4, prop=prop_cap, ration=0.8)
            floors = dict(tax=0.05, draft=0.0, subsidy=0.0, prop=0.0, ration=0.0)
            for lever in tgt:
                t = float(np.clip(tgt[lever], floors[lever], caps[lever]))
                cur = getattr(p, lever)
                setattr(p, lever, cur + float(np.clip(t - cur, -0.05 * sf, 0.05 * sf)))
                new = getattr(p, lever)
                if abs(new - p.logged[lever]) >= 0.07 and (turn - p.last_logged_tick[lever]) * ypt >= 3 * GEO_TURN_REFERENCE_YEARS:
                    up = new > p.logged[lever]
                    verb = {"tax": ("raised taxes to", "cut taxes to"),
                            "draft": ("raised levies to", "eased conscription to"),
                            "subsidy": ("increased subsidies to", "cut subsidies to"),
                            "prop": ("stepped up propaganda to", "scaled back propaganda to"),
                            "ration": ("cut rations to", "eased rationing to")}[lever][0 if up else 1]
                    action = {"tax": "tax_change", "draft": "draft_change", "subsidy": "subsidy_change",
                              "prop": "propaganda_change", "ration": "ration_change"}[lever]
                    cause = ("war" if at_war else "unrest" if um > 0.7 else "treasury" if tr_ratio < 1.0
                             else "threat" if p.threat > 0.8 else "food" if lever == "ration" else "policy")
                    log(turn, action, p.id, magnitude=new, cause=cause,
                        text=f"{p.name} {verb} {round(new / 0.05) * 0.05:.2f}.")
                    p.logged[lever] = new
                    p.last_logged_tick[lever] = turn
            # research allocation and target choice
            p.research_frac = float(np.clip(0.12 + 0.10 * tr['scholarship'] - (0.08 if at_war else 0.0), 0.02, 0.3))
            if p.research_target is None or p.research_target in p.known:
                cands = [t for t in techs.values()
                         if t['name'] not in p.known and all(pr in p.known for pr in t['prereq'])]
                if cands:
                    own_vis_missing = 0.0
                    best, best_score = None, -1.0
                    for t in cands:
                        w = 1.0
                        if "military" in t['tags']: w += tr['militarism'] + p.threat
                        if "economy" in t['tags']: w += tr['greed']
                        if "culture" in t['tags']: w += tr['piety'] + um
                        if "science" in t['tags']: w += tr['scholarship']
                        if "growth" in t['tags']: w += max(0.0, p.food_stress - 0.9) * 3.0
                        if t['unlock'] and R:
                            idx = ctl_idx[p.id]
                            hidden = (res_tier == t['unlock'])
                            if hidden.any() and idx.size:
                                w += 1.5 * float((res_amount[idx][:, hidden] > 0).any(axis=0).sum())
                        score = w / t['cost'] * float(rng.uniform(0.85, 1.15))
                        if score > best_score:
                            best, best_score = t['name'], score
                    p.research_target = best
                else:
                    p.research_target = None

        # ---- 3. economy: population, output, tax, spending ----------------
        has_o = owner >= 0
        oc = np.where(has_o, owner, 0)
        def parr(fn):
            a = np.zeros(Pn)
            for p in alive:
                a[p.id] = fn(p)
            return a
        carry_a = parr(lambda p: p.m['carry'])
        growth_a = parr(lambda p: p.m['growth'] - (0.30 if p.plague_debuff > 0 else 0.0))
        output_a = parr(lambda p: p.m['output'] - (0.10 if p.famine_debuff > 0 else 0.0))
        draft_a = parr(lambda p: p.draft)
        ration_a = parr(lambda p: p.ration); subsidy_a = parr(lambda p: p.subsidy)
        tax_a = parr(lambda p: p.tax)
        famine_debuff_a = parr(lambda p: 1.0 if p.famine_debuff > 0 else 0.0)
        carry_i = np.where(has_o, carry_a[oc], 0.0)
        K = area * avg_habit * GEO_BASE_DENSITY * np.where(has_o, 1.0 + carry_i, GEO_UNCLAIMED_DENSITY_FRAC)
        occ_now = (controller != owner) & has_o
        K_eff = np.maximum(K * (1.0 + 0.3 * np.where(has_o, ration_a[oc], 0.0))
                           * np.where(occ_now, 0.7, 1.0), 1.0)      # armies on the land disrupt harvests
        famine_ratio = pop / K_eff
        rate = GEO_POP_GROWTH_RATE * (1.0 + 0.5 * np.where(has_o, subsidy_a[oc], 0.0)) \
               * (1.0 + np.where(has_o, growth_a[oc], 0.0))
        pop = np.maximum(pop + rate * pop * (1.0 - famine_ratio) * sf, 0.5)

        # resource access (own deposits that the polity can SEE + imports)
        imports = {p.id: np.zeros(R) for p in alive}
        for (a_, b_, r_), F in links.items():
            if b_ in imports:
                imports[b_][r_] += 1.0
        resmult = np.ones(n)
        for p in alive:
            idx = ctl_idx[p.id]
            vis = (res_tier <= p.vis_tier)
            if R and idx.size:
                resmult[idx] = 1.0 + 0.15 * (np.minimum(res_amount[idx], 2.0) * (vis * res_value)[None, :]).sum(axis=1)
                # imported goods are real production inputs: this (not printed money) is the gain from trade
                resmult[idx] += GEO_IMPORT_OUTPUT_BONUS * float((imports[p.id] * (vis * res_value)).sum())
            acc = np.minimum(1.0, (own_amount[p.id] + imports[p.id]) / 2.0) * vis if R else np.zeros(0)
            p.mil_res = float(0.15 * (acc * res_value * res_military).sum()) if R else 0.0
        out = (pop * GEO_OUTPUT_PER_POP * (1.0 + np.where(has_o, output_a[oc], 0.0))
               * (1.0 - 0.6 * np.where(has_o, draft_a[oc], 0.0)) * resmult / (1.0 + 0.3 * unrest))
        cc = np.where(controller >= 0, controller, 0)
        frac = np.where(controller == owner, 1.0, 0.5)          # occupiers keep half the yield
        frac = np.where(controller >= 0, frac, 0.0)
        adm = 0.5 ** (hop / GEO_UNREST_DISTANCE_SCALE)
        E_arr = np.bincount(cc, weights=out * frac, minlength=Pn)
        rev_base = np.bincount(cc, weights=out * frac * adm * tax_a[cc], minlength=Pn)
        for p in alive:
            p.E_prev = p.E
            p.E = float(max(E_arr[p.id], 0.0))
            revenue = float(rev_base[p.id]) * (1.0 + p.m['tax_eff']) * (1.0 - 0.15 * p.ration)
            spend_sub = p.subsidy * 0.4 * p.E
            spend_prop = p.prop * 0.25 * p.E
            upkeep = p.draft * 0.3 * p.E + (0.10 * p.E if p.enemies else 0.0)
            spend_res = (1.0 - (1.0 - p.research_frac) ** sf) * max(p.treasury, 0.0)
            leak = (1.0 - (1.0 - GEO_TREASURY_LEAK) ** sf) * max(p.treasury, 0.0)
            ledger['revenue'] += revenue * sf
            ledger['spend'] += (spend_sub + spend_prop + upkeep) * sf + spend_res
            ledger['leak'] += leak
            p.treasury += (revenue - spend_sub - spend_prop - upkeep) * sf - spend_res - leak
            _floor = -4.0 * max(p.E, 1.0)
            if p.treasury < _floor:
                ledger['floor'] += _floor - p.treasury
                p.treasury = _floor
            # credibility: propaganda has a real, lasting cost. Drain outpaces
            # passive regeneration for any polity actually using the lever;
            # the Printing/person cred_regen bonus is capped so it can soften
            # the cost but never make propaganda free.
            cred_regen_eff = min(p.m['cred_regen'], 0.3)
            p.credibility = float(np.clip(p.credibility - 0.25 * p.prop * sf
                                          + 0.005 * (1.0 + cred_regen_eff) * sf, 0.05, 1.0))
            was_debt = p.debt_crisis
            # Revenue structurally tends to cover spending in this economy (the
            # treasury floor of -4xE is a backstop, not a realistic operating
            # point — empirically treasury never actually goes negative here).
            # The real stress zone is a treasury that's been run down to a
            # sliver of the polity's own annual output.
            p.debt_crisis = p.treasury < 0.12 * max(p.E, 1.0)
            if p.debt_crisis and not was_debt:
                log(turn, "debt_crisis", p.id, magnitude=p.treasury, cause="treasury deficit",
                    text=f"{p.name} fell into a debt crisis (treasury {p.treasury:.0f}, "
                         f"only {p.treasury/max(p.E,1.0):.0%} of annual output).")
            elif was_debt and not p.debt_crisis:
                log(turn, "debt_resolved", p.id, cause="treasury recovery",
                    text=f"{p.name} climbed out of its debt crisis.")
            p._spend_res = spend_res
            p.trade_income = 0.0
            # famine/plague debuffs and capital-loss trauma tick down here,
            # once per turn, after being applied above
            p.famine_debuff = max(0, p.famine_debuff - ypt)
            p.plague_debuff = max(0, p.plague_debuff - ypt)
            p.capital_trauma = max(0, p.capital_trauma - ypt)

        # ---- 4. trade: gravity model on specific resources ---------------
        new_links = {}
        if R and len(alive) > 1:
            ids = [p.id for p in alive]
            cap_xyz = capital_xyz[[polities[i].capital for i in ids]]
            ang = np.arccos(np.clip(cap_xyz @ cap_xyz.T, -1.0, 1.0))
            trade_m = np.array([polities[i].m['trade'] for i in ids])
            navf = 1.0 + 0.5 * (trade_m[:, None] + trade_m[None, :])
            g = 1.0 / (1.0 + (ang * GEO_TRADE_DISTANCE_SCALE / navf) ** 2)
            Ev = np.array([polities[i].E for i in ids]) + 1e-6
            size_term = 2.0 * Ev[:, None] * Ev[None, :] / (Ev[:, None] + Ev[None, :])   # gravity numerator, normalised
            atwar = np.array([[polities[j].id in polities[i].enemies for j in ids] for i in ids])
            # an exporter already serving many partners sees diminishing extra
            # volume per additional link, instead of a hegemon exporter's
            # trade income scaling linearly with its link count
            export_count = {}
            for (ax, bx, rx) in links:
                export_count[ax] = export_count.get(ax, 0) + 1
            sat = np.array([1.0 + 0.1 * export_count.get(i, 0) for i in ids])
            for r in range(R):
                vis = np.array([res_tier[r] <= polities[i].vis_tier for i in ids])
                amt = np.array([own_amount[i][r] for i in ids])
                sup = np.where(vis & (amt > 0.3), 1.0 - np.exp(-amt / 2.0), 0.0)
                dem = vis & (amt < 0.3)
                F = GEO_TRADE_K * g * size_term * sup[:, None] * dem[None, :] * res_value[r]
                F = F / sat[:, None]
                F = np.where(atwar | atwar.T, 0.0, F)
                np.fill_diagonal(F, 0.0)
                for bj in range(len(ids)):
                    col = F[:, bj]
                    for ai in np.argsort(-col)[:2]:
                        if col[ai] > 0.01 * E_ref:
                            new_links[(ids[ai], ids[bj], r)] = float(col[ai])
        for key, F in new_links.items():
            a_, b_, r_ = key
            pa, pb = polities[a_], polities[b_]
            # conserved transfer: key = (exporter, importer, resource). The importer pays,
            # the exporter receives exactly that amount (no money is created), capped at
            # what the importer actually holds.
            pay = min(GEO_TRADE_PRICE_FRAC * F * sf, max(pb.treasury, 0.0))
            pb.treasury -= pay
            pa.treasury += pay
            pa.trade_income += pay; pb.trade_income -= pay
            pair = frozenset((a_, b_))
            if pair not in established_pairs:
                established_pairs.add(pair)
                log(turn, "trade_established", a_, b_, magnitude=F, cause=res_names[r_],
                    text=f"{pa.name} began exporting {res_names[r_]} to {pb.name}.")
        links = new_links
        trade_debug.append((year, float(sum(links.values())),
                            float(np.median([p.treasury for p in alive])),
                            float(np.median([p.E for p in alive]))))

        # ---- 5. research & tech diffusion --------------------------------
        for p in alive:
            t = p.research_target
            if t is None or t in p.known:
                continue
            tech = techs[t]
            knowing = 0; total = 0
            for q in list(nbrs[p.id]) + [b_ for (a_, b_, r_) in links if a_ == p.id] + \
                     [a_ for (a_, b_, r_) in links if b_ == p.id]:
                total += 1
                if t in polities[q].known:
                    knowing += 1
            discount = 1.0 - 0.35 * (knowing / total if total else 0.0)
            cost = tech['cost'] * tech_cost_unit * discount
            p.research_progress[t] = p.research_progress.get(t, 0.0) + p._spend_res * (1.0 + p.m['research'])
            if p.research_progress[t] >= cost:
                p.known.add(t)
                counts['discoveries'] += 1
                extra = ""
                if tech['unlock']:
                    seen = [res_names[r] for r in range(R) if res_tier[r] == tech['unlock']]
                    minerals = [nm for nm in seen if not _is_animal(nm)]
                    herds = [nm for nm in seen if _is_animal(nm)]
                    if minerals:
                        extra = f" Deposits of {', '.join(minerals)} can now be worked."
                    if herds:
                        extra += f" Herds of {', '.join(herds)} can now be put to use."
                log(turn, "tech_discovered", p.id, cause=t, magnitude=tech['tier'],
                    text=f"{p.name} discovered {t}.{extra}")
                p.research_target = None

        # ---- 6a. alliances -----------------------------------------------
        for p in alive:
            for q_id in list(p.allies):
                q = polities[q_id]
                if not q.alive or (rng.random() < pt(0.012)) or \
                        max(p.M, q.M) > 6.0 * max(min(p.M, q.M), 1.0):
                    p.allies.discard(q_id); q.allies.discard(p.id)
                    log(turn, "alliance_dissolved", p.id, q_id, cause="drift",
                        text=f"The alliance between {p.name} and {q.name} dissolved.")
        for p in alive:
            if len(p.allies) >= 2:
                continue
            for q_id in nbrs[p.id]:
                q = polities[q_id]
                if not q.alive or q_id in p.allies or q_id in p.enemies or len(q.allies) >= 2:
                    continue
                if max(p.M, q.M) > 3.0 * max(min(p.M, q.M), 1.0):
                    continue
                common = [c for c in (nbrs[p.id] | nbrs[q_id]) if c not in (p.id, q_id)
                          and c not in p.allies and c not in q.allies
                          and polities[c].M > 0.8 * max(p.M, q.M)]
                if common and rng.random() < pt(0.12 * (0.3 + Ls[p.culture, q.culture])):
                    p.allies.add(q_id); q.allies.add(p.id)
                    foe = polities[max(common, key=lambda c: polities[c].M)]
                    log(turn, "alliance_formed", p.id, q_id, cause=f"shared threat: {foe.name}",
                        text=f"{p.name} and {q.name} formed an alliance against {foe.name}.")
                    break

        # provinces held, as a share of all owned land: used both to make
        # neighbors gang up on a hegemon and to make a hegemon's own
        # periphery more restless (below, in the rebellion step)
        prov_count_by_id = {q.id: int((owner == q.id).sum()) for q in alive}
        total_owned_prov = max(sum(prov_count_by_id.values()), 1)
        share_by_id = {k: v / total_owned_prov for k, v in prov_count_by_id.items()}

        # ---- 6b. war declarations (decision per polity) ------------------
        def start_war(a_id, d_id, cause, cause_text):
            pa, pd = polities[a_id], polities[d_id]
            wars.append(dict(a=a_id, d=d_id, start=turn, wa=0.0, wd=0.0, cause=cause))
            pa.enemies.add(d_id); pd.enemies.add(a_id)
            pa.wars_fought += 1; pd.wars_fought += 1
            cut = sum(1 for (x, y, r) in links if {x, y} == {a_id, d_id})
            log(turn, "war_declared", a_id, d_id, cause=cause,
                text=f"{pa.name} declared war on {pd.name} ({cause_text})"
                     + (f"; {cut} trade link{'s were' if cut != 1 else ' was'} cut." if cut else "."))

        for p in alive:
            if len(p.enemies) >= 2 or not nbrs[p.id]:
                continue
            best_q, best_desire, best_cause = None, 0.0, ""
            for q_id in nbrs[p.id]:
                q = polities[q_id]
                if q_id in p.allies or q_id in p.enemies or p.truce.get(q_id, 0) > 0:
                    continue
                ratio = p.M / (q.M + 1.0)
                ratio_term = float(np.clip(ratio - 0.8, -1.0, 2.0))
                envy, envy_res = 0.0, None
                if R:
                    vis = (res_tier <= p.vis_tier)
                    q_idx = ctl_idx[q_id]
                    if q_idx.size:
                        theirs = (res_amount[q_idx] > 0.3).any(axis=0)
                        want = vis & theirs & (own_amount[p.id] < 0.3)
                        if want.any():
                            envy = float(min(1.5, (res_value * want).sum() / 2.0))
                            envy_res = res_names[int(np.argmax(res_value * want))]
                q_prov = np.flatnonzero(owner == q_id)
                irred = float(np.mean(S[q_prov].argmax(axis=1) == p.culture)) if q_prov.size and \
                        (S[q_prov].sum(axis=1) > 0).any() else 0.0
                opp = max(0.0, q.unrest_mean - 0.5) + (0.3 if q.enemies else 0.0)
                hegemon_bonus = 0.3 * max(0.0, share_by_id.get(q_id, 0.0) - 0.2)
                debt_bonus = 0.5 * p.traits['greed'] * (1.0 if q.debt_crisis else 0.0)
                comps = dict(militarism=0.5 * p.traits['militarism'] * ratio_term,
                             resource=0.7 * p.traits['greed'] * envy,
                             irredentism=0.6 * irred, opportunity=0.3 * opp,
                             containment=hegemon_bonus, debt_recovery=debt_bonus)
                desire = sum(comps.values()) - 0.8 * p.weary_avg - 0.4 * max(0.0, p.unrest_mean - 0.6) - 0.1
                if desire > best_desire:
                    kind = max(comps, key=comps.get)
                    best_q, best_desire = q_id, desire
                    best_cause = {"militarism": "border tension", "resource": f"resource envy ({envy_res})",
                                  "irredentism": "irredentism", "opportunity": "opportunism",
                                  "containment": "a coalition move against a regional hegemon",
                                  "debt_recovery": "debt recovery"}[kind]
            if best_q is not None and rng.random() < pt(min(0.40, 0.25 * best_desire)):
                start_war(p.id, best_q, best_cause.split(" (")[0], best_cause)
                # allies of the defender may join, allies of the attacker sometimes join
                for ally_id in list(polities[best_q].allies):
                    al = polities[ally_id]
                    if al.alive and ally_id not in (p.id,) and ally_id not in p.allies \
                            and ally_id not in p.enemies and rng.random() < 0.6:
                        start_war(p.id, ally_id, "alliance", f"honouring its alliance with {polities[best_q].name}")
                for ally_id in list(p.allies):
                    al = polities[ally_id]
                    if al.alive and ally_id not in polities[best_q].allies and ally_id not in polities[best_q].enemies \
                            and rng.random() < 0.3:
                        start_war(ally_id, best_q, "alliance", f"joining its ally {p.name}")

        # ---- 6c. war resolution -------------------------------------------
        for w in list(wars):
            a_id, d_id = w['a'], w['d']
            pa, pd = polities[a_id], polities[d_id]
            if w not in wars:
                continue
            if not (pa.alive and pd.alive):
                wars.remove(w); continue
            side = (a_id, d_id)
            cu, cv = controller[eu], controller[ev]
            mask = (((cu == a_id) & (cv == d_id)) | ((cu == d_id) & (cv == a_id)))
            mask &= np.isin(owner[eu], side) & np.isin(owner[ev], side)
            pairs = np.flatnonzero(mask)
            cas = {a_id: 0.0, d_id: 0.0}
            took = {a_id: 0, d_id: 0}
            for e in (rng.permutation(pairs) if pairs.size else []):
                for src, dst in ((eu[e], ev[e]), (ev[e], eu[e])):
                    X, Y = int(controller[src]), int(controller[dst])
                    if X == Y or X not in side or Y not in side:
                        continue
                    if rng.random() >= pt(GEO_WAR_ACTION_SCALE):
                        continue
                    A_s = prov_strength(src, polities[X])
                    terr = (1.0 + GEO_DEFENSE_TERRAIN_WEIGHT * avg_elev[dst]) * \
                           (GEO_DEFENSE_RIVER_WEIGHT if river_flag[dst] else 1.0)
                    D_s = prov_strength(dst, polities[Y]) * terr
                    noise = float(rng.lognormal(0.0, GEO_COMBAT_VARIANCE))
                    c_ = 0.03 * min(A_s * noise, D_s)
                    win = rng.random() < contest_prob(A_s * noise, D_s)
                    loser_mult = 1.5
                    pop[src] = max(pop[src] - c_ * (0.6 if win else 0.6 * loser_mult), 0.5)
                    pop[dst] = max(pop[dst] - c_ * (0.6 * loser_mult if win else 0.6), 0.5)
                    cas[X] += c_ * (0.6 if win else 0.6 * loser_mult)
                    cas[Y] += c_ * (0.6 * loser_mult if win else 0.6)
                    if win:
                        controller[dst] = X
                        took[X] += 1
                        if dst == polities[int(owner[dst])].capital and owner[dst] == Y:
                            log(turn, "capital_captured", X, Y, province=dst, cause="battle",
                                text=f"{polities[X].name} occupied the capital of {polities[Y].name}.")
            for X in side:
                first = not w.get(f'occ_logged_{X}')
                if took[X] and (first or took[X] >= 2):
                    w[f'occ_logged_{X}'] = True
                    Y = d_id if X == a_id else a_id
                    log(turn, "occupation", X, Y, magnitude=took[X], cause="battle",
                        text=f"{polities[X].name} took control of {took[X]} province"
                             f"{'s' if took[X] != 1 else ''} in the war with {polities[Y].name}.")
            compute_hops()
            # weariness
            for X, Y in ((a_id, d_id), (d_id, a_id)):
                pX = polities[X]
                ptot = max(pop[owner == X].sum(), 1.0)
                held = int(((owner == X) & (controller != X)).sum())
                relief = (1.0 - 0.4 * min(1.0, pX.prop * pX.credibility)) * (1.0 - pX.m['weary_relief'])
                inc = (GEO_WEARY_CASUALTY_K * cas[X] / ptot + GEO_WEARY_BASE_PER_TURN * sf
                       + 0.02 * sf * held) * relief
                if X == a_id: w['wa'] += inc
                else: w['wd'] += inc
            occ_a = np.flatnonzero((owner == d_id) & (controller == a_id))
            occ_d = np.flatnonzero((owner == a_id) & (controller == d_id))
            n_a = max(int((owner == a_id).sum()), 1); n_d = max(int((owner == d_id).sum()), 1)
            thr_a = 0.6 + 0.6 * pa.traits['militarism']; thr_d = 0.6 + 0.6 * pd.traits['militarism']
            offer = (w['wa'] > thr_a or len(occ_d) / n_a > 0.5 or w['wd'] > thr_d or len(occ_a) / n_d > 0.5)
            stalemate = ((turn - w['start']) * ypt > 12 * GEO_TURN_REFERENCE_YEARS and w['wa'] > 0.5 * thr_a and w['wd'] > 0.5 * thr_d)
            if (offer or stalemate) and rng.random() < 0.8:
                score = (len(occ_a) + (2 if polities[d_id].capital in occ_a else 0)
                         - len(occ_d) - (2 if polities[a_id].capital in occ_d else 0))
                dur = (turn - w['start'] + 1) * ypt
                if score >= 1:
                    winner, loser, ceded = a_id, d_id, occ_a
                elif score <= -1:
                    winner, loser, ceded = d_id, a_id, occ_d
                else:
                    winner, loser, ceded = None, None, np.array([], dtype=np.int64)
                # a long, decisively-won war extracts more than the handful of
                # provinces occupied at the moment peace is offered: the winner
                # also annexes territory adjacent to the front, roughly scaled
                # to how much of the loser's realm the war has been fought over
                if winner is not None:
                    loser_count = int((owner == loser).sum())
                    bonus_n = loser_count // 20
                    if bonus_n > 0:
                        candidates = set()
                        for i in ceded.tolist():
                            for nb in adjacency[i]:
                                if owner[nb] == loser and controller[nb] == loser \
                                        and nb != polities[loser].capital:
                                    candidates.add(nb)
                        bonus_list = list(candidates)[:bonus_n]
                        if bonus_list:
                            ceded = np.concatenate([ceded, np.array(bonus_list, dtype=np.int64)])
                for i in ceded:
                    owner[i] = controller[i] = winner
                    unrest[i] = max(unrest[i], 0.6)
                for i in np.flatnonzero((controller != owner) & np.isin(owner, side)):
                    controller[i] = owner[i]
                wars.remove(w)
                pa.enemies.discard(d_id); pd.enemies.discard(a_id)
                tr_ = GEO_TRUCE_YEARS + ypt          # years; +ypt covers the same-turn decrement
                pa.truce[d_id] = tr_; pd.truce[a_id] = tr_
                if winner is None:
                    log(turn, "peace_signed", a_id, d_id, magnitude=dur, cause="white peace",
                        text=f"{pa.name} and {pd.name} signed a white peace after {dur} years of war.")
                else:
                    polities[winner].wars_won += 1
                    polities[winner].prov_gained_war += len(ceded)
                    polities[loser].prov_lost_war += len(ceded)
                    log(turn, "peace_signed", winner, loser, magnitude=dur,
                        cause=f"cession of {len(ceded)} province{'s' if len(ceded) != 1 else ''}",
                        text=f"{polities[winner].name} and {polities[loser].name} signed peace after "
                             f"{dur} years; {polities[winner].name} gained {len(ceded)} "
                             f"province{'s' if len(ceded) != 1 else ''}.")
                    if not extinct_check(polities[loser], turn, winner):
                        relocate_capital_if_needed(polities[loser], turn)
                compute_hops()

        # ---- 7. peaceful settlement of unclaimed frontier -----------------
        # Capped per polity per turn (a fraction of its unclaimed frontier),
        # so one well-placed polity can't absorb a dozen-plus provinces in a
        # single turn while everyone else is fighting over one or two.
        if eu.size:
            frontier_by_owner: Dict[int, list] = {}
            for e in np.flatnonzero((owner[eu] >= 0) & (owner[ev] < 0)):
                frontier_by_owner.setdefault(int(owner[eu[e]]), []).append((int(eu[e]), int(ev[e])))
            for e in np.flatnonzero((owner[ev] >= 0) & (owner[eu] < 0)):
                frontier_by_owner.setdefault(int(owner[ev[e]]), []).append((int(ev[e]), int(eu[e])))
            for pid_, cand in frontier_by_owner.items():
                p = polities[pid_]
                if not p.alive:
                    continue
                rng.shuffle(cand)
                cap_n = max(1, int(len(set(dst for _s, dst in cand)) * 0.05 * sf))
                settled_this_turn = 0
                for src, dst in cand:
                    if settled_this_turn >= cap_n:
                        break
                    if owner[dst] >= 0 or controller[src] != owner[src]:
                        continue
                    A_s = prov_strength(src, p)
                    D_s = pop[dst] * (1.0 + 0.3 * avg_elev[dst]) / max(GEO_ANNEX_BASE_CHANCE, 1e-3)
                    if rng.random() < pt(contest_prob(A_s, D_s) * GEO_SETTLE_RATE):
                        owner[dst] = controller[dst] = p.id
                        S[dst, :] = 0.0; S[dst, p.culture] = 1.0
                        unrest[dst] = 0.4
                        p.settled += 1
                        p.prov_gained_settle += 1
                        settled_this_turn += 1
        if (turn + 1) % max(1, round(120 / ypt)) == 0:
            for p in alive:
                if p.settled and p.alive:
                    log(turn, "expansion", p.id, magnitude=p.settled, cause="settlement",
                        text=f"{p.name} settled {p.settled} unclaimed province{'s' if p.settled != 1 else ''}.")
                    p.settled = 0

        # ---- 8. culture: diffusion, partial adoption, linguistic distance --
        owned = owner >= 0
        prestige = np.zeros(C)
        for p in alive:
            idx = np.flatnonzero(owner == p.id)
            if idx.size:
                prestige += (S[idx] * (pop[idx] * (1.0 + 0.2 * len(p.known)))[:, None]).sum(axis=0)
        prestige = 0.3 + prestige / (prestige.max() + 1e-9)
        infl = np.asarray(A_sp @ (S * prestige[None, :])) / deg[:, None]
        affinity = S @ Ls                                            # (n, C) similarity of province i to culture c
        gain = GEO_CULTURE_DIFFUSION * sf * infl * (0.15 + affinity)
        cult_of = np.array([p.culture for p in polities])
        rul = np.where(owned, cult_of[np.where(owned, owner, 0)], 0)
        piety_push = np.array([1.0 + p.m.get('cred_regen', 0.0) * 0.5 for p in polities])
        push = GEO_CULTURE_ASSIMILATION * sf * (0.3 + affinity[np.arange(n), rul]) * (0.5 + prestige[rul]) \
               * np.where(owned, piety_push[np.where(owned, owner, 0)], 0.0)
        gain[np.arange(n), rul] += push
        gain = np.minimum(gain, 1.0)
        S_new = S + gain * (1.0 - S)
        S_new[~owned] = S[~owned]
        rs = S_new.sum(axis=1, keepdims=True)
        S = np.where(rs > 0, S_new / np.maximum(rs, 1e-12), 0.0)
        aff_ruler = (S @ Ls)[np.arange(n), rul]

        # ---- 9. unrest, rebellion, famine, plague, exceptional people -----
        tax_i = np.where(owned, tax_a[oc], 0.0)
        prop_eff_a = parr(lambda p: 0.8 * p.prop * p.credibility * (1.0 + p.m['prop_eff']))
        relief_a = parr(lambda p: p.m['unrest_relief'])
        weary_a = parr(lambda p: p.weary_avg)
        debt_a = parr(lambda p: 0.4 if p.debt_crisis else 0.0)
        occupied = (controller != owner) & owned
        comp = dict(
            distance=0.8 * np.minimum(np.where(occupied, 1.5, hop) / GEO_UNREST_DISTANCE_SCALE, 1.5),
            culture=0.6 * (1.0 - aff_ruler),
            taxes=2.0 * np.maximum(tax_i - 0.15, -0.1),
            conscription=0.8 * np.where(owned, draft_a[oc], 0.0),
            rationing=0.5 * np.where(owned, ration_a[oc], 0.0),
            famine=0.4 * np.clip(famine_ratio - 1.0, 0.0, 1.0) * 5.0
                   + 0.15 * np.where(owned, famine_debuff_a[oc], 0.0),
            war_weariness=0.5 * np.where(owned, weary_a[oc], 0.0),
            occupation=np.where(occupied, 1.0, 0.0),
            debt=np.where(owned, debt_a[oc], 0.0),
        )
        target = sum(comp.values()) - 0.05 \
                 - np.where(owned, subsidy_a[oc], 0.0) \
                 - np.where(owned, prop_eff_a[oc], 0.0) - np.where(owned, relief_a[oc], 0.0)
        target = np.clip(target, 0.0, 2.0)
        unrest = np.where(owned, unrest + (1.0 - 0.65 ** sf) * (target - unrest), 0.0)
        # debt crisis grinds on regardless of where the relaxed target sits —
        # a treasury in the red is a standing, compounding source of unrest
        unrest = np.where(owned, unrest + 0.05 * np.where(owned, debt_a[oc] > 0, 0.0) * sf, unrest)
        for p in alive:
            idx = np.flatnonzero(owner == p.id)
            if idx.size:
                wts = pop[idx]
                p.unrest_mean = float(np.average(unrest[idx], weights=wts))
                p.food_stress = float(np.average(famine_ratio[idx], weights=wts))
            ws = [(w_['wa'] if w_['a'] == p.id else w_['wd']) for w_ in wars if p.id in (w_['a'], w_['d'])]
            p.weary_avg = float(np.mean(ws)) if ws else 0.0
            for q_id in list(p.truce):
                p.truce[q_id] -= ypt
                if p.truce[q_id] <= 0:
                    del p.truce[q_id]

        # rebellion / secession (administrative overstretch)
        for p in [q for q in polities if q.alive]:
            if len(polities) >= capacity:
                break
            idx = np.flatnonzero((owner == p.id) & (controller == p.id))
            idx = idx[idx != p.capital]
            if idx.size == 0:
                continue
            j = int(idx[np.argmax(unrest[idx])])
            u_ = unrest[j]
            # a hegemon's own periphery is harder to hold together: containment
            # from neighbors (above) is mirrored by a lower secession bar at home
            is_hegemon = share_by_id.get(p.id, 0.0) > 0.2
            u_thresh = 0.75 if is_hegemon else 0.95
            trauma_mult = 2.0 if p.capital_trauma > 0 else 1.0
            if u_ > u_thresh and rng.random() < pt(0.15 * (u_ - u_thresh) * trauma_mult):
                comps_j = {k_: float(v_[j]) for k_, v_ in comp.items()}
                cause = max(comps_j, key=comps_j.get)
                group = [j] + [int(x) for x in adjacency[j] if owner[x] == p.id and controller[x] == p.id
                               and x != p.capital and unrest[x] > 0.9][:2]
                home_c = int(S[j].argmax()) if S[j].sum() > 0 else p.culture
                child = new_polity(turn, p, group, home_c, cause)
                if child is not None:
                    log(turn, "secession", child.id, p.id, province=j, magnitude=len(group), cause=cause,
                        text=f"{len(group)} province{'s' if len(group) != 1 else ''} broke away from "
                             f"{p.name} over {cause.replace('_', ' ')} and formed {child.name}.")

        # famine
        for p in alive:
            idx = np.flatnonzero(owner == p.id)
            starving = idx[famine_ratio[idx] > 1.12] if idx.size else idx
            if starving.size and (turn - p.last_famine_tick) * ypt >= GEO_FAMINE_DEBUFF_YEARS:
                p.last_famine_tick = turn
                p.famine_debuff = GEO_FAMINE_DEBUFF_YEARS   # -10% output, +0.15 unrest for 45 years
                log(turn, "famine", p.id, magnitude=starving.size, cause="overpopulation",
                    province=int(starving[0]),
                    text=f"Famine struck {starving.size} province{'s' if starving.size != 1 else ''} of {p.name}.")

        # plague
        if rng.random() < pt(GEO_PLAGUE_CHANCE) and pop.sum() > 0:
            wgt = pop * (1.0 + 0.5 * coastal_flag)
            origin = int(rng.choice(n, p=wgt / wgt.sum()))
            hit = {origin}
            frontier_ = [origin]
            for depth in range(4):
                nxt = []
                for i in frontier_:
                    for j in adjacency[i]:
                        if j not in hit and rng.random() < 0.6 ** (depth + 1) * 1.6:
                            hit.add(j); nxt.append(j)
                frontier_ = nxt
            deaths = 0.0
            for i in hit:
                res_ = polities[owner[i]].m['plague_res'] if owner[i] >= 0 else 0.0
                d_ = pop[i] * rng.uniform(0.10, 0.25) * (1.0 - res_)
                pop[i] -= d_; deaths += d_
                unrest[i] = min(unrest[i] + 0.2, 2.0)
            victims = sorted({int(owner[i]) for i in hit if owner[i] >= 0})
            for k_ in victims:
                polities[k_].plague_debuff = GEO_PLAGUE_DEBUFF_YEARS   # slower pop recovery for 75 years
                for person in list(polities[k_].people):
                    if person['home'] in hit:
                        polities[k_].people.remove(person)
                        noun = dict(religious="prophet", philosophical="philosopher",
                                   military="general", financier="financier")[person['role']]
                        log(turn, "person_died", k_, province=person['home'], cause="plague",
                            text=f"{person['name']}, {noun} of {polities[k_].name}, "
                                 f"died in the plague.")
            where = ", ".join(polities[k_].name for k_ in victims[:3]) or "unclaimed lands"
            log(turn, "plague", victims[0] if victims else None, province=origin, magnitude=deaths,
                cause="disease", text=f"Plague broke out and spread through {len(hit)} provinces ({where}), "
                                       f"killing about {int(deaths):,} people.")

        # exceptional people
        for p in alive:
            p.people = [pr for pr in p.people if pr['expires'] > year]
            idx = np.flatnonzero(owner == p.id)
            if idx.size == 0:
                continue
            pop_p = float(pop[idx].sum())
            p_em = pt(min(0.2, GEO_EMERGE_K * (pop_p / pop_ref) * (0.1 + p.unrest_mean)))
            if len(p.people) < 2 and rng.random() < p_em:
                wts = np.array([
                    0.3 + p.traits['piety'] + p.unrest_mean,
                    0.3 + p.traits['scholarship'],
                    0.3 + p.traits['militarism'] + (1.0 if p.enemies else 0.0) + p.threat * 0.5,
                    0.3 + p.traits['greed'] + max(0.0, p.treasury / max(p.E, 1.0)) * 0.1])
                role = str(rng.choice(_GEO_PERSON_ROLES, p=wts / wts.sum()))
                home = int(rng.choice(idx, p=pop[idx] / pop[idx].sum()))
                person = dict(name=new_person_name(p), role=role, born=year,
                              expires=year + int(rng.integers(35, 71)), home=home)
                p.people.append(person)
                noun = dict(religious="prophet", philosophical="philosopher", military="general",
                            financier="financier")[role]
                log(turn, "person_emerged", p.id, province=home, cause=role,
                    text=f"{person['name']}, a {noun}, rose to prominence in {p.name}.")
            for person in list(p.people):
                if person['role'] in ("religious", "military") and p.unrest_mean > 0.5 \
                        and owner[person['home']] == p.id and controller[person['home']] == p.id \
                        and person['home'] != p.capital \
                        and rng.random() < pt(0.40 * (p.unrest_mean - 0.4)) and len(polities) < capacity:
                    j = person['home']
                    group = [j] + [int(x) for x in adjacency[j] if owner[x] == p.id and controller[x] == p.id
                                   and x != p.capital and unrest[x] > 0.7][:2]
                    home_c = int(S[j].argmax()) if S[j].sum() > 0 else p.culture
                    p.people.remove(person)
                    child = new_polity(turn, p, group, home_c, "defection", person)
                    if child is not None:
                        noun = "general" if person['role'] == "military" else "prophet"
                        log(turn, "person_defected", child.id, p.id, province=j, cause=person['role'],
                            text=f"{person['name']}, a {noun} of {p.name}, defected and founded {child.name}.")
                    break

        for p in alive:
            if p.alive:
                extinct_check(p, turn)

    ledger['final'] = float(sum(p.treasury for p in polities))   # every polity, dead or alive
    war_summary = {p.id: dict(wars_fought=p.wars_fought, wars_won=p.wars_won,
                              provinces_gained_by_war=p.prov_gained_war,
                              provinces_lost_by_war=p.prov_lost_war,
                              provinces_gained_by_settlement=p.prov_gained_settle)
                   for p in polities}
    return dict(owner=owner, controller=controller, pop=pop, S=S, cultures=cultures,
                polities=polities, events=events, n_turns=n_turns, ypt=ypt,
                trade_debug=trade_debug, techs=techs, res_names=res_names, unrest=unrest,
                war_summary=war_summary, ledger=ledger)


def run_geopolitics_stage(cfg, progress, ctx):
    """Province partition -> agent-based simulation -> political/culture/
    population maps + history files. `ctx` carries the planet fields the main
    generator has already produced (see the unpack line). Returns the money
    ledger (used by the conservation test); output paths are appended to
    ctx.written."""
    (W, H, px, py, pz, rng, seed, output_prefix, written, land_mask, ocean_mask,
     temperature, precipitation, alt_above_sea_norm, river_mask, coast_prox,
     resource_layers) = (ctx.W, ctx.H, ctx.px, ctx.py, ctx.pz, ctx.rng, ctx.seed,
                         ctx.output_prefix, ctx.written, ctx.land_mask, ctx.ocean_mask,
                         ctx.temperature, ctx.precipitation, ctx.alt_above_sea_norm,
                         ctx.river_mask, ctx.coast_prox, ctx.resource_layers)
    geo_ledger = None
    # ---- provinces: weighted-Voronoi (Lloyd-relaxed) partition ----
    with progress.stage("Geopolitics: provinces"):
        land_count = int(land_mask.sum())
        n_provinces = max(4, min(cfg.geo_num_provinces,
                                  land_count // 40 if land_count > 0 else 4))

        resource_total = np.zeros((H, W), dtype=DTYPE)
        if resource_layers:
            for _rname, _rcolor, _rmask in resource_layers:
                resource_total += _rmask.astype(DTYPE)
            resource_total = box_blur(np.clip(resource_total, 0, 1), 6)

        temp_comfort = np.exp(-((temperature - 0.55) ** 2) / (2 * 0.18 ** 2)).astype(DTYPE)
        precip_comfort = (np.clip(precipitation / 0.6, 0, 1) *
                           np.clip(1.4 - precipitation, 0, 1)).astype(DTYPE)
        flatness = (1.0 - np.clip(alt_above_sea_norm, 0, 1)).astype(DTYPE)
        river_bonus = box_blur(river_mask.astype(DTYPE), 3)
        coastal_bonus = np.clip(coast_prox, 0, 1).astype(DTYPE)
        habitability = (np.clip(
            0.30*temp_comfort + 0.20*precip_comfort + 0.15*flatness +
            0.15*river_bonus + 0.10*coastal_bonus + 0.10*resource_total,
            0, 1) * land_mask).astype(DTYPE)

        land_flat_idx = np.flatnonzero(land_mask.ravel())
        seed_w = habitability.ravel()[land_flat_idx].astype(np.float64) + 0.03
        seed_w /= seed_w.sum()
        seed_flat = rng.choice(land_flat_idx, size=n_provinces, replace=False, p=seed_w)
        seed_xyz = np.stack([px.ravel()[seed_flat], py.ravel()[seed_flat],
                              pz.ravel()[seed_flat]], axis=1).astype(DTYPE)

        def _assign_provinces(seeds):
            n_ = seeds.shape[0]
            pid = np.full((H, W), -1, dtype=np.int32)
            for row_start in range(0, H, CHUNK_ROWS):
                row_end = min(row_start + CHUNK_ROWS, H)
                pxc, pyc, pzc = px[row_start:row_end], py[row_start:row_end], pz[row_start:row_end]
                best = np.full(pxc.shape, -np.inf, dtype=DTYPE)
                bid = np.full(pxc.shape, -1, dtype=np.int32)
                for i in range(n_):
                    sx, sy, sz = float(seeds[i, 0]), float(seeds[i, 1]), float(seeds[i, 2])
                    d = (sx*pxc + sy*pyc + sz*pzc).astype(DTYPE)
                    better = d > best
                    best = np.where(better, d, best)
                    bid = np.where(better, i, bid)
                pid[row_start:row_end] = bid
            return np.where(land_mask, pid, -1)

        province_id = _assign_provinces(seed_xyz)
        for _lloyd in range(PROVINCE_LLOYD_ITERATIONS):
            new_seeds = seed_xyz.copy()
            for i in range(n_provinces):
                m = province_id == i
                if not m.any():
                    continue
                w = (habitability[m].astype(np.float64) + 1e-4)
                cx = float(np.average(px[m], weights=w))
                cy = float(np.average(py[m], weights=w))
                cz = float(np.average(pz[m], weights=w))
                norm = (cx*cx + cy*cy + cz*cz) ** 0.5 + 1e-9
                new_seeds[i] = [cx/norm, cy/norm, cz/norm]
            seed_xyz = new_seeds
            province_id = _assign_provinces(seed_xyz)

        present = np.unique(province_id[province_id >= 0])
        remap = -np.ones(n_provinces, dtype=np.int32)
        remap[present] = np.arange(len(present), dtype=np.int32)
        province_id = np.where(province_id >= 0,
                                remap[np.clip(province_id, 0, n_provinces - 1)], -1)
        n_provinces = len(present)

        valid = province_id >= 0
        ids = province_id[valid]
        area = np.bincount(ids, minlength=n_provinces).astype(np.float64)
        area = np.maximum(area, 1.0)
        sum_habit = np.bincount(ids, weights=habitability[valid].astype(np.float64),
                                 minlength=n_provinces)
        sum_elev = np.bincount(ids, weights=alt_above_sea_norm[valid].astype(np.float64),
                                minlength=n_provinces)
        avg_habit = sum_habit / area
        avg_elev = sum_elev / area

        ocean_e = np.roll(ocean_mask, -1, axis=1); ocean_w = np.roll(ocean_mask, 1, axis=1)
        ocean_n = shift_north(ocean_mask); ocean_s = shift_south(ocean_mask)
        touches_ocean = (ocean_e | ocean_w | ocean_n | ocean_s) & land_mask
        coastal_flag = np.zeros(n_provinces, dtype=bool)
        touch_ids = province_id[touches_ocean & valid]
        if touch_ids.size:
            coastal_flag[np.unique(touch_ids)] = True

        river_flag = np.zeros(n_provinces, dtype=bool)
        river_ids = province_id[(river_mask & land_mask) & valid]
        if river_ids.size:
            river_flag[np.unique(river_ids)] = True

        adjacency = {i: set() for i in range(n_provinces)}
        for nb_arr in (np.roll(province_id, -1, axis=1), np.roll(province_id, 1, axis=1),
                       shift_north(province_id), shift_south(province_id)):
            m2 = valid & (nb_arr >= 0) & (nb_arr != province_id)
            for a_, b_ in zip(province_id[m2].tolist(), nb_arr[m2].tolist()):
                adjacency[a_].add(b_)

        flat_positions = np.flatnonzero(valid.ravel())
        order_ = np.argsort(ids, kind="stable")
        habit_sorted = habitability.ravel()[flat_positions][order_]
        bounds_idx = np.searchsorted(ids[order_], np.arange(n_provinces + 1))
        capital_row = np.zeros(n_provinces, dtype=np.int32)
        capital_col = np.zeros(n_provinces, dtype=np.int32)
        for i in range(n_provinces):
            lo, hi = bounds_idx[i], bounds_idx[i + 1]
            if hi <= lo:
                continue
            local_best = lo + int(np.argmax(habit_sorted[lo:hi]))
            flat_idx = int(flat_positions[order_[local_best]])
            r_, c_ = divmod(flat_idx, W)
            capital_row[i], capital_col[i] = r_, c_
        capital_xyz = np.stack([px[capital_row, capital_col], py[capital_row, capital_col],
                                 pz[capital_row, capital_col]], axis=1).astype(np.float64)
        del temp_comfort, precip_comfort, flatness, river_bonus, coastal_bonus

    # ---- simulation: polities as decision-making agents ----
    with progress.stage("Geopolitics: simulation"):
        name_rng = np.random.default_rng(int(seed) ^ 0xA57EC0DE)
        res_names_geo = [nm for nm, _c, _m in resource_layers]
        res_amount = np.zeros((n_provinces, len(res_names_geo)))
        for r_, (_nm, _col, _mask) in enumerate(resource_layers):
            cnt = np.bincount(province_id[_mask & valid], minlength=n_provinces).astype(np.float64)
            pos = cnt[cnt > 0]
            if pos.size:
                res_amount[:, r_] = np.minimum(cnt / (np.percentile(pos, 75) + 1e-9), 3.0)
        geo = run_geopolitics(cfg, rng, name_rng, n_provinces, area, avg_habit, avg_elev,
                              river_flag, coastal_flag, adjacency, capital_xyz,
                              res_amount, res_names_geo)
        owner, controller, pop, S = geo['owner'], geo['controller'], geo['pop'], geo['S']
        polities, cultures, history = geo['polities'], geo['cultures'], geo['events']
        n_turns, war_summary = geo['n_turns'], geo['war_summary']
        geo_ledger = geo['ledger']

    # ---- render: political / culture / population maps + history ----
    with progress.stage("Geopolitics: render"):
        rng_col = np.random.default_rng(int(seed) ^ 0x51A7E)
        polity_colors = np.array([rng_col.integers(40, 235, size=3) for _ in polities], dtype=np.float64)
        culture_colors = np.array([rng_col.integers(40, 235, size=3) for _ in cultures], dtype=np.float64)
        pid_safe = np.clip(province_id, 0, n_provinces - 1)

        # political map: owner colour, tinted toward the occupier while occupied
        prov_col = np.tile(np.array([115.0, 115.0, 115.0]), (n_provinces, 1))
        owned_m = owner >= 0
        prov_col[owned_m] = polity_colors[owner[owned_m]]
        occ_m = owned_m & (controller != owner)
        prov_col[occ_m] = 0.55 * polity_colors[owner[occ_m]] + 0.45 * polity_colors[controller[occ_m]]
        political_img = np.full((H, W, 3), (10, 20, 45), dtype=np.uint8)
        political_img[land_mask] = prov_col[pid_safe][land_mask].astype(np.uint8)
        Image.fromarray(political_img).save(f"{output_prefix}_23_political.png")
        written.append(f"{output_prefix}_23_political.png")

        # culture map: colours blended by each province's cultural composition
        share_sum = S.sum(axis=1)
        cult_col = np.tile(np.array([115.0, 115.0, 115.0]), (n_provinces, 1))
        has_c = share_sum > 0
        cult_col[has_c] = (S[has_c] / share_sum[has_c, None]) @ culture_colors
        culture_img = np.full((H, W, 3), (10, 20, 45), dtype=np.uint8)
        culture_img[land_mask] = cult_col[pid_safe][land_mask].astype(np.uint8)
        Image.fromarray(culture_img).save(f"{output_prefix}_24_cultures.png")
        written.append(f"{output_prefix}_24_cultures.png")

        pop_density = pop / area
        pop_px = np.where(province_id >= 0, pop_density[pid_safe], 0.0)
        save_gray(np.log1p(pop_px) * land_mask, f"{output_prefix}_25_population.png")
        written.append(f"{output_prefix}_25_population.png")

        pop_by = np.bincount(owner[owned_m], weights=pop[owned_m], minlength=len(polities))
        cnt_by = np.bincount(owner[owned_m], minlength=len(polities))
        sim_years = n_turns * geo['ypt']
        action_counts: Dict[str, int] = {}
        for ev in history:
            action_counts[ev['action']] = action_counts.get(ev['action'], 0) + 1

        hist_path = f"{output_prefix}_history.txt"
        with open(hist_path, "w") as f:
            f.write(f"World history — {sim_years} simulated years, {n_provinces} provinces, "
                    f"{len(polities)} polities over the simulation, {len(history)} recorded events\n")
            f.write("=" * 78 + "\n")
            f.write("Events: " + ", ".join(f"{k} {v}" for k, v in sorted(action_counts.items())) + "\n\n")
            for ev in history:
                f.write(ev['text'] + "\n")
            if not history:
                f.write("(No events were recorded this run.)\n")
            f.write("\nFinal standing polities (by population):\n")
            for p_ in sorted(polities, key=lambda q: -pop_by[q.id]):
                if not p_.alive:
                    continue
                f.write(f"  {p_.name:<28} pop {int(pop_by[p_.id]):>10,}  prov {cnt_by[p_.id]:>3}  "
                        f"techs {len(p_.known):>2}  treasury {p_.treasury:>10.0f}  "
                        f"tax {p_.tax:.2f} draft {p_.draft:.2f}  allies {len(p_.allies)}\n")
            f.write("\nWar record (did fighting actually matter?):\n")
            for p_ in sorted(polities, key=lambda q: -war_summary[q.id]['provinces_gained_by_war']):
                ws = war_summary[p_.id]
                if ws['wars_fought'] == 0 and ws['provinces_gained_by_settlement'] == 0:
                    continue
                tag = "" if p_.alive else "  [extinct]"
                f.write(f"  {p_.name:<28} wars {ws['wars_fought']:>3} (won {ws['wars_won']:>3})  "
                        f"+{ws['provinces_gained_by_war']:>3}/-{ws['provinces_lost_by_war']:>3} prov by war  "
                        f"+{ws['provinces_gained_by_settlement']:>3} by settlement{tag}\n")
        written.append(hist_path)

        json_path = f"{output_prefix}_history.json"
        with open(json_path, "w") as f:
            json.dump(dict(
                meta=dict(seed=int(seed), sim_years=sim_years, years_per_turn=geo['ypt'],
                          provinces=int(n_provinces), resources=geo['res_names']),
                events=history,
                polities=[dict(id=q.id, name=q.name, alive=q.alive, culture=cultures[q.culture]['name'],
                               founded=q.founded, population=float(pop_by[q.id]), provinces=int(cnt_by[q.id]),
                               treasury=float(q.treasury), technologies=sorted(q.known),
                               unrest=float(q.unrest_mean), output=float(q.E),
                               policy=dict(tax=q.tax, draft=q.draft, subsidy=q.subsidy,
                                           propaganda=q.prop, rationing=q.ration),
                               credibility=q.credibility, allies=sorted(q.allies),
                               people=[dict(name=x['name'], role=x['role']) for x in q.people],
                               war_record=war_summary[q.id])
                          for q in polities],
                cultures=[dict(id=i, name=c_['name']) for i, c_ in enumerate(cultures)],
            ), f, indent=1)
        written.append(json_path)
    return geo_ledger
