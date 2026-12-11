#!/usr/bin/env python3
"""Phase 2: build the Reg M-C training team pool and the held-out eval pool.

Sources, all generated locally (no team is copied from another project):

* `random`: Showdown's random-battle set data through pikapro's
  `RandomTeams(mode="sets")`, which draws only Reg M-C-legal sets.
* `perturbed`: a random team with 10-20% of its set fields changed
  (another set of the same species, a move, the item, nature/spread).
* `archetype`: teams assembled around a plan bots often mishandle
  (Trick Room, Tailwind, rain/sun/sand/snow, Perish trap, redirection,
  Fake Out pressure, stall). At least `--archetype-frac` of the pool.
* `paste` (optional): tournament teams from a pokepaste list, with
  `--pokepaste-list` (fetched once into a cache; run where pokepast.es is
  reachable, e.g. on Colab).

Every team passes Showdown's Reg M-C validator (`pikapro.validate`). The
eval pool (default 50 teams) is drawn from a disjoint seed range and no
eval team shares its species set with a training team
(`scripts/check_team_leakage.py` checks this again).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pikapro  # noqa: E402

from vgc_ai import teams as T  # noqa: E402
from vgc_ai.tokenizer import FORMAT  # noqa: E402

ARCHETYPES = {
    "trick_room": {"moves": {"Trick Room"}, "need": 2, "fill": "slow"},
    "tailwind": {"moves": {"Tailwind"}, "need": 1, "fill": "fast"},
    "rain": {"abilities": {"Drizzle"}, "need": 1, "fill_moves": {"Hydro Pump", "Muddy Water", "Weather Ball", "Thunder", "Hurricane", "Surf"}},
    "sun": {"abilities": {"Drought"}, "need": 1, "fill_moves": {"Heat Wave", "Solar Beam", "Weather Ball", "Flamethrower", "Overheat", "Fire Blast"}},
    "sand": {"abilities": {"Sand Stream"}, "need": 1, "fill_moves": {"Rock Slide", "Stone Edge", "High Horsepower", "Earthquake"}},
    "snow": {"abilities": {"Snow Warning"}, "need": 1, "fill_moves": {"Blizzard", "Aurora Veil", "Ice Shard", "Icicle Crash"}},
    "perish_trap": {"moves": {"Perish Song"}, "need": 1, "fill_moves": {"Protect", "Detect", "Mean Look", "Block", "Spiky Shield"}},
    "redirection": {"moves": {"Follow Me", "Rage Powder"}, "need": 1, "fill_moves": {"Swords Dance", "Nasty Plot", "Dragon Dance", "Calm Mind", "Bulk Up"}},
    "fake_out": {"moves": {"Fake Out"}, "need": 2, "fill": "fast"},
    "stall": {"moves": {"Recover", "Roost", "Protect", "Leech Seed", "Toxic", "Wish"}, "need": 3, "fill_moves": {"Protect", "Recover", "Toxic", "Will-O-Wisp"}},
}


SUPPORT = {"Tailwind", "Perish Song", "Follow Me", "Rage Powder", "Trick Room", "Fake Out", "Helping Hand", "Wide Guard"}


def collect_sets(n_teams: int, seed0: int):
    """Per-species sets: Showdown's random-battle sets, plus sets from the
    uniform generator that carry doubles support moves the random-battle
    data lacks (Tailwind, Follow Me, Perish Song, ...)."""
    rt = pikapro.RandomTeams(FORMAT, "sets")
    by_species = defaultdict(list)
    for i in range(n_teams):
        for s in T.parse_team(rt.team(seed0 + i)):
            by_species[T.to_id(s["species"])].append(s)
    uni = pikapro.RandomTeams(FORMAT, "uniform")
    for i in range(n_teams):
        for s in T.parse_team(uni.team(seed0 + i)):
            if SUPPORT & set(s["moves"]):
                s["moves"] = [m for m in s["moves"] if m in SUPPORT][:2] + [m for m in s["moves"] if m not in SUPPORT]
                s["moves"] = s["moves"][:3] + (["Protect"] if "Protect" not in s["moves"] else []) if len(s["moves"]) >= 4 else s["moves"]
                s["moves"] = list(dict.fromkeys(s["moves"]))[:4]
                by_species[T.to_id(s["species"])].append(s)
    return by_species


def valid(text: str) -> bool:
    try:
        return not pikapro.validate(text, FORMAT)
    except ValueError:
        return False


def perturb(team: list[dict], by_species, rng: random.Random, frac: float) -> list[dict]:
    team = [dict(s, moves=list(s["moves"])) for s in team]
    fields = [(i, f) for i in range(len(team)) for f in ("set", "move", "item", "spread")]
    k = max(1, round(frac * len(fields)))
    for i, f in rng.sample(fields, k):
        pool = by_species[T.to_id(team[i]["species"])]
        other = rng.choice(pool)
        if f == "set":
            team[i] = dict(other, moves=list(other["moves"]))
        elif f == "move":
            new = [m for m in other["moves"] if m not in team[i]["moves"]]
            if new and team[i]["moves"]:
                team[i]["moves"][rng.randrange(len(team[i]["moves"]))] = rng.choice(new)
        elif f == "item":
            team[i]["item"] = other["item"]
        else:
            team[i]["nature"], team[i]["evs"] = other["nature"], other["evs"]
    return team


def _has(s, spec):
    return bool(spec.get("moves", set()) & set(s["moves"])) or (s.get("ability") in spec.get("abilities", set()))


def archetype_team(name: str, by_species, speeds, rng: random.Random):
    spec = ARCHETYPES[name]
    setters = [s for sets in by_species.values() for s in sets if _has(s, spec)]
    if not setters:
        return None
    team, species, items = [], set(), set()

    def add(s):
        sid = T.to_id(s["species"])
        if sid in species or (s["item"] and s["item"] in items):
            return False
        team.append(dict(s, moves=list(s["moves"])))
        species.add(sid)
        if s["item"]:
            items.add(s["item"])
        return True

    rng.shuffle(setters)
    for s in setters:
        if sum(_has(x, spec) for x in team) >= spec["need"]:
            break
        add(s)
    fill = [s for sets in by_species.values() for s in sets]
    if spec.get("fill") == "slow":
        fill = [s for s in fill if speeds.get(T.to_id(s["species"]), 100) <= 60]
    elif spec.get("fill") == "fast":
        fill = [s for s in fill if speeds.get(T.to_id(s["species"]), 0) >= 95]
    elif spec.get("fill_moves"):
        fill = [s for s in fill if spec["fill_moves"] & set(s["moves"])] or fill
    rng.shuffle(fill)
    for s in fill:
        if len(team) == 6:
            break
        add(s)
    return team if len(team) == 6 else None




def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=600)
    ap.add_argument("--eval-size", type=int, default=50)
    ap.add_argument("--archetype-frac", type=float, default=0.15)
    ap.add_argument("--perturbed-frac", type=float, default=0.25)
    ap.add_argument("--set-teams", type=int, default=20000, help="random teams read for the per-species set pool")
    ap.add_argument("--pokepaste-list", help="file of pokepast.es links (optional)")
    ap.add_argument("--paste-cache", default=str(Path.home() / ".cache" / "vgc-miku-pastes"))
    ap.add_argument("--out", default=str(ROOT / "data" / "teams" / "regmc_train_pool.json"))
    ap.add_argument("--eval-out", default=str(ROOT / "benchmarks" / "team_pools" / "regmc_eval_50.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    by_species = collect_sets(args.set_teams, 1_000_000)
    speeds = species_speeds(by_species)
    rt = pikapro.RandomTeams(FORMAT, "sets")

    # Held-out eval pool first, from its own seed range.
    eval_teams, eval_keys = [], set()
    s = 5_000_000
    while len(eval_teams) < args.eval_size:
        text = rt.team(s)
        s += 1
        key = T.species_key(text)
        if key in eval_keys or not valid(text):
            continue
        eval_keys.add(key)
        eval_teams.append({"text": text, "source": "random", "seed": s - 1})

    pool, keys = [], set()

    def push(sets_or_text, source, **meta):
        text = sets_or_text if isinstance(sets_or_text, str) else T.format_team(sets_or_text)
        key = T.species_key(text)
        if key in keys or key in eval_keys or not valid(text):
            return False
        keys.add(key)
        pool.append({"text": text, "source": source, **meta})
        return True

    if args.pokepaste_list:
        import pikapro.rl as rl

        pp = rl.teams.from_pokepaste_list(args.pokepaste_list, args.paste_cache, FORMAT)
        for text in pp.teams() if hasattr(pp, "teams") else []:
            push(text, "paste")

    n_arch = max(int(args.archetype_frac * args.size), 1)
    names = list(ARCHETYPES)
    tries = 0
    while sum(p["source"] == "archetype" for p in pool) < n_arch and tries < n_arch * 50:
        tries += 1
        name = names[tries % len(names)]
        t = archetype_team(name, by_species, speeds, rng)
        if t:
            push(t, "archetype", archetype=name)

    n_pert = int(args.perturbed_frac * args.size)
    seed = 0
    while sum(p["source"] == "perturbed" for p in pool) < n_pert:
        base = T.parse_team(rt.team(seed))
        seed += 1
        push(perturb(base, by_species, rng, rng.uniform(0.10, 0.20)), "perturbed")
    while len(pool) < args.size:
        push(rt.team(seed), "random", seed=seed)
        seed += 1

    meta = {"format": FORMAT, "generator": "scripts/build_team_pool.py", "seed": args.seed,
            "counts": {k: sum(p["source"] == k for p in pool) for k in ("random", "perturbed", "archetype", "paste")},
            "archetypes": {a: sum(p.get("archetype") == a for p in pool) for a in ARCHETYPES}}
    for path, teams, m in ((args.out, pool, meta), (args.eval_out, eval_teams, {"format": FORMAT, "held_out": True})):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"meta": m, "teams": teams}, indent=1))
    print(json.dumps(meta, indent=1))
    print(f"wrote {len(pool)} training teams to {args.out} and {len(eval_teams)} eval teams to {args.eval_out}")


def species_speeds(by_species, n_teams: int = 400) -> dict[str, int]:
    """Base Speed per species id, from battle views of generated teams."""
    out = {}
    for mode in ("sets", "uniform"):
        rt = pikapro.RandomTeams(FORMAT, mode)
        for i in range(n_teams):
            text = rt.team(7_000_000 + i)
            try:
                b = pikapro.Battle(FORMAT, (text, text), seed=0)
            except Exception:
                continue
            for p in b.view(0).team.values():
                out[T.to_id(p.species)] = int(p.base_stats["spe"])
    return out


if __name__ == "__main__":
    main()
