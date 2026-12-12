#!/usr/bin/env python3
"""Build Reg M-C team pools that play like doubles teams, not random-battle sets.

The first pools (scripts/build_team_pool.py) are mostly Showdown random-battle
sets, so few teams carry speed control, Fake Out, redirection or Wide Guard,
and the 50-team held-out pool has none. This builder starts from the same
legal per-species sets and gives every team doubles roles:

* one plan: Tailwind, Trick Room, both ("dual"), or a weather core with
  Icy Wind / Electroweb as speed control;
* Fake Out, redirection (Follow Me / Rage Powder), Wide Guard, Helping Hand and
  Intimidate at rates set below;
* Protect on most Pokemon, and single-battle filler (hazards, phazing, Rapid
  Spin...) replaced.

Every move is checked against Showdown's Reg M-C learnsets (`pikapro.validate`)
and every team passes the validator. Outputs:

* a training pool: the new teams plus the old pool (so nothing seen before is
  dropped), default data/teams/regmc_train_pool_v2.json;
* a held-out pool balanced across the four plans, default
  benchmarks/team_pools/regmc_eval_vgc_100.json, whose species sets appear in
  neither training pool. regmc_eval_50.json stays unchanged as a regression
  benchmark.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pikapro  # noqa: E402

from build_team_pool import species_speeds  # noqa: E402
from vgc_ai import teams as T  # noqa: E402
from vgc_ai.tokenizer import FORMAT  # noqa: E402

PLANS = ("tailwind", "trick_room", "dual", "weather")
WEATHER = {"Drizzle", "Drought", "Sand Stream", "Snow Warning"}
JUNK = {"Stealth Rock", "Spikes", "Toxic Spikes", "Sticky Web", "Whirlwind", "Roar", "Rapid Spin", "Defog",
        "Court Change", "Teleport", "Shed Tail", "Mortal Spin", "Haze", "Dragon Tail", "Circle Throw",
        "Pain Split", "Rest", "Sleep Talk", "Substitute", "Baton Pass", "Chilly Reception", "Parting Shot",
        "U-turn", "Volt Switch", "Flip Turn"}
PROTECTS = ("Protect", "Detect", "Spiky Shield", "King's Shield", "Baneful Bunker", "Silk Trap", "Burning Bulwark")
SUPPORT = {"Tailwind", "Trick Room", "Icy Wind", "Electroweb", "Fake Out", "Follow Me", "Rage Powder",
           "Wide Guard", "Helping Hand"}
NO_STATUS_ITEMS = ("Choice Band", "Choice Specs", "Choice Scarf", "Assault Vest")
SPARE_ITEMS = ("Sitrus Berry", "Focus Sash", "Life Orb", "Leftovers", "Mental Herb", "Safety Goggles",
               "Covert Cloak", "Lum Berry", "Expert Belt", "Shell Bell", "Mystic Water", "Charcoal",
               "Miracle Seed", "Magnet", "Black Glasses", "Soft Sand", "Sharp Beak", "Spell Tag")
# Chance that a team of each plan carries each extra role.
RATES = {"fake_out": 0.75, "redirection": 0.40, "wide_guard": 0.15, "helping_hand": 0.30, "intimidate": 0.60,
         "protect": 0.80}


class Legal:
    """Learnset and ability checks through Showdown's validator, cached."""

    def __init__(self):
        self.cache: dict[tuple, bool] = {}

    def _ok(self, s: dict) -> bool:
        errs = pikapro.validate(T.format_set(s), FORMAT)
        return not [e for e in errs if "must bring at least" not in e]

    def move(self, s: dict, move: str) -> bool:
        key = (T.to_id(s["species"]), "m", move)
        if key not in self.cache:
            t = dict(s, moves=[move], item="")
            self.cache[key] = self._ok(t)
        return self.cache[key]

    def ability(self, s: dict, ability: str) -> bool:
        key = (T.to_id(s["species"]), "a", ability)
        if key not in self.cache:
            self.cache[key] = self._ok(dict(s, ability=ability, item=""))
        return self.cache[key]


def _swap_in(s: dict, move: str, keep: set[str], rng: random.Random) -> bool:
    """Put `move` in the set, replacing filler first, then a random move not in `keep`."""
    if move in s["moves"]:
        return True
    if len(s["moves"]) < 4:
        s["moves"].append(move)
        return True
    junk = [i for i, m in enumerate(s["moves"]) if m in JUNK]
    free = [i for i, m in enumerate(s["moves"]) if m not in keep and m not in SUPPORT and m not in PROTECTS]
    pick = junk or free
    if not pick:
        return False
    s["moves"][rng.choice(pick)] = move
    return True


def _fix_item(s: dict, items: set[str], rng: random.Random):
    """Choice items and Assault Vest can't use status moves: swap to an unused spare item."""
    status = SUPPORT - {"Icy Wind", "Electroweb", "Fake Out"} | set(PROTECTS)
    if s.get("item") in NO_STATUS_ITEMS and status & set(s["moves"]):
        spare = [i for i in SPARE_ITEMS if i not in items]
        s["item"] = rng.choice(spare) if spare else ""


class Builder:
    def __init__(self, by_species, speeds, rng: random.Random):
        self.by_species, self.speeds, self.rng = by_species, speeds, rng
        self.legal = Legal()
        self.species = sorted(by_species)

    def spe(self, sid):
        return self.speeds.get(sid, 80)

    def can(self, sid, move):
        return self.legal.move(self.by_species[sid][0], move)

    def pick(self, pred, used):
        cands = [sid for sid in self.species if sid not in used and pred(sid)]
        return self.rng.choice(cands) if cands else None

    def team(self, plan: str):
        rng, used, roles = self.rng, set(), []
        slow = lambda sid: self.spe(sid) <= 65  # noqa: E731
        fast = lambda sid: self.spe(sid) >= 85  # noqa: E731
        if plan == "tailwind":
            roles.append(("Tailwind", lambda sid: self.can(sid, "Tailwind")))
        elif plan == "trick_room":
            roles += [("Trick Room", lambda sid: self.can(sid, "Trick Room"))] * (2 if rng.random() < 0.5 else 1)
        elif plan == "dual":
            roles += [("Tailwind", lambda sid: self.can(sid, "Tailwind")),
                      ("Trick Room", lambda sid: self.can(sid, "Trick Room"))]
        else:
            roles.append(("weather", lambda sid: any(s["ability"] in WEATHER for s in self.by_species[sid])))
            roles.append((rng.choice(["Icy Wind", "Electroweb"]), None))
        if rng.random() < RATES["fake_out"]:
            roles.append(("Fake Out", lambda sid: self.can(sid, "Fake Out")))
        if rng.random() < RATES["redirection"] + (0.2 if plan == "trick_room" else 0.0):
            mv = rng.choice(["Follow Me", "Rage Powder"])
            roles.append((mv, lambda sid, mv=mv: self.can(sid, mv)))
        if rng.random() < RATES["wide_guard"]:
            roles.append(("Wide Guard", lambda sid: self.can(sid, "Wide Guard")))
        if rng.random() < RATES["intimidate"]:
            roles.append(("intimidate", lambda sid: any(s["ability"] == "Intimidate" for s in self.by_species[sid])))
        team, keep_moves = [], []
        for move, pred in roles:
            if pred is None:
                pred = lambda sid, mv=move: self.can(sid, mv)  # noqa: E731
            sid = self.pick(pred, used)
            if sid is None:
                return None
            used.add(sid)
            s = self._set(sid, move)
            if s is None:
                return None
            team.append(s)
        # Attackers to fill: slow under Trick Room, faster under Tailwind.
        fill = slow if plan == "trick_room" else fast if plan == "tailwind" else (lambda sid: True)
        while len(team) < 6:
            sid = self.pick(fill, used) or self.pick(lambda sid: True, used)
            used.add(sid)
            team.append(self._set(sid, None))
        if rng.random() < RATES["helping_hand"]:
            for s in rng.sample(team, len(team)):
                if self.legal.move(s, "Helping Hand") and _swap_in(s, "Helping Hand", set(), rng):
                    break
        items = set()
        for s in team:
            protect = next((p for p in PROTECTS if self.legal.move(s, p)), None)
            if protect and not any(p in s["moves"] for p in PROTECTS) and rng.random() < RATES["protect"]:
                _swap_in(s, protect, set(), rng)
            s["moves"] = [m for m in s["moves"] if m not in JUNK or len(s["moves"]) <= 2]
            if s.get("item") in items:
                s["item"] = ""
            _fix_item(s, items, rng)
            if s.get("item"):
                items.add(s["item"])
        for s in team:
            if not s.get("item"):
                spare = [i for i in SPARE_ITEMS if i not in items]
                s["item"] = rng.choice(spare)
                items.add(s["item"])
        return team

    def _set(self, sid, move):
        sets = self.by_species[sid]
        if move == "weather":
            sets = [s for s in sets if s["ability"] in WEATHER] or sets
        elif move == "intimidate":
            sets = [s for s in sets if s["ability"] == "Intimidate"] or sets
        s = dict(self.rng.choice(sets))
        s["moves"] = list(s["moves"])
        if move and move not in ("weather", "intimidate") and not _swap_in(s, move, set(), self.rng):
            return None
        return s


def valid(text):
    try:
        return not pikapro.validate(text, FORMAT)
    except ValueError:
        return False


def support_counts(texts):
    c = Counter()
    for t in texts:
        sets = T.parse_team(t)
        moves = {m for s in sets for m in s["moves"]}
        for m in ("Trick Room", "Tailwind", "Icy Wind", "Electroweb", "Follow Me", "Rage Powder", "Wide Guard",
                  "Helping Hand", "Fake Out"):
            c[m] += m in moves
        c["Protect-like (mons)"] += sum(any(p in s["moves"] for p in PROTECTS) for s in sets)
        c["Intimidate"] += any(s["ability"] == "Intimidate" for s in sets)
    return dict(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=int, default=1200, help="new doubles-style training teams")
    ap.add_argument("--eval-size", type=int, default=100)
    ap.add_argument("--old-train", default=str(ROOT / "data" / "teams" / "regmc_train_pool.json"))
    ap.add_argument("--old-eval", default=str(ROOT / "benchmarks" / "team_pools" / "regmc_eval_50.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "teams" / "regmc_train_pool_v2.json"))
    ap.add_argument("--eval-out", default=str(ROOT / "benchmarks" / "team_pools" / "regmc_eval_vgc_100.json"))
    ap.add_argument("--set-teams", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    # Base sets: Showdown's random-battle sets only (real spreads and natures); the
    # builder adds the doubles support moves itself, checked against learnsets.
    by_species = defaultdict(list)
    rt = pikapro.RandomTeams(FORMAT, "sets")
    for i in range(args.set_teams):
        for st in T.parse_team(rt.team(1_000_000 + i)):
            by_species[T.to_id(st["species"])].append(st)
    speeds = species_speeds(by_species)
    b = Builder(by_species, speeds, rng)

    load = lambda p: [t["text"] for t in json.loads(Path(p).read_text())["teams"]]  # noqa: E731
    old_train, old_eval = load(args.old_train), load(args.old_eval)
    blocked = {T.species_key(t) for t in old_train + old_eval}

    def make(n, keys, tag):
        out, tries = [], 0
        per_plan = {p: 0 for p in PLANS}
        while len(out) < n and tries < n * 40:
            tries += 1
            plan = min(PLANS, key=lambda p: (per_plan[p], rng.random()))
            t = b.team(plan)
            if t is None:
                continue
            text = T.format_team(t)
            key = T.species_key(text)
            if key in keys or key in blocked or not valid(text):
                continue
            keys.add(key)
            per_plan[plan] += 1
            out.append({"text": text, "source": "vgc", "plan": plan})
        print(f"{tag}: {len(out)} teams in {tries} tries, plans {per_plan}", flush=True)
        return out

    eval_keys: set = set()
    ev = make(args.eval_size, eval_keys, "eval")
    blocked |= eval_keys
    train_keys: set = set()
    new = make(args.new, train_keys, "train")
    old = json.loads(Path(args.old_train).read_text())["teams"]
    pool = new + [dict(t, source=t.get("source", "random")) for t in old]
    meta = {"format": FORMAT, "generator": "scripts/build_vgc_pool.py", "seed": args.seed,
            "counts": dict(Counter(t["source"] for t in pool)), "plans": dict(Counter(t.get("plan") for t in new)),
            "support_new": support_counts([t["text"] for t in new])}
    emeta = {"format": FORMAT, "held_out": True, "generator": "scripts/build_vgc_pool.py", "seed": args.seed,
             "plans": dict(Counter(t["plan"] for t in ev)), "support": support_counts([t["text"] for t in ev])}
    for path, teams, m in ((args.out, pool, meta), (args.eval_out, ev, emeta)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"meta": m, "teams": teams}, indent=1))
    print(json.dumps({"train": meta, "eval": emeta}, indent=1))


if __name__ == "__main__":
    main()
