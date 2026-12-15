#!/usr/bin/env python3
"""Build the Reg M-D training pool and a held-out eval pool from real teams.

Sources (data/teams/regmd_sources/):

* tournament_sheets.txt: full team sheets (species, item, ability, nature,
  moves) of top Reg M-D tournament teams. Sheets carry no EVs, so each set
  gets a spread from its nature (fast attacker, Trick Room attacker, or bulk).
* pikalytics_team_usage.txt: the 100 most used Reg M-D teams by species, with
  how many times each was used. Each species gets a set from the bank of real
  sets (sheets first, then our own teams, then fallback_sets.json), with the
  mega stone that the listed form needs.
* our_teams.json: every team built so far (the user's teams, the roster and
  tuned teams, the Annihilape climb teams, the advisor defaults, the last
  opponent and the gauntlet).
* fallback_sets.json: hand-written sets for species no sheet uses.

The pool holds each base team once, plus variants that swap in other real
sets of the same species, with more variants for teams that are used more.
A share of the old Reg M-C pool that is also legal in Reg M-D is kept so the
model doesn't forget those matchups. Every team passes Showdown's validator.

The held-out pool is tournament sheets whose species set appears in no
training team (exact text and species set), checked by check_team_leakage.py.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pikapro  # noqa: E402

from vgc_ai import teams as T  # noqa: E402

FMT = "gen9championsvgc2026regmd"
SRC = ROOT / "data" / "teams" / "regmd_sources"
FAST_ATK, FAST_SPA = {"Adamant", "Jolly", "Naughty", "Lonely", "Hasty"}, {"Modest", "Timid", "Mild", "Rash", "Naive"}
TR_ATK, TR_SPA = {"Brave"}, {"Quiet"}
BULK_DEF, BULK_SPD = {"Bold", "Impish", "Relaxed", "Lax"}, {"Calm", "Careful", "Sassy", "Gentle"}
SPECIAL_HINTS = ("Beam", "Pulse", "Ball", "Blast", "Wave", "Voice", "Power", "Spout", "Storm", "Psychic", "Moonblast",
                 "Scald", "Hurricane", "Energy", "Draco", "Thunderbolt", "Flamethrower", "Surf", "Eruption")
ALIAS = {"Tatsugiri-Curly": "Tatsugiri"}  # Showdown's Tatsugiri is the Curly form
STONE = re.compile(r"(ite|inite)( [XYZ])?$")


def ok(text: str) -> list[str]:
    """Validator problems for a team (an unparsable team, e.g. an unknown species, is one problem)."""
    try:
        return [e for e in pikapro.validate(text, FMT) if "must bring at least" not in e]
    except ValueError as e:
        return [str(e)]


def spread(nature: str, moves: list[str]) -> str:
    if nature in FAST_ATK:
        special = sum(any(h in m for h in SPECIAL_HINTS) for m in moves) >= 2 and nature in {"Hasty", "Naive"}
        return "2 HP / 32 SpA / 32 Spe" if special else "2 HP / 32 Atk / 32 Spe"
    if nature in FAST_SPA:
        return "2 HP / 32 SpA / 32 Spe"
    if nature in TR_ATK:
        return "32 HP / 32 Atk / 2 Def"
    if nature in TR_SPA:
        return "32 HP / 2 Def / 32 SpA"
    if nature in BULK_DEF:
        return "32 HP / 32 Def / 2 SpD"
    if nature in BULK_SPD:
        return "32 HP / 2 Def / 32 SpD"
    return "32 HP / 17 Def / 17 SpD"


def read_sheets(path: Path) -> list[dict]:
    out, cur = [], None
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        if ln.startswith("# source"):
            continue
        if ln.startswith("#"):
            cur = {"rank": int(ln[1:].split()[0]), "sets": []}
            out.append(cur)
            continue
        sp, item, ab, nat, moves = ln.split("|")
        mv = [m.strip() for m in moves.split("/") if m.strip()]
        cur["sets"].append({"species": sp.strip(), "item": item.strip(), "ability": ab.strip(), "level": 50,
                            "nature": nat.strip().replace(" Nature", ""), "evs": spread(nat.strip(), mv), "moves": mv})
    return out


def read_usage(path: Path) -> list[dict]:
    out = []
    for ln in path.read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        rank, count, mons = ln.split("|")
        out.append({"rank": int(rank), "count": int(count), "mons": [m.strip() for m in mons.split(",")]})
    return out


def clean(s: dict) -> dict:
    return {k: (list(v) if k == "moves" else v) for k, v in s.items() if k in ("species", "item", "ability", "level", "nature", "evs", "moves")}


def team_text(sets: list[dict]) -> str:
    return T.format_team([dict(s, level=50) for s in sets])


def fix_set(s: dict, team_items: set[str]) -> dict | None:
    """Make one sheet set legal: try it as is, then drop illegal moves one at a time, then swap the item."""
    probe = lambda x: ok(T.format_team([x]))  # noqa: E731
    s = dict(s)
    errs = probe(s)
    if not errs:
        return s
    for e in errs:
        m = re.search(r"can't learn (.+?)\.", e)
        if m and m.group(1) in s["moves"]:
            s["moves"] = [x for x in s["moves"] if x != m.group(1)] or ["Protect"]
    if not probe(s):
        return s
    for alt in ("Sitrus Berry", "Leftovers", "Life Orb", "Focus Sash", ""):
        if alt not in team_items:
            if not probe(dict(s, item=alt)):
                return dict(s, item=alt)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "data" / "teams" / "regmd_train_pool.json"))
    ap.add_argument("--eval-out", default=str(ROOT / "benchmarks" / "team_pools" / "regmd_eval_tournament.json"))
    ap.add_argument("--old-pool", default=str(ROOT / "data" / "teams" / "regmc_train_pool_v2.json"))
    ap.add_argument("--old-share", type=int, default=300, help="old Reg M-C pool teams kept (legal in Reg M-D)")
    ap.add_argument("--holdout", type=int, default=16, help="tournament sheets held out for evaluation")
    ap.add_argument("--variants-per-use", type=float, default=0.25,
                    help="variants per recorded use of a Pikalytics team (sheets and our teams get a fixed number)")
    ap.add_argument("--sheet-variants", type=int, default=6)
    ap.add_argument("--our-variants", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    log = Counter()

    # ---- real sets from tournament sheets -------------------------------------------------------
    sheets = []
    for sh in read_sheets(SRC / "tournament_sheets.txt"):
        items, sets = set(), []
        for s in sh["sets"]:
            f = fix_set(s, items)
            if f is None:
                log["sheet_set_dropped"] += 1
                continue
            if f != s:
                log["sheet_set_fixed"] += 1
            items.add(f["item"])
            sets.append(f)
        if len(sets) == 6 and not ok(team_text(sets)):
            sheets.append({"rank": sh["rank"], "sets": sets, "text": team_text(sets)})
        else:
            log["sheet_dropped"] += 1

    bank: dict[str, list[dict]] = defaultdict(list)
    for sh in sheets:
        for s in sh["sets"]:
            bank[s["species"]].append(clean(s))
    ours = json.loads((SRC / "our_teams.json").read_text())
    our_sets = {k: [clean(dict(s, level=50)) for s in T.parse_team(t)] for k, t in ours.items()}
    for sets in our_sets.values():
        for s in sets:
            bank[s["species"]].append(s)
    fallback = json.loads((SRC / "fallback_sets.json").read_text())
    for sp, f in fallback.items():
        sp = ALIAS.get(sp, sp)
        if sp not in bank:
            bank[sp].append({"species": sp, "item": f["item"], "ability": f["ability"], "level": 50,
                             "nature": f["nature"], "evs": f["evs"], "moves": list(f["moves"])})

    def stone_of(name: str) -> tuple[str, str | None]:
        """'Charizard-Mega-Y' -> ('Charizard', ' Y'); 'Heatran' -> ('Heatran', None)."""
        if "-Mega" not in name:
            return ALIAS.get(name, name), None
        base, suf = name.split("-Mega", 1)
        return ALIAS.get(base, base), (" " + suf[1:]) if suf else ""

    def pick_set(name: str, used_items: set[str], tries: int = 20) -> dict | None:
        base, suf = stone_of(name)
        cands = bank.get(base) or bank.get(base.split("-")[0]) or []
        if not cands:
            return None
        if suf is None:
            pool = [s for s in cands if not STONE.search(s["item"] or "")] or cands
        else:
            pool = [s for s in cands if STONE.search(s["item"] or "") and (s["item"].endswith(suf) if suf else
                                                                         not re.search(r" [XYZ]$", s["item"]))]
            if not pool:  # no set holds this stone: take any set and give it the stone
                stones = {s["item"] for v in bank.values() for s in v if STONE.search(s["item"] or "")}
                guess = [st for st in stones if st.startswith(base.split("-")[0][:5]) and (st.endswith(suf) if suf else True)]
                pool = [dict(s, item=guess[0]) for s in cands] if guess else []
        for _ in range(tries):
            if not pool:
                return None
            s = dict(rng.choice(pool))
            s["moves"] = list(s["moves"])
            if s["item"] in used_items:
                alts = [x for x in ("Sitrus Berry", "Leftovers", "Life Orb", "Focus Sash", "Assault Vest", "Mental Herb",
                                    "Lum Berry", "Expert Belt", "Shuca Berry", "Chople Berry") if x not in used_items]
                if suf is not None or not alts:
                    continue
                s["item"] = rng.choice(alts)
            return s
        return None

    def build(names: list[str]) -> str | None:
        for _ in range(8):
            used, sets = set(), []
            for n in names:
                s = pick_set(n, used)
                if s is None:
                    break
                used.add(s["item"])
                sets.append(s)
            if len(sets) == 6:
                t = team_text(sets)
                if not ok(t):
                    return t
        return None

    def variant(sets: list[dict], p_swap: float) -> str | None:
        for _ in range(8):
            used, out = set(), []
            for s in sets:
                cand = s
                if rng.random() < p_swap:
                    same = [b for b in bank.get(s["species"], []) if (STONE.search(b["item"] or "") is not None) ==
                            (STONE.search(s["item"] or "") is not None)]
                    if same:
                        cand = dict(rng.choice(same))
                        if STONE.search(s["item"] or ""):
                            cand["item"] = s["item"]  # keep the mega form the team was built around
                cand = dict(cand, moves=list(cand["moves"]))
                if cand["item"] in used:
                    cand["item"] = s["item"] if s["item"] not in used else ""
                used.add(cand["item"])
                out.append(cand)
            t = team_text(out)
            if not ok(t):
                return t
        return None

    # ---- held-out sheets: species sets used by no other source -----------------------------------
    usage = read_usage(SRC / "pikalytics_team_usage.txt")
    usage_keys = {tuple(sorted(T.to_id(stone_of(m)[0]) for m in u["mons"])) for u in usage}
    our_keys = {T.species_key(t) for t in ours.values()}
    sheet_keys = Counter(T.species_key(sh["text"]) for sh in sheets)
    eligible = [sh for sh in sheets if T.species_key(sh["text"]) not in usage_keys | our_keys
                and sheet_keys[T.species_key(sh["text"])] == 1]
    rng.shuffle(eligible)
    held = eligible[:args.holdout]
    held_keys = {T.species_key(sh["text"]) for sh in held}
    train_sheets = [sh for sh in sheets if T.species_key(sh["text"]) not in held_keys]

    # The bank keeps only training sets, so no held-out sheet's exact sets are copied into training.
    bank.clear()
    for sh in train_sheets:
        for s in sh["sets"]:
            bank[s["species"]].append(clean(s))
    for sets in our_sets.values():
        for s in sets:
            bank[s["species"]].append(s)
    for sp, f in fallback.items():
        sp = ALIAS.get(sp, sp)
        if sp not in bank:
            bank[sp].append({"species": sp, "item": f["item"], "ability": f["ability"], "level": 50,
                             "nature": f["nature"], "evs": f["evs"], "moves": list(f["moves"])})

    # Species that no real or hand-written set covers get pikapro's random-battle sets for Reg M-D.
    need = {stone_of(m)[0] for u in usage for m in u["mons"]} - set(bank)
    need = {n for n in need if n.split("-")[0] not in bank}
    if need:
        gen = pikapro.RandomTeams(FMT, "sets", team_size=6)
        for k in range(4000):
            for s in T.parse_team(gen.team(k)):
                if s["species"] in need or s["species"].split("-")[0] in {n.split("-")[0] for n in need}:
                    bank[s["species"]].append(clean(dict(s, level=50)))
                    log["random_set_harvested"] += 1

    teams: list[dict] = []
    seen: set[str] = set()

    def add(text: str | None, source: str, ref: str):
        if text and text.strip() not in seen and T.species_key(text) not in held_keys:
            seen.add(text.strip())
            teams.append({"text": text, "source": source, "ref": ref})
            log[source] += 1

    for sh in train_sheets:
        add(sh["text"], "tournament", f"sheet {sh['rank']}")
        for _ in range(args.sheet_variants):
            add(variant(sh["sets"], 0.5), "tournament_variant", f"sheet {sh['rank']}")
    for k, sets in our_sets.items():
        add(ours[k], "ours", k)
        for _ in range(args.our_variants):
            add(variant(sets, 0.35), "ours_variant", k)
    missing = Counter()
    for u in usage:
        n = max(2, round(u["count"] * args.variants_per_use))
        made = 0
        for _ in range(n * 3):
            t = build(u["mons"])
            if t is None:
                break
            before = len(teams)
            add(t, "pikalytics_usage", f"usage {u['rank']}")
            made += len(teams) > before
            if made >= n:
                break
        if made == 0:
            missing.update(m for m in u["mons"] if not (bank.get(stone_of(m)[0]) or bank.get(stone_of(m)[0].split("-")[0])))
            log["usage_team_unbuilt"] += 1

    # ---- a share of the old Reg M-C pool that is legal in Reg M-D --------------------------------
    old = json.loads(Path(args.old_pool).read_text())["teams"]
    rng.shuffle(old)
    kept = 0
    for t in old:
        if kept >= args.old_share:
            break
        if not ok(t["text"]) and T.species_key(t["text"]) not in held_keys:
            add(t["text"], "regmc_pool", t.get("source", ""))
            kept += 1

    meta = {"format": FMT, "generator": "scripts/build_regmd_pool.py", "seed": args.seed,
            "counts": dict(Counter(t["source"] for t in teams)), "log": dict(log),
            "usage_species_without_sets": dict(missing)}
    Path(args.out).write_text(json.dumps({"meta": meta, "teams": teams}, indent=1))
    ev = [{"text": sh["text"], "source": "tournament_holdout", "ref": f"sheet {sh['rank']}"} for sh in held]
    Path(args.eval_out).write_text(json.dumps({"meta": {"format": FMT, "generator": "scripts/build_regmd_pool.py",
                                                         "seed": args.seed, "teams": len(ev)}, "teams": ev}, indent=1))
    print(json.dumps(meta, indent=1))
    print(f"train {len(teams)} -> {args.out}; eval {len(ev)} -> {args.eval_out}")


if __name__ == "__main__":
    main()
