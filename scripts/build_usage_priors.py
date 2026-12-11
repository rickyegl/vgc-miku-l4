#!/usr/bin/env python3
"""Phase 2: per-species usage priors for the belief sampler.

Counts, per species, full sets (item, ability, nature, spread, moves,
Tera type) and the marginal frequencies of items, abilities, moves and
spreads, from:

* the training team pool (never the held-out eval pool), and
* Showdown's random-battle sets for Reg M-C (`RandomTeams("sets")`), for
  species the pool lacks;
* optionally a Smogon "chaos" usage JSON for the format (`--smogon`),
  whose item/ability/move/spread usage is merged in as marginals with
  weight `--smogon-weight`. smogon.com is not reachable from every
  machine; download it where it is.

Output: data/usage_priors/regmc_priors.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pikapro  # noqa: E402

from vgc_ai import teams as T  # noqa: E402
from vgc_ai.tokenizer import FORMAT  # noqa: E402


def set_key(s):
    return json.dumps({k: s.get(k) for k in ("item", "ability", "nature", "evs", "tera")} | {"moves": sorted(s["moves"])}, sort_keys=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default=str(ROOT / "data" / "teams" / "regmc_train_pool.json"))
    ap.add_argument("--random-teams", type=int, default=20000)
    ap.add_argument("--random-weight", type=float, default=0.25, help="weight of a random-battle set vs a pool set")
    ap.add_argument("--smogon", help="Smogon chaos JSON for the format (optional)")
    ap.add_argument("--smogon-weight", type=float, default=1.0)
    ap.add_argument("--max-sets", type=int, default=64, help="sets kept per species")
    ap.add_argument("--out", default=str(ROOT / "data" / "usage_priors" / "regmc_priors.json"))
    args = ap.parse_args()

    sets = defaultdict(Counter)
    examples = {}
    marg = defaultdict(lambda: {k: Counter() for k in ("items", "abilities", "moves", "spreads", "tera")})

    def add(s, w):
        sid = T.to_id(s["species"])
        k = set_key(s)
        sets[sid][k] += w
        examples.setdefault((sid, k), {"species": s["species"], **{f: s.get(f) for f in ("item", "ability", "nature", "evs", "tera", "level")}, "moves": s["moves"]})
        m = marg[sid]
        m["items"][s.get("item") or ""] += w
        m["abilities"][s.get("ability") or ""] += w
        m["spreads"][f"{s.get('nature')}|{s.get('evs')}"] += w
        if s.get("tera"):
            m["tera"][s["tera"]] += w
        for mv in s["moves"]:
            m["moves"][mv] += w

    pool = json.loads(Path(args.pool).read_text())["teams"]
    for t in pool:
        for s in T.parse_team(t["text"]):
            add(s, 1.0)
    rt = pikapro.RandomTeams(FORMAT, "sets")
    for i in range(args.random_teams):
        for s in T.parse_team(rt.team(20_000_000 + i)):
            add(s, args.random_weight)
    if args.smogon:
        chaos = json.loads(Path(args.smogon).read_text())["data"]
        for name, d in chaos.items():
            sid = T.to_id(name)
            m = marg[sid]
            for field, key in (("Items", "items"), ("Abilities", "abilities"), ("Moves", "moves"), ("Spreads", "spreads"), ("Tera Types", "tera")):
                tot = sum(d.get(field, {}).values()) or 1.0
                for k, v in d.get(field, {}).items():
                    m[key][k] += args.smogon_weight * v / tot

    out = {"format": FORMAT, "sources": {"pool": args.pool, "random_teams": args.random_teams, "smogon": args.smogon}, "species": {}}
    for sid, c in sets.items():
        top = c.most_common(args.max_sets)
        tot = sum(w for _, w in top)
        out["species"][sid] = {
            "sets": [{"w": w / tot, **examples[(sid, k)]} for k, w in top],
            **{k: {a: round(b, 4) for a, b in v.most_common(40)} for k, v in marg[sid].items()},
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"{len(out['species'])} species -> {args.out}")


if __name__ == "__main__":
    main()
