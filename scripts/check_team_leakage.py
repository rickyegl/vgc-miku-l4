#!/usr/bin/env python3
"""Phase 2 gate: no held-out eval team leaks into the training pool.

A leak is an eval team whose exact text, or whose species set, appears in
the training pool. Also reports near-duplicates (5 of 6 species shared)
as a warning. Exit 1 on any leak.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgc_ai import teams as T  # noqa: E402


def load(path):
    d = json.loads(Path(path).read_text())
    return [t["text"] if isinstance(t, dict) else t for t in (d["teams"] if isinstance(d, dict) else d)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=str(ROOT / "data" / "teams" / "regmc_train_pool.json"))
    ap.add_argument("--eval", default=str(ROOT / "benchmarks" / "team_pools" / "regmc_eval_50.json"))
    args = ap.parse_args()
    train, ev = load(args.train), load(args.eval)
    texts = {t.strip() for t in train}
    keys = [set(T.species_key(t)) for t in train]
    key_set = {tuple(sorted(k)) for k in keys}
    leaks, near = [], 0
    for i, t in enumerate(ev):
        k = set(T.species_key(t))
        if t.strip() in texts or tuple(sorted(k)) in key_set:
            leaks.append(i)
        elif any(len(k & kk) >= 5 for kk in keys):
            near += 1
    print(json.dumps({"train": len(train), "eval": len(ev), "leaks": leaks, "near_duplicates": near}))
    sys.exit(1 if leaks else 0)


if __name__ == "__main__":
    main()
