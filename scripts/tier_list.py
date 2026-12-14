"""Turn tier_duels.py results into a tier list (average duel score per Pokemon).

  python scripts/tier_list.py duels.json > TIERS.md
"""
from __future__ import annotations

import json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from team_search import NEW_IN_MD

TIERS = [("S", 0.70), ("A", 0.60), ("B", 0.50), ("C", 0.40), ("D", 0.0)]


def main(path):
    d = json.load(open(path))["duels"]
    tot, n, best, worst = defaultdict(float), defaultdict(int), {}, {}
    for k, (s, _tie) in d.items():
        x, y = k.split("|")
        for a, b, v in ((x, y, s), (y, x, 1 - s)):
            tot[a] += v; n[a] += 1
            if a not in best or v > best[a][1]: best[a] = (b, v)
            if a not in worst or v < worst[a][1]: worst[a] = (b, v)
    avg = sorted(((tot[m] / n[m], m) for m in tot), reverse=True)
    print("| Tier | Pokemon | Avg 1v1 win | Best matchup | Worst matchup |\n|---|---|---|---|---|")
    for v, m in avg:
        t = next(t for t, lo in TIERS if v >= lo)
        mark = " (new in M-D, unreliable)" if m in NEW_IN_MD else ""
        print(f"| {t} | {m.replace("-Curly", "")}{mark} | {v:.0%} | {best[m][0].replace("-Curly", "")} {best[m][1]:.0%} | {worst[m][0].replace("-Curly", "")} {worst[m][1]:.0%} |")


if __name__ == "__main__":
    main(sys.argv[1])
