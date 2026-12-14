"""Pokemon-vs-Pokemon duels in Reg M-D for a tier list.

Champions VGC needs six Pokemon and is doubles, so a "1v1" here is: each side
leads with its Pokemon beside the same five partners, which know only Protect
(no item, plain abilities). The partners can't deal damage, so the duel is
decided by the two Pokemon; the same model plays both sides. A duel score is
the share of games the first Pokemon wins (ties count half).

  python scripts/tier_duels.py --checkpoint play.pt --games 200 --out duels.json
"""
from __future__ import annotations

import argparse, itertools, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pikapro.rl as rl
import team_search as T
from vgc_ai import policy as pol

PARTNERS = [("Persian", "Limber"), ("Ariados", "Insomnia"), ("Castform", "Forecast"), ("Kecleon", "Color Change"), ("Wigglytuff", "Frisk")]
FILL = "\n\n".join(f"{s}\nAbility: {a}\nLevel: 50\nHardy Nature\n- Protect" for s, a in PARTNERS)


def duel_team(sp):
    return T.team_text([(sp, None)]) + "\n\n" + FILL


@torch.no_grad()
def play(net, pairs, games_per_pair, seed, n=512):
    eps = []
    for a, b in pairs:
        eps += [(a, b, 0), (b, a, 1)]
    env = rl.VecEnv(T.FMT, n=n, seed=seed, observation="tokens", opponent="external", teams=[(x, y) for x, y, _ in eps],
                    max_turns=60, preview="fixed")
    out = env.reset(seed=seed)
    rows0, rows1 = torch.arange(0, 2 * n, 2), torch.arange(1, 2 * n, 2)
    score = np.zeros(len(pairs)); count = np.zeros(len(pairs)); ties = np.zeros(len(pairs))
    episode = np.arange(n)
    need = games_per_pair * len(pairs); done = 0
    while done < need:
        act, _, _ = pol.act_env([(net, rows0), (net, rows1)], out.obs, out.masks, out.min_switches, env.pair_mask, "cpu", greedy=False)
        out = env.step(np.ascontiguousarray(act, dtype=np.int64))
        for i in np.flatnonzero(out.done):
            k = int(episode[i]) % len(eps); p = k // 2; w = int(out.winner[i])
            if count[p] < games_per_pair:
                score[p] += 0.5 if w == 2 else float(w == eps[k][2]); ties[p] += w == 2
                count[p] += 1; done += 1
            episode[i] += n
    return score / np.maximum(count, 1), ties / np.maximum(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="duels.json")
    ap.add_argument("--budget", type=float, default=1500)
    a = ap.parse_args()
    torch.set_num_threads(4)
    net = T.load(a.checkpoint)
    mons = list(T.SETS)
    pairs = list(itertools.combinations(mons, 2))
    st = json.load(open(a.out)) if Path(a.out).exists() else {"games_per_pair": a.games, "duels": {}}
    todo = [p for p in pairs if f"{p[0]}|{p[1]}" not in st["duels"]]
    t0 = time.time(); B = 60
    for i in range(0, len(todo), B):
        batch = todo[i:i + B]
        s, tie = play(net, [(duel_team(x), duel_team(y)) for x, y in batch], a.games, a.seed + i)
        for (x, y), v, t in zip(batch, s, tie):
            st["duels"][f"{x}|{y}"] = [float(v), float(t)]
        json.dump(st, open(a.out, "w"), indent=1)
        print(f"{len(st['duels'])}/{len(pairs)} duels, {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > a.budget:
            return


if __name__ == "__main__":
    main()
