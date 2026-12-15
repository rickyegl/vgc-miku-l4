"""Head-to-head: model A vs model B on mirrored team pairs. Prints A's score."""
import json, sys, itertools, random
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import team_search as T
import pikapro.rl as rl
from vgc_ai import policy as pol
torch.set_num_threads(8)
A, B, pool = T.load(sys.argv[1]), T.load(sys.argv[2]), sys.argv[3]
G = int(sys.argv[4]) if len(sys.argv) > 4 else 960
texts = [t["text"] for t in json.load(open(pool))["teams"]]
pairs = [(a, b) for a, b in itertools.permutations(range(len(texts)), 2)]
random.Random(0).shuffle(pairs)

@torch.no_grad()
def run(n0, n1, pairs, games, seed, n=240):
    env = rl.VecEnv(T.FMT, n=n, seed=seed, observation="tokens", opponent="external",
                    teams=[(texts[a], texts[b]) for a, b in pairs], max_turns=100)
    out = env.reset(seed=seed)
    r0, r1 = torch.arange(0, 2 * n, 2), torch.arange(1, 2 * n, 2)
    s = c = 0
    while c < games:
        act, _, _ = pol.act_env([(n0, r0), (n1, r1)], out.obs, out.masks, out.min_switches, env.pair_mask, "cpu", greedy=False)
        out = env.step(np.ascontiguousarray(act, dtype=np.int64))
        for i in np.flatnonzero(out.done):
            if c < games:
                w = int(out.winner[i]); s += 0.5 if w == 2 else float(w == 0); c += 1
    return s / c
x = run(A, B, pairs, G // 2, 1)        # A is player 0
y = 1 - run(B, A, pairs, G // 2, 2)    # A is player 1
sc = (x + y) / 2
print(json.dumps({"A_score": round(sc, 4), "games": G, "ci95": round(1.96 * (0.25 / G) ** 0.5, 3), "A_as_p0": round(x, 3), "A_as_p1": round(y, 3)}))
