"""Search (NashSearch) vs a built-in bot or vs the raw policy, on held-out teams, in parallel on CPU.

    python benchmarks/search_bench.py --checkpoint runs/l4_v2/latest.pt --opponent simple_heuristics \\
        --pairs 100 --workers 4 --out runs/l4_v2_results/search_vs_heuristic.json

Pairs are mirrored (each team pairing is played from both sides), drawn exactly as
run_oss_gauntlet.run_pairing draws them, so results line up with the raw gauntlet.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVAL_POOL = ROOT / "benchmarks" / "team_pools" / "regmc_eval_50.json"


def _pairs(n_teams, pairs, seed):
    rng = np.random.default_rng(seed)
    return [(k, *map(int, rng.choice(n_teams, 2, replace=False))) for k in range(pairs)]


class TimedSearch:
    """SearchAgent that also counts decisions, searched decisions, fallbacks and time."""

    def __init__(self, net, cfg):
        from vgc_ai.nash_search import NashSearch

        self.search = NashSearch(net, cfg)
        self.name = "search"
        self.stats = {"decisions": 0, "searched": 0, "no_worlds": 0, "seconds": 0.0}

    def start(self, battle, side, team, seed):
        pass

    def choose(self, battle, side):
        t = time.perf_counter()
        c = self.search.choose(battle, side)
        if c is not None:
            self.stats["decisions"] += 1
            self.stats["searched"] += bool(self.search.last.get("search"))
            self.stats["no_worlds"] += self.search.last.get("fallback") == "no_worlds"
            self.stats["seconds"] += time.perf_counter() - t
        return c


_NET = None


def _worker(job):
    import torch

    torch.set_num_threads(1)
    from vgc_ai import agents as ag
    from vgc_ai.nash_search import SearchConfig
    from vgc_ai.showdown_client import load_net

    a, chunk = job
    global _NET
    if _NET is None:
        _NET = load_net(a["checkpoint"], "cpu")
    net = _NET
    cfg = SearchConfig(samples=a["samples"], top_m=a["top"], rolls=a["rolls"], iters=a["iters"],
                       endgame_mons=a["endgame_mons"], depth2_top=a["depth2_top"], depth2_samples=a["depth2_samples"],
                       greedy=a["greedy"], seed=a["seed"] + chunk[0][0])
    s = TimedSearch(net, cfg)
    if a["opponent"] == "raw_greedy":
        o = ag.RawAgent(net, greedy=True, device="cpu", seed=a["seed"], name="raw_greedy")
    elif a["opponent"] == "raw":
        o = ag.RawAgent(net, greedy=False, device="cpu", seed=a["seed"])
    else:
        o = ag.BuiltinAgent(a["opponent"])
    teams = a["teams"]
    games = []
    for k, i, j in chunk:
        for score, r in ag.mirrored_match(s, o, teams[i], teams[j], a["seed"] * 1_000_003 + k, a["max_turns"]):
            games.append({"pair": k, "score": float(score), "turns": r.turns, "reason": r.reason})
    return games, s.stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--opponent", default="simple_heuristics", help="a built-in policy, raw_greedy or raw")
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--rolls", type=int, default=2)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--endgame-mons", type=int, default=4, help="depth-2 search at this many Pokemon left (0 = never)")
    ap.add_argument("--depth2-top", type=int, default=6)
    ap.add_argument("--depth2-samples", type=int, default=4)
    ap.add_argument("--sample", action="store_true", help="sample from the search mix instead of playing its argmax")
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--teams", default=str(EVAL_POOL))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vgc_ai.agents import wilson

    teams = [t["text"] for t in json.loads(Path(args.teams).read_text())["teams"]]
    plan = _pairs(len(teams), args.pairs, args.seed)
    a = dict(checkpoint=args.checkpoint, opponent=args.opponent, samples=args.samples, top=args.top, rolls=args.rolls,
             iters=args.iters, endgame_mons=args.endgame_mons, depth2_top=args.depth2_top,
             depth2_samples=args.depth2_samples, greedy=not args.sample, seed=args.seed, max_turns=args.max_turns,
             teams=teams)
    t0 = time.time()
    parts = []
    prog = Path(args.out).with_suffix(".progress.jsonl")
    prog.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(args.workers) as pool, prog.open("w") as pf:
        for gs, stt in pool.imap_unordered(_worker, [(a, [p]) for p in plan]):
            parts.append((gs, stt))
            for g in gs:
                pf.write(json.dumps({**g, "t": round(time.time() - t0, 1), "s_per_decision": stt["seconds"] / max(1, stt["decisions"])}) + "\n")
            pf.flush()
            done = sum(len(x[0]) for x in parts)
            print(f"{done}/{2 * len(plan)} games, score {sum(g['score'] for x in parts for g in x[0]) / done:.3f}, {time.time() - t0:.0f} s", flush=True)
    games = sorted((g for gs, _ in parts for g in gs), key=lambda g: g["pair"])
    st = {k: sum(p[1][k] for p in parts) for k in parts[0][1]}
    n = len(games)
    w = sum(g["score"] for g in games)
    lo, hi = wilson(w, n)
    reasons = {}
    for g in games:
        reasons[g["reason"]] = reasons.get(g["reason"], 0) + 1
    res = {"agent": "search" + ("" if not args.sample else " (sampled)"), "opponent": args.opponent, "games": n,
           "win_rate": w / max(n, 1), "ci95": [lo, hi], "mean_turns": float(np.mean([g["turns"] for g in games])),
           "end_reasons": reasons, "search": {k: v for k, v in vars(args).items() if k not in ("out", "teams")},
           "decisions": st["decisions"], "searched_decisions": st["searched"], "no_world_fallbacks": st["no_worlds"],
           "seconds_per_decision": st["seconds"] / max(1, st["decisions"]), "wall_seconds": time.time() - t0,
           "games_detail": games}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "games_detail"}))


if __name__ == "__main__":
    main()
