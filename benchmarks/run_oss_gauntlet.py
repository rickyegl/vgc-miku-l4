#!/usr/bin/env python3
"""Phase 5 gauntlet: win rates with Wilson intervals against fixed opponents.

Local opponents (run here, in-process, no server):

* pikapro's built-ins `random`, `max_base_power`, `simple_heuristics`
  (the plan's "heuristic" gate: >= 90%);
* `raw` vs `search`: the search ablation (the same checkpoint with and
  without Phase 4 search, head to head), plus each against the built-ins.

Every pairing plays mirrored pairs on held-out teams
(`benchmarks/team_pools/regmc_eval_50.json`): each team pair twice, teams
and seats swapped, so team strength and seat cancel.

Open-source bots (Nolelle, openVGCengine, vgc-bench, vgc.bot) speak
Showdown and play through a LOCAL server with `vgc_ai.showdown_client`;
their results files can be merged here with `--external NAME=results.json`
so one report holds every gate. Their gates: Nolelle >= 70%,
openVGCengine >= 65%, vgc-bench >= 75%, vgc.bot >= 90%.

    python benchmarks/run_oss_gauntlet.py --checkpoint runs/l4/latest.pt --pairs 50
    python benchmarks/run_oss_gauntlet.py --checkpoint ... --agents raw --opponents simple_heuristics --pairs 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from vgc_ai import agents as ag  # noqa: E402
from vgc_ai.nash_search import SearchConfig  # noqa: E402

GATES = {"simple_heuristics": 0.90, "vgc.bot": 0.90, "vgc-bench": 0.75, "nolelle": 0.70, "openvgcengine": 0.65}
EVAL_POOL = ROOT / "benchmarks" / "team_pools" / "regmc_eval_50.json"


def eval_teams(path=EVAL_POOL):
    return [t["text"] for t in json.loads(Path(path).read_text())["teams"]]


PROGRESS = None  # path: a running tally is written there after every pair (survives a killed run)


def _write_progress(a, b, scores, pairs):
    if not PROGRESS:
        return
    n, w = len(scores), float(np.sum(scores))
    lo, hi = ag.wilson(w, n)
    row = {"agent": a.name, "opponent": b.name, "games": n, "of": 2 * pairs, "win_rate": w / max(n, 1),
           "ci95": [lo, hi], "time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    ms = getattr(a, "move_ms", None)
    if ms:
        row["ms_per_move_so_far"] = {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "n": len(ms)}
    p = Path(PROGRESS)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=1))
    tmp.replace(p)


def run_pairing(a, b, teams, pairs, seed, max_turns):
    rng = np.random.default_rng(seed)
    scores, turns, reasons = [], [], {}
    for k in range(pairs):
        i, j = rng.choice(len(teams), 2, replace=False)
        for score, r in ag.mirrored_match(a, b, teams[i], teams[j], seed * 1_000_003 + k, max_turns):
            scores.append(score)
            turns.append(r.turns)
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
        _write_progress(a, b, scores, pairs)
    n = len(scores)
    w = float(np.sum(scores))
    lo, hi = ag.wilson(w, n)
    return {"agent": a.name, "opponent": b.name, "games": n, "win_rate": w / max(n, 1), "ci95": [lo, hi],
            "mean_turns": float(np.mean(turns)) if turns else 0.0, "end_reasons": reasons}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="trained checkpoint (latest.pt); without it only built-ins play")
    ap.add_argument("--agents", default="raw,search", help="comma list of raw (sampled), raw_greedy, search")
    ap.add_argument("--opponents", default="random,max_base_power,simple_heuristics")
    ap.add_argument("--ablation", action="store_true", default=True, help="also play search vs raw")
    ap.add_argument("--no-ablation", dest="ablation", action="store_false")
    ap.add_argument("--pairs", type=int, default=50, help="mirrored pairs per pairing (2 games each)")
    ap.add_argument("--search-samples", type=int, default=16)
    ap.add_argument("--search-top", type=int, default=12)
    ap.add_argument("--search-iters", type=int, default=200)
    ap.add_argument("--search-preset", choices=("fast", "live", "full"),
                    help="use a SearchConfig preset (overrides --search-samples/--search-top/--search-iters)")
    ap.add_argument("--search-greedy", action="store_true", help="search plays the mix's argmax")
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--teams", default=str(EVAL_POOL))
    ap.add_argument("--external", action="append", default=[], metavar="NAME=RESULTS_JSON",
                    help="results of vgc_ai.showdown_client against an OSS bot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/gauntlet/report.json")
    ap.add_argument("--progress", help="write a running tally (JSON) here after every pair")
    args = ap.parse_args()
    global PROGRESS
    PROGRESS = args.progress

    teams = eval_teams(args.teams)
    agents = []
    if args.checkpoint:
        from vgc_ai.showdown_client import load_net

        net = load_net(args.checkpoint, args.device)
        for name in args.agents.split(","):
            if name == "raw":
                agents.append(ag.RawAgent(net, greedy=False, device=args.device, seed=args.seed))
            elif name == "raw_greedy":
                agents.append(ag.RawAgent(net, greedy=True, device=args.device, seed=args.seed, name="raw_greedy"))
            elif name == "search":
                if args.search_preset:
                    cfg = SearchConfig.preset(args.search_preset, device=args.device, seed=args.seed,
                                              greedy=args.search_greedy)
                else:
                    cfg = SearchConfig(samples=args.search_samples, top_m=args.search_top, iters=args.search_iters,
                                       device=args.device, seed=args.seed, greedy=args.search_greedy)
                agents.append(ag.SearchAgent(net, cfg))
    else:
        agents.append(ag.BuiltinAgent("simple_heuristics"))
    opponents = [ag.BuiltinAgent(o) for o in args.opponents.split(",") if o]

    rows = []
    t0 = time.time()
    for a in agents:
        for b in opponents:
            if a.name == b.name:
                continue
            ms0 = len(getattr(a, "move_ms", []))
            r = run_pairing(a, b, teams, args.pairs, args.seed, args.max_turns)
            ms = getattr(a, "move_ms", [])[ms0:]
            if ms:
                r["ms_per_move"] = {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "n": len(ms)}
            rows.append(r)
            print(json.dumps(r), flush=True)
    names = {a.name: a for a in agents}
    base = "raw" if "raw" in names else "raw_greedy"
    if args.ablation and base in names and "search" in names:
        ms0 = len(names["search"].move_ms)
        r = run_pairing(names["search"], names[base], teams, args.pairs, args.seed + 1, args.max_turns)
        ms = names["search"].move_ms[ms0:]
        if ms:
            r["ms_per_move"] = {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "n": len(ms)}
        rows.append(r)
        print(json.dumps(r), flush=True)
    for spec in args.external:
        name, _, path = spec.partition("=")
        res = json.loads(Path(path).read_text())
        n = len(res)
        w = sum(1.0 if x["result"] == "win" else 0.5 if x["result"] == "tie" else 0.0 for x in res)
        rows.append({"agent": "raw (showdown)", "opponent": name, "games": n, "win_rate": w / max(n, 1),
                     "ci95": list(ag.wilson(w, n)), "source": path})
    for r in rows:
        gate = GATES.get(r["opponent"].lower())
        if gate is not None:
            r["gate"] = gate
            r["gate_pass"] = r["win_rate"] >= gate
    report = {"checkpoint": args.checkpoint, "teams": args.teams, "pairs": args.pairs,
              "seconds": time.time() - t0, "results": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
