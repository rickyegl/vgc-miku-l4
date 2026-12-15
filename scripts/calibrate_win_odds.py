"""Is the critic a good win chance? Self-play check for the advisor's win odds.

Plays games with the policy (sampled moves), and at every move decision records
the critic's value two ways: on the true state (both sides' real sets) and
averaged over K belief worlds (the opponent's sets guessed, which is what the
advisor can see). Then buckets the predicted win chance against who won and
fits two maps from value to win chance, held out by game: Platt,
p = sigmoid(a * v + b), and isotonic (21 knots on v in [-1, 1]).

    PYTHONPATH=. python scripts/calibrate_win_odds.py --checkpoint play.pt --games 300 \\
        --teams data/regmd_train_pool.json --out runs/win_odds_calibration.json

The advisor uses the isotonic knots as `vgc_ai.advisor.WIN_KNOTS`.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pikapro
import torch

from vgc_ai import battle_adapter as ba
from vgc_ai.belief_sampler import BeliefSampler
from vgc_ai.nash_search import NashSearch, SearchConfig
from vgc_ai.showdown_client import load_net

FMT = "gen9championsvgc2026regmd"


def load_teams(path: str | None) -> list[str]:
    if not path:
        return []
    data = json.load(open(path))
    items = data.get("teams", data) if isinstance(data, dict) else data
    out = []
    for t in items:
        text = t.get("text", t.get("team")) if isinstance(t, dict) else t
        if isinstance(text, str) and not pikapro.validate(text, FMT):
            out.append(text)
    return out


def play(net, teams, games, k, seed):
    torch.set_grad_enabled(False)
    ns = NashSearch(net, SearchConfig(device="cpu", bf16=False))
    bs = BeliefSampler(seed=seed + 5)
    rng = np.random.default_rng(seed)
    pick = (lambda: teams[int(rng.integers(len(teams)))]) if teams else (lambda: pikapro.sample_team(FMT))
    rows, t0 = [], time.time()
    for g in range(games):
        bt = pikapro.Battle(FMT, [pick(), pick()], int(rng.integers(1 << 30)))
        recs = []
        for _ in range(400):
            if bt.over:
                break
            for s in (0, 1):
                if ba.decision(bt, s).kind == "move":
                    truth = float(ns._critic([bt], s)[0])
                    worlds = bs.determinized(bt, s, k, seed=int(rng.integers(1 << 30)))
                    guess = float(ns._critic(worlds, s).mean()) if worlds else float("nan")
                    recs.append((s, truth, guess))
            for s in (0, 1):
                c = ba.act(net, bt, s, greedy=False, rng=rng)
                if c is not None:
                    bt.submit(s, c)
        w = bt.winner if bt.over else None
        w = -1 if w is None else int(w)
        rows += [(g, s, tv, gv, 0.5 if w < 0 else float(w == s)) for s, tv, gv in recs]
        if g % 20 == 0:
            print(f"game {g}: {len(rows)} decisions, {time.time() - t0:.0f}s", flush=True)
    return np.array(rows, dtype=float)


def platt(x, y, steps=4000, lr=1.0):
    a, b = 2.0, 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(a * x + b)))
        a -= lr * np.mean((p - y) * x)
        b -= lr * np.mean(p - y)
    return float(a), float(b)


GRID = np.round(np.linspace(-1, 1, 21), 2)


def isotonic(x, y):
    """Pool-adjacent-violators fit, read off at GRID (monotone, clipped to [0.01, 0.99])."""
    o = np.argsort(x)
    vals, wts, ends = [], [], []
    for xi, yi in zip(x[o], y[o]):
        vals.append(float(yi)); wts.append(1.0); ends.append(float(xi))
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2:] = [(vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w]
            wts[-2:] = [w]
            ends[-2:] = [ends[-1]]
    starts = [float(x[o][0])] + ends[:-1]
    centers = [(a + b) / 2 for a, b in zip(starts, ends)]
    return np.clip(np.maximum.accumulate(np.interp(GRID, centers, vals)), 0.01, 0.99)


def buckets(p, y):
    out = []
    edges = np.linspace(0, 1, 11)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi + (hi == 1))
        if m.sum() >= 20:
            out.append({"range": [round(lo, 1), round(hi, 1)], "n": int(m.sum()), "said": round(float(p[m].mean()), 3),
                        "won": round(float(y[m].mean()), 3)})
    return out


def report(R):
    g, _, tv, gv, y = R.T
    keep = (y != 0.5) & np.isfinite(gv)
    g, tv, gv, y = g[keep], tv[keep], gv[keep], y[keep]
    raw = lambda v: (v + 1) / 2  # noqa: E731
    brier = lambda p: float(np.mean((p - y) ** 2))  # noqa: E731
    out = {"decisions": int(len(y)), "games": int(len(set(g.tolist())))}
    for name, v in (("true_sets", tv), ("guessed_sets", gv)):
        out[name] = {"raw_brier": brier(raw(v)), "raw_buckets": buckets(raw(v), y)}
    tr = g % 2 == 0
    a, b = platt(gv[tr], y[tr])
    held = 1 / (1 + np.exp(-(a * gv[~tr] + b)))
    out["platt_half"] = {"a": a, "b": b, "held_out_brier": float(np.mean((held - y[~tr]) ** 2)),
                         "held_out_raw_brier": float(np.mean((raw(gv[~tr]) - y[~tr]) ** 2))}
    a, b = platt(gv, y)
    fit = 1 / (1 + np.exp(-(a * gv + b)))
    out["platt"] = {"a": a, "b": b, "brier": brier(fit), "buckets": buckets(fit, y)}
    k = isotonic(gv[tr], y[tr])
    out["isotonic_half_held_out_brier"] = float(np.mean((np.interp(gv[~tr], GRID, k) - y[~tr]) ** 2))
    k = isotonic(gv, y)
    out["isotonic"] = {"grid": GRID.tolist(), "knots": [round(float(v), 3) for v in k],
                       "buckets": buckets(np.interp(gv, GRID, k), y)}
    out["truth_vs_guess_mean_abs_diff_points"] = float(np.mean(np.abs(tv - gv)) / 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--k", type=int, default=8, help="belief worlds averaged per decision")
    ap.add_argument("--teams", default=None, help="JSON list of team export texts (default: random legal teams)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rows", default=None, help="also save the raw (game, side, truth, guess, won) rows here")
    ap.add_argument("--out", default="win_odds_calibration.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    R = play(load_net(a.checkpoint), load_teams(a.teams), a.games, a.k, a.seed)
    if a.rows:
        json.dump(R.tolist(), open(a.rows, "w"))
    res = report(R)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("decisions", "games", "platt_half", "isotonic_half_held_out_brier")}, indent=1))


if __name__ == "__main__":
    main()
