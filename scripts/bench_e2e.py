#!/usr/bin/env python3
"""Benchmark one training configuration end to end on the training GPU.

Two modes, both from fresh weights with a fixed seed:

* speed (default): a few full iterations (rollout + PPO update) with the KL
  magnet off, then a few with it on (the steady state for all but the first
  `anchor_every` updates). Reports the median rollout time, update time and
  end-to-end env steps/s of the KL-on iterations, skipping the first of each
  phase (compilation).
* learn (--learn-minutes > 0): train for a fixed wall time (equal compute
  units per setting), then play the built-in heuristic bot.

`--root` points at the code tree to import, so one script can time two
versions of the code in the same VM. Writes one JSON file (--out).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import fields
from pathlib import Path


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="code tree to import vgc_ai from")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="l4")
    ap.add_argument("--teams")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="PPOConfig override (JSON value)")
    ap.add_argument("--iters-off", type=int, default=2)
    ap.add_argument("--iters-on", type=int, default=4)
    ap.add_argument("--learn-minutes", type=float, default=0.0)
    ap.add_argument("--eval-battles", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse()
    sys.path.insert(0, args.root)
    import torch

    from scripts.colab_train_chunk import PRESETS
    from vgc_ai.ppo_league import PPOConfig, Trainer, evaluate_builtin

    kw = dict(PRESETS[args.preset])
    teams = args.teams or str(Path(args.root) / "data" / "teams" / "regmc_train_pool.json")
    if Path(teams).exists():  # train on the Reg M-C pool, as the real chunks do
        kw["teams"] = teams
    names = {f.name for f in fields(PPOConfig)}
    for item in args.set:
        k, _, v = item.partition("=")
        if k not in names:
            raise SystemExit(f"unknown PPOConfig field {k!r} in this code tree")
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    torch.manual_seed(args.seed)
    cfg = PPOConfig(**kw)
    t_init = time.perf_counter()
    tr = Trainer(cfg)
    out = dict(label=args.label, root=args.root, cfg=kw, params=tr.net.num_params(),
               gpu=torch.cuda.get_device_name() if tr.device.type == "cuda" else "cpu",
               init_s=time.perf_counter() - t_init)
    rows = []

    def one(phase):
        if tr.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        steps0, t0 = tr.env_steps, time.perf_counter()
        m = tr.iterate()
        if tr.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        r = dict(phase=phase, updates=tr.updates, collect_s=m.get("collect_s"), update_s=m.get("update_s"), iter_s=dt,
                 collect_engine_s=m.get("collect_engine_s"), collect_wait_s=m.get("collect_wait_s"),
                 env_steps=tr.env_steps - steps0, sps=(tr.env_steps - steps0) / dt, kl_coef=m.get("kl_coef"),
                 peak_gib=torch.cuda.max_memory_allocated() / 2**30 if tr.device.type == "cuda" else None)
        rows.append(r)
        print(args.label, json.dumps(r), flush=True)

    try:
        if args.learn_minutes > 0:
            deadline = time.time() + args.learn_minutes * 60
            start = time.time()
            while time.time() < deadline:
                one("learn")
            out["train_minutes"] = (time.time() - start) / 60
            out["env_steps"] = tr.env_steps
            out["updates"] = tr.updates
            out["explained_variance"] = tr.metrics.get("explained_variance")
            out["entropy"] = tr.metrics.get("entropy")
            for greedy in (True, False):
                ev = evaluate_builtin(tr.net, "simple_heuristics", battles=args.eval_battles, teams="sets",
                                      greedy=greedy, bf16=cfg.bf16)
                out["eval_greedy" if greedy else "eval_sampled"] = ev
                print(args.label, "greedy" if greedy else "sampled", json.dumps(ev), flush=True)
            pool = Path(args.root) / "benchmarks" / "team_pools" / "regmc_eval_50.json"
            if pool.exists():  # held-out Reg M-C teams (the target format), next to the random sets above
                out["eval_pool_greedy"] = evaluate_builtin(tr.net, "simple_heuristics", battles=args.eval_battles,
                                                           teams=str(pool), greedy=True, bf16=cfg.bf16)
                print(args.label, "pool_greedy", json.dumps(out["eval_pool_greedy"]), flush=True)
            out["eval_random_greedy"] = evaluate_builtin(tr.net, "random", battles=args.eval_battles // 4, teams="sets",
                                                         greedy=True, bf16=cfg.bf16)
        else:
            for _ in range(args.iters_off):
                one("kl_off")
            tr.updates = max(tr.updates, cfg.anchor_every)  # the KL magnet is on from here (steady state)
            for _ in range(args.iters_on):
                one("kl_on")
            steady = [r for r in rows if r["phase"] == "kl_on"][1:] or [r for r in rows if r["phase"] == "kl_on"]
            off = [r for r in rows if r["phase"] == "kl_off"][1:]
            med = lambda rs, k: statistics.median(v) if (v := [r[k] for r in rs if r[k] is not None]) else None  # noqa: E731
            out["steady"] = {k: med(steady, k) for k in ("collect_s", "collect_engine_s", "collect_wait_s", "update_s", "iter_s", "sps", "peak_gib")}
            out["kl_off"] = {k: med(off, k) for k in ("collect_s", "update_s", "iter_s", "sps")}
    except torch.OutOfMemoryError as e:
        out["error"] = f"OOM: {str(e)[:200]}"
    out["rows"] = rows
    Path(args.out).write_text(json.dumps(out, indent=1, default=str))
    tr.close()
    print(args.label, "done", flush=True)


if __name__ == "__main__":
    main()
