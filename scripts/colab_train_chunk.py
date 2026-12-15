#!/usr/bin/env python3
"""Run one time-boxed chunk of PPO league training, resumable.

Used on the Colab L4 runtime (by `orchestrate_colab.sh`) and locally for
smoke tests. Each chunk:

1. resumes from `<run>/ckpt/latest.pt` when it exists (else starts from
   scratch, or from a behaviour-cloning checkpoint with `--init-mode bc`);
2. trains until `--minutes` have passed, saving `latest.pt` every
   `--ckpt-minutes` (15 by default) and appending one JSON line per update
   to `<run>/metrics.jsonl`;
3. evaluates against pikapro's built-in heuristic every `--eval-every`
   updates;
4. writes `<run>/ckpt/latest.pt` and `<run>/chunk_done.json` at the end.

Nothing here reads credentials; the run directory is the only output.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from vgc_ai.ppo_league import PPOConfig, Trainer, evaluate_builtin  # noqa: E402

PRESETS = {
    # The plan's L4 configuration.
    # One epoch over all samples (train_frac 1.0), Muon, fast critic, MoE + GQA model: the best of the
    # equal-time L4 benchmark (benchmarks/arch3_bench: 69% greedy vs heuristic after 30 minutes, vs 54% for
    # the old preset and 59% for train_frac 0.5, whose policy stayed far less decided).
    "l4": dict(n_envs=4096, n_buffers=2, horizon=32, minibatch=8192, micro_batch=4096, epochs=1, train_frac=1.0, fast_critic=True, optimizer="muon", bf16=True, compile=True,
               compile_update=True,  # fastest on the L4 (runs/l4_smoke_results/update_bench_l4_round2.json)
               threads=10),  # leave 2 of the 12 vCPUs for the notebook kernel so polls answer
    # A CPU smoke test: tiny model, a few hundred battles.
    "smoke": dict(n_envs=256, n_buffers=2, horizon=16, minibatch=1024, epochs=2, bf16=False,
                  snapshot_every=50_000, model=dict(d_model=64, n_layers=2, n_heads=4, d_ff=128)),
}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (checkpoints, metrics)")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="l4")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--eval-every", type=int, default=50, help="updates between heuristic evaluations (0 = off)")
    ap.add_argument("--eval-battles", type=int, default=512)
    ap.add_argument("--eval-teams", default=str(ROOT / "benchmarks" / "team_pools" / "regmc_eval_50.json"),
                    help="held-out Reg M-C teams for a second evaluation (skipped if the file is missing)")
    ap.add_argument("--eval-teams2", default=None, help="a second held-out pool, logged as eval_pool2_greedy")
    ap.add_argument("--init-mode", choices=("scratch", "bc", "checkpoint"), default="scratch",
                    help="bc / checkpoint: start a new run from the model weights in --bc-checkpoint "
                         "(a train_bc.py state_dict, or any saved run checkpoint for fine-tuning)")
    ap.add_argument("--bc-checkpoint", help="model weights to start from, with --init-mode bc or checkpoint")
    ap.add_argument("--teams", help="team pool (directory of export texts or a JSON list)")
    ap.add_argument("--device")
    ap.add_argument("--overrides", help="JSON file of PPOConfig overrides (e.g. from scripts/bench_update.py); ignored if missing")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a PPOConfig field (JSON value), e.g. --set lr=1e-4")
    return ap.parse_args()


def build_config(args) -> PPOConfig:
    kw = dict(PRESETS[args.preset])
    if args.teams:
        kw["teams"] = args.teams
    names = {f.name for f in fields(PPOConfig)}
    if args.overrides and Path(args.overrides).exists():
        for k, v in json.loads(Path(args.overrides).read_text()).items():
            if k not in names:
                raise SystemExit(f"unknown PPOConfig field {k!r} in {args.overrides}")
            kw[k] = v
    for item in args.set:
        k, _, v = item.partition("=")
        if k not in names:
            raise SystemExit(f"unknown PPOConfig field {k!r}")
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    return PPOConfig(**kw)


def main():
    args = parse()
    run = Path(args.run)
    (run / "ckpt").mkdir(parents=True, exist_ok=True)
    latest = run / "ckpt" / "latest.pt"
    cfg = build_config(args)
    init = None
    if not latest.exists() and args.init_mode in ("bc", "checkpoint"):
        if not args.bc_checkpoint:
            raise SystemExit(f"--init-mode {args.init_mode} needs --bc-checkpoint")
        init = torch.load(args.bc_checkpoint, map_location="cpu", weights_only=True)
        init = init.get("model", init)  # scripts/train_bc.py saves {"model": state_dict, ...}
    tr = Trainer(cfg, device=args.device, init_state=init)
    if latest.exists():
        tr.load(latest)
        print(f"resumed {latest} at {tr.env_steps:,} env steps, {tr.updates} updates", flush=True)
    (run / "config.json").write_text(json.dumps({"preset": args.preset, "cfg": tr.state_dict()["cfg"],
                                                 "params": tr.net.num_params(), "device": str(tr.device)}, indent=1))
    start = last_ckpt = time.time()
    deadline = start + args.minutes * 60
    with open(run / "metrics.jsonl", "a") as mf:
        while time.time() < deadline:
            row = tr.iterate()
            if args.eval_every and tr.updates % args.eval_every == 0:
                ev = evaluate_builtin(tr.net, "simple_heuristics", battles=args.eval_battles, teams="sets", fmt=cfg.fmt, bf16=cfg.bf16)
                row["eval"] = ev
                # Greedy play is a cleaner early signal than sampling from a high-entropy policy.
                row["eval_greedy"] = evaluate_builtin(tr.net, "simple_heuristics", battles=args.eval_battles, teams="sets",
                                                      greedy=True, fmt=cfg.fmt, bf16=cfg.bf16)
                # Random sets above (comparable across the run); the held-out Reg M-C teams here (the target).
                if args.eval_teams and Path(args.eval_teams).exists():
                    row["eval_pool_greedy"] = evaluate_builtin(tr.net, "simple_heuristics", battles=args.eval_battles,
                                                               teams=args.eval_teams, greedy=True, fmt=cfg.fmt, bf16=cfg.bf16)
                if args.eval_teams2 and Path(args.eval_teams2).exists():
                    row["eval_pool2_greedy"] = evaluate_builtin(tr.net, "simple_heuristics", battles=args.eval_battles,
                                                                teams=args.eval_teams2, greedy=True, fmt=cfg.fmt, bf16=cfg.bf16)
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            print(f"upd {row['updates']} steps {row['env_steps']:,} sps {row.get('env_steps_per_sec') or 0:,.0f} "
                  f"(rollout {row.get('env_steps_per_s', 0):,.0f}) "
                  f"pi {row.get('loss_pi', 0):.4f} v {row.get('loss_v', 0):.4f} ent {row.get('entropy', 0):.3f} "
                  f"ep_len {row.get('ep_len', 0):.1f} eval {row.get('eval', {}).get('win_rate', '-')} "
                  f"greedy {row.get('eval_greedy', {}).get('win_rate', '-')} "
                  f"pool_greedy {row.get('eval_pool_greedy', {}).get('win_rate', '-')} "
                  f"pool2_greedy {row.get('eval_pool2_greedy', {}).get('win_rate', '-')} lr {row.get('lr', 0):.2e}", flush=True)
            if time.time() - last_ckpt >= args.ckpt_minutes * 60:
                tr.save(latest)
                last_ckpt = time.time()
    tr.save(latest)
    tr.close()
    (run / "chunk_done.json").write_text(json.dumps({"env_steps": tr.env_steps, "updates": tr.updates,
                                                     "minutes": (time.time() - start) / 60}))
    print("chunk done", flush=True)


if __name__ == "__main__":
    main()
