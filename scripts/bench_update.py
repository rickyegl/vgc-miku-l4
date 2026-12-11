#!/usr/bin/env python3
"""Time the PPO update on one real rollout under a few settings and pick the fastest.

Run on the training GPU before a chunk (orchestrate_colab.sh --bench-update):
every setting starts from the same weights, optimizer state and rollout,
so only the update's speed differs. Settings that run out of memory are
skipped. Writes the timings and the fastest setting's overrides as JSON;
colab_train_chunk.py --overrides applies them.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.colab_train_chunk import PRESETS  # noqa: E402
from vgc_ai.ppo_league import PPOConfig, Trainer  # noqa: E402

VARIANTS = {
    "eager_2048": dict(anchor_once=True, fused_encode=True, compile_update=False, micro_batch=2048),
    "compiled_2048": dict(anchor_once=True, fused_encode=True, compile_update=True, micro_batch=2048),
    "compiled_4096": dict(anchor_once=True, fused_encode=True, compile_update=True, micro_batch=4096),
    "compiled_8192": dict(anchor_once=True, fused_encode=True, compile_update=True, micro_batch=0),
}
# Timed for the report only, never picked: fewer epochs changes the algorithm, not just its speed.
REPORT_ONLY = {"compiled_2048_epochs2": dict(anchor_once=True, fused_encode=True, compile_update=True, micro_batch=2048, epochs=2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="l4", choices=sorted(PRESETS))
    ap.add_argument("--teams")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overrides-out", required=True)
    ap.add_argument("--device")
    args = ap.parse_args()
    kw = dict(PRESETS[args.preset])
    if args.teams:
        kw["teams"] = args.teams
    tr = Trainer(PPOConfig(**kw), device=args.device)
    dev = tr.device
    t0 = time.perf_counter()
    buf = tr.collect()
    tr.advantages(buf)
    collect_s = time.perf_counter() - t0
    state = copy.deepcopy(tr.net.state_dict())
    opt_state = copy.deepcopy(tr.opt.state_dict())
    results = {}
    base_epochs = tr.cfg.epochs
    for name, flags in {**VARIANTS, **REPORT_ONLY}.items():
        for k, v in flags.items():
            setattr(tr.cfg, k, v)
        times = []
        try:
            for _ in range(2 if flags["compile_update"] else 1):  # first compiled run includes compile time
                tr.net.load_state_dict(state)
                tr.opt.load_state_dict(opt_state)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                tr.update(buf)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None
            results[name] = dict(flags=flags, update_s=times[-1], first_s=times[0], peak_gib=mem,
                                 loss_pi=tr.metrics.get("loss_pi"), kl_anchor=tr.metrics.get("kl_anchor"))
        except torch.OutOfMemoryError as e:
            results[name] = dict(flags=flags, error=f"OOM: {str(e)[:120]}")
        tr._compiled_micro = None
        tr.cfg.epochs = base_epochs
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(name, json.dumps(results[name]), flush=True)
    ok = {k: v for k, v in results.items() if "update_s" in v and k in VARIANTS}
    best = min(ok, key=lambda k: ok[k]["update_s"])
    report = dict(collect_s=collect_s, env_steps=int(tr.cfg.n_envs * tr.cfg.horizon), decisions=tr.metrics.get("decisions"),
                  results=results, best=best, gpu=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu")
    Path(args.out).write_text(json.dumps(report, indent=1))
    Path(args.overrides_out).write_text(json.dumps(VARIANTS[best]))
    print("best", best, f"{ok[best]['update_s']:.1f}s", flush=True)
    tr.close()


if __name__ == "__main__":
    main()
