#!/usr/bin/env python3
"""Phase 1 gate: the full-size model trains at bf16, batch 4096, under torch.compile.

Builds the default model (the plan wants 8.0-10.5M parameters), collects a
batch of real decisions from the environment (random legal actions,
replicated to the batch size), then times one PPO-style forward and
backward pass (actor log-prob and entropy, critic value) eagerly and with
`torch.compile` on the encoder (as the trainer does with `compile=True`).

Pass criteria: parameter count in range, compiled loss within 1e-2 of eager,
no error, and on CUDA the peak memory is reported. Writes a JSON report to
`runs/compile_gate/<device>.json`.

    python scripts/check_compile.py                 # on the Colab L4
    python scripts/check_compile.py --batch 256 --device cpu --no-bf16   # local smoke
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
import torch  # noqa: E402

from vgc_ai import policy as pol  # noqa: E402
from vgc_ai import tokenizer as tk  # noqa: E402
from vgc_ai.model import ModelConfig, VgcNet  # noqa: E402

PARAMS_RANGE = (8.0e6, 10.5e6)


def real_batch(batch: int, device, seed: int = 0):
    """Decisions from a random-play VecEnv, replicated to `batch` rows."""
    import pikapro.rl as rl

    env = rl.VecEnv(tk.FORMAT, 64, threads=2, seed=seed, observation="tokens", opponent="external",
                    side_randomization=True)
    rng = np.random.default_rng(seed)
    st = env.reset()
    rows = {k: [] for k in ("obs", "foe", "masks", "mask1", "act")}
    for _ in range(40):
        obs, masks, ms = np.array(st.obs), np.array(st.masks), np.array(st.min_switches)
        na = np.array(st.needs_action)
        acts = env.sample_actions(rng)
        # Preview rows ([order, -1]) get PASS for the pair mask, as in training.
        m1 = env.pair_mask(masks, ms, np.where(acts[..., 1] < 0, pol.PASS, acts[..., 0]).astype(np.int64))
        for i, p in zip(*np.nonzero(na)):
            rows["obs"].append(obs[i, p])
            rows["foe"].append(obs[i, 1 - p])
            rows["masks"].append(masks[i, p])
            rows["mask1"].append(m1[i, p])
            rows["act"].append(acts[i, p])
        st = env.step(acts)
    env.close()
    n = len(rows["obs"])
    pick = rng.integers(0, n, batch)
    t = lambda k, dt: torch.as_tensor(np.stack(rows[k])[pick], dtype=dt, device=device)  # noqa: E731
    obs = t("obs", torch.float32).view(batch, tk.TOKENS, tk.TOKEN)
    foe = t("foe", torch.float32).view(batch, tk.TOKENS, tk.TOKEN)
    return obs, foe, t("masks", torch.bool), t("mask1", torch.bool), t("act", torch.long)


def step(net, obs, foe, masks, mask1, act, bf16, device):
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (bf16 and device.type == "cuda") else torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16)
    with ctx:
        logp, ent, _, _ = pol.evaluate_logp(net, obs, masks, mask1, act)
        v, _ = net.value(tk.critic_from_pair(obs, foe), obs)
    loss = -(logp.float().mean()) - 0.01 * ent.float().mean() + 0.5 * v.float().pow(2).mean()
    net.zero_grad(set_to_none=True)
    loss.backward()
    return float(loss.detach())


def timed(fn, reps, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device(args.device)
    bf16 = not args.no_bf16
    torch.manual_seed(0)
    net = VgcNet(ModelConfig.from_engine()).to(device)
    n_params = net.num_params()
    data = real_batch(args.batch, device)
    report = {"device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "batch": args.batch, "bf16": bf16, "params": n_params,
              "params_ok": PARAMS_RANGE[0] <= n_params <= PARAMS_RANGE[1]}

    loss_eager, t_eager = timed(lambda: step(net, *data, bf16, device), args.reps, device)
    report.update(loss_eager=loss_eager, eager_s=t_eager)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        net.encode = torch.compile(net.encode, dynamic=True)
        t0 = time.perf_counter()
        step(net, *data, bf16, device)  # compile
        report["compile_s"] = time.perf_counter() - t0
        loss_c, t_c = timed(lambda: step(net, *data, bf16, device), args.reps, device)
        report.update(loss_compiled=loss_c, compiled_s=t_c, speedup=t_eager / t_c,
                      loss_match=abs(loss_c - loss_eager) < 1e-2, compile_ok=True)
    except Exception as e:  # noqa: BLE001 - the gate reports any compile failure
        report.update(compile_ok=False, compile_error=f"{type(e).__name__}: {e}"[:2000])
    if device.type == "cuda":
        report["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    report["pass"] = bool(report["params_ok"] and report.get("compile_ok") and report.get("loss_match"))
    out = Path(args.out or ROOT / "runs" / "compile_gate" / f"{device.type}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
