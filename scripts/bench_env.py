#!/usr/bin/env python3
"""Phase 0 speed gate: vectorized env steps/s with the tokens observation.

Both players observed (self-play), random legal actions sampled in numpy, so
this measures the engine + encoder + Python wrapper. Also reports whole
battles/s for single-thread `BattlePool.play_random` (engine only).

    python scripts/bench_env.py --threads 1 4 --n 4096
"""

import argparse
import json
import time

import numpy as np
import pikapro
import pikapro.rl as rl

FORMAT = "gen9championsvgc2026regmc"


def bench_env(threads: int, n: int, steps: int) -> dict:
    env = rl.VecEnv(FORMAT, n=n, threads=threads, seed=0, observation="tokens", opponent="external", teams="sets")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(10):
        env.step(env.sample_actions(rng, players=[0, 1]))
    t = time.perf_counter()
    battles = 0
    for _ in range(steps):
        out = env.step(env.sample_actions(rng, players=[0, 1]))
        battles += int(out.terminated.sum() + out.truncated.sum())
    dt = time.perf_counter() - t
    return {"threads": threads, "n": n, "env_steps_per_s": n * steps / dt, "battles_per_s": battles / dt}


def bench_engine(battles: int) -> dict:
    pool = pikapro.BattlePool(FORMAT, "sets", 1024, seed=0, threads=1)
    res = pool.play_random(battles)
    dt = res["elapsed"] if isinstance(res, dict) and "elapsed" in res else None
    played = res.get("battles", battles) if isinstance(res, dict) else battles
    return {"engine_single_thread_battles_per_s": played / dt, "raw": {k: v for k, v in res.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--engine-battles", type=int, default=20000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = [bench_env(t, a.n, a.steps) for t in a.threads]
    for r in res:
        print(f"threads {r['threads']:2d} n {r['n']}: {r['env_steps_per_s']:,.0f} env steps/s, {r['battles_per_s']:,.0f} battles/s")
    try:
        eng = bench_engine(a.engine_battles)
        if eng:
            print(f"engine, 1 thread: {eng['engine_single_thread_battles_per_s']:,.0f} battles/s")
    except Exception as e:  # noqa: BLE001
        eng = {"error": str(e)}
        print("engine bench skipped:", e)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"env": res, "engine": eng}, f, indent=2)


if __name__ == "__main__":
    main()
