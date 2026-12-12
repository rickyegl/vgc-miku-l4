"""Head to head between two checkpoints on a team pool: mirrored pairs (each side plays both teams).

  python benchmarks/checkpoint_h2h.py new.pt old.pt --teams benchmarks/team_pools/regmc_eval_vgc_100.json --pairs 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import torch  # noqa: E402

from run_oss_gauntlet import eval_teams, run_pairing  # noqa: E402
from vgc_ai import agents as ag  # noqa: E402
from vgc_ai.showdown_client import load_net  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--teams", action="append", required=True)
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--greedy", action="store_true", help="greedy play for both (default: sampled)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    na, nb = load_net(a.a, "cpu"), load_net(a.b, "cpu")
    A = ag.RawAgent(na, greedy=a.greedy, device="cpu", seed=a.seed, name="a")
    B = ag.RawAgent(nb, greedy=a.greedy, device="cpu", seed=a.seed + 1, name="b")
    out = {"a": a.a, "b": a.b, "greedy": a.greedy, "pairs": a.pairs, "results": {}}
    for t in a.teams:
        r = run_pairing(A, B, eval_teams(t), a.pairs, a.seed, 100)
        out["results"][Path(t).stem] = r
        print(Path(t).stem, json.dumps({k: r[k] for k in ("games", "win_rate", "ci95")}), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
