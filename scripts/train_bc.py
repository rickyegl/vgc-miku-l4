#!/usr/bin/env python3
"""Optional behaviour-cloning warm start (`colab_train_chunk.py --init-mode bc`).

The plan's BC source is human ladder replays; Smogon and replay sites are
not reachable from the build environment, so this clones a teacher policy
instead: pikapro's `simple_heuristics` (or `max_base_power`) playing both
seats on the training team pool, read through Showdown text exactly as on
a server. It gives the network sensible targeting and switching before
self-play; PPO then moves past the teacher. With replay logs available,
the same loss applies to their (observation, choice) pairs.

    python scripts/train_bc.py --games 20000 --out runs/bc/model.pt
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
import pikapro  # noqa: E402
import torch  # noqa: E402

from vgc_ai import agents as ag  # noqa: E402
from vgc_ai import battle_adapter as ba  # noqa: E402
from vgc_ai import policy as pol  # noqa: E402
from vgc_ai import tokenizer as tk  # noqa: E402
from vgc_ai.model import ModelConfig, VgcNet  # noqa: E402

SLOT = ba.SLOT


def to_row_action(battle, d, idx: int):
    """Position-space choice index -> row-space (a0, a1) (preview: (k, -1))."""
    js = battle.space.joint_size
    if idx >= js:
        return idx - js, -1
    row_of_pos = {p: r for r, p in d.pos_of_row.items()}

    def conv(a):
        return ba.SWITCH_BASE + row_of_pos[a - ba.SWITCH_BASE] if ba.SWITCH_BASE <= a < ba.SWITCH_BASE + 6 else a

    return conv(idx // SLOT), conv(idx % SLOT)


def generate(teams, games, teacher, seed):
    rng = np.random.default_rng(seed)
    X, M, M1, A = [], [], [], []
    for g in range(games):
        i, j = rng.choice(len(teams), 2, replace=False)
        b = pikapro.Battle(tk.FORMAT, (teams[i], teams[j]), seed=int(seed * 1_000_003 + g))
        bots = [ag.BuiltinAgent(teacher), ag.BuiltinAgent(teacher)]
        for s in (0, 1):
            bots[s].start(b, s, (teams[i], teams[j])[s], int(rng.integers(1 << 30)))
        while not b.over and b.turn <= 100:
            moved = False
            for s in (0, 1):
                if b.over or str(b.request_kind(s)) == "wait":
                    continue
                text = bots[s].choose(b, s)
                if text is None:
                    continue
                d = ba.decision(b, s)
                if d.kind in ("preview", "move"):
                    idx = int(b.choice_index(s, text))
                    a0, a1 = to_row_action(b, d, idx)
                    X.append(b.encode_tokens(s))
                    M.append(ba.factored_row(d))
                    m1 = np.zeros(SLOT, dtype=bool)
                    if d.kind == "move":
                        m1 = d.joint[a0]
                    M1.append(m1)
                    A.append((a0, a1))
                b.submit(s, text)
                moved = True
            if not moved:
                break
    return (np.stack(X).astype(np.float32), np.stack(M), np.stack(M1), np.asarray(A, dtype=np.int64))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teams", default=str(ROOT / "data/teams/regmc_train_pool.json"))
    ap.add_argument("--teacher", default="simple_heuristics")
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model", default="{}", help="ModelConfig overrides as JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/bc/model.pt")
    args = ap.parse_args()
    teams = [t["text"] for t in json.loads(Path(args.teams).read_text())["teams"]]
    t0 = time.time()
    X, M, M1, A = generate(teams, args.games, args.teacher, args.seed)
    print(f"{len(X)} decisions from {args.games} games in {time.time() - t0:.0f}s", flush=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    net = VgcNet(ModelConfig.from_engine(**json.loads(args.model))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    n = len(X)
    for ep in range(args.epochs):
        perm = np.random.default_rng(ep).permutation(n)
        tot, cnt = 0.0, 0
        for s in range(0, n, args.batch):
            k = perm[s : s + args.batch]
            tok = torch.as_tensor(X[k], device=dev).view(-1, tk.TOKENS, tk.TOKEN)
            logp, _, _, _ = pol.evaluate_logp(net, tok, torch.as_tensor(M[k], device=dev),
                                              torch.as_tensor(M1[k], device=dev), torch.as_tensor(A[k], device=dev))
            loss = -logp.float().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(k)
            cnt += len(k)
        print(f"epoch {ep}: nll {tot / cnt:.3f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "model_cfg": json.loads(args.model), "teacher": args.teacher}, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
