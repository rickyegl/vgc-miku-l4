"""Phase 3: the PPO league trainer runs end to end on a tiny model."""

import numpy as np
import pytest
import torch

pytest.importorskip("pikapro")

from vgc_ai import tokenizer as tk
from vgc_ai.ppo_league import PPOConfig, Trainer, evaluate_builtin

TINY = dict(d_model=32, n_layers=1, n_heads=2, d_ff=64)


def _cfg(**kw):
    base = dict(n_envs=32, n_buffers=2, threads=1, horizon=8, minibatch=64, epochs=1,
                snapshot_every=256, league_active=2, model=TINY, bf16=False, seed=1)
    base.update(kw)
    return PPOConfig(**base)


def test_gae_accumulates_rewards_over_non_decisions():
    tr = Trainer(_cfg(hp_shaping=0.0, gamma=1.0, lam=1.0), device="cpu")
    T, n = tr.cfg.horizon, 1
    buf = {k: torch.zeros(T, n, 2) for k in ("reward", "value")}
    buf["done"] = torch.zeros(T, n, dtype=torch.bool)
    buf["valid"] = torch.zeros(T, n, 2, dtype=torch.bool)
    buf["reset"] = torch.zeros(T, n, dtype=torch.bool)
    buf["phi"] = torch.zeros(T + 1, n, 2)
    buf["last_value"] = torch.full((n, 2), 0.7)
    buf["valid"][[0, 3, 4], 0, 0] = True
    buf["value"][0, 0, 0] = 0.1
    buf["reward"][5, 0, 0] = 1.0  # terminal reward, after a step player 0 did not act on
    buf["done"][5, 0] = True
    tr.advantages(buf)
    # Every decision of the episode sees the final +1, nothing of the next one.
    assert torch.allclose(buf["ret"][[0, 3, 4], 0, 0], torch.ones(3))
    assert buf["adv"][1, 0, 0] == 0


def test_trainer_runs_and_resumes(tmp_path):
    tr = Trainer(_cfg(), device="cpu")
    rows = [tr.iterate() for _ in range(3)]
    assert rows[-1]["updates"] == 3 and rows[-1]["decisions"] > 0
    assert all(np.isfinite(r["loss_pi"]) and np.isfinite(r["loss_v"]) for r in rows)
    assert len(tr.league.snaps) >= 1, "a snapshot is taken every 256 env steps here"
    rows.append(tr.iterate())  # plays against the snapshot
    path = tmp_path / "ckpt.pt"
    tr.save(path)
    tr2 = Trainer(_cfg(), device="cpu")
    tr2.load(path)
    assert tr2.env_steps == tr.env_steps and len(tr2.league.snaps) == len(tr.league.snaps)
    for a, b in zip(tr.net.parameters(), tr2.net.parameters()):
        assert torch.equal(a, b)
    tr2.iterate()
    tr.close(); tr2.close()


def test_evaluate_builtin_runs():
    tr = Trainer(_cfg(), device="cpu")
    r = evaluate_builtin(tr.net, "random", battles=16, n=8, bf16=False)
    assert r["games"] >= 16 and 0.0 <= r["win_rate"] <= 1.0
