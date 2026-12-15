"""Phase 4: test-time Nash search over simultaneous joint actions.

At a move decision for `side`:

1. Draw K belief samples of the opponent's hidden sets
   (`belief_sampler.BeliefSampler`) and determinise the battle on each.
2. Candidate actions: our policy's top M joint actions on our real view;
   the opponent's top M on each determinised battle's opponent view,
   aggregated across samples (choice indices are positional, so they line
   up across samples; an index illegal in one world is skipped there).
3. Payoff matrix: for each (ours, theirs) pair, R stratified rolls per
   sample (`fork(seed)` with seeds spread over samples x rolls), forced
   decisions (switches after a faint) resolved in batches by the greedy
   policy, then the leaf is scored: +-1 if the battle ended, else the
   asymmetric critic on both players' tokens. With few Pokemon left
   (<= endgame_mons on the field in total) the leaf instead runs a smaller
   nested search (depth 2).
4. Solve the zero-sum matrix game with regret matching+ (`iters`
   iterations, linear averaging), then play a mix of
   `nash_weight` x Nash strategy + (1 - nash_weight) x the best response
   to the opponent's policy prior (a safe exploit), and sample from it.

Team preview and single-choice decisions use the raw policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import battle_adapter as ba
from . import tokenizer as tk
from .belief_sampler import BeliefSampler


@dataclass
class SearchConfig:
    samples: int = 64  # K belief samples
    top_m: int = 24  # candidate joint actions per side
    rolls: int = 1  # R rolls per sample and pair
    iters: int = 200  # RM+ iterations
    nash_weight: float = 0.85
    endgame_mons: int = 4  # depth-2 search with this many or fewer Pokemon left in total
    depth2_top: int = 6
    depth2_samples: int = 4
    max_forced: int = 6  # forced-decision steps resolved before scoring a leaf
    greedy: bool = False  # play the mix's argmax instead of sampling
    batch: int = 2048  # critic batch size
    device: str = "cpu"
    bf16: bool = True  # autocast bf16 when device is CUDA
    seed: int = 0
    # Keep the policy's own first choice unless the search's pick beats it, against
    # the opponent's equilibrium mix, by at least `keep_margin` (value units, 0.05 =
    # 2.5 points of win chance) and `keep_se` standard errors. 0 turns the check off.
    keep_margin: float = 0.0
    keep_se: float = 0.0

    @classmethod
    def preset(cls, name: str, **overrides) -> "SearchConfig":
        presets = {
            "fast": dict(samples=4, top_m=8, rolls=1, iters=150, endgame_mons=3, depth2_top=4, depth2_samples=2),
            "live": dict(samples=8, top_m=8, rolls=1, iters=200, endgame_mons=4, depth2_top=6, depth2_samples=4),
            "full": dict(samples=64, top_m=24, rolls=1, iters=200, endgame_mons=4, depth2_top=6, depth2_samples=4),
            # The move advisor: more belief samples and rolls so one press gives the same
            # answer as the next, and the policy's pick stands unless clearly beaten.
            "advisor": dict(samples=16, top_m=8, rolls=2, iters=200, endgame_mons=3, depth2_top=4, depth2_samples=2,
                            keep_margin=0.05, keep_se=2.0),
        }
        if name not in presets:
            raise ValueError(f"unknown search preset {name!r}; expected one of {sorted(presets)}")
        kw = {**presets[name], **overrides}
        return cls(**kw)


def regret_matching_plus(A: np.ndarray, iters: int = 200, valid: np.ndarray | None = None):
    """Approximate Nash of the zero-sum game where the row player maximises A.

    Returns (x, y, value) with linearly averaged strategies. `valid` masks
    entries with no data; they are filled with the row's mean.
    """
    A = np.asarray(A, dtype=np.float64)
    n, m = A.shape
    if valid is not None and not valid.all():
        A = A.copy()
        fill = np.where(valid.any(1), (A * valid).sum(1) / np.maximum(valid.sum(1), 1), 0.0)
        A[~valid] = np.broadcast_to(fill[:, None], A.shape)[~valid]
    rx, ry = np.zeros(n), np.zeros(m)
    sx, sy = np.zeros(n), np.zeros(m)
    x, y = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    for t in range(1, iters + 1):
        ux = A @ y
        uy = -(x @ A)
        rx = np.maximum(rx + ux - x @ ux, 0.0)
        ry = np.maximum(ry + uy - y @ uy, 0.0)
        x = rx / rx.sum() if rx.sum() > 0 else np.full(n, 1.0 / n)
        y = ry / ry.sum() if ry.sum() > 0 else np.full(m, 1.0 / m)
        sx += t * x
        sy += t * y
    x, y = sx / sx.sum(), sy / sy.sum()
    return x, y, float(x @ A @ y)


def remaining_mons(battle) -> int:
    return sum(1 for s in (0, 1) for m in battle.state().sides[s].team if int(m.hp) > 0)


class NashSearch:
    def __init__(self, net, cfg: SearchConfig | None = None, sampler: BeliefSampler | None = None):
        self.net = net.eval()
        self.cfg = cfg or SearchConfig()
        self.sampler = sampler or BeliefSampler(seed=self.cfg.seed)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.last: dict = {}

    # ------------------------------------------------------------------ api
    @torch.no_grad()
    def choose(self, battle, side: int) -> int | None:
        """A choice index for `side` (None when it has nothing to choose)."""
        cfg = self.cfg
        ours, p_ours, d = ba.joint_candidates(
            self.net, battle, side, top=cfg.top_m, device=cfg.device, bf16=cfg.bf16
        )
        if not ours:
            return None
        if d.kind != "move" or len(ours) == 1:
            self.last = {"kind": d.kind, "search": False}
            return self._pick(ours, p_ours)
        worlds = self.sampler.determinized(battle, side, cfg.samples, seed=int(self.rng.integers(1 << 30)))
        if not worlds:
            # Never fall back to `battle.fork()`: that would expose the opponent's hidden sets.
            self.last = {"kind": "move", "search": False, "fallback": "no_worlds"}
            return self._pick(ours, p_ours)
        depth = 2 if remaining_mons(battle) <= cfg.endgame_mons else 1
        A, valid, theirs, q = self._matrix(worlds, side, ours, cfg.top_m, cfg.rolls, depth)
        if A.shape[1] == 0 or not valid.any():
            self.last = {"kind": "move", "search": False}
            return self._pick(ours, p_ours)
        x, y, v = regret_matching_plus(A, cfg.iters, valid)
        br = np.zeros(len(ours))
        br[int(np.argmax(np.where(valid.any(1), (A * valid) @ q / np.maximum(valid @ q, 1e-9), -2.0)))] = 1.0
        mix = cfg.nash_weight * x + (1 - cfg.nash_weight) * br
        mix = mix / mix.sum()
        # Each of our candidates' value against the opponent's equilibrium mix, with its standard error.
        count, var = self._stats
        w = valid @ y
        row = np.where(w > 0, (A * valid) @ y / np.maximum(w, 1e-12), np.nan)
        se = np.sqrt((valid * var / np.maximum(count, 1)) @ (y * y)) / np.maximum(w, 1e-12)
        self.last = {"kind": "move", "search": True, "value": v, "ours": ours, "theirs": theirs,
                     "x": x, "y": y, "prior": p_ours, "worlds": len(worlds), "depth": depth, "A": A,
                     "row_value": row, "row_se": se, "kept_policy": False,
                     "root": float(np.mean(self._critic(worlds, side)))}
        if cfg.greedy and (cfg.keep_margin > 0 or cfg.keep_se > 0):
            top, best = int(np.argmax(p_ours)), int(np.argmax(mix))
            if best != top and np.isfinite(row[top]):
                gain = row[best] - row[top] if np.isfinite(row[best]) else -np.inf
                need = max(cfg.keep_margin, cfg.keep_se * float(np.hypot(se[best], se[top])))
                self.last.update(gain=float(gain), need=float(need), search_pick=int(best))
                if gain < need:
                    self.last["kept_policy"] = True
                    self.last["picked"] = top
                    return int(ours[top])
            self.last["picked"] = best
            return int(ours[best])
        return self._pick(ours, mix)

    def _pick(self, choices, probs):
        if self.cfg.greedy:
            return int(choices[int(np.argmax(probs))])
        return int(choices[int(self.rng.choice(len(choices), p=probs))])

    # ------------------------------------------------------------- matrix
    def _foe_candidates(self, worlds, foe, top):
        agg: dict[int, float] = {}
        batch = ba.joint_candidates_batch(
            self.net, worlds, [foe] * len(worlds), top=top, device=self.cfg.device, bf16=self.cfg.bf16
        )
        for ch, pr, _ in batch:
            for c, p in zip(ch, pr):
                agg[c] = agg.get(c, 0.0) + float(p)
        best = sorted(agg.items(), key=lambda kv: -kv[1])[:top]
        theirs = [c for c, _ in best]
        q = np.array([p for _, p in best], dtype=np.float64)
        return theirs, q / max(q.sum(), 1e-12)

    def _matrix(self, worlds, side, ours, top, rolls, depth):
        foe = 1 - side
        theirs, q = self._foe_candidates(worlds, foe, top)
        n, m = len(ours), len(theirs)
        total = np.zeros((n, m))
        total2 = np.zeros((n, m))
        count = np.zeros((n, m))
        pending = []  # (i, j, battle) awaiting forced-switch resolution
        base = int(self.rng.integers(1 << 30))
        for wi, w in enumerate(worlds):
            legal_us = set(int(a) for a in w.legal_actions(side))
            legal_them = set(int(a) for a in w.legal_actions(foe))
            for r in range(rolls):
                seed = base + wi * rolls + r  # stratified: every pair sees the same rolls
                for i, a in enumerate(ours):
                    if a not in legal_us:
                        continue
                    for j, b in enumerate(theirs):
                        if b not in legal_them:
                            continue
                        f = w.fork(seed)
                        f.submit(side, a)
                        f.submit(foe, b)
                        pending.append((i, j, f))
        if pending:
            self._advance_batch([f for _, _, f in pending])
        leaves = []  # (i, j, battle) to score with the critic
        for i, j, f in pending:
            if f.over:
                t = _terminal(f, side)
                total[i, j] += t
                total2[i, j] += t * t
                count[i, j] += 1
            elif depth > 1 and remaining_mons(f) > 0:
                t = self._subgame_value(f, side)
                total[i, j] += t
                total2[i, j] += t * t
                count[i, j] += 1
            else:
                leaves.append((i, j, f))
        if leaves:
            vals = self._critic([f for _, _, f in leaves], side)
            for (i, j, _), v in zip(leaves, vals):
                total[i, j] += v
                total2[i, j] += v * v
                count[i, j] += 1
        valid = count > 0
        A = np.where(valid, total / np.maximum(count, 1), 0.0)
        # Per-cell sample variance (the last call to finish is the top-level one).
        var = np.where(count > 1, (total2 - count * A * A) / np.maximum(count - 1, 1), 1.0)
        self._stats = (count, np.maximum(var, 0.0))
        return A, valid, theirs, q

    def _subgame_value(self, battle, side):
        """Depth-2 leaf: a small search from `battle` itself (already determinised)."""
        ours, _, d = ba.joint_candidates(
            self.net, battle, side, top=self.cfg.depth2_top, device=self.cfg.device, bf16=self.cfg.bf16
        )
        if d.kind != "move" or not ours:
            return float(self._critic([battle], side)[0])
        worlds = [battle.fork(int(self.rng.integers(1 << 30))) for _ in range(self.cfg.depth2_samples)]
        A, valid, theirs, _ = self._matrix(worlds, side, ours, self.cfg.depth2_top, 1, depth=1)
        if A.shape[1] == 0 or not valid.any():
            return float(self._critic([battle], side)[0])
        _, _, v = regret_matching_plus(A, max(50, self.cfg.iters // 4), valid)
        return v

    def _advance(self, f):
        """Resolve forced decisions (switch-ins after a faint) with the greedy policy."""
        self._advance_batch([f])

    def _advance_batch(self, battles):
        """Resolve forced decisions across a batch of battles with batched net calls."""
        active = list(battles)
        for _ in range(self.cfg.max_forced):
            need_b, need_s = [], []
            for f in active:
                if f.over:
                    continue
                for s in (0, 1):
                    kind = str(f.request_kind(s)).lower()
                    if ("move" in kind and "force" not in kind) or "wait" in kind:
                        continue
                    need_b.append(f)
                    need_s.append(s)
            if not need_b:
                return
            next_active = []
            seen = set()
            for k in range(0, len(need_b), self.cfg.batch):
                cb = need_b[k : k + self.cfg.batch]
                cs = need_s[k : k + self.cfg.batch]
                acts = ba.act_greedy_batch(self.net, cb, cs, device=self.cfg.device, bf16=self.cfg.bf16)
                for f, s, c in zip(cb, cs, acts):
                    if c is not None:
                        f.submit(s, c)
                        if id(f) not in seen:
                            seen.add(id(f))
                            next_active.append(f)
            if not next_active:
                return
            active = next_active

    def _critic(self, battles, side):
        dev = self.cfg.device
        out = []
        with ba._autocast(dev, self.cfg.bf16):
            for k in range(0, len(battles), self.cfg.batch):
                chunk = battles[k : k + self.cfg.batch]
                own = np.stack([b.encode_tokens(side) for b in chunk])
                foe = np.stack([b.encode_tokens(1 - side) for b in chunk])
                own_t = torch.as_tensor(own, device=dev).view(-1, tk.TOKENS, tk.TOKEN)
                foe_t = torch.as_tensor(foe, device=dev).view(-1, tk.TOKENS, tk.TOKEN)
                v, _ = self.net.value(tk.critic_from_pair(own_t, foe_t), own_t)
                out.append(v.float().cpu().numpy())
        return np.concatenate(out)


def _terminal(f, side) -> float:
    w = f.winner
    if w is None or int(w) < 0:
        return 0.0
    return 1.0 if int(w) == side else -1.0
