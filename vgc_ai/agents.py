"""Agents that play a `pikapro.Battle` seat, and mirrored matches between them.

* `RawAgent`: the trained policy, no search (`battle_adapter.act`).
* `SearchAgent`: the policy with Phase 4 belief sampling + Nash search.
* `BuiltinAgent`: pikapro's built-in policies ("random", "max_base_power",
  "simple_heuristics"), driven through `pikapro.rl.ChannelSession` fed with
  the battle's Showdown text, exactly as they would play over Showdown.

`mirrored_match` plays a team pair twice with the teams swapped between
the agents, so team strength cancels.
"""

from __future__ import annotations

from dataclasses import dataclass

import time

import numpy as np
import pikapro
import pikapro.rl as rl

from . import battle_adapter as ba
from .nash_search import NashSearch, SearchConfig
from .tokenizer import FORMAT

_P = ("p1", "p2")


class Agent:
    name = "agent"

    def start(self, battle, side: int, team: str, seed: int) -> None:
        """Called once before the battle's first decision."""

    def choose(self, battle, side: int):
        """A choice for `battle.submit` (index or Showdown text), or None."""
        raise NotImplementedError


class RawAgent(Agent):
    def __init__(self, net, greedy: bool = False, device: str = "cpu", seed: int = 0, name: str = "raw"):
        self.net, self.greedy, self.device, self.name = net.eval(), greedy, device, name
        self.rng = np.random.default_rng(seed)

    def choose(self, battle, side):
        return ba.act(self.net, battle, side, greedy=self.greedy, device=self.device, rng=self.rng)


class SearchAgent(Agent):
    def __init__(self, net, cfg: SearchConfig | None = None, name: str = "search"):
        self.search = NashSearch(net, cfg)
        self.name = name

        self.move_ms: list[float] = []  # wall time of each move decision (search or its fallback)

    def choose(self, battle, side):
        t0 = time.perf_counter()
        c = self.search.choose(battle, side)
        if (self.search.last or {}).get("kind") == "move":
            self.move_ms.append(1000.0 * (time.perf_counter() - t0))
        return c


class BuiltinAgent(Agent):
    def __init__(self, policy: str = "simple_heuristics"):
        assert policy in rl.BUILTIN_POLICIES, policy
        self.policy = self.name = policy

    def start(self, battle, side, team, seed):
        self.session = rl.ChannelSession(battle.format if isinstance(battle.format, str) else FORMAT,
                                         observation="tokens", team=team, username=_P[side])
        self.cursor = 0
        self.seed = seed
        self.calls = 0

    def choose(self, battle, side):
        if str(battle.request_kind(side)) == "wait":
            return None
        n = battle.event_count
        self.session.feed_many(battle.log(_P[side], self.cursor))
        self.cursor = n
        self.session.feed("|request|" + battle.request_json(side))
        if not self.session.needs_action:
            return None
        self.calls += 1
        return self.session.choose_builtin(self.policy, self.seed * 100_003 + self.calls)


@dataclass
class GameResult:
    winner: int  # 0: agent a, 1: agent b, -1: tie / unfinished
    turns: int
    reason: str


def play(a: Agent, b: Agent, team_a: str, team_b: str, seed: int, max_turns: int = 100, fmt: str = FORMAT) -> GameResult:
    """One game, `a` as p1 with `team_a`, `b` as p2 with `team_b`, in `fmt`."""
    battle = pikapro.Battle(fmt, (team_a, team_b), seed=seed)
    agents = (a, b)
    a.start(battle, 0, team_a, seed)
    b.start(battle, 1, team_b, seed + 1)
    while not battle.over and battle.turn <= max_turns:
        progressed = False
        for side in (0, 1):
            if battle.over or str(battle.request_kind(side)) == "wait":
                continue
            c = agents[side].choose(battle, side)
            if c is not None:
                battle.submit(side, c)
                progressed = True
        if not progressed:
            break
    w = battle.winner
    res = battle.result
    reason = str(getattr(res, "reason", "turn_limit")) if res is not None else "turn_limit"
    return GameResult(int(w) if w is not None else -1, int(battle.turn), reason)


def mirrored_match(a: Agent, b: Agent, team_x: str, team_y: str, seed: int, max_turns: int = 100, fmt: str = FORMAT):
    """Two games, teams swapped; returns `a`'s score in each (1 win, 0.5 tie, 0 loss)."""
    out = []
    for k, (ta, tb) in enumerate(((team_x, team_y), (team_y, team_x))):
        # Alternate seats too, so neither agent is always p1.
        if k == 0:
            r = play(a, b, ta, tb, seed, max_turns, fmt)
            score = 1.0 if r.winner == 0 else 0.0 if r.winner == 1 else 0.5
        else:
            r = play(b, a, tb, ta, seed, max_turns, fmt)
            score = 1.0 if r.winner == 1 else 0.0 if r.winner == 0 else 0.5
        out.append((score, r))
    return out


def wilson(wins: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))
