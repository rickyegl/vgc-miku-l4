"""Unit tests for Option A: batched NashSearch inference, presets, and Showdown SearchPlayer."""

from types import SimpleNamespace
import numpy as np
import torch

from vgc_ai import battle_adapter as ba
from vgc_ai import tokenizer as tk
from vgc_ai.model import ModelConfig, VgcNet
from vgc_ai.nash_search import NashSearch, SearchConfig
from vgc_ai.showdown_client import SearchPlayer


def _tiny_net():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, kv_heads=2, d_ff=128, n_experts=0, fast_critic=True, mt_rank=16)
    return VgcNet(cfg).eval()


def _fake_tokens(seed: int):
    rng = np.random.default_rng(seed)
    t = np.zeros((tk.TOKENS, tk.TOKEN), dtype=np.float32)
    for r in range(6):
        t[r, tk.SPECIES] = 1 + (r + seed) % 20
        t[r, tk.PRESENT] = 1.0
        t[r, tk.OWN] = 1.0
        t[r, tk.HP] = 0.8
        t[r, tk.MOVES : tk.MOVES + 4] = [2, 3, 4, 5]
    t[0, tk.ACTIVE] = 1.0
    t[0, tk.SLOT] = 1.0
    t[1, tk.ACTIVE] = 1.0
    t[1, tk.SLOT + 1] = 1.0
    for r in range(6, 12):
        t[r, tk.SPECIES] = 1 + (r + seed) % 20
        t[r, tk.PRESENT] = 1.0
        t[r, tk.HP] = 0.7
    t[6, tk.ACTIVE] = 1.0
    t[6, tk.SLOT] = 1.0
    t[7, tk.ACTIVE] = 1.0
    t[7, tk.SLOT + 1] = 1.0
    t[12, tk.TOKEN_KIND] = 1.0
    t[12, 0] = 1.0
    return t.reshape(-1)


class _FakeBattle:
    """Minimal pikapro.Battle stand-in that tests batched foe candidates and forced switches."""

    def __init__(self, seed: int = 0, forced_steps: int = 1):
        self.seed = seed
        self.forced_steps = forced_steps
        self.over = False
        self.winner = None
        self.space = SimpleNamespace(joint_size=ba.SLOT * ba.SLOT)
        self._submitted = []
        self._mask = np.zeros(ba.SLOT * ba.SLOT + 360, dtype=bool)
        for a0 in (0, 1, 2, 42):
            for a1 in (0, 1, 2, 43):
                if a0 != a1 or a0 < 40:
                    self._mask[a0 * ba.SLOT + a1] = True

    def state(self):
        mons0 = [SimpleNamespace(id=i, hp=100) for i in range(6)]
        mons1 = [SimpleNamespace(id=i, hp=100) for i in range(6)]
        return SimpleNamespace(sides=[SimpleNamespace(team=mons0), SimpleNamespace(team=mons1)])

    def request_kind(self, side: int):
        if self.forced_steps > 0 and side == 0:
            return "force_switch"
        return "move"

    def action_mask(self, side: int):
        return self._mask

    def legal_actions(self, side: int):
        return np.nonzero(self._mask[: self.space.joint_size])[0].tolist()

    def encode_tokens(self, side: int):
        return _fake_tokens(self.seed * 7 + side + self.forced_steps)

    def fork(self, seed: int):
        return _FakeBattle(seed=seed % 997, forced_steps=self.forced_steps)

    def submit(self, side: int, action: int):
        self._submitted.append((side, action))
        if self.forced_steps > 0 and side == 0:
            self.forced_steps -= 1


def test_batched_joint_candidates_matches_single():
    net = _tiny_net()
    battles = [_FakeBattle(seed=i, forced_steps=0) for i in range(8)]
    sides = [1] * len(battles)
    singles = [ba.joint_candidates(net, b, s, top=6) for b, s in zip(battles, sides)]
    batched = ba.joint_candidates_batch(net, battles, sides, top=6)
    for (c1, p1, _), (c2, p2, _) in zip(singles, batched):
        assert c1 == c2
        assert np.allclose(p1, p2, atol=1e-5)


def test_advance_batch_matches_single_advance():
    net = _tiny_net()
    s1 = NashSearch(net, SearchConfig.preset("fast", greedy=True))
    b_single = [_FakeBattle(seed=i, forced_steps=2) for i in range(12)]
    b_batch = [_FakeBattle(seed=i, forced_steps=2) for i in range(12)]
    for b in b_single:
        s1._advance(b)
    s1._advance_batch(b_batch)
    for a, b in zip(b_single, b_batch):
        assert a.forced_steps == 0
        assert b.forced_steps == 0
        assert a._submitted == b._submitted


def test_search_presets_valid():
    for name in ("fast", "live", "full"):
        cfg = SearchConfig.preset(name)
        assert cfg.samples > 0 and cfg.top_m > 0


def test_showdown_search_player_fallback_and_bridge():
    net = _tiny_net()
    player = SearchPlayer(net, SearchConfig.preset("fast", greedy=True), greedy=True)

    mask = np.zeros(ba.SLOT * ba.SLOT + 360, dtype=bool)
    mask[0 * ba.SLOT + 1] = True
    mask[1 * ba.SLOT + 0] = True
    sess_no_bridge = SimpleNamespace(
        request_kind="move",
        mask=mask,
        obs=_fake_tokens(1),
        choice=lambda idx: f"choice:{idx}",
    )
    out = player.choose(sess_no_bridge)
    assert out.startswith("choice:")

    # With a bridge exposing a Battle, SearchPlayer delegates to NashSearch.
    called = {"used": False}

    def fake_choose(battle, side):
        called["used"] = True
        return 0 * ba.SLOT + 1

    player.search.choose = fake_choose
    sess_with_bridge = SimpleNamespace(
        request_kind="move",
        mask=mask,
        obs=_fake_tokens(1),
        side=0,
        to_battle=lambda seed=0: _FakeBattle(seed=2, forced_steps=0),
        choice=lambda idx: f"choice:{idx}",
    )
    out2 = player.choose(sess_with_bridge)
    assert called["used"] is True
    assert out2 == f"choice:{0 * ba.SLOT + 1}"
