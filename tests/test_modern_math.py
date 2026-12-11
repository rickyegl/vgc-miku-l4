"""Tests for Muon+AdamW, HL-Gauss value targets, EMA anchor, and fused rollout acting."""

import copy

import numpy as np
import torch

from vgc_ai import policy as pol
from vgc_ai import tokenizer as tk
from vgc_ai.model import ModelConfig, VgcNet
from vgc_ai.muon import MuonWithAdamW, split_muon_adamw_params, zeropower_via_newtonschulz5
from vgc_ai.ppo_league import PPOConfig, Trainer


def test_model_param_budget_unchanged():
    net = VgcNet(ModelConfig())
    n = net.num_params()
    assert 8_000_000 <= n <= 10_500_000, n


def test_newton_schulz_orthogonalizes():
    torch.manual_seed(0)
    for shape in ((64, 64), (128, 32), (32, 128)):
        g = torch.randn(shape)
        u = zeropower_via_newtonschulz5(g, steps=5)
        assert u.shape == shape
        gram = u @ u.T if shape[0] <= shape[1] else u.T @ u
        eye = torch.eye(gram.shape[0])
        assert (gram - eye).abs().mean().item() < 0.15


def test_muon_split_and_step(tmp_path):
    torch.manual_seed(0)
    net = VgcNet(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64))
    muon_p, adamw_p = split_muon_adamw_params(net)
    assert len(muon_p) > 0 and len(adamw_p) > 0
    emb_ids = {id(m.weight) for m in (net.species, net.items, net.abilities, net.moves, net.kind, net.row, net.a_static)}
    assert all(p.ndim == 2 and id(p) not in emb_ids for p in muon_p)

    opt = MuonWithAdamW(muon_p, adamw_p, lr=3e-4, weight_decay=1e-2)
    before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    tokens = torch.zeros(4, tk.TOKENS, tk.TOKEN)
    tokens[:, :6, 0] = 1.0
    tokens[:, :12, tk.PRESENT] = 1.0
    tokens[:, 12, tk.TOKEN_KIND] = 1.0
    v, v_dist = net.value(tokens)
    loss = v.pow(2).mean() + v_dist.pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Parameters that received gradients moved; state_dict round-trips cleanly.
    assert not torch.equal(before["v.0.weight"], net.v[0].weight)
    sd = opt.state_dict()
    opt2 = MuonWithAdamW(muon_p, adamw_p, lr=3e-4)
    opt2.load_state_dict(sd)
    assert set(opt2.muon_state.keys()) == set(opt.muon_state.keys())
    # Legacy AdamW dict does not crash.
    opt2.load_state_dict(torch.optim.AdamW(net.parameters(), lr=3e-4).state_dict())


def _patch_no_pikapro(monkeypatch):
    try:
        import pikapro  # noqa: F401
        return
    except ImportError:
        pass
    monkeypatch.setattr(ModelConfig, "from_engine", staticmethod(lambda **kw: ModelConfig(**kw)))
    monkeypatch.setattr(VgcNet, "load_action_table", lambda self, table=None: self)


def test_hl_gauss_target_properties(monkeypatch):
    _patch_no_pikapro(monkeypatch)
    cfg = PPOConfig(model=dict(d_model=32, n_layers=1, n_heads=2, d_ff=64))
    tr = Trainer(cfg, device="cpu")
    try:
        ret = torch.tensor([-0.8, 0.0, 0.5, 0.95])
        tgt = tr._c51_target(ret)
        assert tgt.shape == (4, tr.net.cfg.n_atoms)
        assert torch.allclose(tgt.sum(-1), torch.ones(4), atol=1e-5)
        assert (tgt >= 0).all()
        exp = (tgt * tr.atoms[None, :]).sum(-1)
        assert torch.allclose(exp[:3], ret[:3], atol=0.02)
    finally:
        tr.close()


def test_trainer_update_muon_hl_gauss_ema_anchor(tmp_path, monkeypatch):
    _patch_no_pikapro(monkeypatch)
    torch.manual_seed(0)
    cfg = PPOConfig(
        n_envs=8, n_buffers=1, horizon=4, minibatch=16, epochs=1, bf16=False,
        optimizer="muon", c51_coef=0.5, hl_gauss_sigma=0.03, anchor_ema=0.9, anchor_every=1,
        model=dict(d_model=32, n_layers=1, n_heads=2, d_ff=64),
    )
    tr = Trainer(cfg, device="cpu")
    try:
        T, n = cfg.horizon, cfg.n_envs
        obs = torch.zeros(T, n, 2, tk.TOKENS, tk.TOKEN)
        obs[:, :, :, :6, 0] = 1.0
        obs[:, :, :, :12, tk.PRESENT] = 1.0
        obs[:, :, :, :6, tk.OWN] = 1.0
        obs[:, :, :, 0, tk.ACTIVE] = 1.0
        obs[:, :, :, 0, tk.SLOT] = 1.0
        obs[:, :, :, 1, tk.ACTIVE] = 1.0
        obs[:, :, :, 1, tk.SLOT + 1] = 1.0
        obs[:, :, :, 12, tk.TOKEN_KIND] = 1.0
        masks = torch.ones(T, n, 2, 2 * pol.SLOT + 360, dtype=torch.bool)
        masks[:, :, :, 2 * pol.SLOT :] = False
        mask1 = torch.ones(T, n, 2, pol.SLOT, dtype=torch.bool)
        act = torch.zeros(T, n, 2, 2, dtype=torch.long)
        buf = {
            "obs": obs,
            "masks": masks,
            "mask1": mask1,
            "act": act,
            "logp": torch.full((T, n, 2), -1.0),
            "value": torch.zeros(T, n, 2),
            "reward": torch.zeros(T, n, 2),
            "done": torch.zeros(T, n, dtype=torch.bool),
            "valid": torch.ones(T, n, 2, dtype=torch.bool),
            "learn": torch.ones(T, n, 2, dtype=torch.bool),
            "phi": torch.zeros(T + 1, n, 2),
            "reset": torch.zeros(T, n, dtype=torch.bool),
            "last_value": torch.zeros(n, 2),
        }
        buf["reward"][-1, :, 0] = 1.0
        buf["reward"][-1, :, 1] = -1.0
        buf["done"][-1, :] = True

        anchor_before = copy.deepcopy(tr.anchor.state_dict())
        tr.advantages(buf)
        tr.update(buf)

        assert tr.updates == 1
        assert np.isfinite(tr.metrics["loss_pi"])
        assert np.isfinite(tr.metrics["loss_v"])
        # First refresh: the anchor becomes an exact copy of the net (never an average with the random init).
        for k, v in tr.net.state_dict().items():
            assert torch.equal(tr.anchor.state_dict()[k], v)
        diffs = sum((tr.anchor.state_dict()[k] - anchor_before[k]).abs().sum().item() for k in anchor_before)
        assert diffs > 0.0
        # After that, the anchor trails the net by EMA: it moves, but not all the way.
        copied = copy.deepcopy(tr.anchor.state_dict())
        tr.advantages(buf)
        tr.update(buf)
        moved = sum((tr.anchor.state_dict()[k] - copied[k]).abs().sum().item() for k in copied)
        gap = sum((tr.anchor.state_dict()[k] - tr.net.state_dict()[k]).abs().sum().item() for k in copied)
        assert moved > 0.0 and gap > 0.0

        ckpt = tmp_path / "ckpt.pt"
        tr.save(ckpt)
        tr2 = Trainer(cfg, device="cpu")
        try:
            tr2.load(ckpt)
            for k in tr.net.state_dict():
                assert torch.equal(tr.net.state_dict()[k], tr2.net.state_dict()[k])
        finally:
            tr2.close()
    finally:
        tr.close()


def test_act_and_value_env_matches_separate():
    torch.manual_seed(0)
    net = VgcNet(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval()
    n = 4
    obs = np.zeros((n, 2, tk.SIZE), dtype=np.float32)
    obs_t = torch.as_tensor(obs).view(n, 2, tk.TOKENS, tk.TOKEN)
    obs_t[:, :, :6, 0] = 1.0
    obs_t[:, :, :12, tk.PRESENT] = 1.0
    obs_t[:, :, :6, tk.OWN] = 1.0
    obs_t[:, :, 0, tk.ACTIVE] = 1.0
    obs_t[:, :, 0, tk.SLOT] = 1.0
    obs_t[:, :, 1, tk.ACTIVE] = 1.0
    obs_t[:, :, 1, tk.SLOT + 1] = 1.0
    obs_t[:, :, 12, tk.TOKEN_KIND] = 1.0

    masks = np.ones((n, 2, 2 * pol.SLOT + 360), dtype=bool)
    masks[:, :, 2 * pol.SLOT :] = False
    min_sw = np.zeros((n, 2), dtype=np.int64)

    def pair_mask(m, ms, a0):
        return np.ones((n, 2, pol.SLOT), dtype=bool)

    rows = torch.arange(n * 2)
    crit = tk.critic_tokens_torch(obs_t).view(n * 2, tk.TOKENS, tk.TOKEN)
    with torch.no_grad():
        act1, logp1, mk1 = pol.act_env([(net, rows)], obs, masks, min_sw, pair_mask, torch.device("cpu"), greedy=True)
        v_sep, _ = net.value(crit)
        act2, logp2, mk2, v_fused = pol.act_and_value_env(
            [(net, rows)], obs, masks, min_sw, pair_mask, torch.device("cpu"), crit, greedy=True
        )
    assert np.array_equal(act1, act2)
    assert torch.allclose(logp1, logp2, atol=1e-6)
    assert torch.equal(mk1, mk2)
    assert torch.allclose(v_sep.view(n, 2), v_fused, atol=1e-6)


def test_ema_anchor_waits_for_first_refresh(monkeypatch):
    """With anchor_ema on, the anchor is untouched before `anchor_every` (the KL term is off then)."""
    _patch_no_pikapro(monkeypatch)
    cfg = PPOConfig(anchor_ema=0.99, anchor_every=100, model=dict(d_model=32, n_layers=1, n_heads=2, d_ff=64))
    tr = Trainer(cfg, device="cpu")
    try:
        assert tr.kl_coef() == 0.0
        assert isinstance(tr.opt, torch.optim.AdamW)  # Muon is opt-in
    finally:
        tr.close()


def test_fast_critic_fog_of_war_and_field_prefix():
    torch.manual_seed(0)
    net = VgcNet(ModelConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64)).eval()
    b = 4
    tokens = torch.zeros(b, tk.TOKENS, tk.TOKEN)
    tokens[:, :6, 0] = 1.0
    tokens[:, :12, tk.PRESENT] = 1.0
    tokens[:, :6, tk.OWN] = 1.0
    tokens[:, 0, tk.ACTIVE] = 1.0
    tokens[:, 0, tk.SLOT] = 1.0
    tokens[:, 1, tk.ACTIVE] = 1.0
    tokens[:, 1, tk.SLOT + 1] = 1.0
    tokens[:, 12, tk.TOKEN_KIND] = 1.0
    crit1 = tokens.clone()
    crit1[:, 6:12, tk.TRUTH] = 1.0
    crit2 = crit1.clone()
    crit2[:, 6:12, tk.MOVES] = 42.0
    crit2[:, 6:12, 52:58] = 0.5
    mask0 = torch.ones(b, 47, dtype=torch.bool)
    pmask = torch.ones(b, 360, dtype=torch.bool)
    with torch.no_grad():
        h1, g1, l0a, _, lpa = net(tokens, mask0, pmask)
        h2, g2, l0b, _, lpb = net(tokens, mask0, pmask)
        v1, _ = net.value_from_actor(h1, tokens, crit1)
        v2, _ = net.value_from_actor(h2, tokens, crit2)
    assert (l0a - l0b).abs().max().item() == 0.0
    assert (lpa - lpb).abs().max().item() == 0.0
    assert (v1 - v2).abs().max().item() > 0.0

    # Field token slots 0..7 reach the trunk cleanly via field_prefix.
    tok_f = tokens.clone()
    tok_f[:, 12, 3] = 1.0
    with torch.no_grad():
        _, gf1 = net.encode(tokens)
        _, gf2 = net.encode(tok_f)
    assert (gf1 - gf2).abs().max().item() > 0.0


def test_fast_critic_trainer_update_and_kl_skip(monkeypatch):
    _patch_no_pikapro(monkeypatch)
    torch.manual_seed(0)
    cfg = PPOConfig(
        n_envs=8, n_buffers=1, horizon=4, minibatch=16, epochs=1, bf16=False,
        fast_critic=True, optimizer="muon", anchor_every=10,
        model=dict(d_model=32, n_layers=2, n_heads=2, d_ff=64),
    )
    tr = Trainer(cfg, device="cpu")
    try:
        T, n = cfg.horizon, cfg.n_envs
        obs = torch.zeros(T, n, 2, tk.TOKENS, tk.TOKEN)
        obs[:, :, :, :6, 0] = 1.0
        obs[:, :, :, :12, tk.PRESENT] = 1.0
        obs[:, :, :, :6, tk.OWN] = 1.0
        obs[:, :, :, 0, tk.ACTIVE] = 1.0
        obs[:, :, :, 0, tk.SLOT] = 1.0
        obs[:, :, :, 1, tk.ACTIVE] = 1.0
        obs[:, :, :, 1, tk.SLOT + 1] = 1.0
        obs[:, :, :, 12, tk.TOKEN_KIND] = 1.0
        masks = torch.ones(T, n, 2, 2 * pol.SLOT + 360, dtype=torch.bool)
        masks[:, :, :, 2 * pol.SLOT :] = False
        buf = {
            "obs": obs, "masks": masks,
            "mask1": torch.ones(T, n, 2, pol.SLOT, dtype=torch.bool),
            "act": torch.zeros(T, n, 2, 2, dtype=torch.long),
            "logp": torch.full((T, n, 2), -1.0),
            "value": torch.zeros(T, n, 2),
            "reward": torch.zeros(T, n, 2),
            "done": torch.zeros(T, n, dtype=torch.bool),
            "valid": torch.ones(T, n, 2, dtype=torch.bool),
            "learn": torch.ones(T, n, 2, dtype=torch.bool),
            "phi": torch.zeros(T + 1, n, 2),
            "reset": torch.zeros(T, n, dtype=torch.bool),
            "last_value": torch.zeros(n, 2),
        }
        buf["reward"][-1, :, 0] = 1.0
        buf["done"][-1, :] = True
        tr.advantages(buf)
        tr.update(buf)
        assert tr.updates == 1
        assert tr.metrics["kl_anchor"] == 0.0
        assert np.isfinite(tr.metrics["loss_pi"]) and np.isfinite(tr.metrics["loss_v"])
    finally:
        tr.close()


def test_fast_critic_bootstrap_value_matches_rollout_value():
    """With fast_critic, `net.value` (used for the end-of-rollout bootstrap and in search)
    must be the same function the rollout and the update train, not a full trunk pass."""
    torch.manual_seed(0)
    net = VgcNet(ModelConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, fast_critic=True)).eval()
    n = 4
    obs = np.zeros((n, 2, tk.SIZE), dtype=np.float32)
    obs_t = torch.as_tensor(obs).view(n, 2, tk.TOKENS, tk.TOKEN)
    obs_t[:, :, :6, 0] = 1.0
    obs_t[:, :, :12, tk.PRESENT] = 1.0
    obs_t[:, :, :6, tk.OWN] = 1.0
    obs_t[:, :, 0, tk.ACTIVE] = 1.0
    obs_t[:, :, 0, tk.SLOT] = 1.0
    obs_t[:, :, 1, tk.ACTIVE] = 1.0
    obs_t[:, :, 1, tk.SLOT + 1] = 1.0
    obs_t[:, :, 6:12, 0] = 5.0
    obs_t[:, 1, 6:12, 0] = 7.0
    obs_t[:, :, 12, tk.TOKEN_KIND] = 1.0
    masks = np.ones((n, 2, 2 * pol.SLOT + 360), dtype=bool)
    masks[:, :, 2 * pol.SLOT :] = False
    min_sw = np.zeros((n, 2), dtype=np.int64)
    rows = torch.arange(n * 2)
    crit = tk.critic_tokens_torch(obs_t).view(n * 2, tk.TOKENS, tk.TOKEN)
    with torch.no_grad():
        _, _, _, v_roll = pol.act_and_value_env(
            [(net, rows)], obs, masks, min_sw, lambda m, ms, a0: np.ones((n, 2, pol.SLOT), dtype=bool),
            torch.device("cpu"), crit, greedy=True, fast_critic=True,
        )
        v_boot, _ = net.value(crit, obs_t.reshape(n * 2, tk.TOKENS, tk.TOKEN))
    assert torch.allclose(v_roll, v_boot.view(n, 2), atol=1e-6)
    try:
        net.value(crit)
        raise AssertionError("a fast-critic value without actor tokens must fail loudly")
    except ValueError:
        pass
