"""Tests for the fixes from the review of main: field-token floats, the skipped anchor pass,
loading checkpoints from before field_prefix, and team pools given as a path."""

import torch

from vgc_ai import policy as pol
from vgc_ai import tokenizer as tk
from vgc_ai.model import ModelConfig, VgcNet
from vgc_ai.ppo_league import PPOConfig, Trainer

from test_modern_math import _patch_no_pikapro

SMALL = dict(d_model=32, n_layers=1, n_heads=2, d_ff=64)


def _tokens(b=2):
    t = torch.zeros(b, tk.TOKENS, tk.TOKEN)
    t[:, :6, 0] = 1.0
    t[:, :12, tk.PRESENT] = 1.0
    t[:, :6, tk.OWN] = 1.0
    t[:, 12, tk.TOKEN_KIND] = 1.0
    return t


def test_field_token_floats_are_not_read_as_ids(monkeypatch):
    _patch_no_pikapro(monkeypatch)
    torch.manual_seed(0)
    net = VgcNet(ModelConfig(**SMALL)).eval()
    a, b = _tokens(), _tokens()
    # Field slots 0..6 hold floats (weather turns, terrain, ...). As ids, 0.4 and 0.0 would both be row 0
    # and 3.0 would be species 3; through field_prefix they are three different, continuous inputs.
    a[:, 12, 0], b[:, 12, 0] = 0.4, 0.0
    with torch.no_grad():
        xa, _ = net._embed_tokens(a, net.rows_arange)
        xb, _ = net._embed_tokens(b, net.rows_arange)
        assert not torch.allclose(xa[:, 12], xb[:, 12])
        net.field_prefix.weight.zero_()
        net.field_prefix.bias.zero_()
        a[:, 12, 0] = 3.0  # would have pulled in the species-3 embedding before the fix
        xa, _ = net._embed_tokens(a, net.rows_arange)
        xb, _ = net._embed_tokens(b, net.rows_arange)
        assert torch.allclose(xa[:, 12], xb[:, 12])


def test_checkpoint_without_field_prefix_loads(monkeypatch):
    _patch_no_pikapro(monkeypatch)
    net = VgcNet(ModelConfig(**SMALL))
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith("field_prefix.")}
    net2 = VgcNet(ModelConfig(**SMALL))
    net2.load_state_dict(sd)
    assert net2.field_prefix.weight.abs().sum().item() == 0.0
    assert net2.field_prefix.bias.abs().sum().item() == 0.0


def test_no_anchor_pass_while_kl_is_off(monkeypatch):
    _patch_no_pikapro(monkeypatch)
    torch.manual_seed(0)
    cfg = PPOConfig(n_envs=8, n_buffers=1, horizon=4, minibatch=16, epochs=1, bf16=False,
                    anchor_every=100, model=SMALL)
    tr = Trainer(cfg, device="cpu")
    try:
        assert tr.kl_coef() == 0.0
        calls = []
        real = pol.evaluate_logp

        def spy(net, *a, **k):
            if net is tr.anchor:
                calls.append(1)
            return real(net, *a, **k)

        monkeypatch.setattr(pol, "evaluate_logp", spy)
        T, n = cfg.horizon, cfg.n_envs
        obs = _tokens(T * n * 2).view(T, n, 2, tk.TOKENS, tk.TOKEN)
        obs[..., 0, tk.ACTIVE] = 1.0
        obs[..., 0, tk.SLOT] = 1.0
        obs[..., 1, tk.ACTIVE] = 1.0
        obs[..., 1, tk.SLOT + 1] = 1.0
        masks = torch.ones(T, n, 2, 2 * pol.SLOT + 360, dtype=torch.bool)
        masks[..., 2 * pol.SLOT:] = False
        buf = {
            "obs": obs, "masks": masks, "mask1": torch.ones(T, n, 2, pol.SLOT, dtype=torch.bool),
            "act": torch.zeros(T, n, 2, 2, dtype=torch.long), "logp": torch.full((T, n, 2), -1.0),
            "value": torch.zeros(T, n, 2), "reward": torch.zeros(T, n, 2),
            "done": torch.zeros(T, n, dtype=torch.bool), "valid": torch.ones(T, n, 2, dtype=torch.bool),
            "learn": torch.ones(T, n, 2, dtype=torch.bool), "phi": torch.zeros(T + 1, n, 2),
            "reset": torch.zeros(T, n, dtype=torch.bool), "last_value": torch.zeros(n, 2),
        }
        buf["reward"][-1, :, 0], buf["reward"][-1, :, 1] = 1.0, -1.0
        buf["done"][-1] = True
        tr.advantages(buf)
        tr.update(buf)
        assert tr.updates == 1 and calls == []
        assert tr.metrics["kl_anchor"] == 0.0
    finally:
        tr.close()
