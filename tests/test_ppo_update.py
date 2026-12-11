"""The faster PPO update (anchor once per rollout, fused actor+critic
encode, micro-batches) gives the same parameters as the plain update."""

import copy

import torch

from vgc_ai.ppo_league import PPOConfig, Trainer


def _cfg(**kw):
    base = dict(n_envs=32, n_buffers=1, horizon=8, minibatch=128, epochs=2, bf16=False, kl_alpha=0.1,
                model=dict(d_model=32, n_layers=1, n_heads=2, d_ff=64), seed=3)
    base.update(kw)
    return PPOConfig(**base)


def _params_after_update(tr, buf, state, opt_state, anchor_state, **flags):
    tr.net.load_state_dict(state)
    tr.anchor.load_state_dict(anchor_state)
    tr.opt.load_state_dict(opt_state)
    for k, v in flags.items():
        setattr(tr.cfg, k, v)
    torch.manual_seed(0)
    tr.update(buf)
    return {k: v.detach().clone() for k, v in tr.net.state_dict().items()}, dict(tr.metrics)


def test_fast_update_matches_plain():
    tr = Trainer(_cfg(), device="cpu")
    try:
        buf = tr.collect()
        tr.advantages(buf)
        # Make the anchor differ from the net so the KL term is non-zero.
        with torch.no_grad():
            for p in tr.anchor.parameters():
                p.add_(0.01 * torch.randn_like(p))
        state = copy.deepcopy(tr.net.state_dict())
        anchor_state = copy.deepcopy(tr.anchor.state_dict())
        opt_state = copy.deepcopy(tr.opt.state_dict())
        tr.updates = tr.cfg.anchor_every  # past the first anchor refresh, so the KL term is on
        updates = tr.updates
        plain, m_plain = _params_after_update(tr, buf, state, opt_state, anchor_state,
                                              anchor_once=False, fused_encode=False, micro_batch=0)
        tr.updates = updates
        fast, m_fast = _params_after_update(tr, buf, state, opt_state, anchor_state,
                                            anchor_once=True, fused_encode=True, micro_batch=32)
        assert m_plain["kl_anchor"] > 0
        for k in plain:
            assert torch.allclose(plain[k], fast[k], atol=2e-5, rtol=1e-4), k
        for k in ("loss_pi", "loss_v", "entropy", "kl_anchor", "clipfrac"):
            assert abs(m_plain[k] - m_fast[k]) < 1e-4, k
    finally:
        tr.close()


def test_kl_magnet_off_until_first_anchor_refresh():
    tr = Trainer(_cfg(anchor_every=5), device="cpu")
    try:
        assert tr.kl_coef() == 0.0
        tr.updates = 5
        assert tr.kl_coef() == tr.cfg.kl_alpha
    finally:
        tr.close()
