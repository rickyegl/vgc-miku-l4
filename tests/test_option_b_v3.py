"""Tests for Option B (v3 architecture): multi-block fast critic, move_meta head, and --reset-opt."""
import torch

from vgc_ai import tokenizer as tk
from vgc_ai.model import ModelConfig, VgcNet
from vgc_ai.ppo_league import PPOConfig, Trainer


def _synthetic_obs(batch: int = 4, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    tok = torch.zeros(batch, tk.TOKENS, tk.TOKEN)
    for i in range(tk.ROWS):
        tok[:, i, tk.SPECIES] = i + 1
        tok[:, i, tk.ITEM] = i + 2
        tok[:, i, tk.ABILITY] = i + 3
        tok[:, i, tk.MOVES : tk.MOVES + 4] = torch.arange(1, 5) + i * 4
        tok[:, i, tk.PRESENT] = 1.0
        tok[:, i, tk.OWN] = 1.0
        tok[:, i, tk.HP] = 0.8
        tok[:, i, tk.TOKEN_KIND] = 0.0
        if i < 2:
            tok[:, i, tk.ACTIVE] = 1.0
            tok[:, i, tk.SLOT] = float(i)
    for j in range(tk.ROWS):
        idx = tk.ROWS + j
        tok[:, idx, tk.SPECIES] = j + 10
        tok[:, idx, tk.ITEM] = j + 11
        tok[:, idx, tk.ABILITY] = j + 12
        tok[:, idx, tk.MOVES : tk.MOVES + 4] = torch.arange(20, 24) + j * 4
        tok[:, idx, tk.PRESENT] = 1.0
        tok[:, idx, tk.OWN] = 0.0
        tok[:, idx, tk.HP] = 0.9
        tok[:, idx, tk.TOKEN_KIND] = 0.0
        if j < 2:
            tok[:, idx, tk.ACTIVE] = 1.0
            tok[:, idx, tk.SLOT] = float(j)
    tok[:, 2 * tk.ROWS, tk.PRESENT] = 1.0
    tok[:, 2 * tk.ROWS, tk.TOKEN_KIND] = 1.0
    tok[:, : 2 * tk.ROWS, 12:30] = torch.randn(batch, 2 * tk.ROWS, 18, generator=g) * 0.2
    mask0 = torch.ones(batch, 47, dtype=torch.bool)
    pmask = torch.ones(batch, 360, dtype=torch.bool)
    return tok, mask0, pmask


def test_v3_param_count_under_gate():
    base = VgcNet(ModelConfig(mt_rank=64, fast_critic=True))
    v3 = VgcNet(ModelConfig(mt_rank=64, fast_critic=True, fast_critic_layers=2, move_meta=True))
    base_p = base.num_params()
    v3_p = v3.num_params()
    assert v3_p - base_p == 19 * 16 + 4 * 8 + (16 + 8 + 3) * v3.cfg.d_model
    assert 8_000_000 <= v3_p <= 10_500_000, f"v3 param count {v3_p:,} out of L4 gate"


def test_v3_fog_of_war_isolation_exact_zero():
    cfg = ModelConfig(d_model=64, n_layers=4, n_heads=4, kv_heads=2, d_ff=128,
                      mt_rank=16, fast_critic=True, fast_critic_layers=2, move_meta=True)
    net = VgcNet(cfg).eval()
    actor_tok, mask0, pmask = _synthetic_obs(batch=3, seed=7)
    critic_a = actor_tok.clone()
    critic_b = actor_tok.clone()
    critic_a[:, tk.ROWS : 2 * tk.ROWS, tk.TRUTH] = 1.0
    critic_b[:, tk.ROWS : 2 * tk.ROWS, tk.TRUTH] = 1.0
    critic_b[:, tk.ROWS + 2 : 2 * tk.ROWS, tk.SPECIES] = 99
    critic_b[:, tk.ROWS + 2 : 2 * tk.ROWS, tk.HP] = 0.1

    with torch.no_grad():
        ha, _, l0a, _, lpa = net(actor_tok, mask0, pmask)
        va, _ = net.value_from_actor(ha, actor_tok, critic_a)
        hb, _, l0b, _, lpb = net(actor_tok, mask0, pmask)
        vb, _ = net.value_from_actor(hb, actor_tok, critic_b)
    assert (l0a - l0b).abs().max().item() == 0.0
    assert (lpa - lpb).abs().max().item() == 0.0
    assert (va - vb).abs().max().item() > 0.0


def test_v3_warm_start_from_192m_zero_logit_delta():
    cfg_old = ModelConfig(d_model=64, n_layers=4, n_heads=4, kv_heads=2, d_ff=128,
                          mt_rank=16, fast_critic=True, fast_critic_layers=1, move_meta=False)
    cfg_v3 = ModelConfig(d_model=64, n_layers=4, n_heads=4, kv_heads=2, d_ff=128,
                         mt_rank=16, fast_critic=True, fast_critic_layers=2, move_meta=True)
    old_net = VgcNet(cfg_old).eval()
    v3_net = VgcNet(cfg_v3).eval()
    old_net.idx_move[:4] = torch.arange(4)
    v3_net.idx_move[:4] = torch.arange(4)
    v3_net.load_state_dict(old_net.state_dict())

    tok, mask0, pmask = _synthetic_obs(batch=4, seed=11)
    # Populate move_meta slots on tok: zero-init a_move_meta must still give exact 0.0 logit delta
    tok[:, : tk.ROWS, tk.MOVE_TYPE : tk.MOVE_TYPE + 4] = 5.0
    tok[:, : tk.ROWS, tk.MOVE_CAT : tk.MOVE_CAT + 4] = 2.0
    tok[:, : tk.ROWS, tk.MOVE_ACC : tk.MOVE_ACC + 4] = 0.85
    tok[:, : tk.ROWS, tk.MOVE_SPREAD : tk.MOVE_SPREAD + 4] = 1.0
    tok[:, : tk.ROWS, tk.MOVE_SELF_ALLY : tk.MOVE_SELF_ALLY + 4] = 0.0

    with torch.no_grad():
        _, _, l0_old, _, lp_old = old_net(tok, mask0, pmask)
        _, _, l0_v3, _, lp_v3 = v3_net(tok, mask0, pmask)
    assert (l0_old - l0_v3).abs().max().item() == 0.0
    assert (lp_old - lp_v3).abs().max().item() == 0.0


def test_move_meta_affects_logits_and_gets_gradients():
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, kv_heads=2, d_ff=128,
                      mt_rank=16, fast_critic=True, fast_critic_layers=2, move_meta=True)
    net = VgcNet(cfg)
    # Map actions 0..3 to move slots 0..3 (pikapro-free equivalent of load_action_table())
    net.idx_move[:4] = torch.arange(4)
    tok_a, mask0, pmask = _synthetic_obs(batch=2, seed=19)
    tok_b = tok_a.clone()
    tok_a[:, :2, tk.MOVE_TYPE : tk.MOVE_TYPE + 4] = 1.0
    tok_a[:, :2, tk.MOVE_CAT : tk.MOVE_CAT + 4] = 1.0
    tok_a[:, :2, tk.MOVE_ACC : tk.MOVE_ACC + 4] = 1.0
    tok_b[:, :2, tk.MOVE_TYPE : tk.MOVE_TYPE + 4] = 10.0
    tok_b[:, :2, tk.MOVE_CAT : tk.MOVE_CAT + 4] = 3.0
    tok_b[:, :2, tk.MOVE_SPREAD : tk.MOVE_SPREAD + 4] = 1.0

    h, _, l0, _, _ = net(tok_b, mask0, pmask)
    val, _ = net.value_from_actor(h, tok_b, tok_b)
    loss = l0.pow(2).mean() + val.pow(2).mean()
    loss.backward()
    assert net.a_move_meta.weight.grad is not None
    assert net.a_move_meta.weight.grad.abs().sum().item() > 0.0

    with torch.no_grad():
        net.a_move_meta.weight.fill_(0.05)
        _, _, la, _, _ = net(tok_a, mask0, pmask)
        _, _, lb, _, _ = net(tok_b, mask0, pmask)
    assert (la - lb).abs().max().item() > 1e-4


def test_trainer_load_reset_opt(tmp_path, monkeypatch):
    # Allow pikapro-free testing of Trainer.save / Trainer.load(..., load_opt=False)
    monkeypatch.setattr(ModelConfig, "from_engine", staticmethod(lambda **kw: ModelConfig(**kw)))
    monkeypatch.setattr(VgcNet, "load_action_table", lambda self: self)

    m1 = dict(d_model=32, n_layers=2, n_heads=2, kv_heads=1, d_ff=64,
              mt_rank=8, fast_critic_layers=1, move_meta=False)
    tr1 = Trainer(PPOConfig(model=m1, n_envs=2, horizon=4, fast_critic=True, bf16=False), device="cpu")
    tok, mask0, pmask = _synthetic_obs(batch=2, seed=3)
    h, _, l0, _, _ = tr1.net(tok, mask0, pmask)
    val, _ = tr1.net.value_from_actor(h, tok, tok)
    (l0.pow(2).mean() + val.pow(2).mean()).backward()
    tr1.opt.step()
    tr1.opt.zero_grad()
    tr1.env_steps = 12345
    tr1.updates = 7
    ckpt = tmp_path / "ckpt.pt"
    tr1.save(ckpt)

    m_v3 = dict(d_model=32, n_layers=2, n_heads=2, kv_heads=1, d_ff=64,
                mt_rank=8, fast_critic_layers=2, move_meta=True)
    tr2 = Trainer(PPOConfig(model=m_v3, n_envs=2, horizon=4, fast_critic=True, bf16=False), device="cpu")
    tr2.load(ckpt, load_opt=False)
    assert tr2.env_steps == 12345
    assert tr2.updates == 7
    assert len(tr2.opt.state) == 0
    for k, v in tr1.net.state_dict().items():
        assert torch.equal(tr2.net.state_dict()[k], v)


def test_move_meta_slots_do_not_reach_float_projection():
    """A checkpoint's logits and value must not move when the engine fills slots 103..123."""
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, kv_heads=2, d_ff=128, mt_rank=16, fast_critic=True)
    net = VgcNet(cfg).eval()
    tok, mask0, pmask = _synthetic_obs(batch=3, seed=23)
    filled = tok.clone()
    filled[:, : 2 * tk.ROWS, tk.MOVE_TYPE : tk.MOVE_SELF_ALLY + 4] = 7.0
    with torch.no_grad():
        h0, _, l0, _, lp0 = net(tok, mask0, pmask)
        h1, _, l1, _, lp1 = net(filled, mask0, pmask)
        v0, _ = net.value_from_actor(h0, tok, tok)
        v1, _ = net.value_from_actor(h1, filled, filled)
    assert (l0 - l1).abs().max().item() == 0.0
    assert (lp0 - lp1).abs().max().item() == 0.0
    assert (v0 - v1).abs().max().item() == 0.0
