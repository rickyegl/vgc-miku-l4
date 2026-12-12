"""The low-rank move x target term: loads old checkpoints with unchanged logits, learns, and
lets the preferred target depend on the move (the additive head cannot)."""

import pytest
import torch

pytest.importorskip("pikapro")

from vgc_ai.model import ModelConfig, VgcNet

SMALL = dict(d_model=64, n_layers=2, n_heads=4, d_ff=128)


def _tokens(b=8):
    torch.manual_seed(1)
    t = torch.zeros(b, 13, 128)
    t[:, :12, 0] = torch.randint(1, 100, (b, 12)).float()
    t[:, :6, 1:5] = torch.randint(2, 200, (b, 6, 4)).float()  # move ids
    t[:, :12, 7] = 1.0
    t[:, :6, 8] = 1.0
    t[:, 0, 9] = 1.0
    t[:, 0, 44] = 1.0
    t[:, 1, 9] = 1.0
    t[:, 1, 45] = 1.0
    t[:, 6, 9] = 1.0
    t[:, 6, 44] = 1.0
    t[:, 7, 9] = 1.0
    t[:, 7, 45] = 1.0
    t[:, 12, 127] = 1.0
    return t


def _logits(m, t):
    b = t.shape[0]
    h, g, l0, av0, lp = m(t, torch.ones(b, 47, dtype=torch.bool), torch.ones(b, 360, dtype=torch.bool))
    l1 = m.slot1_logits(h, g, t, l0.argmax(-1), av0, torch.ones(b, 47, dtype=torch.bool))
    return l0, l1


def test_old_checkpoint_loads_with_identical_logits():
    torch.manual_seed(0)
    old = VgcNet(ModelConfig.from_engine(**SMALL)).eval()
    new = VgcNet(ModelConfig.from_engine(mt_rank=8, **SMALL)).eval()
    new.load_state_dict(old.state_dict())
    t = _tokens()
    with torch.no_grad():
        a0, a1 = _logits(old, t)
        b0, b1 = _logits(new, t)
    assert torch.equal(a0, b0) and torch.equal(a1, b1)
    # New parameters come last, so an old optimizer state indexed by parameter order still lines up.
    names = [n for n, _ in new.named_parameters()]
    assert names[-3:] == ["mt_move.weight", "mt_target.weight", "mt_query.weight"]
    assert names[:-3] == [n for n, _ in old.named_parameters()]


def test_interaction_gets_gradient_and_changes_logits():
    torch.manual_seed(0)
    m = VgcNet(ModelConfig.from_engine(mt_rank=8, **SMALL))
    t = _tokens()
    l0, l1 = _logits(m, t)
    (l0.logsumexp(-1).mean() + l0[:, :8].mean()).backward()
    assert m.mt_query.weight.grad is not None and m.mt_query.weight.grad.abs().sum() > 0
    with torch.no_grad():
        m.mt_query.weight.normal_(0, 0.5)
        m2 = VgcNet(ModelConfig.from_engine(mt_rank=8, **SMALL))
        m2.load_state_dict(m.state_dict())
        m2.mt_query.weight.zero_()
        assert not torch.allclose(_logits(m, t)[0], _logits(m2, t)[0])


def _target_gap(m, t):
    """logit(move, foe 1) - logit(move, foe 2) for each of the 4 moves (no gimmick): (B, 4)."""
    with torch.no_grad():
        l0, _ = _logits(m, t)
    out = []
    for mv in range(4):
        a1 = [a for a in range(47) if m.idx_move[a] == mv and m.idx_target[a] == 1 and m.idx_static[a] == 0][0]
        a2 = [a for a in range(47) if m.idx_move[a] == mv and m.idx_target[a] == 2 and m.idx_static[a] == 0][0]
        out.append(l0[:, a1] - l0[:, a2])
    return torch.stack(out, 1)


def test_target_preference_can_depend_on_the_move():
    """The additive head scores (move i, target j) as f(i) + g(j), so the gap between two targets is
    the same for every move. With the interaction it varies by move."""
    torch.manual_seed(0)
    t = _tokens(16)
    old = VgcNet(ModelConfig.from_engine(**SMALL)).eval()
    gap = _target_gap(old, t)
    assert (gap - gap[:, :1]).abs().max() < 1e-5
    new = VgcNet(ModelConfig.from_engine(mt_rank=8, **SMALL)).eval()
    new.load_state_dict(old.state_dict())
    with torch.no_grad():
        for w in (new.mt_move.weight, new.mt_target.weight, new.mt_query.weight):
            w.normal_(0, 1.0)
    gap = _target_gap(new, t)
    assert (gap - gap[:, :1]).abs().max() > 100 * (_target_gap(old, t) - _target_gap(old, t)[:, :1]).abs().max() + 1e-4
