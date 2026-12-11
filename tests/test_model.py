import pytest
import torch

pytest.importorskip("pikapro")

from vgc_ai.model import ModelConfig, VgcNet


def test_param_budget():
    n = VgcNet(ModelConfig.from_engine()).num_params()
    assert 8_000_000 <= n <= 10_500_000, n


def test_forward_backward_bf16_small_batch():
    torch.manual_seed(0)
    m = VgcNet(ModelConfig.from_engine(d_model=64, n_layers=2, n_heads=4, d_ff=128)).load_action_table()
    b = 8
    tokens = torch.zeros(b, 13, 128)
    tokens[:, :6, 0] = torch.randint(1, 100, (b, 6)).float()
    tokens[:, :12, 7] = 1.0
    tokens[:, :6, 8] = 1.0
    tokens[:, 0, 9] = 1.0
    tokens[:, 0, 44] = 1.0
    tokens[:, 1, 9] = 1.0
    tokens[:, 1, 45] = 1.0
    tokens[:, 12, 127] = 1.0
    mask0 = torch.ones(b, 47, dtype=torch.bool)
    pmask = torch.ones(b, 360, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h, g, l0, av0, lp = m(tokens, mask0, pmask)
        a0 = l0.argmax(-1)
        l1 = m.slot1_logits(h, g, tokens, a0, av0, mask0)
        v, dist = m.value(tokens)
        loss = l0.logsumexp(-1).mean() + l1.logsumexp(-1).mean() + lp.logsumexp(-1).mean() + v.float().mean()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert any(gr is not None and gr.abs().sum() > 0 for gr in grads)
