"""The engine fills slots 103..123 with move facts; the model's generic float projection must ignore them."""
import torch

from vgc_ai import tokenizer as tk
from vgc_ai.model import ModelConfig, VgcNet


def test_move_meta_slots_do_not_reach_float_projection():
    torch.manual_seed(0)
    net = VgcNet(ModelConfig(d_model=64, n_layers=2, n_heads=4, kv_heads=2, d_ff=128, mt_rank=16, fast_critic=True)).eval()
    tok = torch.zeros(3, tk.TOKENS, tk.TOKEN)
    tok[:, : 2 * tk.ROWS, tk.SPECIES] = torch.arange(1, 13).float()
    tok[:, : 2 * tk.ROWS, tk.PRESENT] = 1.0
    tok[:, : tk.ROWS, tk.OWN] = 1.0
    tok[:, : 2 * tk.ROWS, tk.HP] = 0.8
    tok[:, 2 * tk.ROWS, tk.TOKEN_KIND] = 1.0
    filled = tok.clone()
    filled[:, : 2 * tk.ROWS, tk.MOVE_TYPE : tk.MOVE_SELF_ALLY + 4] = 7.0
    with torch.no_grad():
        h0, g0 = net.encode(tok)
        h1, g1 = net.encode(filled)
    assert (h0 - h1).abs().max().item() == 0.0
    assert (g0 - g1).abs().max().item() == 0.0
