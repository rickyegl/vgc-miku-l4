"""Acting with a `VgcNet` on factored pikapro masks.

A decision is either a team preview (one of 360 orders) or a turn (slot 0,
then slot 1 given slot 0). Acting is two-stage because slot-1 legality
depends on the slot-0 choice: `stage1` runs the trunk, the value head and
the slot-0 / preview heads; the caller computes the slot-1 mask with the
environment's `pair_mask`; `stage2` samples slot 1.

Layout of a factored mask row (width 454): slot 0 [0, 47), slot 1
[47, 94), preview orders [94, 454).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import tokenizer as tk

SLOT = 47
PASS = SLOT - 1  # kind 2: no action for this slot
PREVIEW_OFF = 2 * SLOT


def split_masks(masks: torch.Tensor):
    """masks (B, 454) bool -> (is_preview (B,), mask0 (B,47), pmask (B,360)).

    Rows that do not use a head get one dummy legal entry so that every
    distribution is well defined (those rows are never trained on that head).
    """
    pmask = masks[:, PREVIEW_OFF:].clone()
    mask0 = masks[:, :SLOT].clone()
    preview = pmask.any(-1)
    mask0[~mask0.any(-1), PASS] = True
    pmask[~preview, 0] = True
    return preview, mask0, pmask


def fix_mask1(mask1: torch.Tensor) -> torch.Tensor:
    mask1 = mask1.clone()
    mask1[~mask1.any(-1), PASS] = True
    return mask1


@dataclass
class Stage1:
    h: torch.Tensor
    g: torch.Tensor
    l0: torch.Tensor
    av0: torch.Tensor
    lp: torch.Tensor
    preview: torch.Tensor
    a0: torch.Tensor  # slot-0 action, or preview order on preview rows
    logp: torch.Tensor  # log-prob of a0 (or of the preview order)
    tokens: torch.Tensor


def _sample(logits: torch.Tensor, greedy: bool):
    if greedy:
        return logits.argmax(-1)
    return torch.distributions.Categorical(logits=logits).sample()


def _stage1_from(net, h, g, tokens, masks, greedy: bool = False) -> Stage1:
    preview, mask0, pmask = split_masks(masks)
    l0, av0 = net.slot0_logits(h, g, tokens, mask0)
    lp = net.preview_logits(h, g, pmask)
    a_slot = _sample(l0, greedy)
    a_prev = _sample(lp, greedy)
    a0 = torch.where(preview, a_prev, a_slot)
    lp0 = torch.log_softmax(l0, -1).gather(-1, a_slot[:, None]).squeeze(-1)
    lpp = torch.log_softmax(lp, -1).gather(-1, a_prev[:, None]).squeeze(-1)
    return Stage1(h, g, l0, av0, lp, preview, a0, torch.where(preview, lpp, lp0), tokens)


@torch.no_grad()
def stage1(net, tokens: torch.Tensor, masks: torch.Tensor, greedy: bool = False) -> Stage1:
    h, g = net.encode(tokens)
    return _stage1_from(net, h, g, tokens, masks, greedy)


def a0_for_pair_mask(s1: Stage1) -> torch.Tensor:
    """Slot-0 actions in range for `pair_mask` (preview rows get PASS)."""
    return torch.where(s1.preview, torch.full_like(s1.a0, PASS), s1.a0)


@torch.no_grad()
def stage2(net, s1: Stage1, mask1: torch.Tensor, greedy: bool = False):
    """Returns actions (B, 2) int64 for the engine, total log-prob, mask1 used."""
    mask1 = fix_mask1(mask1)
    a0 = a0_for_pair_mask(s1)
    l1 = net.slot1_logits(s1.h, s1.g, s1.tokens, a0, s1.av0, mask1)
    a1 = _sample(l1, greedy)
    lp1 = torch.log_softmax(l1, -1).gather(-1, a1[:, None]).squeeze(-1)
    logp = s1.logp + torch.where(s1.preview, torch.zeros_like(lp1), lp1)
    act = torch.stack([s1.a0, torch.where(s1.preview, torch.full_like(a1, -1), a1)], -1)
    return act, logp, mask1


def act_env(nets_rows, obs: np.ndarray, masks: np.ndarray, min_switches: np.ndarray, pair_mask, device, greedy=False):
    """Act for selected (battle, player) rows with possibly different nets.

    `nets_rows`: list of (net, rows) with `rows` a LongTensor of flat indices
    into the (n*2) player rows. Returns actions (n, 2, 2) int64 numpy (rows not
    covered are 0) and per-row dict of training data on `device`.
    """
    n = obs.shape[0]
    obs_t = torch.as_tensor(obs, device=device).view(n * 2, tk.TOKENS, tk.TOKEN)
    masks_t = torch.as_tensor(masks, device=device).view(n * 2, -1)
    a0_all = torch.full((n * 2,), PASS, dtype=torch.long, device=device)
    s1s = []
    for net, rows in nets_rows:
        if rows.numel() == 0:
            s1s.append(None)
            continue
        s1 = stage1(net, obs_t[rows], masks_t[rows], greedy)
        a0_all[rows] = a0_for_pair_mask(s1)
        s1s.append(s1)
    m1 = pair_mask(masks, min_switches, a0_all.view(n, 2).cpu().numpy())
    m1_t = torch.as_tensor(m1, device=device).view(n * 2, -1)
    act = torch.zeros(n * 2, 2, dtype=torch.long, device=device)
    logp = torch.zeros(n * 2, device=device)
    mask1 = torch.zeros(n * 2, SLOT, dtype=torch.bool, device=device)
    for (net, rows), s1 in zip(nets_rows, s1s):
        if s1 is None:
            continue
        a, lp, mk = stage2(net, s1, m1_t[rows], greedy)
        act[rows], logp[rows], mask1[rows] = a, lp, mk
    return act.view(n, 2, 2).cpu().numpy(), logp.view(n, 2), mask1.view(n, 2, SLOT)


@torch.no_grad()
def act_and_value_env(nets_rows, obs: np.ndarray, masks: np.ndarray, min_switches: np.ndarray, pair_mask, device,
                      crit_learner: torch.Tensor, greedy: bool = False, fast_critic: bool = False):
    """Like `act_env`, but fuses the learner's actor + critic pass into one call."""
    n = obs.shape[0]
    obs_t = torch.as_tensor(obs, device=device).view(n * 2, tk.TOKENS, tk.TOKEN)
    masks_t = torch.as_tensor(masks, device=device).view(n * 2, -1)
    a0_all = torch.full((n * 2,), PASS, dtype=torch.long, device=device)
    values = torch.zeros(n * 2, device=device)
    s1s = []
    for i, (net, rows) in enumerate(nets_rows):
        if rows.numel() == 0:
            s1s.append(None)
            continue
        if i == 0:
            if fast_critic:
                tok_l = obs_t[rows]
                h_l, g_l = net.encode(tok_l)
                s1 = _stage1_from(net, h_l, g_l, tok_l, masks_t[rows], greedy)
                v_l, _ = net.value_from_actor(h_l, tok_l, crit_learner)
            else:
                m = rows.numel()
                h_all, g_all = net.encode(torch.cat([obs_t[rows], crit_learner], 0))
                s1 = _stage1_from(net, h_all[:m], g_all[:m], obs_t[rows], masks_t[rows], greedy)
                v_l, _ = net.value_from_g(g_all[m:])
            values[rows] = v_l.float()
        else:
            s1 = stage1(net, obs_t[rows], masks_t[rows], greedy)
        a0_all[rows] = a0_for_pair_mask(s1)
        s1s.append(s1)
    m1 = pair_mask(masks, min_switches, a0_all.view(n, 2).cpu().numpy())
    m1_t = torch.as_tensor(m1, device=device).view(n * 2, -1)
    act = torch.zeros(n * 2, 2, dtype=torch.long, device=device)
    logp = torch.zeros(n * 2, device=device)
    mask1 = torch.zeros(n * 2, SLOT, dtype=torch.bool, device=device)
    for (net, rows), s1 in zip(nets_rows, s1s):
        if s1 is None:
            continue
        a, lp, mk = stage2(net, s1, m1_t[rows], greedy)
        act[rows], logp[rows], mask1[rows] = a, lp, mk
    return act.view(n, 2, 2).cpu().numpy(), logp.view(n, 2), mask1.view(n, 2, SLOT), values.view(n, 2)


def evaluate_logp(net, tokens, masks, mask1, act):
    """Training-time re-evaluation of stored decisions.

    Returns log-prob (B,), entropy (B,), and the per-head logits for KL.
    """
    h, g = net.encode(tokens)
    return evaluate_logp_from(net, h, g, tokens, masks, mask1, act)


def evaluate_logp_from(net, h, g, tokens, masks, mask1, act):
    """`evaluate_logp` on an already-encoded batch (h, g = net.encode(tokens))."""
    preview, mask0, pmask = split_masks(masks)
    parts = net._action_parts(h, tokens)
    l0, av0 = net.slot0_logits(h, g, tokens, mask0, parts)
    lp = net.preview_logits(h, g, pmask)
    a0 = act[:, 0]
    a_slot = torch.where(preview, torch.full_like(a0, PASS), a0)
    a_prev = torch.where(preview, a0, torch.zeros_like(a0))
    a1 = act[:, 1].clamp_min(0)
    l1 = net.slot1_logits(h, g, tokens, a_slot, av0, fix_mask1(mask1), parts)
    ls0, ls1, lsp = (torch.log_softmax(x, -1) for x in (l0, l1, lp))
    lp_move = ls0.gather(-1, a_slot[:, None]).squeeze(-1) + ls1.gather(-1, a1[:, None]).squeeze(-1)
    lp_prev = lsp.gather(-1, a_prev[:, None]).squeeze(-1)
    logp = torch.where(preview, lp_prev, lp_move)

    def ent(ls):
        return -(ls.exp() * ls).sum(-1)

    entropy = torch.where(preview, ent(lsp), ent(ls0) + ent(ls1))
    return logp, entropy, (preview, ls0, ls1, lsp), (h, g)


def kl_to(anchor_heads, heads):
    """KL(current || anchor) of the factored policy; slot 1 at the stored slot-0 action."""
    preview, ls0, ls1, lsp = heads
    _, a0, a1, ap = anchor_heads

    def kl(p, q):
        return (p.exp() * (p - q)).sum(-1)

    return torch.where(preview, kl(lsp, ap), kl(ls0, a0) + kl(ls1, a1))
