"""The policy on a single `pikapro.Battle` (search, local matches).

Training uses `VecEnv(switch_by="row")`: a switch action names an
observation row, which is the Pokemon's registration index. A `Battle`
names switches by current team position. This module converts masks and
actions between the two, so that the same network acts identically in
both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import policy as pol
from . import tokenizer as tk

SLOT = pol.SLOT
SWITCH_BASE = 40  # Champions doubles: 4 moves x 2 gimmicks x 5 targets


def _autocast(device, enabled: bool):
    dev = torch.device(device)
    if dev.type == "cuda" and enabled:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@dataclass
class Decision:
    kind: str  # "preview", "move" (also forced switches) or "wait"
    mask0: np.ndarray | None = None  # (47,) row space
    joint: np.ndarray | None = None  # (47, 47) row space: joint[a0, a1] legal
    pmask: np.ndarray | None = None  # (360,)
    pos_of_row: dict | None = None


def rows_to_positions(battle, side: int) -> dict[int, int]:
    team = battle.state().sides[side].team
    return {int(m.id): p for p, m in enumerate(team)}


def _row_perm(pos_of_row: dict[int, int]) -> np.ndarray:
    """Index array mapping a row-space slot action to its position-space index (-1 = none)."""
    perm = np.arange(SLOT)
    for r in range(6):
        perm[SWITCH_BASE + r] = SWITCH_BASE + pos_of_row[r] if r in pos_of_row else -1
    return perm


def decision(battle, side: int) -> Decision:
    kind = str(battle.request_kind(side)).lower()
    if "preview" in kind:
        space = battle.space
        m = np.asarray(battle.action_mask(side), dtype=bool)
        return Decision("preview", pmask=m[space.joint_size :])
    if "wait" in kind or battle.over:
        return Decision("wait")
    pos_of_row = rows_to_positions(battle, side)
    perm = _row_perm(pos_of_row)
    ok = perm >= 0
    m = np.asarray(battle.action_mask(side), dtype=bool)
    space = battle.space
    joint_pos = m[: space.joint_size].reshape(SLOT, SLOT)
    joint = np.zeros((SLOT, SLOT), dtype=bool)
    joint[np.ix_(ok, ok)] = joint_pos[np.ix_(perm[ok], perm[ok])]
    mask0 = joint.any(1)
    return Decision("move", mask0=mask0, joint=joint, pos_of_row=pos_of_row)


def choice_index(battle, d: Decision, a0: int, a1: int) -> int:
    """Engine choice index of a row-space action pair (or a preview order a0)."""
    space = battle.space
    if d.kind == "preview":
        return space.joint_size + int(a0)
    perm = _row_perm(d.pos_of_row)
    return int(perm[a0]) * SLOT + int(perm[a1])


def factored_row(d: Decision) -> np.ndarray:
    """A VecEnv-style mask row (454) for the network's first stage."""
    row = np.zeros(2 * SLOT + 360, dtype=bool)
    if d.kind == "preview":
        row[2 * SLOT :] = d.pmask
    elif d.kind == "move":
        row[:SLOT] = d.mask0
    return row


def _pairs_from_stage1(net, d: Decision, h, g, l0, av0, lp, t, top: int, device):
    if d.kind == "preview":
        p = torch.softmax(lp[0].float(), -1)
        k = min(top, int(d.pmask.sum()))
        pr, idx = p.topk(k)
        return [(int(i), -1) for i in idx], (pr / pr.sum()).cpu().numpy()
    p0 = torch.softmax(l0[0].float(), -1)
    cand0 = torch.nonzero(p0 > 0).squeeze(-1)
    cand0 = cand0[p0[cand0].argsort(descending=True)][: max(top, 4)]
    n = cand0.numel()
    mask1 = torch.as_tensor(d.joint, device=device)[cand0]
    l1 = net.slot1_logits(
        h.expand(n, -1, -1), g.expand(n, -1), t.expand(n, -1, -1), cand0, av0.expand(n, -1, -1), pol.fix_mask1(mask1)
    )
    p1 = torch.softmax(l1.float(), -1) * mask1  # an illegal pair gets 0
    flat = (p0[cand0, None] * p1).flatten()
    k = min(top, int((flat > 0).sum()))
    pr, idx = flat.topk(k)
    return [(int(cand0[i // SLOT]), int(i % SLOT)) for i in idx], (pr / pr.sum()).cpu().numpy()


@torch.no_grad()
def policy_pairs(net, d: Decision, tokens, top: int = 8, device="cpu", bf16: bool = False):
    """The policy's `top` most likely legal row-space actions for a decision.

    Returns ([(a0, a1)], probs): at team preview a0 is the order index and
    a1 is -1. Enumerates slot 0 x slot 1 with the autoregressive head
    (slot-1 logits for each candidate slot-0 action), so probabilities are
    exact.
    """
    t = torch.as_tensor(np.asarray(tokens, dtype=np.float32), device=device).view(1, tk.TOKENS, tk.TOKEN)
    masks = torch.as_tensor(factored_row(d), device=device)[None]
    preview, mask0, pmask = pol.split_masks(masks)
    with _autocast(device, bf16):
        h, g, l0, av0, lp = net(t, mask0, pmask)
        return _pairs_from_stage1(net, d, h, g, l0, av0, lp, t, top, device)


@torch.no_grad()
def policy_pairs_batch(net, decisions: list[Decision], tokens_list, top: int = 8, device="cpu", bf16: bool = False):
    """Batched `policy_pairs`: runs one `net.encode` over all decisions."""
    if not decisions:
        return []
    t = torch.as_tensor(np.asarray(tokens_list, dtype=np.float32), device=device).view(len(decisions), tk.TOKENS, tk.TOKEN)
    masks = torch.as_tensor(np.stack([factored_row(d) for d in decisions]), device=device)
    _, mask0, pmask = pol.split_masks(masks)
    out = []
    with _autocast(device, bf16):
        h, g, l0, av0, lp = net(t, mask0, pmask)
        for i, d in enumerate(decisions):
            out.append(
                _pairs_from_stage1(
                    net, d, h[i : i + 1], g[i : i + 1], l0[i : i + 1], av0[i : i + 1], lp[i : i + 1], t[i : i + 1], top, device
                )
            )
    return out


@torch.no_grad()
def joint_candidates(net, battle, side: int, top: int = 8, device="cpu", tokens=None, bf16: bool = False):
    """The policy's `top` most likely legal joint actions, as (choice indices, probs, d)."""
    d = decision(battle, side)
    if d.kind == "wait":
        return [], np.zeros(0), d
    if tokens is None:
        tokens = battle.encode_tokens(side)
    pairs, probs = policy_pairs(net, d, tokens, top, device, bf16=bf16)
    return [choice_index(battle, d, a0, max(a1, 0)) for a0, a1 in pairs], probs, d


@torch.no_grad()
def joint_candidates_batch(net, battles, sides, top: int = 8, device="cpu", bf16: bool = False):
    """Batched `joint_candidates` across multiple `(battle, side)` pairs."""
    decisions = [decision(b, s) for b, s in zip(battles, sides)]
    active = [i for i, d in enumerate(decisions) if d.kind != "wait"]
    results = [([], np.zeros(0), d) for d in decisions]
    if not active:
        return results
    toks = [battles[i].encode_tokens(sides[i]) for i in active]
    batch_out = policy_pairs_batch(net, [decisions[i] for i in active], toks, top=top, device=device, bf16=bf16)
    for i, (pairs, probs) in zip(active, batch_out):
        d = decisions[i]
        choices = [choice_index(battles[i], d, a0, max(a1, 0)) for a0, a1 in pairs]
        results[i] = (choices, probs, d)
    return results


@torch.no_grad()
def act(net, battle, side: int, greedy: bool = False, device="cpu", rng=None, bf16: bool = False) -> int | None:
    """One choice index for `side` from the raw policy (None when it waits)."""
    choices, probs, d = joint_candidates(net, battle, side, top=SLOT * SLOT, device=device, bf16=bf16)
    if not choices:
        return None
    if greedy:
        return choices[int(np.argmax(probs))]
    rng = rng or np.random.default_rng()
    return choices[int(rng.choice(len(choices), p=probs))]


@torch.no_grad()
def act_greedy_batch(net, battles, sides, device="cpu", bf16: bool = False) -> list[int | None]:
    """Batched greedy action selection for forced decisions during search."""
    if not battles:
        return []
    res = joint_candidates_batch(net, battles, sides, top=SLOT * SLOT, device=device, bf16=bf16)
    return [choices[int(np.argmax(probs))] if choices else None for choices, probs, _ in res]
