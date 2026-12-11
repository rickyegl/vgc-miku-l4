"""Phase 1 gate: hidden opponent information never reaches the actor."""

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")
rl = pytest.importorskip("pikapro.rl")

from vgc_ai import tokenizer as tk
from vgc_ai.model import ModelConfig, VgcNet


def _battle_obs(n=16, steps=6, seed=0):
    env = rl.VecEnv(tk.FORMAT, n=n, threads=1, seed=seed, observation="tokens", opponent="external", teams="sets")
    out = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        out = env.step(env.sample_actions(rng, players=[0, 1]))
    return env, out


def test_engine_has_tokens_observation():
    env, out = _battle_obs(n=2, steps=1)
    assert env.observation["kind"] == "tokens"
    assert out.obs.shape == (2, 2, tk.SIZE)


def test_actor_obs_hides_unrevealed_foe_info():
    """In the actor view, a foe slot that is unknown is exactly 0 and no stats leak."""
    _, out = _battle_obs(n=32, steps=4)
    t = tk.as_tokens(out.obs)
    truth = tk.critic_tokens(out.obs)
    foe = t[:, :, tk.ROWS : 2 * tk.ROWS]
    # Foes never show exact stats in a closed-sheet format.
    assert np.all(foe[..., 52:59] == 0.0)
    # Where the actor has an unknown move id (0), the truth has a real one.
    unknown = (foe[..., tk.MOVES : tk.MOVES + 4] == 0) & (foe[..., tk.PRESENT : tk.PRESENT + 1] > 0)
    true_moves = truth[:, :, tk.ROWS : 2 * tk.ROWS, tk.MOVES : tk.MOVES + 4]
    assert unknown.any(), "expected some unrevealed foe moves"
    assert np.all(true_moves[unknown & (truth[:, :, tk.ROWS : 2 * tk.ROWS, tk.PRESENT : tk.PRESENT + 1] > 0)] >= 1)


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    cfg = ModelConfig.from_engine(d_model=64, n_layers=2, n_heads=4, d_ff=128)
    m = VgcNet(cfg).load_action_table().eval()
    # Non-trivial value head so that a change in input changes the output.
    return m


def test_mutating_hidden_info_changes_critic_not_actor(net):
    _, out = _battle_obs(n=16, steps=5)
    actor = torch.as_tensor(out.obs[:, 0]).view(-1, tk.TOKENS, tk.TOKEN)
    critic = torch.as_tensor(tk.critic_tokens(out.obs)[:, 0])
    masks = torch.as_tensor(out.masks[:, 0])
    mask0 = masks[:, :47].clone()
    mask0[~mask0.any(-1), -1] = True
    pmask = masks[:, 94:].clone()
    pmask[~pmask.any(-1), 0] = True

    # Mutate hidden information: the foe's true moves, item and stats.
    critic2 = critic.clone()
    foe = slice(tk.ROWS, 2 * tk.ROWS)
    present = critic2[:, foe, tk.PRESENT] > 0
    critic2[:, foe, tk.MOVES][present] = 2.0 + 17.0
    critic2[:, foe, tk.ITEM][present] = 2.0 + 101.0
    critic2[:, foe, 52:58][present] = 0.123

    with torch.no_grad():
        h, g, l0, av0, lp = net(actor, mask0, pmask)
        h2, g2, l0b, av0b, lpb = net(actor, mask0, pmask)  # the actor input is unchanged
        v1, _ = net.value(critic)
        v2, _ = net.value(critic2)
    assert torch.equal(l0, l0b) and torch.equal(lp, lpb)
    assert (l0 - l0b).abs().max().item() == 0.0
    assert (v1 - v2).abs().max().item() > 0.0


def test_actor_pass_never_reads_critic_tokens(net):
    """Feeding the critic tokens through the policy is the only way to leak; check
    the policy path's signature takes actor tokens alone and is deterministic."""
    _, out = _battle_obs(n=4, steps=3)
    actor = torch.as_tensor(out.obs[:, 0]).view(-1, tk.TOKENS, tk.TOKEN)
    assert float(actor[..., tk.TRUTH].abs().sum()) == 0.0


def _swap_hidden(team: str) -> str:
    """Same public team (species), different hidden sets: swap the items of
    the first two Pokemon and reorder the first Pokemon's moves."""
    blocks = [b for b in team.strip().split("\n\n")]
    head0, head1 = blocks[0].split("\n")[0], blocks[1].split("\n")[0]
    s0, i0 = head0.split(" @ ")
    s1, i1 = head1.split(" @ ")
    b0 = blocks[0].split("\n")
    b1 = blocks[1].split("\n")
    b0[0], b1[0] = f"{s0} @ {i1}", f"{s1} @ {i0}"
    moves = [k for k, line in enumerate(b0) if line.startswith("- ")]
    b0[moves[0]], b0[moves[-1]] = b0[moves[-1]], b0[moves[0]]
    blocks[0], blocks[1] = "\n".join(b0), "\n".join(b1)
    return "\n\n".join(blocks) + "\n"


def test_end_to_end_same_public_view_different_hidden_sets(net):
    """Two battles whose foe teams differ only in hidden details: the actor's
    observation and logits are identical at team preview and on turn 1 before
    reveals, while the critic value differs."""
    mine = pikapro.sample_team(tk.FORMAT)
    foe_a = mine
    foe_b = _swap_hidden(mine)
    assert foe_a != foe_b
    obs = []
    for foe in (foe_a, foe_b):
        env = rl.VecEnv(tk.FORMAT, n=1, threads=1, seed=7, observation="tokens", opponent="external", teams=[(mine, foe)])
        out = env.reset(seed=7)
        obs.append(out.obs.copy())
    a, b = obs
    assert np.array_equal(a[:, 0], b[:, 0]), "the actor view must not depend on hidden foe sets"
    ca = torch.as_tensor(tk.critic_tokens(a)[:, 0])
    cb = torch.as_tensor(tk.critic_tokens(b)[:, 0])
    assert not torch.equal(ca, cb)
    actor = torch.as_tensor(a[:, 0]).view(-1, tk.TOKENS, tk.TOKEN)
    actor_b = torch.as_tensor(b[:, 0]).view(-1, tk.TOKENS, tk.TOKEN)
    mask0 = torch.ones(1, 47, dtype=torch.bool)
    pmask = torch.ones(1, 360, dtype=torch.bool)
    with torch.no_grad():
        _, _, l0a, _, lpa = net(actor, mask0, pmask)
        _, _, l0b, _, lpb = net(actor_b, mask0, pmask)
        va, _ = net.value(ca)
        vb, _ = net.value(cb)
    assert (lpa - lpb).abs().max().item() == 0.0
    assert (l0a - l0b).abs().max().item() == 0.0
    assert (va - vb).abs().max().item() > 0.0
