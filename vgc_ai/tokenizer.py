"""The observation contract between `engine_rs` (the Rust `tokens` encoder) and the model.

Each player's observation is 13 tokens x 128 floats (see
`engine_rs/vgc-tokens/src/lib.rs`): six own Pokemon, six foe Pokemon, one
field token. The first 7 floats of a Pokemon token are integer ids.

Actor observations are the player's own view (fog of war is enforced in
Rust: the encoder only ever receives a `PlayerView`). The critic's
observation is built here from *both* players' views: in player p's critic
tokens, the six foe tokens are replaced by the foe's own tokens from the
foe's view, which carry its true moves, item, ability, stats and exact HP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOKEN = 128
ROWS = 6
TOKENS = 2 * ROWS + 1
SIZE = TOKENS * TOKEN
ID_SLOTS = 7

# Offsets inside a Pokemon token (mirror `off` in vgc-tokens).
SPECIES, ITEM, ABILITY, MOVES = 0, 1, 2, 3
PRESENT, OWN, ACTIVE, FAINTED, HP = 7, 8, 9, 10, 11
SLOT = 44
BROUGHT, REVEALED, PREVIEWED = 46, 47, 48
# Optional per-move semantics inside the unused 103..123 slots of a 128-wide Pokemon token:
# MOVE_TYPE (1..18, 0=unknown), MOVE_CAT (1=Phys, 2=Spec, 3=Status, 0=unknown),
# MOVE_ACC (0..1), MOVE_SPREAD (0/1), MOVE_SELF_ALLY (0/1). Zero on older engine wheels.
MOVE_TYPE, MOVE_CAT, MOVE_ACC, MOVE_SPREAD, MOVE_SELF_ALLY = 103, 107, 111, 115, 119
TOKEN_KIND = 127
# A float free in every token, set to 1 on foe tokens of a critic
# observation (ground truth); always 0 in actor observations.
TRUTH = 126

FORMAT = "gen9championsvgc2026regmc"


@dataclass(frozen=True)
class Vocab:
    """Embedding table sizes, from the engine's shared ID space."""

    species: int
    items: int
    abilities: int
    moves: int

    @staticmethod
    def from_engine() -> "Vocab":
        import pikapro

        return Vocab(
            species=len(pikapro.names("species")) + 1,
            items=len(pikapro.names("items")) + 2,
            abilities=len(pikapro.names("abilities")) + 1,
            moves=len(pikapro.names("moves")) + 2,
        )


# Fallback when the engine isn't importable (sizes of pikapro 0.3.0).
DEFAULT_VOCAB = Vocab(species=1389, items=583, abilities=320, moves=853)


def as_tokens(obs: np.ndarray) -> np.ndarray:
    """(..., SIZE) -> (..., TOKENS, TOKEN), a view."""
    return obs.reshape(*obs.shape[:-1], TOKENS, TOKEN)


def critic_tokens(obs: np.ndarray) -> np.ndarray:
    """Critic observations for both players from both actor observations.

    `obs`: (n, 2, SIZE) or (n, 2, TOKENS, TOKEN), both players observed.
    Returns (n, 2, TOKENS, TOKEN): player p's own tokens and field token,
    with its foe tokens replaced by the foe's own (true) tokens, marked with
    `TRUTH` and with `OWN` cleared.
    """
    t = as_tokens(np.asarray(obs)) if obs.shape[-1] == SIZE else np.asarray(obs)
    out = t.copy()
    for p in (0, 1):
        truth = t[:, 1 - p, :ROWS].copy()
        truth[..., OWN] = 0.0
        present = truth[..., PRESENT] > 0
        truth[..., TRUTH] = present.astype(np.float32)
        out[:, p, ROWS : 2 * ROWS] = truth
    return out


def critic_tokens_torch(obs):
    """`critic_tokens` for a torch tensor (n, 2, TOKENS, TOKEN)."""
    import torch

    t = obs if obs.shape[-1] == TOKEN else obs.view(*obs.shape[:-1], TOKENS, TOKEN)
    out = t.clone()
    for p in (0, 1):
        truth = t[:, 1 - p, :ROWS].clone()
        truth[..., OWN] = 0.0
        truth[..., TRUTH] = (truth[..., PRESENT] > 0).to(truth.dtype)
        out[:, p, ROWS : 2 * ROWS] = truth
    return out


def split_ids(tokens):
    """(…, TOKENS, TOKEN) -> (ids long (…, TOKENS, 7), floats (…, TOKENS, TOKEN-7))."""
    import torch

    ids = tokens[..., :ID_SLOTS].round().to(torch.long)
    return ids, tokens[..., ID_SLOTS:]


class ActionTable:
    """Static per-action columns of the factored action space (numpy)."""

    def __init__(self, fmt: str = FORMAT):
        import pikapro
        import pikapro.rl as rl

        t = rl.action_table(fmt)
        space = pikapro.ActionSpace(fmt)
        self.slot_size = space.slot_size
        self.preview_size = space.preview_size
        self.active = space.active
        n = self.slot_size
        self.kind = np.asarray(t["kind"][:n], dtype=np.int64)
        self.move_slot = np.asarray(t["move_slot"][:n], dtype=np.int64)
        self.target = np.asarray(t["target"][:n], dtype=np.int64)
        self.gimmick = np.asarray(t["gimmick"][:n], dtype=np.int64)
        self.switch = np.asarray(t["switch"][:n], dtype=np.int64)
        self.preview_orders = np.asarray(t["preview_orders"], dtype=np.int64)  # (360, 4)
        self.mask_width = self.active * self.slot_size + self.preview_size


def critic_from_pair(own, foe):
    """Critic tokens of one player from its own and its opponent's actor tokens.

    `own`, `foe`: torch (B, TOKENS, TOKEN). Same result as `critic_tokens` for
    the player whose view is `own`.
    """
    out = own.clone()
    truth = foe[:, :ROWS].clone()
    truth[..., OWN] = 0.0
    truth[..., TRUTH] = (truth[..., PRESENT] > 0).to(truth.dtype)
    out[:, ROWS : 2 * ROWS] = truth
    return out


def torch_where(cond, x):
    return x * cond.to(x.dtype)


def hp_potential(tokens):
    """Public HP potential: own HP left over the 4 brought minus the foe's, in [-1, 1], (B,).

    The foe's unrevealed brought Pokemon count as full HP (4 brought minus
    the revealed ones).
    """
    own = tokens[:, :ROWS]
    foe = tokens[:, ROWS : 2 * ROWS]
    own_hp = (own[..., HP] * (own[..., BROUGHT] > 0)).sum(-1)
    rev = (foe[..., REVEALED] > 0) & (foe[..., PRESENT] > 0)
    foe_hp = (foe[..., HP] * rev).sum(-1) + (4 - rev.sum(-1)).clamp_min(0)
    started = (own[..., BROUGHT] > 0).any(-1)
    return torch_where(started, (own_hp - foe_hp) / 4.0)
