"""Team schedule shared by both sides of a Showdown match (standard library only).

Game 2p plays team pool[i] (ours) vs pool[j] (theirs); game 2p+1 swaps them, so
team strength cancels over each pair. Both processes call `schedule` with the
same pool, seed and pair count and so agree on every game's teams.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def load_pool(path: str | Path) -> list[str]:
    data = json.loads(Path(path).read_text())
    teams = data["teams"] if isinstance(data, dict) else data
    return [t["text"] if isinstance(t, dict) else t for t in teams]


def schedule(pool: list[str], pairs: int, seed: int = 0) -> list[tuple[str, str]]:
    """[(our team, their team), ...] for 2 * pairs games."""
    rng = random.Random(seed)
    games = []
    for _ in range(pairs):
        i, j = rng.sample(range(len(pool)), 2)
        games += [(pool[i], pool[j]), (pool[j], pool[i])]
    return games
