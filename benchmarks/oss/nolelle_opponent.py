"""Nolelle/pokemon-vgc-ai's bot as a gauntlet opponent on a LOCAL Showdown server.

Runs inside the bot's own environment (vendor/setup_oss_gauntlet.sh makes it) and
imports the bot from vendor/pokemon-vgc-ai at its pinned commit; none of its code
is copied here (that repository has no license file). It accepts challenges from
our client and plays the teams `pair_schedule.schedule` gives it, game by game.

The bot's promoted reinforcement-learning checkpoint is not published, so this
is its rule-based evaluator with its own search (`VgcPlayer` defaults).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOT = ROOT / "vendor" / "pokemon-vgc-ai"
sys.path[:0] = [str(HERE), str(BOT / "src"), str(BOT)]

from pair_schedule import load_pool, schedule  # noqa: E402
from poke_env.ps_client.account_configuration import AccountConfiguration  # noqa: E402
from poke_env.ps_client.server_configuration import LocalhostServerConfiguration  # noqa: E402
from poke_env.teambuilder import Teambuilder  # noqa: E402
from vgc.agent import VgcPlayer  # noqa: E402


class ScheduledTeams(Teambuilder):
    def __init__(self, teams: list[str]):
        self.packed = [self.join_team(self.parse_showdown_team(t)) for t in teams]
        self.k = 0

    def yield_team(self) -> str:
        team = self.packed[self.k % len(self.packed)]
        self.k += 1
        return team


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "benchmarks" / "team_pools" / "regmc_eval_50.json"))
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", default="gen9championsvgc2026regmc")
    ap.add_argument("--username", default="nolelle-local")
    ap.add_argument("--challenger", default="miku-l4-local")
    a = ap.parse_args()
    games = schedule(load_pool(a.pool), a.pairs, a.seed)
    player = VgcPlayer(
        account_configuration=AccountConfiguration(a.username, None),
        server_configuration=LocalhostServerConfiguration,
        battle_format=a.format,
        team=ScheduledTeams([theirs for _, theirs in games]),
        accept_open_team_sheet=False,
        max_concurrent_battles=1,
    )
    await player.accept_challenges(a.challenger, len(games))
    print(f"nolelle: {player.n_won_battles}/{player.n_finished_battles} wins", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
