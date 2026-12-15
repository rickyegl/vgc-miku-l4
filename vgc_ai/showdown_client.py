"""Play the policy (or NashSearch when supported) over the Pokemon Showdown protocol (a LOCAL server).

For the Phase 5 gauntlet against open-source bots that speak Showdown
(Nolelle, openVGCengine, vgc-bench, vgc.bot): start a local server with
`node pokemon-showdown start --no-security`, start the opponent bot
against it, then

    python -m vgc_ai.showdown_client --checkpoint runs/l4/latest.pt \\
        --username miku-l4-local --challenge OpponentBot --games 100

Only `ws://localhost` / `ws://127.0.0.1` servers are accepted: playing on
the public ladder (`sim.smogon.com`) is a separate, explicitly approved
step (README, Phase 5.4) and needs an account; this client never logs in
with a password.

The battle state comes from `pikapro.rl.ChannelSession` reading the
room's text; its token observation is identical to the training
environment's (`tests/test_showdown_client.py`). Passing `--search`
enables `SearchPlayer`, which runs `NashSearch` on the battle that
`ChannelSession.to_battle()` rebuilds from the session's own view (the
Showdown bridge, engine_rs/patches/bridge.rs; parity in
tests/test_showdown_bridge.py), and falls back to the raw policy when the
bridge fails or the search picks an action the session does not allow.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from . import battle_adapter as ba
from .tokenizer import FORMAT

SLOT = ba.SLOT
JOINT = SLOT * SLOT
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def session_decision(sess) -> ba.Decision:
    m = np.asarray(sess.mask, dtype=bool)
    if "preview" in str(sess.request_kind).lower():
        return ba.Decision("preview", pmask=m[JOINT:])
    joint = m[:JOINT].reshape(SLOT, SLOT)
    return ba.Decision("move", mask0=joint.any(1), joint=joint)


class PolicyPlayer:
    """Chooses `/choose` texts for a ChannelSession with the raw policy."""

    def __init__(self, net, greedy: bool = True, device: str = "cpu", seed: int = 0, bf16: bool = True):
        self.net, self.greedy, self.device, self.bf16 = net.eval(), greedy, device, bf16
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def choose(self, sess) -> str:
        d = session_decision(sess)
        pairs, probs = ba.policy_pairs(self.net, d, sess.obs, top=SLOT * SLOT, device=self.device, bf16=self.bf16)
        k = int(np.argmax(probs)) if self.greedy else int(self.rng.choice(len(pairs), p=probs))
        a0, a1 = pairs[k]
        idx = JOINT + a0 if d.kind == "preview" else a0 * SLOT + a1
        return sess.choice(idx)


class SearchPlayer:
    """Runs `NashSearch` on the battle that `ChannelSession.to_battle()` rebuilds
    from the session's own view (engine_rs/patches/bridge.rs), falling back to
    `PolicyPlayer` when the bridge is missing, fails, or picks an action the
    session does not allow. `stats` counts searched turns and every fallback.
    """

    def __init__(self, net, search_cfg=None, greedy: bool = True, device: str = "cpu", seed: int = 0, bf16: bool = True):
        from .nash_search import NashSearch, SearchConfig

        self.raw = PolicyPlayer(net, greedy=greedy, device=device, seed=seed, bf16=bf16)
        cfg = search_cfg or SearchConfig.preset("live", greedy=greedy, device=device, bf16=bf16, seed=seed)
        self.search = NashSearch(net, cfg)
        self.rng = np.random.default_rng(seed + 7919)
        self._warned_no_bridge = False
        self.last_battle, self.last_sidx = None, None
        self.stats = {"move_turns": 0, "searched": 0, "fallback_no_bridge": 0, "fallback_bridge_error": 0,
                      "fallback_illegal": 0, "fallback_no_search": 0, "ms": []}

    @staticmethod
    def side_of(sess) -> int:
        idx = getattr(sess, "side_index", None)
        if idx is not None:
            return int(idx)
        return 1 if str(getattr(sess, "side", "p1")) == "p2" else 0

    @staticmethod
    def to_session_index(battle, side: int, idx: int) -> int | None:
        perm = ba._row_perm(ba.rows_to_positions(battle, side))
        inv = {int(p): r for r, p in enumerate(perm) if p >= 0}
        a0, a1 = divmod(int(idx), SLOT)
        if a0 not in inv or a1 not in inv:
            return None
        return inv[a0] * SLOT + inv[a1]

    def _battle(self, sess):
        if hasattr(sess, "to_battle") and callable(sess.to_battle):
            return sess.to_battle(int(self.rng.integers(1 << 62)))
        return getattr(sess, "battle", None)

    def _fallback(self, sess, why: str) -> str:
        self.stats[why] += 1
        return self.raw.choose(sess)

    @torch.no_grad()
    def choose(self, sess) -> str:
        # Search only plans a turn's moves; team preview and forced switches
        # go to the policy (they are not fallbacks).
        if str(sess.request_kind).lower() != "move":
            return self.raw.choose(sess)
        self.stats["move_turns"] += 1
        self.last_battle, self.last_sidx, self.search.last = None, None, {}
        t0 = time.perf_counter()
        try:
            battle = self._battle(sess)
        except Exception as e:  # noqa: BLE001 - any bridge failure falls back to the policy
            if self.stats["fallback_bridge_error"] < 5:
                print(f"[showdown_client] to_battle failed ({e}); using the policy this turn.", flush=True)
            return self._fallback(sess, "fallback_bridge_error")
        if battle is None:
            if not self._warned_no_bridge:
                print("[showdown_client] ChannelSession has no battle bridge; falling back to the policy.", flush=True)
                self._warned_no_bridge = True
            return self._fallback(sess, "fallback_no_bridge")
        idx = self.search.choose(battle, self.side_of(sess))
        self.last_battle, self.last_sidx = battle, None
        self.stats["ms"].append((time.perf_counter() - t0) * 1e3)
        if idx is None:
            return self._fallback(sess, "fallback_no_search")
        # The rebuilt battle names switches by team position, the session by
        # row (registration index): convert, then check the session allows it.
        sidx = self.to_session_index(battle, self.side_of(sess), int(idx))
        mask = np.asarray(sess.mask, dtype=bool)
        if sidx is not None and 0 <= sidx < len(mask) and mask[sidx]:
            if self.search.last.get("search", False):
                self.stats["searched"] += 1
            self.last_sidx = int(sidx)
            return sess.choice(sidx)
        return self._fallback(sess, "fallback_illegal")

    def summary(self) -> dict:
        ms = np.asarray(self.stats["ms"]) if self.stats["ms"] else np.zeros(1)
        out = {k: v for k, v in self.stats.items() if k != "ms"}
        out["median_ms"] = float(np.median(ms))
        out["p95_ms"] = float(np.percentile(ms, 95))
        out["fallbacks"] = sum(v for k, v in out.items() if k.startswith("fallback_"))
        return out


def _to_id(text: str | None) -> str:
    import re

    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _challenges(line: str, me: str | None) -> dict[str, str]:
    """Challenges to `me` in a server line: {challenger: format}.

    Older servers list them in `|updatechallenges|`; current ones send a PM
    `|pm| sender| receiver|/challenge FORMAT|...` (an empty format cancels).
    """
    if line.startswith("|updatechallenges|"):
        return dict(json.loads(line.split("|", 2)[2]).get("challengesFrom", {}))
    parts = line.split("|")
    if len(parts) > 4 and parts[4].startswith("/challenge ") and _to_id(parts[3]) == _to_id(me):
        cfmt = parts[4][len("/challenge "):].strip()
        if cfmt:
            return {parts[2].strip().lstrip("+%@*&#~ "): cfmt}
    return {}


def new_session(team: str | None, username: str | None, fmt: str = FORMAT):
    import pikapro.rl as rl

    return rl.ChannelSession(fmt, observation="tokens", masks="joint", switch_by="row", team=team, username=username)


@dataclass
class RoomHandler:
    """Feeds one battle room's messages to a session; returns what to send."""

    player: PolicyPlayer | SearchPlayer
    team: str | None
    username: str | None
    room: str = ""
    fmt: str = FORMAT
    sess: object = None
    result: str | None = None
    log: list = field(default_factory=list)

    def handle(self, lines: list[str]) -> list[str]:
        if self.sess is None:
            self.sess = new_session(self.team, self.username, self.fmt)
        out = []
        for line in lines:
            if not line.startswith("|"):
                continue
            self.log.append(line)
            if line.startswith("|request|"):
                if len(line) <= len("|request|"):
                    continue
                self.sess.feed(line)
            elif line.startswith("|win|"):
                self.result = "win" if self.username and line[5:].strip() == self.username else "loss"
                self.sess.feed(line)
            elif line == "|tie" or line.startswith("|tie|"):
                self.result = "tie"
                self.sess.feed(line)
            elif line.startswith("|error|"):
                out.append(f"error:{line}")
            else:
                self.sess.feed(line)
        if self.result is None and self.sess.needs_action:
            out.append(f"{self.room}|/choose {self.player.choose(self.sess)}")
        if self.result is not None:
            out.append(f"|/leave {self.room}")
        return out


class ShowdownClient:
    def __init__(self, uri: str, username: str, player: PolicyPlayer | SearchPlayer, team: str | list[str] | None,
                 fmt: str = FORMAT, team_maker=None, only_from: str | None = None):
        host = urlparse(uri).hostname
        if host not in LOCAL_HOSTS:
            raise SystemExit(f"refusing {uri}: this client plays on a local server only")
        # One team, or one team per game (a schedule shared with the opponent, benchmarks/oss/pair_schedule.py),
        # or `team_maker(game_index, fmt)` for a fresh team before every game (--random-team).
        self.team_maker = team_maker
        self.games_started = 0
        if team is None:
            team = team_maker(0, fmt)
        self.teams = [team] if isinstance(team, str) else list(team)
        self.uri, self.username, self.player, self.team, self.fmt = uri, username, player, self.teams[0], fmt
        self.only_from = only_from  # accept challenges from this user only (to_id), when set
        self.rooms: dict[str, RoomHandler] = {}
        self.results: list[dict] = []
        self.log_dir: str | None = None  # save each battle's protocol log here when set

    async def run(self, challenge: str | None, games: int, accept: bool = False, timeout: float = 3600):
        import websockets  # optional dependency: pip install websockets

        async with websockets.connect(self.uri, max_size=None) as ws:
            done = asyncio.Event()
            started = 0

            async def send(msg):
                await ws.send(msg)

            async def next_game():
                nonlocal started
                if challenge and started < games:
                    self.team = self._team_for(started)
                    started += 1
                    await send(f"|/utm {self._packed()}")
                    await send(f"|/challenge {challenge}, {self.fmt}")

            t_end = time.time() + timeout
            async for raw in ws:
                if time.time() > t_end:
                    break
                lines = raw.split("\n")
                room = lines[0][1:] if lines and lines[0].startswith(">") else ""
                body = lines[1:] if room else lines
                if not room:
                    for ln in body:
                        if ln.startswith("|challstr|"):
                            await send(f"|/trn {self.username},0,")
                        elif ln.startswith("|updateuser|") and ln.split("|")[2].strip().lstrip(" ") == self.username:
                            await next_game()
                        elif accept and (ln.startswith("|updatechallenges|") or ln.startswith("|pm|")):
                            ch = _challenges(ln, self.username)
                            for who, cfmt in ch.items():
                                if self.only_from and _to_id(who) != _to_id(self.only_from):
                                    await send(f"|/reject {who}")
                                    continue
                                if not self._accepts(cfmt):
                                    print(f"rejecting {who}: format {cfmt} is not {self.fmt}", flush=True)
                                    await send(f"|/reject {who}")
                                    continue
                                self.fmt = cfmt or self.fmt
                                self.team = self._team_for(self.games_started)
                                self.games_started += 1
                                await send(f"|/utm {self._packed()}")
                                await send(f"|/accept {who}")
                    continue
                if not room.startswith("battle-"):
                    continue
                h = self.rooms.get(room)
                if h is None:
                    h = self.rooms[room] = RoomHandler(self.player, self.team, self.username, room=room, fmt=self.fmt)
                for msg in h.handle(body):
                    if msg.startswith("error:"):
                        print(room, msg[6:], flush=True)
                    else:
                        await send(msg)
                if h.result is not None and not getattr(h, "_counted", False):
                    h._counted = True
                    forfeit = any("forfeited" in ln or "|inactive|" in ln for ln in h.log)
                    errors = sum(ln.startswith("|error|") for ln in h.log)
                    self.results.append({"room": room, "result": h.result, "turns": h.sess.turn,
                                         "forfeit_or_timer": forfeit, "errors": errors})
                    if self.log_dir:
                        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
                        (Path(self.log_dir) / f"{room}.log").write_text("\n".join(h.log))
                    print(f"[{len(self.results)}/{games}] {room}: {h.result}", flush=True)
                    if len(self.results) >= games:
                        done.set()
                        break
                    await next_game()

    def _team_for(self, i: int) -> str:
        if self.team_maker is not None:
            return self.team_maker(i, self.fmt)
        return self.teams[i % len(self.teams)]

    def _accepts(self, cfmt: str | None) -> bool:
        """A challenge in this client's format (its base id and team size rules)."""
        if not cfmt:
            return True
        from . import teams as T

        def size_rules(f):
            """{min, max, picked} from '@@@' rules, or None for any other rule."""
            out = {}
            for r in (f.split("@@@", 1)[1] if "@@@" in f else "").split(","):
                key, _, val = _to_id(r).partition("teamsize")
                if not r.strip():
                    continue
                if key not in ("min", "max", "picked") or not val.isdigit():
                    return None
                out[key] = int(val)
            return out

        mine, theirs = size_rules(self.fmt), size_rules(cfmt)
        if _to_id(T.base_format(cfmt)) != _to_id(T.base_format(self.fmt)) or mine is None or theirs is None:
            return False
        if mine == theirs:
            return True
        # Same team size from fewer rules, e.g. only "Min Team Size = 4": our team still fits.
        size = mine.get("max", mine.get("min"))
        return bool(size) and "picked" not in theirs and theirs.get("min") == size and theirs.get("max", 6) >= size

    def _packed(self) -> str:
        import pikapro

        return pikapro.pack(self.team, self.fmt) if hasattr(pikapro, "pack") else self.team


def load_net(path: str | Path, device: str = "cpu"):
    from .model import ModelConfig, VgcNet

    ck = torch.load(path, map_location=device, weights_only=False)
    model_kw = {}
    if isinstance(ck, dict):
        model_kw = dict((ck.get("cfg") or {}).get("model") or ck.get("model_cfg") or {})
        if (ck.get("cfg") or {}).get("fast_critic"):
            model_kw["fast_critic"] = True
    net = VgcNet(ModelConfig.from_engine(**model_kw)).to(device)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in state.items()})
    return net.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--uri", default="ws://localhost:8000/showdown/websocket")
    ap.add_argument("--username", default="miku-l4-local")
    ap.add_argument("--team", default=None, help="export-text team file (default: first held-out eval team)")
    ap.add_argument("--challenge", help="opponent username to challenge")
    ap.add_argument("--accept", action="store_true", help="accept incoming challenges instead")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--sample", action="store_true", help="sample from the policy instead of greedy")
    ap.add_argument("--device", default="cpu", help="inference device (cpu or cuda)")
    ap.add_argument("--search", action="store_true", help="enable NashSearch when ChannelSession exposes a battle bridge")
    ap.add_argument("--search-preset", choices=("fast", "live", "full"), default="live")
    ap.add_argument("--out", default="runs/showdown/results.json")
    ap.add_argument("--pool", help="team pool JSON: play `--pairs` mirrored team pairs from it (overrides --team and --games)")
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-logs", default=None, help="directory for each battle's protocol log")
    ap.add_argument("--format", default=FORMAT, help="Showdown format id (custom team-size rules are added for --team-size)")
    ap.add_argument("--team-size", type=int, default=6, help="Pokemon per team: 6 (bring 6 pick 4) or 4 (2+2)")
    ap.add_argument("--random-team", action="store_true", help="a fresh random legal team before every game")
    ap.add_argument("--random-preset", choices=("champions", "pool"), default="champions")
    ap.add_argument("--only-from", default=None, help="with --accept: accept challenges from this user only")
    args = ap.parse_args()
    from . import teams as T

    fmt = T.sized_format(args.format, args.team_size)
    team_maker = None
    if args.random_team:
        def team_maker(i, f, _seed=args.seed, _preset=args.random_preset):
            return T.random_team(T.base_format(f), size=args.team_size, preset=_preset, seed=_seed * 100_003 + i)

        team = None
    elif args.pool:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "oss"))
        from pair_schedule import load_pool, schedule

        team = [ours for ours, _ in schedule(load_pool(args.pool), args.pairs, args.seed)]
        args.games = len(team)
    elif args.team:
        team = Path(args.team).read_text()
    else:
        root = Path(__file__).resolve().parents[1]
        team = json.loads((root / "benchmarks/team_pools/regmc_eval_50.json").read_text())["teams"][0]["text"]
    net = load_net(args.checkpoint, device=args.device)
    if args.search:
        from .nash_search import SearchConfig

        scfg = SearchConfig.preset(args.search_preset, greedy=not args.sample, device=args.device, seed=args.seed)
        player = SearchPlayer(net, scfg, greedy=not args.sample, device=args.device, seed=args.seed)
    else:
        player = PolicyPlayer(net, greedy=not args.sample, device=args.device, seed=args.seed)
    client = ShowdownClient(args.uri, args.username, player, team, fmt=fmt, team_maker=team_maker, only_from=args.only_from)
    client.log_dir = args.save_logs
    asyncio.run(client.run(args.challenge, args.games, accept=args.accept))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(client.results, indent=2))
    wins = sum(r["result"] == "win" for r in client.results)
    print(f"{wins}/{len(client.results)} wins; protocol errors: {sum(r.get('errors', 0) for r in client.results)}")
    if isinstance(player, SearchPlayer):
        summ = player.summary()
        out.with_name(out.stem + "_search.json").write_text(json.dumps(summ, indent=2))
        print("search:", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
