"""`ChannelSession.to_battle()`: the battle rebuilt from what a Showdown player sees.

The bridge (engine_rs/patches/bridge.rs) rebuilds a forkable `pikapro.Battle`
from a `ChannelSession`'s own view: our side from the request (exact), the
opponent's from the public record with placeholders for what is hidden. These
tests replay random games through a session as player 2 and compare the
rebuilt battle with the real one at every move request.

What can't match, by design, is hidden information: the opponent's unrevealed
Pokémon, items, moves and bench order. Two public-record limits remain:
Transform (a transformed Pokémon keeps its own moves and stats in the
rebuild) and Illusion (the record can't tell who is in the slot). There the
legal actions can differ, which is why `SearchPlayer` checks the searched
action against the session's own mask and falls back to the policy.
"""

import collections
import itertools
import json

import numpy as np
import pikapro
import pikapro.rl
import pytest
import torch

from vgc_ai import nash_search as ns
from vgc_ai import showdown_client as sc
from vgc_ai.model import ModelConfig, VgcNet
from vgc_ai.tokenizer import FORMAT

pytestmark = pytest.mark.skipif(
    not hasattr(pikapro.rl.ChannelSession, "to_battle"), reason="engine wheel built without the Showdown bridge"
)

GAMES = 60


FIELD_MOVES = {"Trick Room", "Tailwind", "Protect", "Detect", "Spiky Shield", "King's Shield", "Rain Dance",
               "Sunny Day", "Snowscape", "Sandstorm", "Electric Terrain", "Grassy Terrain", "Psychic Terrain",
               "Misty Terrain"}


def _pick(b, side, rng, favour):
    """A random legal action; with `favour`, one using a field move when there is one."""
    acts = [int(a) for a in b.legal_actions(side)]
    if favour and rng.random() < 0.6:
        names = [[str(mv.id) for mv in m.moves] for m in b.state().sides[side].team[:2]]
        good = []
        for a, c in zip(acts, b.legal_choices(side)):
            parts = str(c).split(", ")
            for slot, part in enumerate(parts[:2]):
                w = part.split()
                if w and w[0] == "move" and w[1].isdigit() and int(w[1]) - 1 < len(names[slot]):
                    if names[slot][int(w[1]) - 1] in FIELD_MOVES:
                        good.append(a)
                        break
        if good:
            return int(rng.choice(good))
    return int(rng.choice(acts))


def _with_field_moves(team) -> str:
    """The team with Tailwind and Trick Room in place of a move each (the
    random sets have neither; the engine doesn't check learnsets)."""
    blocks = str(team).strip().split("\n\n")
    for k, mv in ((0, "Tailwind"), (1, "Trick Room")):
        lines = blocks[k].split("\n")
        last = max(j for j, ln in enumerate(lines) if ln.startswith("- "))
        lines[last] = "- " + mv
        blocks[k] = "\n".join(lines)
    return "\n\n".join(blocks) + "\n"


def _replay(games=GAMES, base=170, favour=False):
    """(real battle, session, rebuilt battle) at each of p2's move requests."""
    rt = pikapro.RandomTeams(FORMAT, "sets")
    for g in range(games):
        a, b_ = rt.team(base + g), rt.team(base + 20 + g)
        if favour:
            a, b_ = _with_field_moves(a), _with_field_moves(b_)
        b = pikapro.Battle(FORMAT, (a, b_), seed=g)
        sess = sc.new_session(b_, "p2")
        rng = np.random.default_rng(g)
        cur = 0
        while not b.over:
            for side in (0, 1):
                if str(b.request_kind(side)) == "wait":
                    continue
                if side == 0:
                    b.submit(0, _pick(b, 0, rng, favour))
                    continue
                n = b.event_count
                sess.feed_many(list(b.log("p2", cur)) + ["|request|" + b.request_json(1)])
                cur = n
                if sess.request_kind == "move":
                    yield g, b, sess, sess.to_battle(g)
                b.submit(1, _pick(b, 1, rng, favour))


@pytest.fixture(scope="module")
def parity():
    """Per-turn parity records, with the edge cases each turn shows."""
    rows = []
    replays = itertools.chain(_replay(), _replay(games=GAMES, base=600, favour=True))
    for g, b, sess, rb in replays:
        S = b.state()
        own = S.sides[1]
        f = S.field
        tags = set()
        if str(f.weather) not in ("None", ""):
            tags.add("weather")
        if str(f.terrain) not in ("None", ""):
            tags.add("terrain")
        if f.trick_room_turns:
            tags.add("trick_room")
        if any(int(c.tailwind) > 0 for c in (S.sides[0].conditions, own.conditions)):
            tags.add("tailwind")
        if any("Mega" in str(m.species) for m in own.team[:2]) or any("Mega" in str(m.species) for m in S.sides[0].team[:2]):
            tags.add("mega")
        if any(int(m.protect_counter) > 0 or int(m.stall_turns) > 0 for m in own.team[:2]):
            tags.add("protect_chain")
        if any((int(m.volatiles.bits) >> 64) & 1 for m in own.team[:2]):  # CHOICE_LOCK
            tags.add("choice")
        rows.append(
            dict(
                g=g,
                kind=(str(rb.request_kind(1)) == str(b.request_kind(1))),
                mask=np.array_equal(np.asarray(rb.action_mask(1)), np.asarray(b.action_mask(1))),
                own_legal_subset=set(map(int, rb.legal_actions(1))) <= set(map(int, b.legal_actions(1))),
                tokens=np.allclose(rb.encode_tokens(1), b.encode_tokens(1), atol=1e-5),
                obs=np.allclose(rb.encode_tokens(1), np.asarray(sess.obs).ravel(), atol=1e-5),
                tags=tags,
            )
        )
    return rows


def test_rebuilt_request_kind_matches(parity):
    assert len(parity) > 150
    assert all(r["kind"] for r in parity)


def test_rebuilt_legal_actions_match(parity):
    eq = sum(r["mask"] for r in parity)
    # Exact on all but Transform/Illusion turns (a handful in this sample).
    assert eq >= 0.97 * len(parity), (eq, len(parity))


def test_rebuilt_tokens_are_the_sessions_observation(parity):
    # The rebuilt battle's tokens for our side are exactly what the policy sees.
    eq = sum(r["obs"] for r in parity)
    assert eq >= 0.97 * len(parity), (eq, len(parity))
    assert sum(r["tokens"] for r in parity) >= 0.97 * len(parity)


def test_edge_cases_are_covered_and_match(parity):
    seen = collections.Counter()
    ok = collections.Counter()
    for r in parity:
        for t in r["tags"]:
            seen[t] += 1
            ok[t] += r["mask"] and r["obs"]
    for t in ("weather", "terrain", "trick_room", "tailwind", "mega", "protect_chain", "choice"):
        assert seen[t] > 0, f"no {t} turn in the sample: {dict(seen)}"
        assert ok[t] >= 0.9 * seen[t], (t, ok[t], seen[t])


def test_forced_switch_is_not_rebuilt():
    """Search plans move turns only; a forced switch goes to the policy."""
    rt = pikapro.RandomTeams(FORMAT, "sets")
    for g in range(30):
        b = pikapro.Battle(FORMAT, (rt.team(300 + g), rt.team(330 + g)), seed=g)
        sess = sc.new_session(rt.team(330 + g), "p2")
        rng = np.random.default_rng(g)
        cur = 0
        while not b.over:
            for side in (0, 1):
                if str(b.request_kind(side)) == "wait":
                    continue
                if side == 1:
                    n = b.event_count
                    sess.feed_many(list(b.log("p2", cur)) + ["|request|" + b.request_json(1)])
                    cur = n
                    if sess.request_kind == "switch":
                        with pytest.raises(ValueError):
                            sess.to_battle(0)
                        return
                b.submit(side, int(rng.choice(b.legal_actions(side))))
    pytest.skip("no forced switch in the sample")


def _tiny_net():
    torch.manual_seed(0)
    return VgcNet(ModelConfig.from_engine(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval()


def test_fast_search_runs_on_the_rebuilt_battle():
    net = _tiny_net()
    search = ns.NashSearch(net, ns.SearchConfig.preset("fast", seed=3))
    searched = 0
    for g, b, sess, rb in _replay(games=3, base=400):
        idx = search.choose(rb, sess.side_index)
        assert idx is not None
        if search.last.get("search"):
            searched += 1
            assert search.last["worlds"] > 0
        # The searched choice is legal in the real battle (switches are named
        # by position in both), and the real battle takes it.
        choice = dict(zip(map(int, rb.legal_actions(1)), rb.legal_choices(1)))[int(idx)]
        real_idx = int(b.choice_index(1, choice))
        assert real_idx in set(map(int, b.legal_actions(1)))
        b.fork().submit(1, real_idx)
        if searched >= 8:
            break
    assert searched >= 8


def test_search_player_plays_full_games_through_room_text():
    net = _tiny_net()
    rt = pikapro.RandomTeams(FORMAT, "sets")
    cfg = ns.SearchConfig.preset("fast", samples=2, top_m=4, iters=60, seed=1)
    player = sc.SearchPlayer(net, cfg, greedy=False, seed=1)
    for g in range(3):
        a, b_ = rt.team(500 + g), rt.team(520 + g)
        b = pikapro.Battle(FORMAT, (a, b_), seed=g)
        h = sc.RoomHandler(player, b_, "p2", room="battle-bridge")
        rng = np.random.default_rng(g)
        cur = 0
        while not b.over:
            for side in (0, 1):
                if str(b.request_kind(side)) == "wait":
                    continue
                if side == 0:
                    b.submit(0, int(rng.choice(b.legal_actions(0))))
                    continue
                n = b.event_count
                out = h.handle(list(b.log("p2", cur)) + ["|request|" + b.request_json(1)])
                cur = n
                assert not any(m.startswith("error:") for m in out), out
                sent = [m for m in out if "/choose" in m]
                assert len(sent) == 1, out
                b.submit(1, sent[0].split("/choose ", 1)[1])
        h.handle(list(b.log("p2", cur)))
        assert h.result in ("win", "loss", "tie")
        assert not any(ln.startswith("|error|") for ln in h.log)
    s = player.summary()
    assert s["searched"] > 0
    assert s["fallback_bridge_error"] == 0 and s["fallback_no_bridge"] == 0
    assert s["fallbacks"] <= 0.05 * s["move_turns"], json.dumps(s)
