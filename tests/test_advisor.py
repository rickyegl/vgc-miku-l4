"""The move advisor rebuilds a typed-in game state that the policy can read."""

import json

import numpy as np
import pikapro
import torch

from vgc_ai import advisor as A
from vgc_ai.model import ModelConfig, VgcNet

OPP = ["Incineroar", "Garchomp", "Sneasler", "Kingambit", "Pelipper", "Archaludon"]


def _net():
    torch.manual_seed(0)
    return VgcNet(ModelConfig.from_engine(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval()


def _state(turn, since, hp0=100):
    return {"turn": turn, "opp_species": OPP,
            "me": {"brought": [4, 5, 0, 1], "active": [4, 5], "since": since,
                   "mons": {"4": {"hp": hp0}, "5": {"hp": 50, "status": "brn"}}, "boosts": [{"atk": -1}, {}]},
            "opp": {"mons": [{"species": "Incineroar", "hp": 60, "moves": ["Fake Out"]}, {"species": "Garchomp", "mega": True}],
                    "active": [0, 1], "since": since, "boosts": [{}, {"spe": 1}]},
            "field": {"weather": "rain", "trickroom": 1, "me": {"tailwind": turn}, "opp": {"reflect": 1}}}


def test_preview_and_turns():
    own = A.OwnTeam.build(pikapro.sample_team(A.FMT))
    adv = A.Advisor(_net())
    opts = adv.preview(own, OPP)["options"]
    assert len(opts) == 3 and all(len(set(o["order"])) == 4 for o in opts)
    for turn, since in ((1, [1, 1]), (3, [1, 3])):
        res = adv.turn(own, _state(turn, since), search=False)
        assert "error" not in res and res["options"], res
        sess, _ = A.turn_session(own, _state(turn, since))
        v = sess.view
        assert v.turn == turn and round(v.active_pokemon[1].current_hp_fraction, 2) == 0.5
        assert v.opponent_active_pokemon[1].is_mega
        tok = np.asarray(sess.obs).reshape(13, 128)
        # Turns active follow the turn each one came in; Fake Out is out after the first turn.
        assert [round(float(x), 1) for x in tok[4:6, 97]] == [round(0.2 * (turn - s + 1), 1) for s in since]
        req = A._move_request(own, _state(turn, since)["me"], [s >= turn for s in since])
        fake = [m for m in req["active"][0]["moves"] if m["id"] == "fakeout"]
        assert fake and fake[0]["disabled"] == (turn > since[0])


def test_fainted_active_passes():
    own = A.OwnTeam.build(pikapro.sample_team(A.FMT))
    adv = A.Advisor(_net())
    res = adv.turn(own, _state(4, [1, 1], hp0=0), search=False)
    assert "error" not in res
    assert all(o["choice"].startswith("pass") for o in res["options"]), json.dumps(res)[:300]


def test_switches_only_to_the_brought_back_line():
    """`switch k` counts the request's list (actives, then the rest of the brought
    four), so every legal switch names one of the two brought back-line Pokemon."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("advisor_server", Path(__file__).parents[1] / "scripts/advisor_server.py")
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)

    own = A.OwnTeam.build(pikapro.sample_team(A.FMT))
    # Lead 0 + 4, back 5 + 2: the team order differs from the request order.
    st = _state(2, [1, 1])
    st["me"].update(brought=[0, 4, 5, 2], active=[0, 4], mons={})
    assert A.request_order(st["me"]) == [0, 4, 5, 2]
    sess, _ = A.turn_session(own, st)
    legal = np.flatnonzero(np.asarray(sess.mask))
    names = {own.mons[i]["details"].split(",")[0] for i in (5, 2)}
    seen = set()
    for idx in legal:
        s2, _ = A.turn_session(own, st)
        choice = s2.choice(int(idx))
        for line in srv.describe(own, st, choice):
            if line.get("kind") == "switch":
                assert line["to"] in (5, 2), (choice, line)
                assert line["text"].removeprefix("Switch to ") in names
                seen.add(line["to"])
    assert seen == {5, 2}


def test_replacement_after_a_faint_picks_from_the_bench():
    """A fainted active gets the forced-switch request: only the brought, living bench can come in."""
    own = A.OwnTeam.build(pikapro.sample_team(A.FMT))
    adv = A.Advisor(_net())
    st = _state(3, [1, 3])
    for faint, want in (([0], ["switch", "pass"]), ([1], ["pass", "switch"]), ([0, 1], ["switch", "switch"])):
        res = adv.replace(own, st, faint)
        assert "error" not in res and res["options"], res
        for o in res["options"]:
            assert [p.split()[0] for p in o["choice"].split(", ")] == want, o
    st["me"]["mons"]["0"] = {"hp": 0}
    for o in adv.replace(own, st, [0, 1])["options"]:
        assert "switch 3" not in o["choice"]  # Pokemon 0 (request position 3) has fainted
    st["me"]["mons"]["1"] = {"hp": 0}
    assert "error" in adv.replace(own, st, [0])
