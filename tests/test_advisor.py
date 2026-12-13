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
