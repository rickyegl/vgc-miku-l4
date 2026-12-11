"""The Showdown client plays from room text exactly as the policy plays a Battle."""

import numpy as np
import pikapro
import pytest
import torch

from vgc_ai import showdown_client as sc
from vgc_ai.model import ModelConfig, VgcNet
from vgc_ai.tokenizer import FORMAT


def test_room_handler_plays_legal_games_from_showdown_text():
    torch.manual_seed(0)
    net = VgcNet(ModelConfig.from_engine(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval()
    rt = pikapro.RandomTeams(FORMAT, "sets")
    for g in range(3):
        a, b_ = rt.team(70 + g), rt.team(90 + g)
        b = pikapro.Battle(FORMAT, (a, b_), seed=g)
        h = sc.RoomHandler(sc.PolicyPlayer(net, greedy=False, seed=g), b_, "p2", room="battle-test")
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
                lines = list(b.log("p2", cur)) + ["|request|" + b.request_json(1)]
                cur = n
                out = h.handle(lines)
                sent = [m for m in out if "/choose" in m]
                assert len(sent) == 1, out
                if str(b.request_kind(1)) != "team_preview":
                    assert np.array_equal(np.asarray(h.sess.obs).ravel(), b.encode_tokens(1))
                b.submit(1, sent[0].split("/choose ", 1)[1])
        out = h.handle(list(b.log("p2", cur)))
        assert h.result in ("win", "loss", "tie")


def test_client_refuses_remote_servers():
    with pytest.raises(SystemExit):
        sc.ShowdownClient("wss://sim3.psim.us/showdown/websocket", "x", None, "")
