import numpy as np
import pikapro
import torch

from vgc_ai import battle_adapter as ba
from vgc_ai import nash_search as ns
from vgc_ai.model import ModelConfig, VgcNet
from vgc_ai.tokenizer import FORMAT


def test_regret_matching_solves_rock_paper_scissors():
    A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)
    x, y, v = ns.regret_matching_plus(A, 500)
    assert np.allclose(x, 1 / 3, atol=0.02) and np.allclose(y, 1 / 3, atol=0.02)
    assert abs(v) < 0.01


def test_regret_matching_finds_dominant_action():
    A = np.array([[0.2, 0.3], [0.5, 0.9]])
    x, y, v = ns.regret_matching_plus(A, 200)
    assert x[1] > 0.95 and y[0] > 0.95 and abs(v - 0.5) < 0.05


def test_search_plays_legal_choices_to_the_end():
    torch.manual_seed(0)
    net = VgcNet(ModelConfig.from_engine(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval()
    search = ns.NashSearch(net, ns.SearchConfig(samples=2, top_m=4, iters=50, depth2_top=3, depth2_samples=1, seed=1))
    rt = pikapro.RandomTeams(FORMAT, "sets")
    b = pikapro.Battle(FORMAT, (rt.team(7), rt.team(8)), seed=2)
    searched = 0
    while not b.over and b.turn < 25:
        for s in (0, 1):
            c = search.choose(b, s) if s == 0 else ba.act(net, b, s)
            if c is not None:
                if s == 0:
                    assert c in set(int(a) for a in b.legal_actions(0))
                    searched += bool(search.last.get("search"))
                b.submit(s, c)
    assert searched > 0


def test_battle_tokens_match_the_training_environment():
    """Search encodes `pikapro.Battle` states; they must equal VecEnv observations."""
    import pikapro.rl as rl

    env = rl.VecEnv(FORMAT, 4, threads=1, seed=5, observation="tokens", opponent="external",
                    side_randomization=True, record=True)
    st = env.reset()
    rng = np.random.default_rng(0)
    checks = 0
    for step in range(30):
        obs, na, done = np.array(st.obs), np.array(st.needs_action), np.array(st.done)
        for i in range(4):
            if step and not done[i] and na[i].any():
                b = rl.replay(FORMAT, env.record(i))
                for p in (0, 1):
                    if na[i, p]:
                        assert np.array_equal(b.encode_tokens(env.side_of(i, p)), obs[i, p])
                        checks += 1
        st = env.step(env.sample_actions(rng))
    env.close()
    assert checks > 50


def test_search_never_reads_hidden_state_when_no_world_fits():
    """With no determinised world, search must fall back to the raw policy, not fork the real battle."""

    class NoWorlds:
        def determinized(self, battle, side, k, seed=0):
            return []

    torch.manual_seed(0)
    net = VgcNet(ModelConfig.from_engine(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval()
    search = ns.NashSearch(net, ns.SearchConfig(samples=2, top_m=4, iters=50, seed=1, greedy=True), sampler=NoWorlds())
    rt = pikapro.RandomTeams(FORMAT, "sets")
    b = pikapro.Battle(FORMAT, (rt.team(7), rt.team(8)), seed=2)
    moves = 0
    while not b.over and b.turn < 10:
        for s in (0, 1):
            if s == 0:
                ours, p, d = ba.joint_candidates(net, b, 0, top=4)
                c = search.choose(b, 0)
                if c is not None and d.kind == "move" and len(ours) > 1:
                    assert search.last == {"kind": "move", "search": False, "fallback": "no_worlds"}
                    assert c == int(ours[int(np.argmax(p))])  # greedy raw-policy pick
                    moves += 1
            else:
                c = ba.act(net, b, s)
            if c is not None:
                b.submit(s, c)
    assert moves > 0
