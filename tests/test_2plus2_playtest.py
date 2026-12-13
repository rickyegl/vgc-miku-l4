"""2+2 (teams of 4) in the current Champions regulation, and scripts/play_vs_ai.py.

The engine reads Showdown's team-size custom rules
(engine_rs/patches/team_size_core.rs), so a 4-Pokemon game is
`<regulation>@@@!! Min Team Size = 4, Max Team Size = 4`, the same id a
Showdown server takes in a challenge.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pikapro = pytest.importorskip("pikapro")
pytest.importorskip("pikapro.rl")
torch = pytest.importorskip("torch")

from vgc_ai import teams as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MY_TEAM = ROOT / "tests" / "data" / "my_team_2plus2.txt"  # Incineroar, Raichu, Rillaboom, Basculegion (random sets)


def _needs_team_size_rules():
    try:
        pikapro.Battle(T.sized_format(T.latest_champions_format(), 4), (MY_TEAM.read_text(),) * 2, seed=0)
    except ValueError as e:
        pytest.skip(f"engine without the team size patch: {e}")


def test_latest_format_and_sizes():
    fmt = T.latest_champions_format()
    assert fmt in {r["vgc"] for r in pikapro.regulations()}
    assert [r for r in pikapro.regulations() if r["vgc"] == fmt][0]["current"]
    assert T.sized_format(fmt, 6) == fmt
    assert T.base_format(T.sized_format(fmt, 4)) == fmt
    with pytest.raises(ValueError):
        T.sized_format(fmt, 3)


@pytest.mark.parametrize("preset", ["champions", "pool"])
def test_random_team_valid(preset):
    _needs_team_size_rules()
    fmt = T.sized_format(T.latest_champions_format(), 4)
    seen = set()
    for seed in range(20):
        text = T.random_team(size=4, preset=preset, seed=seed)
        sets = T.parse_team(text)
        assert len(sets) == 4
        assert pikapro.validate(text, fmt) == [], (seed, text)
        species = [T.to_id(s["species"]) for s in sets]
        items = [T.to_id(s["item"]) for s in sets if s["item"]]
        assert len(set(species)) == 4 and len(set(items)) == len(items)  # Species and Item Clause
        assert all(len(s["moves"]) >= 1 for s in sets)
        seen.add(tuple(species))
    assert len(seen) > 15  # random, not one team
    assert T.random_team(size=4, preset=preset, seed=3) == T.random_team(size=4, preset=preset, seed=3)


def test_four_mon_rules_in_engine():
    _needs_team_size_rules()
    base = T.latest_champions_format()
    fmt = T.sized_format(base, 4)
    assert pikapro.validate(MY_TEAM.read_text(), fmt) == []
    assert pikapro.validate(MY_TEAM.read_text(), base)  # 4 is too few for the regulation itself
    b = pikapro.Battle(fmt, (MY_TEAM.read_text(), T.random_team(size=4, seed=1)), seed=0)
    assert b.space.preview_size == 360  # same 360 orders as bring-6-pick-4 ...
    m = np.asarray(b.action_mask(0), dtype=bool)[b.space.joint_size:]
    assert m.sum() == 24  # ... with the 4! orders of positions 0-3 legal
    orders = np.asarray(pikapro.rl.action_table(fmt)["preview_orders"])
    assert (orders[m] < 4).all() and not (orders[~m] < 4).all(1).any()
    with pytest.raises(ValueError):
        pikapro.Battle(base + "@@@Banana Clause", (MY_TEAM.read_text(),) * 2, seed=0)


@pytest.fixture(scope="module")
def net():
    from vgc_ai.model import ModelConfig, VgcNet

    torch.manual_seed(0)
    return VgcNet(ModelConfig.from_engine(d_model=64, n_layers=2, n_heads=4, d_ff=128)).eval()


def test_four_mon_game_with_search(net):
    """A whole 4v4 game: VgcNet + NashSearch(fast) on one side, the policy on the
    other; every action legal, and search always has sampled worlds."""
    _needs_team_size_rules()
    from vgc_ai.agents import RawAgent, SearchAgent
    from vgc_ai.nash_search import SearchConfig

    fmt = T.sized_format(T.latest_champions_format(), 4)
    for g in range(2):
        battle = pikapro.Battle(fmt, (MY_TEAM.read_text(), T.random_team(size=4, seed=g)), seed=g)
        agents = (SearchAgent(net, SearchConfig.preset("fast", greedy=True, seed=g)), RawAgent(net, seed=g))
        searched = no_worlds = 0
        while not battle.over and battle.turn <= 60:
            moved = False
            for side in (0, 1):
                if battle.over or str(battle.request_kind(side)).lower() == "wait":
                    continue
                c = agents[side].choose(battle, side)
                if c is None:
                    continue
                assert np.asarray(battle.action_mask(side), dtype=bool)[int(c)]
                if side == 0 and (agents[0].search.last or {}).get("kind") == "move":
                    searched += bool(agents[0].search.last.get("search"))
                    no_worlds += agents[0].search.last.get("fallback") == "no_worlds"
                battle.submit(side, c)
                moved = True
            assert moved
        assert searched >= 1 and no_worlds == 0


def test_belief_fallback_for_species_without_priors(tmp_path):
    """Species the usage priors lack (Reg M-D's new ones, Basculegion among them)
    get pikapro's random-battle sets instead of a bare placeholder set."""
    _needs_team_size_rules()
    from vgc_ai.belief_sampler import BeliefSampler, Priors

    real = Priors()
    assert not real.sets("Basculegion")  # the Reg M-C priors have no Basculegion
    empty = tmp_path / "priors.json"
    empty.write_text(json.dumps({"species": {}}))
    fmt = T.sized_format(T.latest_champions_format(), 4)
    b = pikapro.Battle(fmt, (T.random_team(size=4, seed=5), MY_TEAM.read_text()), seed=0)
    b.submit(0, b.legal_actions(0)[0])
    b.submit(1, b.legal_actions(1)[0])
    s = BeliefSampler(Priors(empty), seed=0)
    texts = s.sample_teams(b, 0, 4)
    assert texts and s.fallback_species == {"Incineroar", "Raichu", "Rillaboom", "Basculegion"}
    for text in texts:
        for st in T.parse_team(text):
            assert len(st["moves"]) == 4 and st["ability"], st  # a real set, not ["Protect"]
    assert len(s.determinized(b, 0, 4)) == 4


def test_play_vs_ai_sim_smoke(tmp_path, net):
    """`play_vs_ai.py --sim 4` end to end (tiny untrained net as the checkpoint)."""
    _needs_team_size_rules()
    ck = tmp_path / "tiny.pt"
    torch.save({"model": net.state_dict(), "model_cfg": {"d_model": 64, "n_layers": 2, "n_heads": 4, "d_ff": 128}}, ck)
    out = tmp_path / "sim.json"
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "play_vs_ai.py"), "--my-team", str(MY_TEAM), "--sim", "4",
         "--random-preset", "champions", "--checkpoint", str(ck), "--out", str(out), "--min-seen", "1"],
        capture_output=True, text=True, timeout=600, cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads(out.read_text())
    assert rep["games"] == 4 and 0.0 <= rep["win_rate"] <= 1.0 and rep["illegal_actions"] == 0
    assert len(rep["by_lead"]) == 6  # every lead pair of a team of 4
    assert sum(v["games"] for v in rep["by_lead"].values()) == 4
    assert "Win rate" in r.stdout


def test_client_challenge_parsing():
    from vgc_ai.showdown_client import ShowdownClient, _challenges

    fmt = T.sized_format("gen9championsvgc2026regmd", 4)
    pm = f"|pm| Tester| miku-l4-local|/challenge {fmt.replace(', ', ',')}|{fmt}|||"
    assert _challenges(pm, "miku-l4-local") == {"Tester": fmt.replace(", ", ",")}
    assert _challenges("|pm| Tester| miku-l4-local|/challenge|||", "miku-l4-local") == {}
    assert _challenges(pm, "someone-else") == {}
    c = ShowdownClient("ws://localhost:8000/showdown/websocket", "miku-l4-local", None, None, fmt=fmt,
                       team_maker=lambda i, f: T.random_team(T.base_format(f), size=4, seed=i))
    assert c._accepts(fmt.replace(", ", ","))
    assert not c._accepts("gen9championsvgc2026regmd")  # teams of 6
    assert not c._accepts("gen9championsvgc2026regmc@@@!! Min Team Size = 4, Max Team Size = 4")
    with pytest.raises(SystemExit):
        ShowdownClient("wss://sim3.psim.us/showdown/websocket", "x", None, "team")


def test_accepts_min_only_team_size_rule():
    """Showdown's challenge box may send only 'Min Team Size'; a 4-Pokémon bot team still fits."""
    from vgc_ai.showdown_client import ShowdownClient

    c = ShowdownClient.__new__(ShowdownClient)
    c.fmt = "gen9championsvgc2026regmd@@@!! Min Team Size = 4, Max Team Size = 4"
    md = "gen9championsvgc2026regmd"
    assert c._accepts(md + "@@@!! Min Team Size = 4")
    assert c._accepts(md + "@@@!! Min Team Size = 4,Max Team Size = 4")
    assert not c._accepts(md)
    assert not c._accepts(md + "@@@!! Min Team Size = 5")
    assert not c._accepts("gen9championsvgc2026regmc@@@!! Min Team Size = 4")
    assert not c._accepts(md + "@@@!! Min Team Size = 4, Sleep Clause Mod")
