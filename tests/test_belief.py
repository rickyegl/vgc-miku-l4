import numpy as np
import pikapro
import pytest

from vgc_ai import belief_sampler as bs
from vgc_ai import teams as T
from vgc_ai.tokenizer import FORMAT


def _midgame(seed, turns=8):
    rt = pikapro.RandomTeams(FORMAT, "sets")
    a, b_ = rt.team(500 + seed), rt.team(600 + seed)
    b = pikapro.Battle(FORMAT, (a, b_), seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(turns):
        if b.over:
            break
        for s in (0, 1):
            la = b.legal_actions(s)
            if len(la):
                b.submit(s, int(rng.choice(la)))
    return b, b_


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_samples_keep_revealed_info_and_actor_view(seed):
    b, _ = _midgame(seed)
    if b.over:
        pytest.skip("battle ended early")
    known = bs.foe_knowledge(b, 0)
    sampler = bs.BeliefSampler(seed=seed)
    texts = sampler.sample_teams(b, 0, 6)
    assert texts
    x = b.encode_tokens(0)
    for text in texts:
        assert pikapro.validate(text, FORMAT) == []
        sets = T.parse_team(text)
        assert [T.to_id(s["species"]) for s in sets] == [T.to_id(m.species) for m in known]
        for s, m in zip(sets, known):
            ids = {T.to_id(mv) for mv in s["moves"]}
            assert set(m.revealed_moves) <= ids
            if m.item:
                assert T.to_id(s["item"]) == m.item
        d = b.determinize(1, text, 0)
        assert np.abs(d.encode_tokens(0) - x).max() == 0.0
        assert sorted(d.legal_actions(0)) == sorted(b.legal_actions(0))


def test_true_team_rarely_violates_speed_facts():
    sampler = bs.BeliefSampler(seed=0)
    facts = bad = 0
    for g in range(40):
        b, truth = _midgame(100 + g, 10)
        if b.over:
            continue
        f = bs.speed_facts(b, 0)
        facts += len(f)
        bad += sampler._violations(b, 0, truth, f) or 0
    assert facts > 10
    assert bad <= max(1, facts // 20)


def test_base_keeps_species_that_contain_mega():
    assert bs._base("Meganium, L50") == "meganium"
    assert bs._base("Yanmega") == "yanmega"
    assert bs._base("Meganium-Mega") == "meganium"
    assert bs._base("Charizard-Mega-X, L50, M") == "charizard"
    assert bs._base("Venusaur-Mega") == "venusaur"


def test_field_condition_start_and_end_share_a_key():
    start = "|-fieldstart|move: Trick Room|[of] p1a: Cresselia".split("|")
    end = "|-fieldend|move: Trick Room".split("|")
    assert bs._condition_key(start) == bs._condition_key(end)
    t_start = "|-fieldstart|move: Electric Terrain|[from] ability: Electric Surge|[of] p2a: Pincurchin".split("|")
    assert bs._condition_key(t_start) == bs._condition_key("|-fieldend|move: Electric Terrain".split("|"))
    p1 = bs._condition_key("|-sidestart|p1: Alice|move: Tailwind".split("|"))
    p2 = bs._condition_key("|-sideend|p2: Bob|move: Tailwind".split("|"))
    assert p1 != p2 and p1 == bs._condition_key("|-sideend|p1: Alice|move: Tailwind".split("|"))
