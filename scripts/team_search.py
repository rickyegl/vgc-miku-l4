"""Which Reg M-D team does the model win most with? Self-play: the same checkpoint
plays both sides, so a team's score is how well the model pilots it against the
model piloting the opponent's.

  python scripts/team_search.py --checkpoint play.pt rr        # round robin of the gauntlet
  python scripts/team_search.py --checkpoint play.pt climb A   # one-Pokemon swaps from team A
"""
from __future__ import annotations

import argparse, itertools, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pikapro
import pikapro.rl as rl
from vgc_ai import policy as pol
from vgc_ai.advisor import FMT
from vgc_ai.model import ModelConfig, VgcNet

# Most-used Reg M-D builds (Pikalytics, data of Dec 11 2026); alt items for the item clause.
SETS = {
 "Rillaboom": ("Assault Vest", "Grassy Surge", "Adamant", "32 HP / 32 Atk / 2 Spe", ["Grassy Glide", "Fake Out", "Wood Hammer", "High Horsepower"], ["Miracle Seed", "Life Orb"]),
 "Sneasler": ("White Herb", "Unburden", "Adamant", "2 HP / 32 Atk / 32 Spe", ["Close Combat", "Protect", "Dire Claw", "Fake Out"], ["Grassy Seed", "Psychic Seed", "Focus Sash"]),
 "Heatran": ("Shuca Berry", "Flash Fire", "Modest", "32 HP / 32 SpA / 2 Spe", ["Earth Power", "Protect", "Heat Wave", "Flash Cannon"], ["Heatranite", "Life Orb"]),
 "Regidrago": ("Life Orb", "Dragon's Maw", "Timid", "2 HP / 32 SpA / 32 Spe", ["Dragon Energy", "Earth Power", "Draco Meteor", "Protect"], ["Dragon Fang", "Choice Scarf"]),
 "Whimsicott": ("Focus Sash", "Prankster", "Timid", "2 HP / 32 SpA / 32 Spe", ["Tailwind", "Moonblast", "Protect", "Encore"], ["Occa Berry", "Babiri Berry"]),
 "Basculegion": ("Choice Scarf", "Adaptability", "Adamant", "2 HP / 32 Atk / 32 Spe", ["Last Respects", "Aqua Jet", "Wave Crash", "Flip Turn"], ["Choice Band", "Life Orb"]),
 "Incineroar": ("Sitrus Berry", "Intimidate", "Careful", "32 HP / 14 Def / 20 SpD", ["Fake Out", "Flare Blitz", "Parting Shot", "Darkest Lariat"], ["Chople Berry", "Safety Goggles"]),
 "Garchomp": ("Life Orb", "Rough Skin", "Jolly", "2 HP / 32 Atk / 32 Spe", ["Protect", "Dragon Claw", "Rock Slide", "Stomping Tantrum"], ["Garchompite Z", "Choice Scarf"]),
 "Froslass": ("Froslassite", "Cursed Body", "Timid", "2 HP / 32 SpA / 32 Spe", ["Blizzard", "Shadow Ball", "Protect", "Aurora Veil"], ["Focus Sash"]),
 "Regieleki": ("Focus Sash", "Transistor", "Timid", "2 HP / 32 SpA / 32 Spe", ["Volt Switch", "Electroweb", "Thunderbolt", "Protect"], ["Magnet", "Life Orb"]),
 "Primarina": ("Leftovers", "Liquid Voice", "Modest", "21 HP / 24 Def / 5 SpA / 16 Spe", ["Hyper Voice", "Moonblast", "Protect", "Calm Mind"], ["Life Orb", "Sitrus Berry"]),
 "Gholdengo": ("Choice Specs", "Good as Gold", "Modest", "2 HP / 32 SpA / 32 Spe", ["Make It Rain", "Shadow Ball", "Power Gem", "Trick"], ["Life Orb", "Metal Coat"]),
 "Raichu": ("Raichunite Y", "Lightning Rod", "Timid", "2 HP / 32 SpA / 32 Spe", ["Fake Out", "Protect", "Focus Blast", "Zap Cannon"], ["Raichunite X", "Focus Sash"]),
 "Farigiraf": ("Sitrus Berry", "Armor Tail", "Bold", "29 HP / 14 Def / 23 SpD", ["Trick Room", "Helping Hand", "Psychic", "Protect"], ["Leftovers", "Mental Herb"]),
 "Charizard": ("Charizardite Y", "Blaze", "Modest", "2 HP / 32 SpA / 32 Spe", ["Heat Wave", "Weather Ball", "Solar Beam", "Protect"], ["Charizardite X", "Life Orb"]),
 "Kingambit": ("Assault Vest", "Defiant", "Adamant", "32 HP / 32 Atk / 2 SpD", ["Sucker Punch", "Kowtow Cleave", "Iron Head", "Low Kick"], ["Life Orb", "Chople Berry"]),
 "Floette-Eternal": ("Floettite", "Flower Veil", "Modest", "2 HP / 32 SpA / 32 Spe", ["Protect", "Dazzling Gleam", "Moonblast", "Calm Mind"], ["Choice Scarf", "Fairy Feather"]),
 "Salamence": ("Salamencite", "Intimidate", "Timid", "2 HP / 32 SpA / 32 Spe", ["Protect", "Hyper Voice", "Tailwind", "Draco Meteor"], ["Life Orb", "Focus Sash"]),
 "Archaludon": ("Assault Vest", "Stamina", "Modest", "32 HP / 32 SpD / 2 Spe", ["Electro Shot", "Flash Cannon", "Dragon Pulse", "Snarl"], ["Leftovers", "Rocky Helmet"]),
 "Indeedee-F": ("Rocky Helmet", "Psychic Surge", "Relaxed", "32 HP / 32 Def / 2 SpD", ["Follow Me", "Helping Hand", "Psychic", "Trick Room"], ["Sitrus Berry", "Psychic Seed"]),
 "Pelipper": ("Sitrus Berry", "Drizzle", "Modest", "2 HP / 32 SpA / 32 Spe", ["Weather Ball", "Hurricane", "Tailwind", "Wide Guard"], ["Focus Sash", "Damp Rock"]),
 "Staraptor": ("Staraptite", "Intimidate", "Jolly", "2 HP / 32 Atk / 32 Spe", ["Close Combat", "Protect", "Brave Bird", "Tailwind"], ["Choice Scarf", "Life Orb"]),
 "Dondozo": ("Leftovers", "Unaware", "Adamant", "2 HP / 32 Atk / 32 Spe", ["Order Up", "Protect", "Wave Crash", "Earthquake"], ["Sitrus Berry", "Assault Vest"]),
 "Tatsugiri-Curly": ("Tatsugirinite", "Commander", "Timid", "2 HP / 32 SpA / 32 Spe", ["Protect", "Muddy Water", "Draco Meteor", "Icy Wind"], ["Choice Scarf", "Focus Sash"]),
 "Ninetales-Alola": ("Light Clay", "Snow Warning", "Timid", "2 HP / 32 SpA / 32 Spe", ["Blizzard", "Aurora Veil", "Protect", "Encore"], ["Focus Sash", "Choice Scarf"]),
 "Latios": ("Life Orb", "Levitate", "Timid", "2 HP / 32 SpA / 32 Spe", ["Luster Purge", "Draco Meteor", "Protect", "Tailwind"], ["Latiosite", "Choice Scarf"]),
 "Terrakion": ("Life Orb", "Justified", "Jolly", "2 HP / 32 Atk / 32 Spe", ["Rock Slide", "Protect", "Close Combat", "High Horsepower"], ["Focus Sash", "Choice Band"]),
 "Annihilape": ("Sitrus Berry", "Defiant", "Adamant", "29 HP / 1 Atk / 30 SpD / 6 Spe", ["Rage Fist", "Protect", "Drain Punch", "Bulk Up"], ["Choice Scarf", "Leftovers"]),
 "Swampert": ("Swampertite", "Torrent", "Adamant", "2 HP / 32 Atk / 32 Spe", ["Protect", "Wave Crash", "Ice Punch", "High Horsepower"], ["Leftovers", "Sitrus Berry"]),
 "Grimmsnarl": ("Light Clay", "Prankster", "Careful", "32 HP / 19 Def / 15 SpD", ["Light Screen", "Reflect", "Parting Shot", "Spirit Break"], ["Sitrus Berry", "Roseli Berry"]),
 "Gardevoir": ("Gardevoirite", "Trace", "Modest", "2 HP / 32 SpA / 32 Spe", ["Protect", "Hyper Voice", "Expanding Force", "Thunderbolt"], ["Choice Scarf", "Focus Sash"]),
 "Talonflame": ("Sharp Beak", "Gale Wings", "Jolly", "2 HP / 32 Atk / 32 Spe", ["Tailwind", "Flare Blitz", "Protect", "Dual Wingbeat"], ["Focus Sash", "Expert Belt"]),
 "Gengar": ("Gengarite", "Cursed Body", "Timid", "2 HP / 32 SpA / 32 Spe", ["Shadow Ball", "Protect", "Sludge Bomb", "Perish Song"], ["Focus Sash", "Choice Scarf"]),
 "Venusaur": ("Focus Sash", "Chlorophyll", "Modest", "2 Def / 32 SpA / 32 Spe", ["Leaf Storm", "Sludge Bomb", "Sleep Powder", "Protect"], ["Venusaurite", "Life Orb"]),
 "Sylveon": ("Fairy Feather", "Pixilate", "Modest", "32 HP / 2 Def / 32 SpA", ["Hyper Voice", "Hyper Beam", "Detect", "Quick Attack"], ["Choice Specs", "Leftovers"]),
}
# C's in-game Team 2 sets where they differ from the usage build.
TEAM2_GARCHOMP = ("Life Orb", "Rough Skin", "Adamant", "32 Atk / 2 SpD / 32 Spe", ["Earthquake", "Rock Slide", "Dragon Claw", "Protect"], ["Garchompite Z", "Choice Scarf"])

# Top Reg M-D tournament teams (Pokemon Zone / Pikalytics, Dec 4-12 2026), with items where the source gave them.
GAUNTLET = {
 "Shishio_Ax": [("Sneasler", "Focus Sash"), ("Kingambit", "Life Orb"), ("Rillaboom", "Assault Vest"), ("Incineroar", "Sitrus Berry"), ("Garchomp", "Garchompite Z"), ("Floette-Eternal", "Floettite")],
 "TKL": [("Pelipper", "Sitrus Berry"), ("Venusaur", "Focus Sash"), ("Archaludon", "Assault Vest"), ("Charizard", "Charizardite Y"), ("Swampert", "Swampertite"), ("Grimmsnarl", "Light Clay")],
 "Testing444": [("Whimsicott", "Focus Sash"), ("Charizard", "Charizardite Y"), ("Garchomp", "Life Orb"), ("Floette-Eternal", "Floettite"), ("Basculegion", "Choice Band"), ("Kingambit", "Assault Vest")],
 "Leon000": [("Latios", "Life Orb"), ("Annihilape", "Sitrus Berry"), ("Raichu", "Raichunite Y"), ("Rillaboom", "Assault Vest"), ("Ninetales-Alola", "Light Clay"), ("Heatran", "Heatranite")],
 "FarigiBoy": [("Heatran", "Heatranite"), ("Farigiraf", "Sitrus Berry"), ("Staraptor", "Staraptite"), ("Rillaboom", "Assault Vest"), ("Regidrago", "Choice Scarf"), ("Primarina", "Life Orb")],
 "lorcylovesyou": [("Sneasler", None), ("Rillaboom", None), ("Salamence", "Salamencite"), ("Heatran", None), ("Raichu", "Raichunite Y"), ("Primarina", None)],
 "AdityaKS": [("Regidrago", "Life Orb"), ("Indeedee-F", "Sitrus Berry"), ("Gardevoir", "Gardevoirite"), ("Talonflame", "Expert Belt"), ("Terrakion", "Focus Sash"), ("Gengar", "Gengarite")],
 "Mahir_X": [("Regieleki", None), ("Sylveon", None), ("Sneasler", None), ("Rillaboom", None), ("Garchomp", "Garchompite Z"), ("Kingambit", None)],
 "C_Team2": [("Charizard", "Charizardite Y"), ("Venusaur", "Focus Sash"), ("Farigiraf", "Sitrus Berry"), ("Garchomp*", "Life Orb"), ("Incineroar", "Chople Berry"), ("Sylveon", "Fairy Feather")],
}


def team_text(mons) -> str:
    """mons: [(species, item or None)]; items follow the item clause (later duplicates take an alt)."""
    used, out = set(), []
    for sp, item in mons:
        s = TEAM2_GARCHOMP if sp == "Garchomp*" else SETS[sp]
        sp = {"Tatsugiri-Curly": "Tatsugiri"}.get(sp.rstrip("*"), sp.rstrip("*"))  # Curly is the base form
        it = item or s[0]
        for cand in [it, s[0], *s[5], "Sitrus Berry", "Leftovers", "Focus Sash", "Life Orb", "Shuca Berry", "Chople Berry"]:
            if cand not in used:
                it = cand
                break
        used.add(it)
        out.append(f"{sp} @ {it}\nAbility: {s[1]}\nLevel: 50\nEVs: {s[3]}\n{s[2]} Nature\n" + "\n".join("- " + m for m in s[4]))
    return "\n\n".join(out)


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    net = VgcNet(ModelConfig(**(d["cfg"].get("model") or {})))
    net.load_state_dict(d["model"])
    return net.eval()


@torch.no_grad()
def play(net, pairs, games_per_pair: int, seed: int = 1, n: int = 256, greedy=False):
    """pairs: [(textA, textB)]. Both orders are played, half each. Returns A's score per pair."""
    eps = []
    for a, b in pairs:
        eps += [(a, b, 0), (b, a, 1)]  # (player0 team, player1 team, which is A: 0 -> player0)
    env = rl.VecEnv(FMT, n=n, seed=seed, observation="tokens", opponent="external", teams=[(x, y) for x, y, _ in eps],
                    max_turns=100, record=True)
    out = env.reset(seed=seed)
    rows0, rows1 = torch.arange(0, 2 * n, 2), torch.arange(1, 2 * n, 2)
    need = games_per_pair * len(pairs)
    score = np.zeros(len(pairs)); count = np.zeros(len(pairs))
    episode = np.arange(n)  # episode number each battle is playing
    done_total = 0
    while done_total < need:
        act, _, _ = pol.act_env([(net, rows0), (net, rows1)], out.obs, out.masks, out.min_switches, env.pair_mask, "cpu", greedy=greedy)
        out = env.step(np.ascontiguousarray(act, dtype=np.int64))
        for i in np.flatnonzero(out.done):
            e = int(episode[i]); k = e % len(eps); p = k // 2
            w = int(out.winner[i])
            if count[p] < games_per_pair:
                a_is = eps[k][2]
                score[p] += 0.5 if w == 2 else float(w == a_is)
                count[p] += 1
                done_total += 1
            episode[i] += n
    return score / np.maximum(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("mode", choices=["check", "rr", "climb"])
    ap.add_argument("start", nargs="?")
    ap.add_argument("--out", default="team_search.json")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget", type=float, default=1500, help="seconds before a resumable stop")
    ap.add_argument("--allow-new", action="store_true", help="also try Pokemon new in Reg M-D")
    ap.add_argument("--greedy", action="store_true", help="argmax play (near-deterministic); default samples the policy")
    a = ap.parse_args()
    torch.set_num_threads(4)
    texts = {k: team_text(v) for k, v in GAUNTLET.items()}
    for k, t in texts.items():
        bad = pikapro.validate(t, FMT)
        if bad:
            print("INVALID", k, bad)
    if a.mode == "check":
        return
    net = load(a.checkpoint)
    if a.mode == "rr":
        names = list(texts)
        pairs = list(itertools.combinations(names, 2))
        t0 = time.time()
        res = play(net, [(texts[x], texts[y]) for x, y in pairs], a.games, a.seed, greedy=a.greedy)
        tab = {x: {} for x in names}
        for (x, y), s in zip(pairs, res):
            tab[x][y] = float(s); tab[y][x] = 1 - float(s)
        avg = {x: float(np.mean(list(tab[x].values()))) for x in names}
        for x in sorted(names, key=lambda z: -avg[z]):
            print(f"{x:14s} {avg[x]:.3f} " + " ".join(f"{tab[x].get(y, float('nan')):.2f}" for y in names))
        print(f"{len(pairs) * a.games} games in {time.time() - t0:.0f}s")
        json.dump({"table": tab, "avg": avg, "games_per_pair": a.games}, open(a.out, "w"), indent=1)
    elif a.mode == "climb":
        climb(net, a)


# Pokemon the model trained with: Reg M-C's list (M-D added these, so the model has never seen them).
NEW_IN_MD = {"Heatran", "Latios", "Regidrago", "Regieleki", "Terrakion", "Dondozo", "Tatsugiri-Curly"}


def score_vs(net, team, opps, games, seed):
    texts = {k: team_text(v) for k, v in GAUNTLET.items()}
    res = play(net, [(team_text(team), texts[o]) for o in opps], games, seed)
    return float(np.mean(res)), [float(x) for x in res]


def climb(net, a):
    """Greedy one-swap hill climb from GAUNTLET[start] against the other tournament teams;
    resumable through --out."""
    opps = [k for k in GAUNTLET if k not in (a.start, "C_Team2")]
    state = json.load(open(a.out)) if Path(a.out).exists() else {"team": GAUNTLET[a.start], "rounds": []}
    team = [tuple(x) for x in state["team"]]
    pool = [sp for sp in SETS if sp not in NEW_IN_MD] if not a.allow_new else list(SETS)
    while len(state["rounds"]) < a.rounds:
        rnd = state.setdefault("current", {"base": None, "cands": {}})
        if rnd["base"] is None:
            rnd["base"] = score_vs(net, team, opps, a.games, a.seed + 1000 * len(state["rounds"]))
            json.dump(state, open(a.out, "w"), indent=1)
        have = {sp.rstrip("*") for sp, _ in team}
        cands = []
        for j in range(6):
            for sp in pool:
                if sp in have or sp.split("-")[0] in {h.split("-")[0] for h in have}:
                    continue
                t = list(team); t[j] = (sp, None)
                if not pikapro.validate(team_text(t), FMT):
                    cands.append((f"{j}:{sp}", t))
        t0 = time.time()
        todo = [(k, t) for k, t in cands if k not in rnd["cands"]]
        B = 24  # candidates per batch: one env, many pairs
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            texts = {k: team_text(v) for k, v in GAUNTLET.items()}
            pairs = [(team_text(t), texts[o]) for _, t in batch for o in opps]
            res = play(net, pairs, a.games, a.seed + 1000 * len(state["rounds"]) + 7)
            for b, (k, _) in enumerate(batch):
                r = res[b * len(opps):(b + 1) * len(opps)]
                rnd["cands"][k] = [float(np.mean(r)), [float(x) for x in r]]
            json.dump(state, open(a.out, "w"), indent=1)
            print(f"round {len(state['rounds'])}: {len(rnd['cands'])}/{len(cands)} candidates, {time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > a.budget:
                return
        best = sorted(rnd["cands"].items(), key=lambda kv: -kv[1][0])[:8]
        print("base", round(rnd["base"][0], 3), "best", [(k, round(v[0], 3)) for k, v in best], flush=True)
        # Re-check the top 5 with fresh games before accepting one.
        top = [(k, dict(cands)[k]) for k, _ in best[:5]]
        seed2 = a.seed + 999 + 1000 * len(state["rounds"])
        base2 = score_vs(net, team, opps, a.games * 2, seed2)[0]
        rec = [(k, score_vs(net, t, opps, a.games * 2, seed2)[0], t) for k, t in top]
        rec.sort(key=lambda x: -x[1])
        print("recheck base", round(base2, 3), [(k, round(s, 3)) for k, s, _ in rec], flush=True)
        entry = {"base": rnd["base"][0], "base_recheck": base2, "top": [(k, s) for k, s, _ in rec]}
        if rec[0][1] > base2 + 0.01:
            team = rec[0][2]; entry["took"] = rec[0][0]
        state["rounds"].append(entry); state["team"] = team; state.pop("current")
        json.dump(state, open(a.out, "w"), indent=1)
        if "took" not in entry:
            print("no swap beats the team", flush=True)
            break
    print("TEAM", team, flush=True)
    print(team_text(team), flush=True)


if __name__ == "__main__":
    main()
