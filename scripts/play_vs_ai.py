"""Play your own team against the AI, or stress-test it, in Champions VGC.

Export your team from pokemon-zone.com (or Showdown's teambuilder) as text
into `my_team.txt`. A team of 4 plays 2+2 (two active, two in back, no
picking at preview); a team of 6 plays the regular bring 6 pick 4. The AI
gets a fresh random team legal in the current Champions regulation every
game (`--random-preset champions`), or one drawn from a team pool's sets
(`--random-preset pool`).

Three modes:

    # Play in this terminal: numbered choices, `q` quits, `r` starts a rematch.
    python scripts/play_vs_ai.py --my-team my_team.txt --cli

    # Play in a browser on a local Showdown server (this computer only).
    python scripts/play_vs_ai.py --my-team my_team.txt --showdown --start-server

    # Stress test: N games of your team (piloted by the AI) vs random teams.
    python scripts/play_vs_ai.py --my-team my_team.txt --sim 100

Search (NashSearch, `--search-preset fast`) is on for --cli and --showdown
and off for --sim, where it doubles the time per game; `--search` or
`--no-search` overrides either.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pikapro  # noqa: E402

from vgc_ai import teams as T  # noqa: E402

CHECKPOINTS = ("runs/l4_v2_unstick_results/latest.pt", "runs/l4_v2_unstick/latest.pt")
P = ("p1", "p2")


# ----------------------------------------------------------------- setup


def find_checkpoint(path: str | None) -> Path:
    cands = [path] if path else list(CHECKPOINTS)
    for c in cands:
        p = Path(c)
        p = p if p.is_absolute() else ROOT / p
        if p.exists():
            return p
    raise SystemExit(
        f"no checkpoint at {', '.join(cands)}: pass --checkpoint (the 192M model's latest.pt; "
        "checkpoints are not in the git repo)"
    )


def make_agent(net, args, seed: int, name: str):
    from vgc_ai.agents import RawAgent, SearchAgent
    from vgc_ai.nash_search import SearchConfig

    if args.search:
        cfg = SearchConfig.preset(args.search_preset, greedy=not args.sample, device=args.device, seed=seed)
        return SearchAgent(net, cfg, name=name)
    return RawAgent(net, greedy=not args.sample, device=args.device, seed=seed, name=name)


def ai_team(args, i: int) -> str:
    return T.random_team(args.format, size=args.team_size, preset=args.random_preset, seed=args.seed * 100_003 + i)


def species_of(details: str) -> str:
    return details.split(",")[0].strip()


def leads(battle, side: int) -> tuple[str, str] | None:
    """The species `side` led with (its first two switch-ins)."""
    found = {}
    for ln in battle.log(P[side]):
        parts = ln.split("|")
        if len(parts) > 3 and parts[1] in ("switch", "drag") and parts[2][:3] in (f"{P[side]}a", f"{P[side]}b"):
            found.setdefault(parts[2][:3], species_of(parts[3]))
        if len(found) == 2:
            return tuple(sorted(found.values()))
    return None


def brought(battle, side: int) -> set[str]:
    """The species `side` sent out during the battle (base species, no Mega)."""
    out = set()
    for ln in battle.log(P[side]):
        parts = ln.split("|")
        if len(parts) > 3 and parts[1] in ("switch", "drag") and parts[2].startswith(P[side]):
            out.add(re.sub(r"-Mega(-[XY])?$", "", species_of(parts[3])))
    return out


# ------------------------------------------------------------ the --cli view


def _hp(cond: str) -> str:
    return cond.split(" ")[0] if cond else "?"


def render(battle, me: int) -> str:
    """A compact view of the battle from `me`'s side."""
    v = battle.view(me)
    req = json.loads(battle.request_json(me) or "{}")
    if "preview" in str(battle.request_kind(me)).lower():
        team = (req.get("side") or {}).get("pokemon", [])
        theirs = [p.species_name for p in v.opponent_team.values()]
        return "--- Team preview ---\nThem: " + ", ".join(theirs) + "\nYou:  " + ", ".join(
            species_of(p["details"]) for p in team)
    lines = [f"--- Turn {v.turn} ---"]
    field = []
    if v.weather:
        field.append("weather: " + ", ".join(str(k) for k in v.weather))
    if v.fields:
        field.append("field: " + ", ".join(str(k) for k in v.fields))
    if v.side_conditions:
        field.append("your side: " + ", ".join(str(k) for k in v.side_conditions))
    if v.opponent_side_conditions:
        field.append("their side: " + ", ".join(str(k) for k in v.opponent_side_conditions))
    if field:
        lines.append(" | ".join(field))

    def mon(p, own=False):
        if p is None:
            return "(empty)"
        hp = f"{p.current_hp}/{p.max_hp}" if own else f"{round(100 * (p.current_hp_fraction or 0))}%"
        bits = [p.species_name if hasattr(p, "species_name") else str(p.species), hp]
        if p.status:
            bits.append(str(p.status).upper())
        boosts = {k: x for k, x in (p.boosts or {}).items() if x}
        if boosts:
            bits.append(" ".join(f"{k}{x:+d}" for k, x in boosts.items()))
        if p.is_mega:
            bits.append("Mega")
        if not own and p.item not in (None, "", "unknown_item"):
            bits.append(f"@{p.item}")
        return " ".join(bits)

    lines.append("Them: " + "  |  ".join(mon(p) for p in v.opponent_active_pokemon))
    lines.append("You:  " + "  |  ".join(mon(p, own=True) for p in v.active_pokemon))
    bench = [p for p in (req.get("side") or {}).get("pokemon", []) if not p.get("active")]
    if bench:
        lines.append("Bench: " + ", ".join(f"{species_of(p['details'])} {_hp(p['condition'])}" for p in bench))
    return "\n".join(lines)


def describe_part(part: str, req: dict, battle, me: int) -> str:
    """A slot's part of a Showdown choice (`move 2 1 mega`, `switch 3`) in words."""
    w = part.split()
    team = (req.get("side") or {}).get("pokemon", [])
    if w[0] == "move":
        slot = int(req.get("_slot", 0))
        moves = req["active"][slot]["moves"]
        n = int(w[1])
        name = moves[n - 1]["move"] if n - 1 < len(moves) else f"move {n}"
        extra = ""
        if len(w) > 2 and re.fullmatch(r"-?\d", w[2]):
            t = int(w[2])
            if t > 0:
                foes = battle.view(me).opponent_active_pokemon
                tgt = foes[t - 1] if t - 1 < len(foes) and foes[t - 1] is not None else None
                extra = f" -> {tgt.species_name if tgt else f'foe {t}'}"
            else:
                mine = battle.view(me).active_pokemon
                tgt = mine[-t - 1] if -t - 1 < len(mine) and mine[-t - 1] is not None else None
                extra = f" -> {tgt.species_name if tgt else 'ally'} (yours)"
        return name + extra + (" + Mega" if "mega" in w else "")
    if w[0] == "switch":
        p = team[int(w[1]) - 1]
        return f"switch to {species_of(p['details'])} ({_hp(p['condition'])})"
    if w[0] == "pass":
        return "pass"
    if w[0] == "team":
        order = [team[int(c) - 1] for c in w[1]]
        names = [species_of(p["details"]) for p in order]
        if len(names) <= 2:
            return " + ".join(names)
        return f"lead {names[0]} + {names[1]}, back {', '.join(names[2:])}"
    return part


def ask(prompt: str, options: list[str]) -> int | str:
    for i, o in enumerate(options, 1):
        print(f"  {i:>2}. {o}")
    while True:
        s = input(prompt).strip().lower()
        if s in ("q", "r"):
            return s
        if s.isdigit() and 1 <= int(s) <= len(options):
            return int(s) - 1
        print(f"  type 1-{len(options)}, q to quit or r for a rematch")


def human_choice(battle, me: int):
    """Ask the player for a whole choice; returns an action index, 'q' or 'r'."""
    acts = list(battle.legal_actions(me))
    texts = [str(c) for c in battle.legal_choices(me)]
    req = json.loads(battle.request_json(me) or "{}")
    kind = str(battle.request_kind(me)).lower()
    if "preview" in kind:
        # Orders of all four (2+2), or picks of 4 from 6: group by the lead pair first.
        by_lead = defaultdict(list)
        for a, t in zip(acts, texts):
            digits = t.split()[1]
            by_lead[tuple(sorted(digits[:2]))].append((a, t))
        lead_keys = sorted(by_lead)
        team = (req.get("side") or {}).get("pokemon", [])
        names = lambda key: " + ".join(species_of(team[int(c) - 1]["details"]) for c in key)
        k = ask("Lead pair> ", [names(key) for key in lead_keys])
        if isinstance(k, str):
            return k
        opts = by_lead[lead_keys[k]]
        if len(opts) == 1:
            return opts[0][0]
        k = ask("Order> ", [describe_part(t, req, battle, me) for _, t in opts])
        return k if isinstance(k, str) else opts[k][0]
    parts = [t.split(", ") for t in texts]
    if len(parts[0]) == 1:  # one slot to answer (a forced switch of one Pokemon)
        k = ask("Choice> ", [describe_part(t, {**req, "_slot": _slot_of(req, 0)}, battle, me) for t in texts])
        return k if isinstance(k, str) else acts[k]
    first = list(dict.fromkeys(p[0] for p in parts))
    a_name = _active_name(req, 0)
    print(f"{a_name}:")
    k = ask(f"{a_name}> ", [describe_part(p, {**req, '_slot': 0}, battle, me) for p in first])
    if isinstance(k, str):
        return k
    rest = [(a, p[1]) for a, p in zip(acts, parts) if p[0] == first[k]]
    if len(rest) == 1:
        return rest[0][0]
    b_name = _active_name(req, 1)
    print(f"{b_name}:")
    k = ask(f"{b_name}> ", [describe_part(p, {**req, '_slot': 1}, battle, me) for _, p in rest])
    return k if isinstance(k, str) else rest[k][0]


def _active_name(req: dict, slot: int) -> str:
    act = [p for p in (req.get("side") or {}).get("pokemon", []) if p.get("active")]
    return species_of(act[slot]["details"]) if slot < len(act) else f"slot {slot + 1}"


def _slot_of(req: dict, i: int) -> int:
    fs = req.get("forceSwitch")
    if fs:
        return [k for k, x in enumerate(fs) if x][i]
    return i


_SHOW = ("move", "switch", "drag", "faint", "-damage", "-heal", "-mega", "-status", "-boost", "-unboost",
         "-supereffective", "-resisted", "-immune", "-crit", "-miss", "-fail", "-weather", "-fieldstart",
         "-fieldend", "-sidestart", "-sideend", "-enditem", "-item", "-ability", "cant", "-activate", "win", "tie")


def show_events(battle, me: int, cursor: int) -> int:
    for ln in battle.log(P[me], cursor):
        parts = ln.split("|")
        if len(parts) > 3 and parts[1] in ("switch", "drag"):
            print(f"   {parts[2]} comes in ({parts[4] if len(parts) > 4 else ''})")
        elif len(parts) > 1 and parts[1] in _SHOW:
            print("   " + " ".join(x for x in parts[1:] if x and not x.startswith("[still]")))
    return battle.event_count


def play_cli(args, net) -> None:
    me = 0
    game = 0
    while True:
        theirs = ai_team(args, game)
        battle = pikapro.Battle(args.fmt, (args.my_text, theirs), seed=args.seed + game)
        ai = make_agent(net, args, args.seed + game, "ai")
        ai.start(battle, 1 - me, theirs, args.seed + game)
        print(f"\n=== Game {game + 1}: your {args.team_size} vs a random {args.random_preset} team ({args.fmt}) ===")
        cursor = 0
        verdict = None
        while not battle.over:
            cursor = show_events(battle, me, cursor)
            mine = str(battle.request_kind(me)).lower()
            if "wait" not in mine:
                print(render(battle, me))
                c = human_choice(battle, me)
                if c == "q":
                    return
                if c == "r":
                    verdict = "rematch"
                    break
                battle.submit(me, int(c))
            if not battle.over and "wait" not in str(battle.request_kind(1 - me)).lower():
                t0 = time.perf_counter()
                c = ai.choose(battle, 1 - me)
                if c is not None:
                    battle.submit(1 - me, c)
                if args.search:
                    print(f"   (AI thought for {time.perf_counter() - t0:.1f}s)")
        if verdict is None:
            show_events(battle, me, cursor)
            w = battle.winner
            print("\nYou won!" if w == me else "\nThe AI won." if w == 1 - me else "\nTie.")
            s = input("r for a rematch, anything else quits> ").strip().lower()
            if s != "r":
                return
        game += 1


# ------------------------------------------------------- the --showdown mode


def play_showdown(args) -> None:
    uri = "ws://localhost:8000/showdown/websocket"
    server = None
    if args.start_server:
        sd = ROOT / "vendor" / "pokemon-showdown"
        if not (sd / "pokemon-showdown").exists():
            raise SystemExit(f"no Showdown checkout at {sd} (vendor/fetch.sh fetches it)")
        server = subprocess.Popen(["node", "pokemon-showdown", "start", "8000", "--no-security"], cwd=sd,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(90):
            try:
                urllib.request.urlopen("http://localhost:8000", timeout=1)
                break
            except OSError:
                time.sleep(1)
    reg = next((r["name"] for r in pikapro.regulations() if r["vgc"] == T.base_format(args.fmt)), "?")
    challenge = f"/challenge {args.username}, {args.fmt}"
    print("\n1. Open http://localhost:8000 in Chrome on this computer and pick any name.")
    print(f"2. Teambuilder: new team in [Gen 9 Champions] VGC 2026 Reg {reg}, Import from text, paste {args.my_team}.")
    print(f"3. In any chat box type: {challenge}")
    print("   The AI accepts, with a fresh random team each game. Ctrl+C stops it.\n")
    cmd = [sys.executable, "-m", "vgc_ai.showdown_client", "--checkpoint", str(args.checkpoint), "--uri", uri,
           "--username", args.username, "--accept", "--games", str(args.games), "--format", T.base_format(args.fmt),
           "--team-size", str(args.team_size), "--random-team", "--random-preset", args.random_preset,
           "--seed", str(args.seed), "--device", args.device, "--out", str(ROOT / "runs/showdown/play_vs_ai.json")]
    if args.search:
        cmd += ["--search", "--search-preset", args.search_preset]
    if args.sample:
        cmd += ["--sample"]
    try:
        subprocess.run(cmd, cwd=ROOT, check=False)
    finally:
        if server is not None:
            server.terminate()


# ------------------------------------------------------------ the --sim mode


def run_game(a, b, team_a: str, team_b: str, seed: int, fmt: str, max_turns: int = 100):
    battle = pikapro.Battle(fmt, (team_a, team_b), seed=seed)
    agents = (a, b)
    a.start(battle, 0, team_a, seed)
    b.start(battle, 1, team_b, seed + 1)
    illegal = 0
    while not battle.over and battle.turn <= max_turns:
        progressed = False
        for side in (0, 1):
            if battle.over or str(battle.request_kind(side)).lower() == "wait":
                continue
            c = agents[side].choose(battle, side)
            if c is None:
                continue
            if not np.asarray(battle.action_mask(side), dtype=bool)[int(c)]:
                illegal += 1
            battle.submit(side, c)
            progressed = True
        if not progressed:
            break
    return battle, illegal


def simulate(args, net, n: int) -> dict:
    from vgc_ai.agents import wilson

    score = 0.0
    lead_stats = defaultdict(lambda: [0.0, 0])
    met = Counter()
    beat_us = Counter()
    illegal = 0
    no_worlds = 0
    move_turns = 0
    turns = []
    t0 = time.time()
    my_species = [s["species"] for s in T.parse_team(args.my_text)]
    for i in range(n):
        theirs = ai_team(args, i)
        me = i % 2  # alternate seats
        mine_agent = make_agent(net, args, args.seed + 2 * i, "me")
        ai_agent = make_agent(net, args, args.seed + 2 * i + 1, "ai")
        agents = (mine_agent, ai_agent) if me == 0 else (ai_agent, mine_agent)
        teams = (args.my_text, theirs) if me == 0 else (theirs, args.my_text)
        if args.search:
            for ag in agents:
                _count_search(ag)
        battle, bad = run_game(*agents, *teams, seed=args.seed + i, fmt=args.fmt)
        illegal += bad
        w = battle.winner
        s = 1.0 if w == me else 0.0 if w == 1 - me else 0.5
        score += s
        turns.append(int(battle.turn))
        lp = leads(battle, me)
        if lp:
            lead_stats[lp][0] += s
            lead_stats[lp][1] += 1
        for sp in brought(battle, 1 - me):
            met[sp] += 1
            beat_us[sp] += 1.0 - s
        if args.search:
            for ag in agents:
                no_worlds += ag._no_worlds
                move_turns += ag._moves
        if args.verbose or (i + 1) % max(1, n // 10) == 0:
            print(f"[{i + 1}/{n}] {score:.1f} won ({time.time() - t0:.0f}s)", flush=True)
    lo, hi = wilson(score, n)
    pairs = [tuple(sorted(p)) for p in combinations(my_species, 2)]
    by_lead = {f"{a} + {b}": (lead_stats[(a, b)][0], lead_stats[(a, b)][1]) for a, b in pairs}
    for k, (w, c) in lead_stats.items():  # a Mega or forme name the team text spells differently
        name = f"{k[0]} + {k[1]}"
        if name not in by_lead:
            by_lead[name] = (w, c)
    threats = sorted(((beat_us[s] / met[s], met[s], s) for s in met if met[s] >= args.min_seen), reverse=True)
    return {
        "games": n, "format": args.fmt, "preset": args.random_preset, "search": bool(args.search),
        "win_rate": score / n if n else 0.0, "ci95": [lo, hi], "mean_turns": float(np.mean(turns)) if turns else 0.0,
        "by_lead": {k: {"won": w, "games": c} for k, (w, c) in by_lead.items()},
        "threats": [{"species": s, "lost": round(r * c, 1), "games": c, "loss_rate": r} for r, c, s in threats[:10]],
        "illegal_actions": illegal, "no_worlds": no_worlds, "search_move_turns": move_turns,
        "seconds": time.time() - t0,
    }


def _count_search(agent) -> None:
    agent._no_worlds = 0
    agent._moves = 0
    inner = agent.choose

    def choose(battle, side):
        c = inner(battle, side)
        last = agent.search.last or {}
        if last.get("kind") == "move":
            agent._moves += 1
            agent._no_worlds += last.get("fallback") == "no_worlds"
        return c

    agent.choose = choose


def print_report(r: dict, my_team: str) -> None:
    lo, hi = r["ci95"]
    print(f"\nYour team ({my_team}) vs {r['games']} random {r['preset']} teams, {r['format']}, "
          f"search {'on' if r['search'] else 'off'}:")
    print(f"  Win rate {100 * r['win_rate']:.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f}%), "
          f"{r['mean_turns']:.1f} turns a game")
    print("  By lead pair:")
    for k, v in sorted(r["by_lead"].items(), key=lambda kv: -kv[1]["games"]):
        rate = f"{100 * v['won'] / v['games']:.0f}%" if v["games"] else "-"
        print(f"    {k:<36} {rate:>5} of {v['games']}")
    if r["threats"]:
        print("  Species that beat you most (loss rate when they came out):")
        for t in r["threats"][:5]:
            print(f"    {t['species']:<20} lost {t['lost']:g} of {t['games']} ({100 * t['loss_rate']:.0f}%)")
    print(f"  Illegal actions: {r['illegal_actions']}; search turns without sampled worlds: {r['no_worlds']}")


# ------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cli", action="store_true", help="play in this terminal")
    mode.add_argument("--showdown", action="store_true", help="play in a browser on a local Showdown server")
    mode.add_argument("--sim", type=int, metavar="N", help="N automated games of your team vs random teams")
    ap.add_argument("--my-team", required=True, help="Showdown export text of your team (4 or 6 Pokemon)")
    ap.add_argument("--checkpoint", default=None, help=f"model checkpoint (default: the first of {', '.join(CHECKPOINTS)})")
    ap.add_argument("--team-size", type=int, default=None, help="4 (2+2) or 6 (bring 6 pick 4); default: your team's")
    ap.add_argument("--random-preset", choices=("champions", "pool"), default="champions")
    ap.add_argument("--format", default=None, help="Champions VGC format (default: the newest pikapro knows)")
    ap.add_argument("--search", action=argparse.BooleanOptionalAction, default=None,
                    help="NashSearch for the AI (default: on for --cli/--showdown, off for --sim)")
    ap.add_argument("--search-preset", choices=("fast", "live"), default="fast")
    ap.add_argument("--sample", action="store_true", help="sample from the policy instead of its best choice")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--username", default="miku-l4-local", help="--showdown: the AI's name on the server")
    ap.add_argument("--games", type=int, default=100, help="--showdown: games to accept before stopping")
    ap.add_argument("--start-server", action="store_true", help="--showdown: start vendor/pokemon-showdown on port 8000")
    ap.add_argument("--min-seen", type=int, default=3, help="--sim: list a threat only after this many games")
    ap.add_argument("--out", default=None, help="--sim: write the report as JSON here")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    args.my_text = Path(args.my_team).read_text()
    size = T.team_size_of(args.my_text)
    args.team_size = args.team_size or size
    if size != args.team_size:
        raise SystemExit(f"{args.my_team} has {size} Pokemon, not --team-size {args.team_size}")
    args.format = T.base_format(args.format or T.latest_champions_format())
    args.fmt = T.sized_format(args.format, args.team_size)
    problems = pikapro.validate(args.my_text, args.fmt)
    if problems:
        raise SystemExit(f"{args.my_team} isn't legal in {args.fmt}:\n  " + "\n  ".join(problems))
    if args.search is None:
        args.search = args.sim is None
    args.checkpoint = find_checkpoint(args.checkpoint)

    if args.showdown:
        play_showdown(args)
        return 0
    from vgc_ai.showdown_client import load_net

    net = load_net(args.checkpoint, device=args.device)
    if args.cli:
        play_cli(args, net)
        return 0
    r = simulate(args, net, args.sim)
    print_report(r, args.my_team)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
