"""Move advisor: the model's advice for a game you play somewhere else.

You type your team and what you see (the opponent's six at team preview,
then each turn's actives, HP, status, boosts, Mega and field), and the
advisor rebuilds that game as the Showdown text a player would have seen
(a synthetic log and `|request|`), feeds it to a `ChannelSession` and asks
the policy (and, for move turns, a short search) what to do.

The rebuilt game is an approximation: it knows the state you typed, not
the turns that led there (no move history, no PP used, field effects as if
they had just started). `scripts/advisor_server.py` serves the web page.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch

from . import battle_adapter as ba
from .showdown_client import JOINT, SLOT, SearchPlayer, new_session, session_decision
from .teams import parse_team

FMT = "gen9championsvgc2026regmd"
STATUSES = ("", "brn", "par", "psn", "tox", "slp", "frz")
WEATHERS = {"": None, "sun": "SunnyDay", "rain": "RainDance", "sand": "Sandstorm", "snow": "Snowscape"}
TERRAINS = {"": None, "electric": "Electric Terrain", "grassy": "Grassy Terrain", "psychic": "Psychic Terrain",
            "misty": "Misty Terrain"}
SIDE_EFFECTS = {"tailwind": "move: Tailwind", "reflect": "Reflect", "lightscreen": "move: Light Screen",
                "auroraveil": "move: Aurora Veil"}
BOOST_STATS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
ME, OPP = "You", "Opponent"


def to_id(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


@lru_cache(maxsize=1)
def species_names() -> dict[str, str]:
    import pikapro

    return {to_id(n): n for n in pikapro.names("species")}


def mega_forme(species: str, item: str | None = None) -> str:
    """The Mega forme's name for a species (X/Y from the stone when given)."""
    names = species_names()
    base = to_id(species)
    cands = [n for k, n in names.items() if k.startswith(base + "mega")]
    if not cands:
        return species + "-Mega"
    if len(cands) > 1 and item:
        tail = to_id(item)[-1:]
        for n in cands:
            if to_id(n).endswith("mega" + tail):
                return n
    return sorted(cands, key=len)[0]


def canonical_species(name: str) -> str:
    return species_names().get(to_id(name), name.strip())


# ---------------------------------------------------------------- your team


@dataclass
class OwnTeam:
    """Your six, with what Showdown's requests would show for each."""

    text: str
    fmt: str = FMT
    sets: list = field(default_factory=list)
    mons: list = field(default_factory=list)  # preview request's side.pokemon entries (6)
    moves: dict = field(default_factory=dict)  # team index -> active entry ({"moves": [...]})
    megas: dict = field(default_factory=dict)  # team index -> mega profile {details, stats, ability}

    @staticmethod
    def build(text: str, fmt: str = FMT) -> "OwnTeam":
        import pikapro

        problems = pikapro.validate(text, fmt)
        if problems:
            raise ValueError("; ".join(problems[:6]))
        t = OwnTeam(text=text, fmt=fmt, sets=parse_team(text))
        foe = pikapro.sample_team(fmt)
        b = pikapro.Battle(fmt, (foe, text), seed=0)
        req = json.loads(b.request_json(1))
        t.mons = req["side"]["pokemon"]
        n = len(t.mons)
        for lead in range(0, n, 2):
            order = [lead, (lead + 1) % n] + [i for i in range(n) if i not in (lead, (lead + 1) % n)]
            b = pikapro.Battle(fmt, (foe, text), seed=1)
            b.submit(1, "team " + "".join(str(i + 1) for i in order[:4]))
            b.submit(0, "team 1234")
            r = json.loads(b.request_json(1))
            for slot, entry in enumerate(r.get("active", [])[:2]):
                t.moves[order[slot]] = {k: v for k, v in entry.items() if k != "canMegaEvo"}
                if entry.get("canMegaEvo"):
                    t.megas.setdefault(order[slot], None)
        for i in list(t.megas):
            t.megas[i] = t._mega_profile(i)
        return t

    def _mega_profile(self, i: int) -> dict | None:
        """Mega-evolve team member `i` in a real battle and read its new details."""
        import pikapro

        n = len(self.mons)
        order = [i] + [j for j in range(n) if j != i]
        b = pikapro.Battle(self.fmt, (pikapro.sample_team(self.fmt), self.text), seed=2)
        b.submit(1, "team " + "".join(str(j + 1) for j in order[:4]))
        b.submit(0, "team 1234")
        r = json.loads(b.request_json(1))

        def move_text(entry, mega):
            for k, m in enumerate(entry["moves"], 1):
                if m.get("disabled"):
                    continue
                tgt = " 1" if m["target"] in ("normal", "any", "adjacentFoe") else ""
                return f"move {k}{tgt}{' mega' if mega else ''}"
            return "pass"

        try:
            b.submit(1, ", ".join(move_text(e, s == 0) for s, e in enumerate(r["active"][:2])))
            b.submit(0, int(np.random.default_rng(0).choice(b.legal_actions(0))))
            r2 = json.loads(b.request_json(1))
        except Exception:  # noqa: BLE001 - no profile: the request keeps the base forme
            return None
        for p in r2.get("side", {}).get("pokemon", []):
            if p["ident"] == self.mons[i]["ident"] and "-Mega" in p["details"]:
                return {"details": p["details"], "stats": p["stats"], "ability": p.get("ability")}
        return None

    def summary(self) -> list[dict]:
        out = []
        for i, (m, s) in enumerate(zip(self.mons, self.sets)):
            out.append({
                "index": i,
                "species": m["details"].split(",")[0],
                "item": s.get("item"),
                "ability": s.get("ability"),
                "moves": [x["move"] for x in self.moves.get(i, {}).get("moves", [])] or s.get("moves", []),
                "maxhp": int(m["condition"].split("/")[1].split()[0]),
                "canMega": i in self.megas,
                "megaSpecies": (self.megas.get(i) or {}).get("details", "").split(",")[0] or None,
            })
        return out


# ---------------------------------------------------------------- the rebuilt game


def _header(own: OwnTeam, opp_species: list[str]) -> list[str]:
    lines = [f"|player|p1|{OPP}||", f"|player|p2|{ME}||", "|gen|9", "|gametype|doubles", "|clearpoke"]
    lines += [f"|poke|p1|{canonical_species(s)}, L50|" for s in opp_species if s]
    lines += [f"|poke|p2|{m['details']}|" for m in own.mons]
    lines.append("|teampreview|4")
    return lines


def _cond(pct: float, maxhp: int, status: str, exact: bool) -> str:
    pct = max(0.0, min(100.0, float(pct)))
    if pct <= 0:
        return "0 fnt"
    hp = max(1, round(pct * maxhp / 100)) if exact else max(1, round(pct))
    base = f"{hp}/{maxhp if exact else 100}"
    return f"{base} {status}" if status in STATUSES[1:] else base


def new_advisor_session(own: OwnTeam):
    return new_session(own.text, ME, own.fmt)


def preview_session(own: OwnTeam, opp_species: list[str]):
    sess = new_advisor_session(own)
    for ln in _header(own, opp_species):
        sess.feed(ln)
    sess.feed("|request|" + json.dumps(_preview_request(own)))
    return sess


def _preview_request(own: OwnTeam) -> dict:
    return {"teamPreview": True, "maxChosenTeamSize": 4, "side": {"name": ME, "id": "p2", "pokemon": own.mons}}


def turn_session(own: OwnTeam, state: dict, faint=()):
    """A session at the start of a turn, rebuilt from the page's state.

    `faint` lists your active slots (0/1) that just fainted: the session then
    ends with the forced-switch request the game sends mid-turn, not a move request.

    state = {
      "turn": 3,
      "opp_species": [6 names],
      "me":  {"brought": [team idx x4], "active": [idx|None, idx|None],
              "mons": {idx: {"hp": 0-100, "status": "", "mega": bool}}, "boosts": [{...}, {...}]},
      "opp": {"mons": [{"species", "hp", "status", "mega", "item", "ability", "moves": []}],
              "active": [pos|None, pos|None], "boosts": [{...}, {...}]},
      "field": {"weather": "", "terrain": "", "trickroom": bool,
                "me": {"tailwind": bool, ...}, "opp": {...}},
    }
    """
    me, opp, fld = state["me"], state["opp"], state.get("field", {})
    sess = new_advisor_session(own)
    lines = _header(own, state["opp_species"])
    lines.append("|request|" + json.dumps(_preview_request(own)))
    lines += ["|", "|start", "|teamsize|p1|4", "|teamsize|p2|4"]
    # Opponent: every mon seen, through slot a (its moves, item and ability
    # shown there), then the actives.
    omons = opp.get("mons", [])
    oact = [a for a in opp.get("active", []) if a is not None]

    def odetails(m):
        sp = canonical_species(m["species"])
        if m.get("mega"):
            sp = mega_forme(sp, m.get("item"))
        return f"{sp}, L50"

    def oident(slot, m):
        return f"p1{'ab'[slot]}: {canonical_species(m['species'])}"

    order = [i for i in range(len(omons)) if i not in oact] + oact
    for i in order:
        m = omons[i]
        if not m.get("species"):
            continue
        idn = oident(0, m)
        lines.append(f"|switch|{idn}|{canonical_species(m['species'])}, L50|100/100")
        if m.get("ability"):
            lines.append(f"|-ability|{idn}|{m['ability']}")
        if m.get("item"):
            lines.append(f"|-item|{idn}|{m['item']}")
        for mv in m.get("moves", []):
            if mv:
                lines.append(f"|move|{idn}|{mv}|{idn}|[still]")
        if float(m.get("hp", 100)) <= 0:
            lines += [f"|-damage|{idn}|0 fnt", f"|faint|{idn}"]
    turn = max(1, int(state.get("turn", 1)))

    def since_of(st):  # the turn each active came in (1 = led), clamped to 1..turn
        out = []
        for k in list(st.get("since") or [])[:2] + [1, 1]:
            try:
                out.append(min(turn, max(1, int(k))))
            except (TypeError, ValueError):
                out.append(1)
        return out[:2]

    osince, msince = since_of(opp), since_of(me)
    at = {k: [] for k in range(1, turn + 1)}  # switches made just before `|turn|k`

    for slot, i in enumerate(opp.get("active", [None, None])):
        if i is None:
            continue
        m = omons[i]
        tgt = at[osince[slot]]
        idn = oident(slot, m)
        tgt.append(f"|switch|{idn}|{canonical_species(m['species'])}, L50|{_cond(m.get('hp', 100), 100, m.get('status', ''), False)}")
        if m.get("mega"):
            tgt += [f"|detailschange|{idn}|{odetails(m)}", f"|-mega|{idn}|{canonical_species(m['species'])}|{m.get('item') or ''}"]
    # You: actives switch in (the request below carries everything else).
    mine = me.get("mons", {})
    mstate = lambda i: mine.get(i, mine.get(str(i), {}))  # noqa: E731
    for slot, i in enumerate(me.get("active", [None, None])):
        if i is None:
            continue
        mon = own.mons[i]
        sp = mon["details"]
        idn = f"p2{'ab'[slot]}: {mon['ident'].split(': ', 1)[1]}"
        tgt = at[msince[slot]]
        hp = mstate(i).get("hp", 100)
        if slot in faint:  # it came in alive and fainted this turn
            hp = max(1.0, float(hp))
        tgt.append(f"|switch|{idn}|{sp}|{_cond(hp, _maxhp(mon), mstate(i).get('status', ''), True)}")
        if mstate(i).get("mega") and own.megas.get(i):
            tgt += [f"|detailschange|{idn}|{own.megas[i]['details']}", f"|-mega|{idn}|{sp.split(',')[0]}|{own.sets[i].get('item') or ''}"]
    # Boosts, field.
    boost_at = len(lines)
    for side, st in (("p1", opp), ("p2", me)):
        acts = st.get("active", [None, None])
        for slot, boosts in enumerate(st.get("boosts", [])[:2]):
            if slot >= len(acts) or acts[slot] is None:
                continue
            if side == "p1":
                idn = oident(slot, omons[acts[slot]])
            else:
                idn = f"p2{'ab'[slot]}: {own.mons[acts[slot]]['ident'].split(': ', 1)[1]}"
            for stat, v in (boosts or {}).items():
                v = int(v)
                if stat in BOOST_STATS and v:
                    lines.append(f"|-{'boost' if v > 0 else 'unboost'}|{idn}|{stat}|{abs(v)}")
    def started(v):  # a field toggle: True (started this turn) or the turn it started
        if not v:
            return None
        if v is True:
            return turn
        try:
            return min(turn, max(1, int(v)))
        except (TypeError, ValueError):
            return turn

    fx = []  # (start turn, line)
    if WEATHERS.get(fld.get("weather", "")):
        fx.append((started(fld.get("weather_since", True)), f"|-weather|{WEATHERS[fld['weather']]}"))
    if TERRAINS.get(fld.get("terrain", "")):
        fx.append((started(fld.get("terrain_since", True)), f"|-fieldstart|move: {TERRAINS[fld['terrain']]}"))
    if fld.get("trickroom"):
        fx.append((started(fld["trickroom"]), "|-fieldstart|move: Trick Room"))
    for side, name, key in (("p2", ME, "me"), ("p1", OPP, "opp")):
        for eff, text in SIDE_EFFECTS.items():
            v = (fld.get(key) or {}).get(eff)
            if v:
                fx.append((started(v), f"|-sidestart|{side}: {name}|{text}"))
    for k, ln in fx:
        at[k].append(ln)
    # Protect used last turn (the next one may fail).
    for side, st, since in (("p1", opp, osince), ("p2", me, msince)):
        acts = st.get("active", [None, None])
        for slot, on in enumerate(list(st.get("protected") or [])[:2]):
            if not on or turn < 2 or slot >= len(acts) or acts[slot] is None or since[slot] >= turn:
                continue
            idn = oident(slot, omons[acts[slot]]) if side == "p1" else \
                f"p2{'ab'[slot]}: {own.mons[acts[slot]]['ident'].split(': ', 1)[1]}"
            at[turn][:0] = [f"|move|{idn}|Protect|{idn}", f"|-singleturn|{idn}|Protect"]
    body = list(at[1])
    for k in range(2, turn + 1):
        body += [f"|turn|{k - 1}", "|", "|upkeep"] + at[k]
    lines = lines[:boost_at] + body + lines[boost_at:]
    lines.append(f"|turn|{turn}")
    req = _move_request(own, me, [k >= turn for k in msince])
    if faint:
        acts = me.get("active", [None, None])
        for slot in sorted(set(faint)):
            idn = f"p2{'ab'[slot]}: {own.mons[acts[slot]]['ident'].split(': ', 1)[1]}"
            lines += ["|", f"|-damage|{idn}|0 fnt", f"|faint|{idn}"]
        lines.append("|upkeep")
        req = _switch_request(req, me, faint)
    for ln in lines:
        sess.feed(ln)
    sess.feed("|request|" + json.dumps(req))
    return sess, lines


def _switch_request(move_req: dict, me: dict, faint) -> dict:
    """The forced switch the game asks for when your active(s) in `faint` fainted."""
    side = json.loads(json.dumps(move_req["side"]))
    acts = me.get("active", [None, None])
    gone = {acts[s] for s in faint if s < len(acts) and acts[s] is not None}
    for mon, i in zip(side["pokemon"], request_order(me)):
        if i in gone:
            mon["condition"] = "0 fnt"
    force = [s in faint and s < len(acts) and acts[s] is not None for s in range(2)]
    return {"forceSwitch": force, "side": side, "noCancel": True}


def _maxhp(mon: dict) -> int:
    return int(mon["condition"].split("/")[1].split()[0])


FIRST_TURN_ONLY = {"fakeout", "firstimpression", "matblock"}


def request_order(me: dict) -> list[int]:
    """Team indices in the order the move request lists them: actives, then the rest
    of the brought four. `switch k` in a choice means `request_order(me)[k - 1]`."""
    brought = [i for i in me.get("brought", []) if i is not None][:4]
    active = me.get("active", [None, None])
    return [i for i in active if i is not None] + [i for i in brought if i not in active]


def _move_request(own: OwnTeam, me: dict, fresh=(True, True)) -> dict:
    mine = me.get("mons", {})
    mstate = lambda i: mine.get(i, mine.get(str(i), {}))  # noqa: E731
    brought = [i for i in me.get("brought", []) if i is not None][:4]
    active = me.get("active", [None, None])
    order = request_order(me)
    any_mega = any(mstate(i).get("mega") for i in brought)
    pokemon, entries = [], []
    for i in order:
        mon = dict(own.mons[i])
        st = mstate(i)
        if st.get("mega") and own.megas.get(i):
            mon.update({k: v for k, v in own.megas[i].items() if v})
        mon["condition"] = _cond(st.get("hp", 100), _maxhp(own.mons[i]), st.get("status", ""), True)
        mon["active"] = i in active
        pokemon.append(mon)
    for slot, i in enumerate(active):
        if i is None:
            continue
        e = json.loads(json.dumps(own.moves.get(i, {"moves": []})))
        if not fresh[slot]:
            for mv in e["moves"]:
                if mv["id"] in FIRST_TURN_ONLY:
                    mv["disabled"] = True
        if i in own.megas and not any_mega:
            e["canMegaEvo"] = True
        entries.append(e)
    return {"active": entries, "side": {"name": ME, "id": "p2", "pokemon": pokemon}}


# ---------------------------------------------------------------- advice


_CHOICE = re.compile(r"^(move|switch|pass|team)\s*(.*)$")


def describe_choice(text: str, sess_view_names: dict) -> list[dict]:
    """'move 2 1 mega, switch 3' -> one dict per slot for the page."""
    out = []
    for part in [p.strip() for p in text.split(",")]:
        m = _CHOICE.match(part)
        if not m:
            out.append({"kind": "other", "text": part})
            continue
        kind, rest = m.group(1), m.group(2).split()
        out.append({"kind": kind, "args": rest, "text": part})
    return out


# Critic value (tanh, -1 loss .. +1 win), averaged over guessed opponent sets, to a
# win chance: an isotonic fit on 300 self-play games, 9,005 decisions
# (scripts/calibrate_win_odds.py, regmd_ft 73M). Raw (v + 1) / 2 ran 10-15 points
# high in the middle, because guessed sets make the opponent look weaker than it is.
WIN_GRID = [-1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
WIN_KNOTS = [0.01, 0.013, 0.067, 0.11, 0.133, 0.143, 0.19, 0.283, 0.32, 0.401, 0.412, 0.435, 0.457, 0.494, 0.547, 0.601, 0.666, 0.734, 0.785, 0.914, 0.99]


def win_chance(v: float) -> float:
    return float(np.interp(v, WIN_GRID, WIN_KNOTS))


@dataclass
class Advisor:
    net: object
    search_preset: str = "advisor"
    device: str = "cpu"

    def __post_init__(self):
        from .nash_search import SearchConfig

        self.search = SearchPlayer(self.net, SearchConfig.preset(self.search_preset, greedy=True, device=self.device),
                                   device=self.device)

    @torch.no_grad()
    def top(self, make, k: int = 3):
        """`make()` returns a fresh session: each `choice()` answers its request."""
        sess = make()
        d = session_decision(sess)
        pairs, probs = ba.policy_pairs(self.net, d, sess.obs, top=SLOT * SLOT, device=self.device, bf16=False)
        order = np.argsort(-np.asarray(probs))
        out = []
        for j in order[:k]:
            a0, a1 = pairs[j]
            idx = JOINT + a0 if d.kind == "preview" else a0 * SLOT + a1
            out.append({"choice": make().choice(idx), "p": float(probs[j]), "idx": int(idx)})
        return out, d.kind

    def preview(self, own: OwnTeam, opp_species: list[str]) -> dict:
        top, _ = self.top(lambda: preview_session(own, opp_species), 3)
        for t in top:
            t.pop("idx", None)
            digits = [int(c) - 1 for c in t["choice"].split()[1]]
            t["order"] = digits[:4]
        return {"options": top}

    def replace(self, own: OwnTeam, state: dict, faint: list[int]) -> dict:
        """Which benched Pokemon to send in for the active slot(s) in `faint` (no turn passes)."""
        me = state["me"]
        acts = me.get("active", [None, None])
        faint = sorted({int(s) for s in faint if int(s) in (0, 1) and int(s) < len(acts) and acts[int(s)] is not None})
        if not faint:
            return {"error": "Pick which of your active Pokemon fainted."}
        mine = me.get("mons", {})
        hp = lambda i: float(mine.get(i, mine.get(str(i), {})).get("hp", 100))  # noqa: E731
        bench = [i for i in request_order(me) if i not in acts and hp(i) > 0]
        if not bench:
            return {"error": "You have no Pokemon left to send in."}
        sess, _ = turn_session(own, state, faint)
        if not sess.needs_action:
            return {"error": "The rebuilt game is not asking for a replacement. Check the actives and HP.",
                    "unknown": list(sess.unknown_lines)[:5]}
        top, _ = self.top(lambda: turn_session(own, state, faint)[0], 3)
        for o in top:
            o.pop("idx", None)
            after = _after_switch(state, o["choice"])
            if after is not None:
                o["win"] = self.win_now(lambda: turn_session(own, after)[0])
        return {"options": top, "best": dict(top[0]) if top else None, "faint": faint}

    def turn(self, own: OwnTeam, state: dict, search: bool = True) -> dict:
        sess, lines = turn_session(own, state)
        if not sess.needs_action:
            return {"error": "The rebuilt game is not waiting for your move. Check the actives and HP.",
                    "unknown": list(sess.unknown_lines)[:5]}
        top, kind = self.top(lambda: turn_session(own, state)[0], 3)
        best, ms = None, None
        if search and str(sess.request_kind).lower() == "move":
            t0 = time.perf_counter()
            before = dict(self.search.stats)
            choice = self.search.choose(turn_session(own, state)[0])
            ms = (time.perf_counter() - t0) * 1e3
            searched = self.search.stats["searched"] > before["searched"]
            best = {"choice": choice, "searched": searched}
            win = self._search_odds(sess, top, best) if searched else None
        else:
            win = None
        if win is None:
            win = self.win_now(lambda: turn_session(own, state)[0])
        for o in top:
            o.pop("idx", None)
        return {"options": top, "best": best, "search_ms": ms, "unknown": list(sess.unknown_lines)[:5],
                "slots": [_slot_info(own, state, s) for s in range(2)], "win": win}

    def _search_odds(self, sess, top, best) -> float | None:
        """Puts the search's own win chance on each option it scored; returns the position's."""
        L, sp = self.search.search.last, self.search
        if not L.get("search") or sp.last_battle is None:
            return None
        side = sp.side_of(sess)
        scored = {}
        for i, a in enumerate(L["ours"]):
            sidx = sp.to_session_index(sp.last_battle, side, int(a))
            if sidx is not None and np.isfinite(L["row_value"][i]):
                scored[sidx] = (float(L["row_value"][i]), float(L["row_se"][i]), i)
        for o in top:
            if o["idx"] in scored:
                o["win"] = win_chance(scored[o["idx"]][0])
        if sp.last_sidx in scored:
            v, se, i = scored[sp.last_sidx]
            best.update(win=win_chance(v), kept_policy=bool(L.get("kept_policy")))
            first = int(np.argmax(L["prior"]))
            if first != i:
                best["first_win"] = win_chance(float(L["row_value"][first]))
            elif L.get("kept_policy") and "search_pick" in L:
                # The search leaned to another move, but not by enough to trust over the model.
                best["search_alt_win"] = win_chance(float(L["row_value"][L["search_pick"]]))
        return win_chance(L["root"])

    @torch.no_grad()
    def win_now(self, make, k: int = 16) -> float | None:
        """Win chance of the position: the critic averaged over k guesses of the opponent's sets."""
        try:
            sess = make()
            battle = self.search._battle(sess)
            if battle is None:
                return None
            side = self.search.side_of(sess)
            ns = self.search.search
            worlds = ns.sampler.determinized(battle, side, k, seed=int(ns.rng.integers(1 << 30)))
            if not worlds:
                return None
            return win_chance(float(np.mean(ns._critic(worlds, side))))
        except Exception:  # noqa: BLE001 - odds are optional; the move advice stands without them
            return None


def _after_switch(state: dict, choice: str) -> dict | None:
    """The state once a replacement choice ("switch k, pass") has sent its Pokemon in."""
    st = json.loads(json.dumps(state))
    me = st["me"]
    order = request_order(me)
    act = list(me.get("active", [None, None]))
    since = list(me.get("since", [1, 1]))
    changed = False
    for slot, part in enumerate(choice.split(",")[:2]):
        w = part.split()
        if len(w) == 2 and w[0] == "switch" and w[1].isdigit() and 0 < int(w[1]) <= len(order):
            act[slot] = order[int(w[1]) - 1]
            since[slot] = int(st.get("turn", 1))
            changed = True
    if not changed:
        return None
    me["active"], me["since"] = act, since
    return st


def _slot_info(own: OwnTeam, state: dict, slot: int) -> dict | None:
    act = state["me"].get("active", [None, None])
    if slot >= len(act) or act[slot] is None:
        return None
    i = act[slot]
    return {"index": i, "moves": [m["move"] for m in own.moves.get(i, {}).get("moves", [])]}
