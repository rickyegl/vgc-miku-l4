"""Phase 4: belief sampling over the opponent's hidden sets.

From the searching player's view (never the opponent's true sets), draw K
hypothetical opponent teams and turn each into a determinised battle with
`pikapro.Battle.determinize`:

1. **Reveal constraints.** Species come from team preview (registration
   order, from the `|poke|` lines). A sampled set keeps every revealed
   move, a revealed item (or no item once it is gone), a revealed ability
   and a revealed Tera type / Mega.
2. **Prior.** Each set is drawn from the per-species usage prior
   (`data/usage_priors/regmc_priors.json`), weighted by how many revealed
   moves it already has; missing revealed moves replace unrevealed ones. A species the priors
   lack (one only a newer regulation allows) draws from pikapro's
   random-battle sets for it in the battle's format instead.
3. **Speed constraints.** From the log of turns played, every pair of
   moves of equal priority between one of our Pokemon and one of theirs,
   with no Trick Room, Tailwind, weather, paralysis or Speed change that
   turn, gives an order: the candidate's actual Speed stat (read from the
   determinised battle, so Champions stat points and natures are exact)
   times its Choice Scarf must agree with it. Candidates are drawn in
   excess and filtered; if none survive, the least-violating are kept.

Damage-roll constraints are not modelled yet (README, deviations).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import teams as T
from .tokenizer import FORMAT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIORS = ROOT / "data" / "usage_priors" / "regmc_priors.json"

_SIDE = {0: "p1", 1: "p2"}


class Priors:
    def __init__(self, path: str | Path = DEFAULT_PRIORS):
        d = json.loads(Path(path).read_text())
        self.species = d["species"]

    def sets(self, species_id: str):
        sid = T.to_id(species_id)
        if sid in self.species:
            return self.species[sid]["sets"]
        base = sid.replace("mega", "")
        return self.species.get(base, {}).get("sets", [])


@dataclass
class FoeMon:
    species: str  # registered (base) species name
    revealed_moves: list[str] = field(default_factory=list)  # move ids
    item: str | None = None  # item id if known
    item_gone: bool = False
    ability: str | None = None
    view: object = None


def foe_knowledge(battle, side: int) -> list[FoeMon]:
    """What `side` knows of the opponent's team, in registration order."""
    foe = _SIDE[1 - side]
    order = []
    for line in battle.log(_SIDE[side]):
        if line.startswith(f"|poke|{foe}|"):
            order.append(line.split("|")[3].split(",")[0].strip())
    view = battle.view(side)
    seen = {}
    for p in view.opponent_team.values():
        seen[T.to_id(p.base_species) if getattr(p, "base_species", None) else T.to_id(p.species)] = p
    mons = []
    for sp in order:
        sid = T.to_id(sp)
        p = seen.get(sid) or next((v for k, v in seen.items() if k.startswith(sid) or sid.startswith(k)), None)
        m = FoeMon(species=sp, view=p)
        if p is not None:
            m.revealed_moves = list(p.moves)
            item = p.item
            if item in ("", None):
                m.item_gone = True
            elif item != "unknown_item":
                m.item = item
            m.ability = p.ability or None
        mons.append(m)
    return mons


def _name_lookup(names):
    return {T.to_id(n): n for n in names}


@dataclass
class SpeedFact:
    ours: str  # our species id
    theirs: str  # their (base) species id
    we_first: bool
    our_speed: float  # our effective Speed that turn


_TRIAGE = {"drainpunch", "gigadrain", "hornleech", "drainingkiss", "paraboliccharge", "leechlife",
           "oblivionwing", "bitterblade", "matchagotcha", "absorb", "megadrain", "dreameater"}


def speed_facts(battle, side: int) -> list[SpeedFact]:
    """Move-order facts between our and their Pokemon, from the turns played.

    Conservative: a pair counts only when both moves are damaging, of the
    same known priority and not drain moves (Prankster / Triage / Gale
    Wings can't move them), the turn has no move-order effect (Quick Claw,
    Quash, After You, ...), no field / side condition or weather is in
    force, and neither Pokemon ever had its Speed changed, was paralysed,
    Mega Evolved, transformed or changed forme during the battle."""
    me = _SIDE[side]
    view = battle.view(side)
    own = {}
    moveinfo = {}
    for p in view.team.values():
        own[T.to_id(p.species)] = p
        own[T.to_id(p.base_species or p.species)] = p
    for p in list(view.team.values()) + list(view.opponent_team.values()):
        for mid, mv in p.moves.items():
            moveinfo[mid] = mv
    log = battle.log(me)
    names: dict[str, str] = {}
    tainted: set[str] = set()

    def who(pos_field):
        return names.get(pos_field.split(":")[0], "?")

    for line in log:  # pass 1: Pokemon whose Speed ever changed
        parts = line.split("|")
        if line.startswith(("|switch|", "|drag|", "|replace|")):
            names[parts[2].split(":")[0]] = _base(parts[3])
        elif line.startswith(("|-boost|", "|-unboost|", "|-setboost|", "|-copyboost|", "|-swapboost|")) and "spe" in line:
            tainted.add(who(parts[2]))
        elif line.startswith("|-status|") and len(parts) > 3 and parts[3] == "par":
            tainted.add(who(parts[2]))
        elif line.startswith(("|-mega|", "|detailschange|", "|-formechange|", "|-transform|", "|-terastallize|", "|-endability|")):
            tainted.add(who(parts[2]))
            if line.startswith(("|detailschange|", "|-formechange|")):
                tainted.add(_base(parts[3]))
    names = {}
    active: set[str] = set()
    weather = False
    facts: list[SpeedFact] = []
    turn: list[tuple[str, str, str | None]] = []
    blocked = False
    for line in log + ["|turn|end"]:  # pass 2
        parts = line.split("|")
        if line.startswith(("|switch|", "|drag|", "|replace|")):
            names[parts[2].split(":")[0]] = _base(parts[3])
        elif line.startswith("|move|") and "[from]" not in line:
            pos = parts[2].split(":")[0]
            turn.append((pos, T.to_id(parts[3]), names.get(pos)))
        elif line.startswith(("|-fieldstart|", "|-sidestart|")):
            active.add(_condition_key(parts))
            blocked = True
        elif line.startswith(("|-fieldend|", "|-sideend|")):
            active.discard(_condition_key(parts))
        elif line.startswith("|-weather|"):
            weather = parts[2] not in ("none", "")
            blocked = True
        if any(b in line for b in _BLOCKERS):
            blocked = True
        if line.startswith("|turn|"):
            if not blocked and not active and not weather:
                facts += _facts_of_turn(turn, me, tainted, own, moveinfo)
            turn, blocked = [], False
    return facts


def _condition_key(parts: list[str]) -> str:
    """The same key for a field or side condition's start and end lines.

    `|-fieldstart|move: Trick Room|[of] p1a: X` and `|-fieldend|move: Trick Room`
    (the condition is field 2; trailing [of]/[from] tags vary), and
    `|-sidestart|p1: Name|move: Tailwind` / `|-sideend|p1: Name|move: Tailwind`
    (side and condition are fields 2 and 3).
    """
    if parts[1] in ("-fieldstart", "-fieldend"):
        return parts[2]
    return parts[2].split(":")[0] + "|" + parts[3]


_MEGA = re.compile(r"mega[xyz]?$")


def _species_ids() -> frozenset:
    global _SPECIES_IDS
    if _SPECIES_IDS is None:
        try:
            import pikapro

            _SPECIES_IDS = frozenset(T.to_id(n) for n in pikapro.names("species"))
        except ImportError:
            _SPECIES_IDS = frozenset()
    return _SPECIES_IDS


_SPECIES_IDS = None


def _base_id(sid: str) -> str:
    """Species id without a Mega suffix: charizardmegax -> charizard, meganiummega -> meganium,
    but meganium and yanmega stay as they are (the rest would not be a species)."""
    m = _MEGA.search(sid)
    if m and sid[: m.start()] in _species_ids():
        return sid[: m.start()]
    return sid


def _base(details: str) -> str:
    return _base_id(T.to_id(details.split(",")[0]))


_SPEED_ABILITIES = {"unburden", "quickfeet", "slowstart", "swiftswim", "chlorophyll", "sandrush", "slushrush",
                    "surgesurfer", "protosynthesis", "quarkdrive", "stall", "mycelium might".replace(" ", "")}

_BLOCKERS = ("Trick Room", "Tailwind", "Quick Claw", "Custap", "Quash", "After You", "Quick Draw",
             "Lagging Tail", "Full Incense", "Unburden", "Instruct", "Dancer", "Ally Switch")


def _facts_of_turn(moves, me, tainted, own, moveinfo):
    facts = []
    for i, (pa, ma, sa) in enumerate(moves):
        for pb, mb, sb in moves[i + 1 :]:
            ia, ib = moveinfo.get(ma), moveinfo.get(mb)
            if pa[:2] == pb[:2] or ia is None or ib is None or ia.priority != ib.priority:
                continue
            if "status" in (str(ia.category).lower(), str(ib.category).lower()) or ma in _TRIAGE or mb in _TRIAGE:
                continue
            ours_first = pa.startswith(me)
            o, t = (sa, sb) if ours_first else (sb, sa)
            if o is None or t is None or o not in own or o in tainted or t in tainted:
                continue
            p = own[o]
            if T.to_id(p.ability or "") in _SPEED_ABILITIES:
                continue
            st = p.stats
            spe = float(st.get("spe") or 0) if isinstance(st, dict) else float(getattr(st, "spe", 0) or 0)
            if not spe:
                continue
            if T.to_id(p.item or "") == "choicescarf":
                spe *= 1.5
            facts.append(SpeedFact(o, t, ours_first, spe))
    return facts


def _one_mon_format(fmt: str) -> str:
    """`fmt` with teams of one Pokemon, so pikapro's generator draws single sets."""
    return fmt.split("@@@")[0] + "@@@Min Team Size = 1, Max Team Size = 1, Picked Team Size = 1"


class BeliefSampler:
    FALLBACK_SETS = 8  # random-battle sets drawn per species the priors lack

    def __init__(self, priors: Priors | None = None, oversample: int = 4, seed: int = 0):
        self.priors = priors or Priors()
        self.oversample = oversample
        self.rng = random.Random(seed)
        self.fmt = FORMAT
        self._fallback: dict[tuple[str, str], list[dict]] = {}
        self.fallback_species: set[str] = set()  # species drawn from the fallback so far

    def _random_sets(self, species: str) -> list[dict]:
        """Sets for a species the usage priors lack (a newer regulation's):
        pikapro's random-battle sets for it in this format, equally weighted."""
        key = (self.fmt.split("@@@")[0], T.to_id(species))
        if key not in self._fallback:
            out = []
            try:
                import pikapro

                gen = pikapro.RandomTeams(_one_mon_format(self.fmt), "sets", team_size=1, species=[species])
                for i in range(self.FALLBACK_SETS):
                    for st in T.parse_team(gen.team(i)):
                        out.append({**st, "w": 1.0})
            except (ValueError, RuntimeError, ImportError):
                out = []
            self._fallback[key] = out
        return self._fallback[key]

    def _sample_set(self, m: FoeMon) -> dict:
        cands = self.priors.sets(m.species)
        if not cands:
            cands = self._random_sets(m.species)
            if cands:
                self.fallback_species.add(m.species)
        rev = set(m.revealed_moves)
        if cands:
            w = [c["w"] * (1.0 + 4.0 * len(rev & {T.to_id(x) for x in c["moves"]})) for c in cands]
            if m.item:
                w = [wi * (5.0 if T.to_id(c.get("item")) == m.item else 1.0) for wi, c in zip(w, cands)]
            c = self.rng.choices(cands, weights=w, k=1)[0]
            s = {k: c.get(k) for k in ("species", "item", "ability", "nature", "evs", "tera", "level")}
            moves = list(c["moves"])
        else:
            s = {"species": m.species, "item": None, "ability": None, "nature": "Hardy", "evs": None, "tera": None, "level": 50}
            moves = []
        s["species"] = m.species
        s["gender"] = None
        # Revealed moves stay; they replace unrevealed ones.
        have = {T.to_id(x) for x in moves}
        missing = [x for x in m.revealed_moves if x not in have]
        keep = [x for x in moves if T.to_id(x) in rev]
        free = [x for x in moves if T.to_id(x) not in rev]
        self.rng.shuffle(free)
        moves = keep + [self._move_name(x, m) for x in missing] + free
        s["moves"] = list(dict.fromkeys(moves))[:4] or ["Protect"]
        if m.item:
            s["item"] = self._item_name(m.item, m)
        if m.ability:
            s["ability"] = self._ability_name(m.ability)
        return s

    def _move_name(self, mid, m):
        if m.view is not None and mid in m.view.moves:
            return getattr(m.view.moves[mid], "name", mid)
        return mid

    @staticmethod
    def _item_name(iid, m):
        return iid

    @staticmethod
    def _ability_name(aid):
        return aid

    def sample_teams(self, battle, side: int, k: int) -> list[str]:
        fmt = getattr(battle, "format", None)
        self.fmt = fmt if isinstance(fmt, str) else FORMAT
        mons = foe_knowledge(battle, side)
        if len(mons) < 2:
            return []
        facts = speed_facts(battle, side)
        scored = []
        tries = 0
        while len(scored) < k * self.oversample and tries < k * self.oversample * 3:
            tries += 1
            sets = self._item_clause([self._sample_set(m) for m in mons], mons)
            text = T.format_team(sets)
            v = self._violations(battle, side, text, facts)
            if v is None:
                continue
            scored.append((v, self.rng.random(), text))
        scored.sort()
        return [t for _, _, t in scored[:k]]

    _FALLBACK_ITEMS = ("Sitrus Berry", "Leftovers", "Focus Sash", "Lum Berry", "Shuca Berry", "Occa Berry",
                       "Wacan Berry", "Yache Berry", "Chople Berry", "Mental Herb", "Coba Berry", "Kebia Berry",
                       "Charti Berry", "Haban Berry", "Colbur Berry", "Babiri Berry", "Rindo Berry", "Passho Berry")

    def _item_clause(self, sets, mons):
        """Enforce the item clause: revealed items keep theirs, others redraw."""
        used = {T.to_id(s["item"]) for s, m in zip(sets, mons) if m.item and s.get("item")}
        for s, m in zip(sets, mons):
            if m.item or m.item_gone:
                if m.item_gone:
                    s["item"] = None
                continue
            iid = T.to_id(s.get("item"))
            if iid and iid not in used:
                used.add(iid)
                continue
            opts = dict(self.priors.species.get(T.to_id(m.species), {}).get("items", {}))
            opts = {k: w for k, w in opts.items() if T.to_id(k) not in used and not T.to_id(k).endswith("ite")}
            if opts:
                pick = self.rng.choices(list(opts), weights=list(opts.values()), k=1)[0]
            else:
                pick = next((x for x in self._FALLBACK_ITEMS if T.to_id(x) not in used), None)
            s["item"] = pick
            if pick:
                used.add(T.to_id(pick))
        return sets

    def _violations(self, battle, side, text, facts):
        try:
            b = battle.determinize(1 - side, text, 0)
        except (ValueError, RuntimeError):
            return None
        team = b.state().sides[1 - side].team
        spe = {}
        sets = {T.to_id(s["species"]): s for s in T.parse_team(text)}
        for mon in team:
            sid = _base_id(T.to_id(str(mon.species)))
            s = sets.get(sid)
            mult = 1.5 if s and T.to_id(s.get("item")) == "choicescarf" else 1.0
            spe[sid] = float(mon.stats["spe"] if isinstance(mon.stats, dict) else mon.stats.spe) * mult
        bad = 0
        for f in facts:
            theirs = spe.get(f.theirs)
            if theirs is None:
                continue
            if f.we_first and theirs > f.our_speed:
                bad += 1
            elif not f.we_first and theirs < f.our_speed:
                bad += 1
        return bad

    def determinized(self, battle, side: int, k: int, seed: int = 0):
        """K determinised battles (opponent sets sampled, randomness reseeded)."""
        out = []
        for i, text in enumerate(self.sample_teams(battle, side, k)):
            try:
                out.append(battle.determinize(1 - side, text, seed * 1009 + i))
            except (ValueError, RuntimeError):
                continue
        return out
