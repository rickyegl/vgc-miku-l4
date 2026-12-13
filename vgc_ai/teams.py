"""Showdown export-format team text: parse, format, perturb.

A set is a dict with keys species, item, ability, level, nature, evs (the
EVs line's text, Champions stat points included), ivs, tera, gender,
moves (list). Unknown lines are kept in `extra`.
"""

from __future__ import annotations

import re

_HEADER = re.compile(r"^(?P<name>.+?)(?: \((?P<g>[MF])\))?(?: @ (?P<item>.+))?$")


def parse_set(block: str) -> dict:
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    head = lines[0]
    m = _HEADER.match(head)
    name, gender, item = m.group("name"), m.group("g"), m.group("item")
    species = name
    nick = re.match(r"^(.*) \((.+)\)$", name)
    if nick and len(nick.group(2)) > 1:
        species = nick.group(2)
    s = {"species": species.strip(), "item": item.strip() if item else None, "ability": None, "level": None,
         "nature": None, "evs": None, "ivs": None, "tera": None, "gender": gender, "moves": [], "extra": []}
    for ln in lines[1:]:
        if ln.startswith("- "):
            s["moves"].append(ln[2:].strip())
        elif ln.startswith("Ability:"):
            s["ability"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("Level:"):
            s["level"] = int(ln.split(":", 1)[1])
        elif ln.endswith(" Nature"):
            s["nature"] = ln[: -len(" Nature")].strip()
        elif ln.startswith("EVs:"):
            s["evs"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("IVs:"):
            s["ivs"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("Tera Type:"):
            s["tera"] = ln.split(":", 1)[1].strip()
        else:
            s["extra"].append(ln)
    return s


def parse_team(text: str) -> list[dict]:
    blocks = [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
    return [parse_set(b) for b in blocks]


def format_set(s: dict) -> str:
    head = s["species"]
    if s.get("gender"):
        head += f" ({s['gender']})"
    if s.get("item"):
        head += f" @ {s['item']}"
    out = [head]
    if s.get("ability"):
        out.append(f"Ability: {s['ability']}")
    if s.get("level"):
        out.append(f"Level: {s['level']}")
    if s.get("tera"):
        out.append(f"Tera Type: {s['tera']}")
    if s.get("evs"):
        out.append(f"EVs: {s['evs']}")
    if s.get("nature"):
        out.append(f"{s['nature']} Nature")
    if s.get("ivs"):
        out.append(f"IVs: {s['ivs']}")
    out += [f"- {m}" for m in s["moves"]]
    return "\n".join(out)


def format_team(sets: list[dict]) -> str:
    return "\n\n".join(format_set(s) for s in sets) + "\n"


def to_id(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def species_key(text: str) -> tuple[str, ...]:
    """The sorted species of a team (for leakage checks)."""
    return tuple(sorted(to_id(s["species"]) for s in parse_team(text)))


# ---- formats by team size, and random legal teams ---------------------------


def latest_champions_format() -> str:
    """The Showdown id of the newest Champions VGC regulation pikapro knows
    (the one it marks `current`; Reg M-D in the pinned engine)."""
    import pikapro

    regs = pikapro.regulations()
    cur = [r for r in regs if r.get("current")] or regs[-1:]
    return cur[-1]["vgc"]


def base_format(fmt: str) -> str:
    """`fmt` without Showdown custom rules (`format@@@rules`)."""
    return fmt.split("@@@")[0].strip()


def sized_format(fmt: str, size: int) -> str:
    """`fmt` for teams of exactly `size` Pokemon.

    Champions VGC brings 6 and picks 4. Teams of 4 (2+2: two active, two in
    back) use Showdown's own custom rules, `Min Team Size = 4, Max Team Size
    = 4`, which the patched engine reads (engine_rs/patches/team_size_core.rs)
    and a Showdown server accepts in a challenge (with `!!` before the first,
    since it overrides the regulation's own minimum). 6 is the format itself.
    """
    if size == 6:
        return base_format(fmt)
    if not 4 <= size <= 6:
        raise ValueError(f"team size {size}: Champions VGC picks 4, so teams have 4 to 6 Pokemon")
    # `!!` overrides the regulation's own `Min Team Size = 6` (Showdown refuses a
    # silent conflict); the engine reads the rule either way.
    return f"{base_format(fmt)}@@@!! Min Team Size = {size}, Max Team Size = {size}"


def team_size_of(text: str) -> int:
    return len(parse_team(text))


def _clauses_ok(sets: list[dict]) -> bool:
    species = [to_id(s["species"]).replace("mega", "") for s in sets]
    items = [to_id(s.get("item")) for s in sets if s.get("item")]
    return len(set(species)) == len(species) and len(set(items)) == len(items)


_GENERATORS: dict = {}
_POOLS: dict = {}
DEFAULT_POOL = "benchmarks/team_pools/regmc_eval_vgc_100.json"


def random_team(fmt: str | None = None, size: int = 4, preset: str = "champions", seed: int = 0,
                pool: str | None = None) -> str:
    """A random `size`-Pokemon team legal in `fmt` (default: the newest
    Champions regulation), in export text, deterministic from `seed`.

    * `preset="champions"`: every set drawn by pikapro's team generator from
      the regulation's whole legal roster (random-battle sets: legal moves,
      items and abilities), Species Clause and Item Clause enforced.
    * `preset="pool"`: `size` sets drawn from a team pool's sets
      (`benchmarks/team_pools/regmc_eval_vgc_100.json` by default), so the
      opponent is more like a real team.

    Both are checked with pikapro's validator for the sized format, so no
    banned or unobtainable Pokemon, move or item gets through.
    """
    import random as _random

    import pikapro

    fmt = sized_format(fmt or latest_champions_format(), size)
    if preset == "champions":
        key = (fmt, size)
        if key not in _GENERATORS:
            _GENERATORS[key] = pikapro.RandomTeams(fmt, "sets", team_size=size)
        gen = _GENERATORS[key]
        for k in range(64):
            text = gen.team(seed * 64 + k)
            if _clauses_ok(parse_team(text)) and not pikapro.validate(text, fmt):
                return text
        raise RuntimeError(f"no valid random team in 64 draws for {fmt}")
    if preset == "pool":
        import json
        from pathlib import Path

        path = Path(pool or DEFAULT_POOL)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        if path not in _POOLS:
            data = json.loads(path.read_text())
            sets = [s for t in data["teams"] for s in parse_team(t["text"])]
            _POOLS[path] = sets
        sets = _POOLS[path]
        rng = _random.Random(seed)
        for _ in range(256):
            pick = rng.sample(sets, size)
            if not _clauses_ok(pick):
                continue
            text = format_team(pick)
            if not pikapro.validate(text, fmt):
                return text
        raise RuntimeError(f"no valid team of {size} from {path.name} in 256 draws for {fmt}")
    raise ValueError(f"unknown preset {preset!r} (champions or pool)")
