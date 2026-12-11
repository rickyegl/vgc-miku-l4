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
