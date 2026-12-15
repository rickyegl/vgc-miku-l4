"""Move advisor web page: type your game in, get the model's pick.

    python scripts/advisor_server.py --checkpoint play.pt --port 8001

Serves `web/advisor.html` and a small JSON API (`vgc_ai/advisor.py` does the
work). Open http://localhost:8001 (or a tunnel to it) on your phone.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgc_ai import advisor as A  # noqa: E402

PAGE = ROOT / "web" / "advisor.html"
PRIORS = ROOT / "data" / "usage_priors" / "regmc_priors.json"
LOCK = threading.Lock()
TEAMS: "OrderedDict[str, A.OwnTeam]" = OrderedDict()
STATE: dict = {}


def dex() -> dict:
    if "dex" in STATE:
        return STATE["dex"]
    import pikapro

    sp = json.loads(PRIORS.read_text())["species"] if PRIORS.exists() else {}
    species, sets = [], {}
    for key, v in sp.items():
        if not v.get("sets"):
            continue
        best = max(v["sets"], key=lambda s: s.get("w", 0))
        name = best["species"]
        species.append(name)
        sets[name] = {
            "set": best,
            "moves": [m for m, _ in sorted(v.get("moves", {}).items(), key=lambda kv: -kv[1])][:16],
            "items": [m for m, _ in sorted(v.get("items", {}).items(), key=lambda kv: -kv[1])][:8],
            "abilities": [m for m, _ in sorted(v.get("abilities", {}).items(), key=lambda kv: -kv[1])][:3],
        }
    STATE["dex"] = {
        "format": A.FMT,
        "species": sorted(species),
        "all_species": [n for n in pikapro.names("species") if n],
        "sets": sets,
        "items": sorted(n for n in pikapro.names("items") if n),
        "moves": sorted(n for n in pikapro.names("moves") if n),
    }
    return STATE["dex"]


def own_team(text: str) -> A.OwnTeam:
    text = text.strip()
    if text in TEAMS:
        TEAMS.move_to_end(text)
        return TEAMS[text]
    t = A.OwnTeam.build(text, STATE["fmt"])
    TEAMS[text] = t
    while len(TEAMS) > 16:
        TEAMS.popitem(last=False)
    return t


def describe(own: A.OwnTeam, state: dict, choice: str) -> list[dict]:
    """One line per active slot: what to do, in words."""
    me, opp = state["me"], state["opp"]
    acts = me.get("active", [None, None])
    alive = [i for i in acts if i is not None]
    parts = [p.strip() for p in choice.split(",")]
    out = []
    opp_act = opp.get("active", [None, None])
    omons = opp.get("mons", [])

    def foe(k):
        i = opp_act[k] if k < len(opp_act) else None
        return omons[i]["species"] if i is not None and i < len(omons) else "the empty slot"

    def mine(k):
        i = acts[k] if k < len(acts) else None
        return A.canonical_species(own.mons[i]["details"].split(",")[0]) if i is not None else "the empty slot"

    for slot, part in zip(alive, parts):
        sl = acts.index(slot)
        w = part.split()
        line = {"slot": sl, "mon": slot, "species": own.mons[slot]["details"].split(",")[0], "raw": part}
        if not w or w[0] == "pass":
            continue
        elif w[0] == "switch":
            # `switch k` counts the move request's list (actives, then the rest of the
            # brought four), not the team of six.
            j = A.request_order(me)[int(w[1]) - 1]
            line.update(kind="switch", to=j, text=f"Switch to {own.mons[j]['details'].split(',')[0]}")
        elif w[0] == "move":
            k = int(w[1]) - 1
            moves = own.moves.get(slot, {}).get("moves", [])
            name = moves[k]["move"] if k < len(moves) else f"move {k + 1}"
            tgt = None
            for x in w[2:]:
                if x.lstrip("-").isdigit():
                    t = int(x)
                    tgt = foe(t - 1) if t > 0 else mine(-t - 1)
                    line["target_side"] = "opp" if t > 0 else "me"
                    line["target_slot"] = abs(t) - 1
            line.update(kind="move", move=name, target=tgt, mega="mega" in w,
                        text=("Mega Evolve + " if "mega" in w else "") + name + (f" into {tgt}" if tgt else ""))
        else:
            line.update(kind="other", text=part)
        out.append(line)
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "MikuAdvisor/1"

    def log_message(self, fmt, *args):  # quieter log
        sys.stderr.write("[advisor] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html") or self.path.startswith("/?"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/dex":
            return self._json(dex())
        if self.path == "/health":
            return self._json({"ok": True})
        self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 200_000:
                return self._json({"error": "request too large"}, 413)
            req = json.loads(self.rfile.read(n) or b"{}")
            with LOCK:
                if self.path == "/api/team":
                    t = own_team(req["team"])
                    return self._json({"mons": t.summary()})
                if self.path == "/api/preview":
                    t = own_team(req["team"])
                    opp = [s for s in req.get("opp", []) if s][:6]
                    res = STATE["adv"].preview(t, opp)
                    return self._json(res)
                if self.path == "/api/replace":
                    t = own_team(req["team"])
                    state = req["state"]
                    res = STATE["adv"].replace(t, state, list(req.get("faint") or []))
                    if "error" not in res:
                        for o in res["options"]:
                            o["lines"] = describe(t, state, o["choice"])
                        res["best"]["lines"] = describe(t, state, res["best"]["choice"])
                    return self._json(res)
                if self.path == "/api/turn":
                    t = own_team(req["team"])
                    state = req["state"]
                    res = STATE["adv"].turn(t, state, search=bool(req.get("search", True)))
                    if "error" not in res:
                        for o in res["options"]:
                            o["lines"] = describe(t, state, o["choice"])
                        if res.get("best"):
                            res["best"]["lines"] = describe(t, state, res["best"]["choice"])
                    return self._json(res)
            self._json({"error": "unknown endpoint"}, 404)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001 - report to the page, keep serving
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--format", default=A.FMT)
    ap.add_argument("--search-preset", default="advisor")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(max(1, torch.get_num_threads()))
    from vgc_ai.showdown_client import load_net

    STATE["fmt"] = args.format
    STATE["adv"] = A.Advisor(load_net(args.checkpoint), search_preset=args.search_preset)
    dex()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[advisor] serving on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
