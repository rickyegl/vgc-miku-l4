#!/usr/bin/env python3
"""Phase 0 gate: differential fuzzing of the engine against Pokemon Showdown.

The engine (pikapro + our tokens encoder, which changes no mechanics) is
replayed against Showdown's own simulator at pikapro's pinned commit through
pikapro-conformance: the same teams and choices go through both, and every
log line, every request and (with --trace) every random draw must match.
That is stricter than comparing outcomes over the server protocol: damage
rolls, speed order and ties, Mega Evolution, Tailwind / Trick Room, Protect
decay, spread modifiers and legal-choice generation are all covered by the
draw-for-draw comparison.

Runs batches in three modes (fuzzer teams, legal sets, mirrors) in Reg M-C
until --turns turns have been compared, and writes a JSON report.

Needs a patched pikapro checkout (engine_rs/build_engine.sh) with
`npm ci` run in tools/showdown-oracle (Node 22.18+).

    python scripts/parity_fuzz.py --turns 10000 --pikapro engine_rs/.build/pikapro-engine
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FORMAT = "gen9championsvgc2026regmc"
MODES = {
    "fuzz": [],
    "legal": ["--legal", "sets"],
    "mirror": ["--mirror"],
}
TURN = re.compile(r"\|turn\|(\d+)")
RESULT = re.compile(r"(\d+) passed, (\d+) failed")


def run_batch(pikapro: Path, mode: str, seed: int, battles: int, trace: bool) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "cargo", "conformance", "--format", FORMAT, "--battles", str(battles),
            "--seed", str(seed), "--record", tmp, *MODES[mode],
        ]
        if trace:
            cmd.append("--trace")
        p = subprocess.run(cmd, cwd=pikapro, capture_output=True, text=True)
        m = RESULT.search(p.stdout + p.stderr)
        if not m:
            raise RuntimeError(f"conformance did not report a result:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        passed, failed = int(m.group(1)), int(m.group(2))
        turns = 0
        for f in Path(tmp).glob("*.txt"):
            seen = [int(t) for t in TURN.findall(f.read_text(errors="replace"))]
            turns += max(seen) if seen else 0
        failures = [line for line in (p.stdout + p.stderr).splitlines() if "diverge" in line.lower() or "FAIL" in line]
        return {"mode": mode, "seed": seed, "battles": battles, "passed": passed, "failed": failed,
                "turns": turns, "failures": failures[:20]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=10_000)
    ap.add_argument("--pikapro", type=Path, default=Path("engine_rs/.build/pikapro-engine"))
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--seed", type=int, default=93_000_000)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/parity/parity_report.json"))
    args = ap.parse_args()

    batches, total_turns, total_failed, total_battles = [], 0, 0, 0
    seed = args.seed
    t0 = time.time()
    while total_turns < args.turns:
        for mode in MODES:
            b = run_batch(args.pikapro, mode, seed, args.batch, not args.no_trace)
            seed += args.batch
            batches.append(b)
            total_turns += b["turns"]
            total_failed += b["failed"]
            total_battles += b["passed"] + b["failed"]
            print(f"{mode:6s} seed {b['seed']}: {b['passed']} passed, {b['failed']} failed, "
                  f"{b['turns']} turns (total {total_turns})", flush=True)
            if total_turns >= args.turns:
                break
    report = {
        "format": FORMAT, "battles": total_battles, "turns": total_turns, "failed": total_failed,
        "divergences": total_failed, "seconds": round(time.time() - t0, 1),
        "showdown_pin": _showdown_pin(args.pikapro), "batches": batches,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    ok = total_failed == 0 and total_turns >= args.turns
    print(f"{'PASS' if ok else 'FAIL'}: {total_turns} turns, {total_battles} battles, {total_failed} divergent")
    return 0 if ok else 1


def _showdown_pin(pikapro: Path) -> str:
    try:
        pkg = json.loads((pikapro / "tools/showdown-oracle/package.json").read_text())
        return pkg["dependencies"]["pokemon-showdown"].split("#")[-1]
    except Exception:  # noqa: BLE001
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
