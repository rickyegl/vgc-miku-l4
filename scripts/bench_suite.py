#!/usr/bin/env python3
"""Run a list of scripts/bench_e2e.py settings one after another on the VM.

    python scripts/bench_suite.py SPEC.json OUT_DIR

SPEC is a JSON list of {"label", "root", "set": [...], "learn_minutes"?}.
Each setting runs in its own process (so GPU memory and torch.compile
caches start clean) and writes OUT_DIR/<label>.json; settings that already
have a result are skipped, so a relaunch after a crash carries on.
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    teams = sys.argv[3] if len(sys.argv) > 3 else None
    for s in spec:
        res = out / f"{s['label']}.json"
        if res.exists():
            continue
        cmd = [sys.executable, str(HERE / "bench_e2e.py"), "--root", s["root"], "--label", s["label"], "--out", str(res)]
        if teams:
            cmd += ["--teams", teams]
        if s.get("preset"):
            cmd += ["--preset", s["preset"]]
        for kv in s.get("set", []):
            cmd += ["--set", kv]
        if s.get("learn_minutes"):
            cmd += ["--learn-minutes", str(s["learn_minutes"]), "--eval-battles", str(s.get("eval_battles", 1024))]
        print("[suite] start", s["label"], flush=True)
        r = subprocess.run(cmd, cwd=s["root"])
        if r.returncode != 0 and not res.exists():
            res.write_text(json.dumps({"label": s["label"], "error": f"exit {r.returncode}"}))
        print("[suite] end", s["label"], r.returncode, flush=True)
    (out / "suite_done.json").write_text(json.dumps({"n": len(spec)}))


if __name__ == "__main__":
    main()
