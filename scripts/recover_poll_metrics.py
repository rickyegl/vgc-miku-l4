"""Recover training points from the orchestrator's Colab session notebooks (each poll prints the last
chunk.log lines and the latest metrics row). Used for the first l4_v2 chunk (0-55M steps), whose
metrics.jsonl was overwritten when the second chunk started on a fresh VM.

  python3 scripts/recover_poll_metrics.py runs/l4_v2/session_*.ipynb  -> /tmp/gate/first_chunk_from_notebook.json
"""
import json, re, sys, ast
rows = {}
upd_re = re.compile(r"upd (\d+) steps ([\d,]+) sps ([\d,]+).*?pi (-?[\d.]+) v ([\d.]+) ent ([\d.]+) ep_len ([\d.]+) eval (\S+) greedy (\S+) pool_greedy (\S+)")
dict_re = re.compile(r"(\{'env_steps'.*?\})")
for path in sys.argv[1:]:
    nb = json.load(open(path))
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            t = o.get("text") or "".join(o.get("data", {}).get("text/plain", []))
            t = "".join(t) if isinstance(t, list) else t
            for m in upd_re.finditer(t):
                u = int(m[1]); r = rows.setdefault(u, {"updates": u})
                r["env_steps"] = int(m[2].replace(",", "")); r["sps"] = int(m[3].replace(",", ""))
                r.update(loss_pi=float(m[4]), loss_v=float(m[5]), entropy=float(m[6]), ep_len=float(m[7]))
                for k, v in (("eval", m[8]), ("eval_greedy", m[9]), ("eval_pool_greedy", m[10])):
                    if v != "-": r[k] = float(v)
            for m in dict_re.finditer(t):
                d = ast.literal_eval(m[1]); u = d.get("updates")
                if u is None: continue
                r = rows.setdefault(u, {"updates": u}); r["env_steps"] = d["env_steps"]
                for k in ("entropy", "explained_variance", "win_vs_league"):
                    if d.get(k) is not None: r[k] = d[k]
                if d.get("eval_win_rate") is not None: r["eval"] = d["eval_win_rate"]
out = [rows[u] for u in sorted(rows) if u <= 422]
dest = "runs/l4_v2_results/metrics_0_55M_from_polls.json"
json.dump(out, open(dest, "w"), indent=0)
print(len(out), "updates;", sum("eval" in r for r in out), "with eval;", sum("eval_greedy" in r for r in out), "greedy;",
      sum("eval_pool_greedy" in r for r in out), "pool;", sum("win_vs_league" in r for r in out), "league;", sum("explained_variance" in r for r in out), "ev")
