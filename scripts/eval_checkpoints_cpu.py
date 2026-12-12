"""Greedy win rate vs simple_heuristics for checkpoints on CPU, same battles for each (2048 per pool, seed 12345).

  python scripts/eval_checkpoints_cpu.py out.json ckpt_a.pt ckpt_b.pt
"""
import json, sys, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vgc_ai.model import VgcNet, ModelConfig
from vgc_ai.ppo_league import evaluate_builtin
torch.set_num_threads(4)
res = {}
for path in sys.argv[2:]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    net = VgcNet(ModelConfig(**(d["cfg"].get("model") or {}))); net.load_state_dict(d["model"]); net.eval()
    r = {"env_steps": d["env_steps"]}
    for name, teams in (("regmc_eval_vgc_100", "benchmarks/team_pools/regmc_eval_vgc_100.json"), ("regmc_eval_50", "benchmarks/team_pools/regmc_eval_50.json"), ("random_sets", "sets")):
        r[name] = evaluate_builtin(net, "simple_heuristics", battles=2048, teams=teams, greedy=True, bf16=False)
    res[path] = r; print(path, json.dumps(r), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
