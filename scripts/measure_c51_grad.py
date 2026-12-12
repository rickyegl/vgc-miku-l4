"""Gradient of the C51 value loss vs the scalar value loss on a trained checkpoint (CPU).

    python scripts/measure_c51_grad.py runs/l4_v2/latest.pt runs/l4_v2/config.json
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch, torch.nn.functional as F
from vgc_ai.ppo_league import PPOConfig, Trainer
c = json.load(open(sys.argv[2]))["cfg"]
c.update(n_envs=512, n_buffers=1, threads=8, bf16=False, compile=False, compile_update=False, optimizer="muon",
         teams=str(ROOT / "data/teams/regmc_train_pool.json"))
c = {k: v for k, v in c.items() if k in PPOConfig.__dataclass_fields__}
tr = Trainer(PPOConfig(**c), device="cpu")
tr.load(sys.argv[1])
buf = tr.collect(); tr.advantages(buf)
idx = buf["learn"].nonzero(as_tuple=False)
flat = tr._flatten(buf, idx)
n = min(4096, idx.shape[0]); print("samples", idx.shape[0], "using", n)
net = tr.net; net.train(); cfg = tr.cfg
tok = flat["tokens"][:n]; crit = flat["crit"][:n]; ret = flat["ret"][:n].float()
trunk = [p for nme, p in net.named_parameters() if not nme.startswith(("v.", "v_dist.")) and p.requires_grad]
allp = [p for p in net.parameters() if p.requires_grad]
h, g = net.encode(tok)
v, vl = net.value_from_actor(h, tok, crit)
mse = cfg.vf_coef * F.mse_loss(v.float(), ret.clamp(-1.5, 1.5))
ce = cfg.c51_coef * -(tr._c51_target(ret) * torch.log_softmax(vl.float(), -1)).sum(-1).mean()
def gn(loss, ps):
    gs = torch.autograd.grad(loss, ps, allow_unused=True, retain_graph=True)
    return torch.sqrt(sum((x.float() ** 2).sum() for x in gs if x is not None)).item(), gs
for name, ps in (("trunk", trunk), ("all", allp)):
    nm, gm = gn(mse, ps); nc, gc = gn(ce, ps)
    cos = sum((a * b).sum() for a, b in zip(gm, gc) if a is not None and b is not None) / (nm * nc)
    print(f"{name}: grad norm scalar(vf 0.5) {nm:.4f}  c51(coef 0.5) {nc:.4f}  ratio {nc/nm:.2f}  cosine {cos.item():.3f}")
print(f"weighted loss: scalar {mse.item():.4f}  c51 {ce.item():.4f}")
atoms = torch.linspace(-1, 1, vl.shape[-1]); mean = (torch.softmax(vl.float(), -1) * atoms).sum(-1)
r = ret.clamp(-1, 1); ev = lambda p: (1 - (r - p).var() / r.var()).item()
print(f"explained var: scalar {ev(v.float()):.3f}  c51 mean {ev(mean):.3f}")
print("ret var", r.var().item(), "mean |adv|", flat["adv"][:n].abs().mean().item())
tr.close()
