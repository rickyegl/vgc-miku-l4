import json, sys, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
h2h = json.load(open(sys.argv[2])); out = sys.argv[3]
base = {"sets": 0.775, "greedy": 0.797, "pool": 0.773}
def ser(key, fn):
    xs, ys = [], []
    for r in rows:
        v = r.get(key)
        if v is not None:
            v = fn(v)
            if v is not None: xs.append(r["env_steps"] / 1e6); ys.append(v)
    return xs, ys
wr = lambda v: v.get("win_rate") if isinstance(v, dict) else None
def smooth(ys, k=9):
    o = []
    for i in range(len(ys)):
        w = ys[max(0, i - k + 1):i + 1]; o.append(sum(w) / len(w))
    return o
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
last = rows[-1]["env_steps"] / 1e6
for a in ax.flat:
    a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    a.set_xlabel("steps since the 192M model (millions)"); a.set_xlim(0, max(last, 1) * 1.03)
a = ax[0, 0]
xs = [h["steps"] / 1e6 for h in h2h]; ys = [100 * h["score"] for h in h2h]
ci = [100 * 1.96 * math.sqrt(0.25 / h["games"]) for h in h2h]
a.errorbar(xs, ys, yerr=ci, color=BLUE, marker="o", lw=2, capsize=4)
for x, y in zip(xs, ys): a.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", color=INK, fontsize=9)
a.axhline(50, color=INK2, ls="--", lw=1); a.text(0.3, 51, "even with the 192M model", color=INK2, fontsize=8)
a.set_ylim(40, 85); a.set_ylabel("score %")
a.set_title("New model vs the 192M model\n16 unseen tournament teams, mirrored", loc="left", color=INK, fontsize=11)
a = ax[0, 1]
for key, lab, c, b in (("eval_pool_greedy", "unseen tournament teams (greedy)", BLUE, "pool"), ("eval_greedy", "random sets (greedy)", ORANGE, "greedy"), ("eval", "random sets (sampled)", AQUA, "sets")):
    x, y = ser(key, wr); a.plot(x, [100 * v for v in y], color=c, lw=2, marker="o", ms=3, label=lab)
    a.axhline(100 * base[b], color=c, ls=":", lw=1.2)
a.set_ylim(60, 100); a.set_ylabel("win %"); a.legend(frameon=False, fontsize=8, loc="lower right")
a.set_title("Wins vs the rule bot (256 games each)\ndotted: the 192M model on the same test", loc="left", color=INK, fontsize=11)
a = ax[1, 0]
x, y = ser("win_vs_league", lambda v: v)
a.plot(x, [100 * v for v in y], color=INK2, lw=0.8, alpha=0.4); a.plot(x, [100 * v for v in smooth(y)], color=BLUE, lw=2)
a.axhline(50, color=INK2, ls="--", lw=1); a.set_ylim(30, 70); a.set_ylabel("win %")
a.set_title("Win rate vs its own past versions (league)", loc="left", color=INK, fontsize=11)
a = ax[1, 1]
x, y = ser("entropy", lambda v: v); a.plot(x, smooth(y), color=ORANGE, lw=2, label="policy entropy")
a.set_ylabel("entropy", color=ORANGE)
b = a.twinx(); x2, y2 = ser("explained_variance", lambda v: v); b.plot(x2, smooth(y2), color=AQUA, lw=2, label="value fit (explained variance)")
b.set_ylabel("explained variance", color=AQUA); b.spines[["top"]].set_visible(False); b.set_ylim(0.4, 0.8)
a.set_title("Training health", loc="left", color=INK, fontsize=11)
a.legend(handles=a.get_lines() + b.get_lines(), frameon=False, fontsize=8, loc="lower left")
fig.suptitle(f"Reg M-D fine-tune from 192M on real tournament and Pikalytics teams: {last:.1f}M steps", x=0.01, ha="left", fontsize=13, color=INK)
fig.tight_layout(); fig.savefig(out, dpi=140)
print(out)
