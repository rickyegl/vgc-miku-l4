"""Training curves for runs/l4_v2: win rate vs the heuristic bot, win vs league, entropy, explained variance.

  python scripts/plot_training.py --out /mnt/project-files/charts/l4_v2_training_0_103M.png
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def wr(v):
    return v.get("win_rate") if isinstance(v, dict) else v


def load(full, sparse):
    rows = [json.loads(l) for l in open(full) if l.strip()]
    early = json.load(open(sparse)) if sparse and Path(sparse).exists() else []
    return early, rows


def series(rows, key, fn=lambda v: v):
    xs, ys = [], []
    for r in rows:
        v = fn(r.get(key)) if r.get(key) is not None else None
        if v is not None and v == v:
            xs.append(r["env_steps"] / 1e6); ys.append(v)
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(ROOT / "runs/l4_v2_results/metrics.jsonl"))
    ap.add_argument("--early", default=str(ROOT / "runs/l4_v2_results/metrics_0_55M_from_polls.json"))
    ap.add_argument("--metrics2", help="a run resumed from the end of --metrics (e.g. runs/l4_v2_unstick/metrics.jsonl)")
    ap.add_argument("--label2", default="new head + doubles pool")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    early, full = load(a.metrics, a.early)
    split = full[0]["env_steps"] / 1e6
    resume = None
    if a.metrics2:
        more = [json.loads(l) for l in open(a.metrics2) if l.strip()]
        resume = more[0]["env_steps"] / 1e6
        full = [r for r in full if r["env_steps"] < more[0]["env_steps"]] + more
    end = full[-1]["env_steps"] / 1e6

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    panels = [
        (axes[0, 0], "Win rate vs heuristic bot", [("eval", "Sampled, random sets", BLUE, wr),
                                                   ("eval_greedy", "Greedy, random sets", ORANGE, wr),
                                                   ("eval_pool_greedy", "Greedy, held-out Reg M-C teams", AQUA, wr),
                                                   ("eval_pool2_greedy", "Greedy, held-out doubles teams", YELLOW, wr)]),
        (axes[0, 1], "Win rate vs league opponents", [("win_vs_league", "Win vs league", BLUE, wr)]),  # 25-update mean
        (axes[1, 0], "Policy entropy", [("entropy", "Entropy", BLUE, lambda v: v)]),
        (axes[1, 1], "Explained variance of the value head", [("explained_variance", "Explained variance", BLUE, lambda v: v)]),
    ]
    for ax, title, lines in panels:
        ax.axvspan(0, split, color="#f3f3f3", zorder=0, lw=0)
        for key, label, color, fn in lines:
            xs, ys = series(full, key, fn)
            if key == "win_vs_league":  # noisy per update: faint raw line, bold 25-update mean
                ax.plot(xs, ys, color=color, lw=0.8, alpha=0.3, zorder=2)
                k = 25
                ys = [sum(ys[max(0, i - k + 1):i + 1]) / len(ys[max(0, i - k + 1):i + 1]) for i in range(len(ys))]
            ax.plot(xs, ys, color=color, lw=2, label=label if len(lines) > 1 else None, zorder=3)
            ex, ey = series(early, key, fn)
            ax.plot(ex, ey, color=color, lw=0, marker="o", ms=5, mec="white", mew=1.5, zorder=4)
        if resume is not None:
            ax.axvline(resume, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
            ax.text(resume, 1.0, " " + a.label2, transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xlim(0, end * 1.02)
        if len(lines) > 1 and any(ax.get_legend_handles_labels()):
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes[1]:
        ax.set_xlabel("Environment steps (millions)")
    fig.suptitle(f"l4_v2 training, 0 to {end:.0f}M steps" + (f" (resumed at {resume:.0f}M as l4_v2_unstick)" if resume else ""), x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.005, f"Shaded 0 to {split:.0f}M: dots are the points printed by the Colab monitor every few minutes;\n"
             "that chunk's full log was overwritten. After it, lines are every update (league: 25-update mean; evals every 25 updates, about 256 games each).",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
