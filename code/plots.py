"""Figures of the report, from logs/ and agent/plan.npz."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import ROOT

COL = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, SOFT = "#222222", "#777777"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "legend.frameon": False})


def curves():
    runs = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(ROOT / "logs" / "training.csv")):
        runs[r["run"]][r["seed"]].append((int(r["step"]), float(r["score"])))
    return runs


def learning(ax_all, ax_p):
    runs = curves()
    show = [("Q-learning", "2-step (reference)"), ("Q-learning, 1-step", "1-step"),
            ("Q-learning, 8-step", "8-step"), ("Q-learning, default reward, gamma 0.99", "default reward, $\\gamma$ = 0.99")]
    for c, (k, lab) in zip(COL, show):
        Y = np.array([[s for _, s in sorted(v)] for v in runs[k].values()])
        x = np.mean([[t for t, _ in sorted(v)] for v in runs[k].values()], 0) / 1e6
        ax_all.fill_between(x, Y.min(0), Y.max(0), color=c, alpha=0.18, lw=0)
        ax_all.plot(x, Y.mean(0), color=c, lw=1.8, label=lab)
    ax_all.axhline(903.4, color=SOFT, lw=1, ls="--")
    ax_all.text(12, 850, "course baseline", ha="right", color=SOFT, fontsize=7.5)
    ax_all.set(xlabel="training decisions (millions)", ylabel="mean official score", ylim=(0, 1010))
    ax_all.set_title("(a) Q-learning", pad=30)
    ax_all.legend(fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2)
    by = defaultdict(list)
    for v in runs["planner"].values():
        for i, p in enumerate(sorted(v)):
            by[i].append(p)
    x = [np.mean([p[0] for p in by[i]]) for i in sorted(by)]
    Y = [[p[1] for p in by[i]] for i in sorted(by)]
    ax_p.fill_between(x, [min(y) for y in Y], [max(y) for y in Y], color=COL[0], alpha=0.18, lw=0)
    ax_p.plot(x, [np.mean(y) for y in Y], color=COL[0], lw=1.8, marker="o", ms=4)
    best = np.mean([sorted(v)[-1][1] for v in runs["Q-learning"].values()])
    ax_p.axhline(best, color=SOFT, lw=1, ls="--")
    ax_p.text(x[-1], best + 0.5, "Q-learning after 12 million", ha="right", color=SOFT, fontsize=7.5)
    ax_p.set(xscale="log", xlabel="exploration decisions (log scale)")
    ax_p.set_title("(b) planner on the learned model", pad=30)


def policy(a1, a2):
    z = np.load(ROOT / "agent" / "plan.npz")
    H = np.arange(91) * 20.0
    M = np.arange(-2, 7.01, 0.2)
    A = z["Adv"].astype(float)
    use = (H >= 200) & (H <= 1700)

    def threshold(d, b):
        out = []
        for i in range(91):
            a = A[d, b, :, i]
            j = np.where((a[:-1] <= 0) & (a[1:] > 0))[0]
            out.append(M[j[0]] - a[j[0]] / (a[j[0] + 1] - a[j[0]]) * 0.2 if len(j) else np.nan)
        return np.array(out)
    a1.plot(H[use], (threshold(70, 0) - z["c"] + z["b"])[use], color=COL[0], lw=1.8, label="start: entry reading needed")
    b = 5                                           # belief after about six circles
    a1.plot(H[use], (threshold(70, b) * z["f"] - z["c"])[use], color=COL[1], lw=1.8,
            label="continue after about 6 circles:\nclimb at this height needed")
    a1.set(xlabel="height (m)", ylabel="m/s", title="(a) when to circle, 70 km to go")
    a1.legend(fontsize=7.2, loc="upper left")
    for c, d in zip(COL, (70, 20, 10)):
        q = z["Qc"][d, 0]
        a2.step(H[2:], q[2:].argmax(1), color=c, lw=1.8, where="mid", label=f"{d} km to go")
    a2.set(xlabel="height (m)", ylabel="speed action", title="(b) cruise speed between thermals", yticks=range(5))
    a2.legend(fontsize=7.2, loc="lower right")


if __name__ == "__main__":
    for name, f in (("learning_curves", learning), ("policy", policy)):
        fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9 if name == "learning_curves" else 2.5))
        f(*ax)
        fig.tight_layout()
        fig.savefig(ROOT / "report" / f"{name}.pdf")
        fig.savefig(f"/tmp/{name}.png", dpi=130)
