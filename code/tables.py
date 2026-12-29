"""Prints the rows of the report's ablation table (LaTeX) and the other numbers of logs/final.csv.

    python code/tables.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE, REF = 903.41, 995.0
ROWS = [("planner", r"\textbf{Planner (final agent)}"),
        ("planner, readings taken as truth", r"\quad readings taken as truth (no belief)"),
        ("planner, no height profile", r"\quad no height profile"),
        ("planner, only speed 0", r"\quad only speed 0"), ("planner, only speed 2", r"\quad only speed 2"),
        ("planner, T0 = 0.7 h", r"\quad $T_0=0.7$\,h"), ("planner, T0 = 1.5 h", r"\quad $T_0=1.5$\,h"), None,
        ("Q-learning", r"\textbf{Q-learning, 2-step (reference)}"), ("Q-learning, 1-step", r"\quad 1-step"),
        ("Q-learning, 8-step", r"\quad 8-step"), ("Q-learning, default reward, gamma 1", r"\quad default reward"),
        ("Q-learning, default reward, gamma 0.99", r"\quad default reward and $\gamma=0.99$"),
        ("Q-learning, gamma 0.99", r"\quad $\gamma=0.99$"), ("Q-learning, no distance to go", r"\quad no distance to go"),
        ("Q-learning, official starts only", r"\quad official starts only")]

if __name__ == "__main__":
    runs = defaultdict(list)
    with open(Path(__file__).resolve().parents[1] / "logs" / "final.csv", newline="") as f:
        for r in csv.DictReader(f):
            runs[r["run"], r["flights"]].append([float(r[k]) for k in (
                "score_0_999", "finished", "score_validation", "decisions", "wall_s", "circles_at_cloud_base")])
    print("Ablation table (paste into report.tex):\n")
    for row in ROWS:
        if row is None:
            print(r"    \midrule")
            continue
        v = np.array(runs[row[0], "4000" if row[0].startswith("planner") else ""])
        m = v[:, 0].mean()
        pct = f"{100 * (m - BASE) / (REF - BASE):.0f}".replace("-", "$-$")
        print(f"    {row[1]} & {m:.1f} & [{v[:, 0].min():.1f}, {v[:, 0].max():.1f}] & {pct} & {100 * v[:, 1].mean():.1f}\\,\\% \\\\")
    print("\nAll configurations: seeds, score 0-999, validation score, decisions, seconds, circles at cloud base")
    for (n, f), v in runs.items():
        v = np.array(v)
        m = v.mean(0)
        print(f"  {n:40s} {f:>6s} {len(v)}  {m[0]:6.1f}  {m[2]:6.1f}  {m[3]:9.0f}  {m[4]:4.0f}  {m[5]:4.1f}")
