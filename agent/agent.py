"""Submission agent: flies the plan stored in plan.npz (made by code/train.py). Needs numpy only.

In a thermal it keeps a belief about the core lift w: a precision B and a precision-weighted mean A / B, started
by the entry reading and updated by the climb of every circle. The tables give the advantage of one more circle
over leaving, Adv[km to go, B, A / B, height], and the cruise values Qc[km to go, in thermal, height, speed].
"""
from pathlib import Path

import numpy as np

DH, M0, DM = 20.0, -2.0, 0.2                 # grids of plan.py: height step, first mean, mean step
CEILING = 1799.9


class Agent:
    def __init__(self, path=Path(__file__).resolve().parent / "plan.npz"):
        with np.load(path) as z:
            self.p = {k: z[k].astype(np.float64) if z[k].ndim < 2 else z[k] for k in z.files}
        self.nm = self.p["Adv"].shape[2]
        self.reset()

    def reset(self):
        self.A = self.B = self.h_before = 0.0

    def update_belief(self, o, n):
        p, h = self.p, o[0]
        if n == 0:
            self.B = 1 / p["se2"]
            self.A = (o[5] + p["c"] - p["b"]) * self.B
        elif h < CEILING:                    # a circle cut off by the cloud base says nothing about w
            f = np.interp(self.h_before / DH, np.arange(len(p["f"])), p["f"]) * (p["g"] if n == 1 else 1.0)
            self.A += f * (o[6] + p["c"]) / p["s2"]
            self.B += f * f / p["s2"]
        self.h_before = h

    def advantage(self, d, i, x, n):
        g = self.p["B"]
        k = min(max(int(np.searchsorted(g, self.B, "right")) - 1, 1 if n else 0), len(g) - 2)
        wb = min(max((self.B - g[k]) / (g[k + 1] - g[k]), 0.0), 1.0) if n else 0.0
        y = min(max((self.A / self.B - M0) / DM, 0.0), self.nm - 1.0001)
        m = int(y); y -= m
        t = self.p["Adv"][d, k:k + 2, m:m + 2, i:i + 2].astype(np.float64)
        return np.array([1 - wb, wb]) @ (t @ np.array([1 - x, x])) @ np.array([1 - y, y])

    def act(self, o):
        d, in_thermal, n = int(round(o[1] / 1000)), o[3] > 0.5, int(o[4])
        x = min(o[0] / DH, 89.9999)
        i = int(x); x -= i
        if in_thermal:
            self.update_belief(o, n)
            if o[0] < CEILING and self.advantage(d, i, x, n) > 0:
                return 5
        q = self.p["Qc"][d, int(in_thermal)]
        return int(np.argmax((1 - x) * q[i] + x * q[i + 1]))
