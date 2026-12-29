"""Weather model estimated from the agent's own flights (training seeds only).

Circle k in a thermal of core lift w climbs    y_k = w * f(h_k) * g^[k = 0] - c + N(0, sig2)
The entry reading is                           e   = w - c + b + N(0, sig2_e)
c is the sink of the circling glider (mean climb of circles outside thermals). w has a free-form prior on
a grid. f (knots over height), g, b, the noises and the prior are fitted by expectation-maximisation.
"""
import numpy as np

KN = np.arange(200.0, 1801.0, 100.0)
W = np.arange(0.0, 8.01, 0.1)


def basis(h):
    x = np.clip((np.asarray(h) - KN[0]) / 100.0, 0, len(KN) - 1 - 1e-9)
    i = x.astype(int); fr = x - i
    B = np.zeros((len(x), len(KN))); r = np.arange(len(x))
    B[r, i] = 1 - fr; B[r, i + 1] = fr
    return B


def fit(T, N, iters=40, top=1720.0, height_profile=True):
    """T, N: circling sequences inside / outside thermals, from collect.py. EM for the model above."""
    c = -np.mean([s[2] for t in N for s in t[1]])
    e = np.array([t[0] for t in T]); J, h, y, first = [], [], [], []
    for j, t in enumerate(T):
        for k, s in enumerate(t[1]):
            if s[0] < top:                      # circles that may be cut off by the cloud base are left out
                J.append(j); h.append(s[0]); y.append(s[2] + c); first.append(k == 0)
    J, h, y, first = np.array(J), np.array(h), np.array(y), np.array(first)
    B = basis(h); n = len(T)
    f = np.ones(len(KN)); g = 0.8; b = 0.0; s2 = 0.45; se2 = 1.4
    prior = np.exp(-0.5 * ((W - 2.5) / 1.0) ** 2); prior /= prior.sum()
    for it in range(iters):
        m = (B @ f) * np.where(first, g, 1.0)
        # sufficient statistics per thermal: log-lik is quadratic in w
        A = np.bincount(J, y * m, n) / s2; Q = np.bincount(J, m * m, n) / s2
        ll = A[:, None] * W - 0.5 * Q[:, None] * W ** 2 - 0.5 * (e[:, None] + c - b - W) ** 2 / se2 + np.log(prior + 1e-12)
        p = np.exp(ll - ll.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        m1 = p @ W; m2 = p @ W ** 2
        prior = p.mean(0)
        gg = np.where(first, g, 1.0)
        X = B * gg[:, None]
        f = np.linalg.solve((X * m2[J][:, None]).T @ X + 1e-6 * np.eye(len(KN)), X.T @ (m1[J] * y))
        if not height_profile:                    # ablation: the same lift at every height
            f[:] = (m1[J] * y * gg).sum() / (m2[J] * gg ** 2).sum()
        f0 = B @ f
        g = (m1[J] * y * f0)[first].sum() / (m2[J] * f0 ** 2)[first].sum()
        k = f.max(); f = f / k; f0 = f0 / k          # scale convention: max f = 1
        mm = f0 * np.where(first, g, 1.0)
        s2 = np.mean(y ** 2 - 2 * y * mm * m1[J] + mm ** 2 * m2[J])
        b = np.mean(e + c - m1); se2 = np.mean((e + c - b) ** 2 - 2 * (e + c - b) * m1 + m2)
    f[-1] = f[-2] + (f[-2] - f[-3])               # knot at the cloud base: extrapolated
    return dict(c=c, g=g, b=b, s2=s2, se2=se2, f=f, prior=prior)
