"""Dynamic programming on the learned model: backward value iteration over (km to go, height, belief)."""
import numpy as np, numba as nb
from weather_model import KN, W
H = np.arange(0.0, 1801.0, 20.0)
BL = np.array([0.66, 2.2, 4.4, 6.8, 9.2, 13., 18., 25., 40., 80.])
M = np.arange(-2.0, 7.01, 0.2)
CIRC = 17.4923
# 7-point Gauss-Hermite rule for N(0, 1)
GX = np.array([-3.750440, -2.366759, -1.154405, 0.0, 1.154405, 2.366759, 3.750440])
GW = np.array([0.000548269, 0.0307571, 0.240123, 0.457143, 0.240123, 0.0307571, 0.000548269])


def tables(mod, cruise, nq=25, trust_readings=False):
    B = BL.copy(); B[0] = 1 / mod["se2"]
    # posterior mean and sd of the core lift w for each (B, m)
    lp = np.log(mod["prior"] + 1e-12) + B[:, None, None] * (M[None, :, None] * W - 0.5 * W ** 2)
    p = np.exp(lp - lp.max(2, keepdims=True)); p /= p.sum(2, keepdims=True)
    mu = p @ W; sd = np.sqrt(np.maximum(p @ W ** 2 - mu ** 2, 1e-9))
    if trust_readings:                          # ablation: the average reading is taken as the truth
        mu = np.repeat(np.clip(M, 0, 8)[None], len(B), 0); sd = np.zeros_like(mu)
    f = np.interp(H, KN, mod["f"])
    # entry statistic m0 = e + c - b = w + noise
    z = np.linspace(-4, 4, 41); pz = np.exp(-z * z / 2); pz /= pz.sum()
    pm0 = np.zeros(len(M))
    for w, q in zip(W, mod["prior"]):
        x = np.clip((w + z * mod["se2"] ** .5 - M[0]) / 0.2, 0, len(M) - 1.001); i = x.astype(int)
        np.add.at(pm0, i, q * pz * (1 - x + i)); np.add.at(pm0, i + 1, q * pz * (x - i))
    dh = np.zeros((2, 5, nq)); dt = np.zeros((2, 5, nq))
    for a in range(5):
        for th in (0, 1):
            r = cruise[(cruise[:, 0] == a) & (cruise[:, 1] == th)]
            r = r[np.argsort(r[:, 2])]
            for q, part in enumerate(np.array_split(r, nq)):
                dh[th, a, q] = part[:, 2].mean(); dt[th, a, q] = part[:, 3].mean()
    return B, mu, sd, f, pm0, dh, dt


@nb.njit(cache=True)
def ip(V, h):
    x = h / 20.0
    i = int(x)
    if i >= 90: return V[90]
    return V[i] + (x - i) * (V[i + 1] - V[i])


@nb.njit(cache=True, parallel=True)
def solve(B, mu, sd, f, pm0, dh, dt, pth, lam, tkm, K, g, c, s2, M, sweeps=6):
    nH, nB, nM, nq = 91, len(B), len(M), dh.shape[2]
    a_pt = 6.5
    VA = np.zeros((101, nH))                    # value on entering a segment with d km to go
    Qc = np.zeros((101, 2, nH, 5))              # cruise values
    Adv = np.zeros((101, nB, nM, nH), np.float32)   # circle minus leave
    VA[0, :] = K
    U = np.zeros((nB, nM, nH))
    for d in range(1, 101):
        for th in range(2):
            for i in range(nH):
                h = i * 20.0
                for a in range(5):
                    s = 0.0
                    for q in range(nq):
                        h2 = h + dh[th, a, q]
                        if h2 <= 0:
                            fr = h / (h - h2) if h > 0 else 0.0
                            s += a_pt * fr + lam * tkm * (100 - d)
                        else:
                            s += a_pt - lam * dt[th, a, q] + ip(VA[d - 1], min(h2, 1800.0))
                    Qc[d, th, i, a] = s / nq
        L = np.zeros(nH)
        for i in range(nH): L[i] = Qc[d, 1, i].max()
        for b in range(nB - 1, -1, -1):
            top = b == nB - 1
            if top and d == 1:
                for m in range(nM): U[b, m, :] = L
            for m in nb.prange(nM):
                for sw in range(sweeps * (4 if d == 1 else 1) if top else 1):
                    for i in range(nH - 1, 0, -1):
                        h = i * 20.0
                        fh = f[i] * (g if b == 0 else 1.0)
                        mean = mu[b, m] * fh - c; std = (fh * fh * sd[b, m] ** 2 + s2) ** 0.5
                        B2 = B[b] + fh * fh / s2
                        if top: lo = b; wb = 0.0; hi = b
                        else:
                            hi = b + 1
                            while hi < nB - 1 and B[hi] < B2: hi += 1
                            lo = hi - 1
                            wb = min(max((B2 - B[lo]) / (B[hi] - B[lo]), 0.0), 1.0)
                            if lo == b: lo = hi       # information always moves up one level
                        s = 0.0
                        for q in range(7):
                            y = mean + std * GX[q]
                            h2 = h + y * 17.4923
                            if h2 <= 0:
                                s += GW[q] * lam * tkm * (100 - d); continue
                            if h2 > 1800.0: h2 = 1800.0
                            m2 = (B[b] * M[m] + fh * (y + c) / s2) / B2
                            x = min(max((m2 - M[0]) / 0.2, 0.0), nM - 1.0001); j = int(x); x -= j
                            v = (1 - wb) * ((1 - x) * ip(U[lo, j], h2) + x * ip(U[lo, j + 1], h2))
                            v += wb * ((1 - x) * ip(U[hi, j], h2) + x * ip(U[hi, j + 1], h2))
                            s += GW[q] * (v - lam * 17.4923)
                        Adv[d, b, m, i] = s - L[i]
                        U[b, m, i] = max(s, L[i])
                    U[b, m, 0] = L[0]
        for i in range(nH):
            s = 0.0
            for m in range(nM): s += pm0[m] * U[0, m, i]
            VA[d, i] = (1 - pth) * Qc[d, 0, i].max() + pth * s
        VA[d, 0] = lam * tkm * (100 - d)
        # prime top level for the next km
        U[nB - 1] += a_pt - lam * tkm
    return VA, Qc, Adv


def plan(mod, cruise, t0=3600.0, speeds=(0, 1, 2, 3, 4), trust_readings=False):
    """Solves the learned model. t0 [s] is the flight time around which the speed points are linearised."""
    B, mu, sd, f, pm0, dh, dt = tables(mod, cruise, trust_readings=trust_readings)
    for a in range(5):                          # ablation: a forbidden speed is replaced by an allowed one
        if a not in speeds:
            dh[:, a] = dh[:, speeds[0]]; dt[:, a] = dt[:, speeds[0]]
    lam = 350 * 3600 / t0 ** 2
    K = 350 * 3600 / t0 + lam * t0
    pth = cruise[:, 4].mean()
    VA, Qc, Adv = solve(B, mu, sd, f, pm0, dh, dt, pth, lam, t0 / 100, K, mod["g"], mod["c"], mod["s2"], M)
    return dict(B=B, Qc=Qc.astype(np.float32), Adv=Adv.astype(np.float16), f=f, c=mod["c"], b=mod["b"], g=mod["g"],
                s2=mod["s2"], se2=mod["se2"], V0=VA[100, 50])
