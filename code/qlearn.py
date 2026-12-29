"""Model-free agent: tabular n-step Q-learning with a redesigned state and reward.

Reward (points): r = lam * (pace * dx - dt), plus at a land-out  650 d/D - 1000 - lam * (pace * d - t).
With lam = 350 * 3600 / T0^2 and pace = T0 / D the undiscounted return is (official score - 1000), with the
speed points 350 V / V_ref linearised around a flight time of T0 = 1 h. Switches allow one-change ablations.
"""
import argparse
import time
from bisect import bisect_right

import numpy as np

from kit import MacCreadyRaceV05Env, VAL

T0 = 3600.0
LAM = 350 * 3600 / T0 ** 2
H_EDGES = [100 * i for i in range(1, 18)]
D_EDGES = [2.5, 5.5, 8.5, 12.5, 17.5, 22.5, 27.5, 32.5, 40.5]          # km to go
E_EDGES = [0.0, 0.8, 1.6, 2.4, 3.2, 4.2]                               # entry reading before the first circle
A_EDGES = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0]                     # average climb afterwards
N_H, N_D, N_E, N_A = len(H_EDGES) + 1, len(D_EDGES) + 1, len(E_EDGES) + 1, len(A_EDGES) + 1
N_INFO = 2 + N_E + 3 * N_A


def state(o, use_dist=True):
    h = bisect_right(H_EDGES, o[0])
    d = bisect_right(D_EDGES, o[1] / 1000) if use_dist else 0
    n = o[4]
    if o[3] < 0.5:
        i = 0 if n == 0 else 1
    elif n == 0:
        i = 2 + bisect_right(E_EDGES, o[5])
    else:
        i = 2 + N_E + (0 if n == 1 else 1 if n <= 3 else 2) * N_A + bisect_right(A_EDGES, o[7])
    return (h * N_D + d) * N_INFO + i


def greedy_flights(Q, seeds, use_dist, env):
    """Greedy flights: score, status, circles flown at the cloud base."""
    out = []
    pol = [max(range(6), key=q.__getitem__) for q in Q]
    for s in seeds:
        o, info = env.reset(seed=s)
        done, top = False, 0
        while not done:
            a = pol[state(o, use_dist)]
            top += a == 5 and o[0] >= 1799.9
            o, _, done, _, info = env.step(a)
        out.append((info["score"], info["status"], top))
    return out


def greedy_score(Q, seeds, use_dist, env):
    return np.array([f[0] for f in greedy_flights(Q, seeds, use_dist, env)])


def train(seed=0, steps=12_000_000, n=2, gamma=1.0, reward="score", use_dist=True, random_start=0.5,
          eps=(0.2, 0.02), alpha=(0.2, 0.002), evals=10, log=None, val=range(2_000_000, 2_000_300)):
    env = MacCreadyRaceV05Env(train_seeds=True)
    ev = MacCreadyRaceV05Env()
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    Q = [[0.0] * 6 for _ in range(N_H * N_D * N_INFO)]
    t0 = time.perf_counter()
    done_steps, curve, next_eval = 0, [], steps // evals
    U = rng.random(1 << 16).tolist(); R = rng.integers(0, 6, 1 << 16).tolist(); u = 0
    while done_steps < steps:
        frac = done_steps / steps
        ep = eps[0] * (eps[1] / eps[0]) ** frac
        al = alpha[0] * (alpha[1] / alpha[0]) ** frac
        opt = None
        if rng.random() < random_start:
            opt = {"x0": int(rng.integers(0, 95)), "h0": float(rng.uniform(200, 1800))}
        o, _ = env.reset(options=opt)
        S, A, G, X = [state(o, use_dist)], [], [], []
        done = False
        while not done:
            q = Q[S[-1]]
            u = (u + 1) & 65535
            b = q.index(max(q))
            a = R[u] if U[u] < ep else b
            X.append(a != b)
            x, t = o[1], o[2]
            o, r, done, _, info = env.step(a)
            if reward == "score":
                r = LAM * (T0 * (x - o[1]) / 1e5 - (o[2] - t))
                if info["status"] != "finished" and done:
                    d = info["distance_m"] / 1e5
                    r += 650 * d - 1000 - LAM * (T0 * d - o[2])
            A.append(a); G.append(r); S.append(state(o, use_dist))
        # updates at the end of the flight, last decision first; the n-step return is cut at the next
        # exploratory action (as in Watkins's Q(lambda)), where it bootstraps from max Q
        L = len(A)
        last_cut = L
        for k in range(L - 1, -1, -1):
            j = min(k + n, last_cut)
            g = 0.0 if j == L else max(Q[S[j]])
            for i in range(j - 1, k - 1, -1):
                g = G[i] + gamma * g
            q = Q[S[k]]
            q[A[k]] += al * (g - q[A[k]])
            if X[k]:
                last_cut = k
        done_steps += len(A)
        if done_steps >= next_eval:
            next_eval += steps // evals
            sc = greedy_score(Q, val, use_dist, ev).mean()
            curve.append((done_steps, time.perf_counter() - t0, sc))
            if log:
                log(*curve[-1])
    return Q, curve


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12_000_000)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--alpha-end", type=float, default=0.002)
    a = ap.parse_args()
    Q, _ = train(a.seed, a.steps, a.n, alpha=(0.2, a.alpha_end), log=lambda s, w, x: print(f"{s:>9d} decisions {w:6.0f} s  score {x:.1f}", flush=True))
    s = greedy_score(Q, VAL, True, MacCreadyRaceV05Env())
    print("validation", s.mean())
