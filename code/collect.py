"""Exploration flights: random starts, random cruise speeds, and random stops, long and short, to circle.

Only what the Gymnasium API returns is recorded, on training courses (seeds >= 1 000 000) only.
"""
import numpy as np

from kit import MacCreadyRaceV05Env


def collect(seed, flights):
    env = MacCreadyRaceV05Env(train_seeds=True)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    cruise, thermal, outside, steps = [], [], [], 0
    for _ in range(flights):
        o, _ = env.reset(options={"x0": int(rng.integers(0, 95)), "h0": float(rng.uniform(300, 1200))})
        done = False
        while not done:
            in_th, entry, seq = o[3] > 0.5, o[5], []
            k = 60 if in_th and rng.random() < 0.5 else (int(rng.integers(0, 6)) if rng.random() < 0.3 else 0)
            for _ in range(k):
                h = o[0]
                o, _, done, _, _ = env.step(5)
                steps += 1
                seq.append((h, o[0], o[6]))                # height before, height after, climb of the circle
                if done or o[0] > 1795:
                    break
            if seq:
                (thermal if in_th else outside).append((entry, seq))
            if done:
                break
            a, h = int(rng.integers(0, 5)), o[0]
            o, _, done, _, info = env.step(a)
            steps += 1
            if not done:                                   # a, was in thermal, dh, dt, next segment has a thermal
                cruise.append((a, float(in_th), o[0] - h, info["dt"], o[3]))
    return np.array(cruise), thermal, outside, steps
