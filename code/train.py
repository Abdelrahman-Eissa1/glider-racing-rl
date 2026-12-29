"""Trains the final agent: explore, fit the weather model, plan by dynamic programming, save agent/plan.npz.

    python code/train.py --seed 0 --flights 4000
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from collect import collect
from kit import MacCreadyRaceV05Env, VAL
from plan import plan
from weather_model import fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from agent import Agent  # noqa: E402


def save(P, path):
    np.savez_compressed(path, **P)


def train(seed, flights, fit_kw={}, plan_kw={}):
    t = time.perf_counter()
    cruise, T, N, steps = collect(seed, flights)
    P = plan(fit(T, N, **fit_kw), cruise, **plan_kw)
    return P, steps, time.perf_counter() - t


def fly(job):
    path, seeds = job
    env, ag, out = MacCreadyRaceV05Env(), Agent(path), []
    for s in seeds:
        o, info = env.reset(seed=int(s)); ag.reset()
        done = False
        while not done:
            o, _, done, _, info = env.step(ag.act(o))
        out.append((info["score"], info["time_s"], info["status"] == "finished"))
    return out


def evaluate(path, seeds, procs=4):
    if procs == 1:
        return np.array(fly((path, seeds)))
    with Pool(procs) as p:
        return np.array(sum(p.map(fly, [(path, s) for s in np.array_split(np.array(seeds), procs)]), []))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flights", type=int, default=4000)
    ap.add_argument("--out", default=str(ROOT / "agent" / "plan.npz"))
    a = ap.parse_args()
    P, steps, wall = train(a.seed, a.flights)
    save(P, a.out)
    print(f"{a.flights} flights, {steps} decisions, {wall:.0f} s, predicted value {P['V0']:.1f}")
    r = evaluate(a.out, VAL)
    print(f"validation courses 2000000-2000999: score {r[:, 0].mean():.1f}, finished {100 * r[:, 2].mean():.1f} %")
