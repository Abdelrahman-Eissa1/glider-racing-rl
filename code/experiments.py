"""Runs every experiment of the report. Writes logs/training.csv (learning curves) and logs/final.csv (final scores).

    python code/experiments.py planner
    python code/experiments.py qlearning
"""
import argparse
import csv
import os
import tempfile
import time

os.environ["NUMBA_NUM_THREADS"] = "1"                 # one core per run; the runs themselves are parallel
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import qlearn  # noqa: E402
import train as tr  # noqa: E402
from kit import MacCreadyRaceV05Env, SELF_CHECK, VAL  # noqa: E402

LOGS = Path(__file__).resolve().parents[1] / "logs"
SEEDS = range(5)
PLANNER_ABL = {
    "planner, no height profile": dict(fit_kw=dict(height_profile=False)),
    "planner, readings taken as truth": dict(plan_kw=dict(trust_readings=True)),
    "planner, only speed 0": dict(plan_kw=dict(speeds=(0,))),
    "planner, only speed 2": dict(plan_kw=dict(speeds=(2,))),
    "planner, T0 = 0.7 h": dict(plan_kw=dict(t0=2520.0)),
    "planner, T0 = 1.5 h": dict(plan_kw=dict(t0=5400.0)),
}
FLIGHTS = [30, 100, 300, 1000, 4000, 16000]
QL = {
    "Q-learning": {},
    "Q-learning, 1-step": dict(n=1),
    "Q-learning, 8-step": dict(n=8),
    "Q-learning, default reward, gamma 0.99": dict(reward="basic", gamma=0.99),
    "Q-learning, default reward, gamma 1": dict(reward="basic"),
    "Q-learning, gamma 0.99": dict(gamma=0.99),
    "Q-learning, no distance to go": dict(use_dist=False),
    "Q-learning, official starts only": dict(random_start=0.0),
}


def run(job):
    kind, name, seed, flights, kw = job
    if kind == "planner":
        P, steps, wall = tr.train(seed, flights, **kw)
        with tempfile.TemporaryDirectory() as d:
            path = d + "/plan.npz"
            tr.save(P, path)
            val, chk = tr.evaluate(path, VAL, 1), tr.evaluate(path, SELF_CHECK, 1)
        curve = [(steps, wall, val[:, 0].mean())]
        row = [name, seed, flights, steps, wall, val[:, 0].mean(), chk[:, 0].mean(), chk[:, 2].mean(), 0.0, 0.0]
    else:
        t = time.perf_counter()
        Q, curve = qlearn.train(seed, **kw)
        wall = time.perf_counter() - t
        ud, env = kw.get("use_dist", True), MacCreadyRaceV05Env()
        v = qlearn.greedy_score(Q, VAL, ud, env).mean()
        f = qlearn.greedy_flights(Q, SELF_CHECK, ud, env)
        row = [name, seed, "", curve[-1][0], wall, v, np.mean([x[0] for x in f]),
               np.mean([x[1] == "finished" for x in f]), np.mean([x[1] == "timeout" for x in f]),
               np.mean([x[2] for x in f])]
    return name, seed, curve, row


def drop_old_rows(path, part):
    """A part replaces its own earlier rows, so it can be run again."""
    if path.exists():
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        keep = [r for r in rows[1:] if r[0].startswith("planner") != (part == "planner")]
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(rows[:1] + keep)


def append(path, header, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows([[round(float(x), 4) if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["planner", "qlearning"])
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.part == "planner":
        jobs = [("planner", "planner", s, f, {}) for f in FLIGHTS[::-1] for s in SEEDS]
        jobs += [("planner", n, s, 4000, kw) for n, kw in PLANNER_ABL.items() for s in SEEDS]
    else:
        jobs = [("q", n, s, 0, kw) for n, kw in QL.items() for s in SEEDS]
    LOGS.mkdir(exist_ok=True)
    for f in ("training.csv", "final.csv"):
        drop_old_rows(LOGS / f, a.part)
    with Pool(a.procs, maxtasksperchild=1) as p:
        for name, seed, curve, row in p.imap_unordered(run, jobs, chunksize=1):
            append(LOGS / "training.csv", ["run", "seed", "step", "wall_s", "score"],
                   [(name, seed, *c) for c in curve])
            append(LOGS / "final.csv", ["run", "seed", "flights", "decisions", "wall_s", "score_validation",
                                         "score_0_999", "finished", "timeout", "circles_at_cloud_base"], [row])
            print(name, seed, row[2:], flush=True)
