"""Flies the final agent and the baseline on courses 0-999 and prints / saves the behaviour used in the analysis."""
import json
import sys

import numpy as np

from kit import MacCreadyRaceV05Env, SELF_CHECK
from train import Agent, ROOT

import mcfg_agent  # from the kit


def flights(ag):
    env = MacCreadyRaceV05Env()
    F, stops, cruise = [], [], []
    for s in SELF_CHECK:
        o, info = env.reset(seed=s); ag.reset()
        done = False
        t_circ = 0.0
        while not done:
            a = ag.act(o)
            p = o
            if p[3] > 0.5 and p[4] == 0:
                stops.append([s, p[0], p[1], p[5], a == 5, p[0], 0, 0.0])      # height, to go, entry, taken
            o, _, done, _, info = env.step(a)
            if a == 5:
                t_circ += info["dt"]
                if p[3] > 0.5:
                    stops[-1][5:] = [o[0], o[4], o[6]]                          # height, circles, last climb
            else:
                cruise.append((p[0], p[1], a))
        F.append((info["score"], info["time_s"], info["status"] == "finished", t_circ, info["distance_m"], o[0]))
    return np.array(F, float), np.array(stops, float), np.array(cruise, float)


out = {}
for name, ag in (("agent", Agent()), ("baseline", mcfg_agent.Agent())):
    F, S, C = flights(ag)
    ok = F[:, 2] > 0
    far = S[:, 2] > 40000
    out[name] = {
        "score": F[:, 0].mean(), "score_se": F[:, 0].std(ddof=1) / len(F) ** 0.5, "finished": ok.mean(),
        "score_finished": F[ok, 0].mean(), "score_landed": F[~ok, 0].mean() if (~ok).any() else None,
        "landed_at_km": (F[~ok, 4] / 1000).round().tolist(),
        "time_min_finished": F[ok, 1].mean() / 60, "circling_min_finished": F[ok, 3].mean() / 60,
        "height_at_goal": F[ok, 5].mean(), "height_at_goal_median": float(np.median(F[ok, 5])),
        "thermals_met": len(S) / len(F), "thermals_taken": S[:, 4].sum() / len(F),
        "circles_per_stop": S[S[:, 4] > 0, 6].mean(), "tried_and_left_after_1_or_2": (S[S[:, 4] > 0, 6] <= 2).mean(),
        "taken_by_height": {f"{lo}-{lo + 400}": S[far & (S[:, 1] >= lo) & (S[:, 1] < lo + 400), 4].mean().round(3)
                            for lo in (200, 600, 1000, 1400)},
        "leave_height_median_long_stops": float(np.median(S[far & (S[:, 6] >= 5), 5])),
        "speed_share": [(C[:, 2] == a).mean().round(3) for a in range(5)],
        "mean_speed_setting_by_height_far": {f"{lo}-{lo + 400}": C[(C[:, 1] > 40000) & (C[:, 0] >= lo) & (C[:, 0] < lo + 400), 2].mean().round(2)
                                             for lo in (0, 400, 800, 1200)},
    }
    out[name + "_scores"] = F[:, 0].round(2).tolist()
json.dump(out, open(ROOT / "logs" / "analysis.json", "w"), indent=1, default=float)
d = np.array(out["agent_scores"]) - np.array(out["baseline_scores"])
print(json.dumps({k: v for k, v in out.items() if not k.endswith("scores")}, indent=1, default=float))
print("agent - baseline", d.mean(), "+-", d.std(ddof=1) / len(d) ** 0.5, "better on", (d > 0).mean(), "score% ~", 100 * d.mean() / (995 - 903.4))
