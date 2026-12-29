# Glider racing with reinforcement learning

An agent that flies a glider over a 100 km course as fast as it can, in the `MacCreadyRace-v0.5` environment
of the Reinforcement Learning UE 2026W at JKU Linz.

| Agent | Mean official score, courses 0-999 | Score % |
|---|---|---|
| MacCready 0 + final glide (course baseline) | 903.4 | 0 |
| Tabular 2-step Q-learning (model-free) | 967.2 | 70 |
| **Belief-state planner on a learned model (final agent)** | **990.0** | **94** |

Score % uses the course's 100 % reference of about 995 points.

## How it works

1. **Explore.** Fly 4 000 training flights with random actions and record what the Gymnasium API returns.
2. **Learn a model.** Fit how thermals behave (strength, reading noise, weaker lift near the cloud base) by
   expectation-maximisation, and take the cruise outcomes directly from the recorded flights.
3. **Plan.** Solve the learned model by dynamic programming over distance to go, height and the belief about the
   current thermal.
4. **Fly.** The agent updates its belief after every circle and looks up the best action.

The model-free comparison is tabular n-step Q-learning with a redesigned state and reward.

## Run it

You need Python 3.12 or 3.13 and the race kit `maccready_race_kit_0.5.0`, which is distributed by the course on
Moodle and is not part of this repository.

```bash
pip install -r <kit>/requirements.txt          # run this one from inside the kit folder
pip install -r code/requirements.txt
export MACCREADY_KIT=<kit>                     # Windows: set MACCREADY_KIT=<kit>

python code/train.py --seed 0                  # about 20 s on 4 cores, writes agent/plan.npz
python code/qlearn.py --seed 0                 # model-free agent, about 1 min
python code/experiments.py planner             # all runs of the report, about 8 min on 4 cores
python code/experiments.py qlearning           # about 12 min on 4 cores
python code/analyse.py                         # behaviour of the final agent
python code/tables.py                          # rows of the ablation table
python code/plots.py                           # figures

cd <kit> && python evaluate_agent.py <repo>/agent/agent.py --seeds 0-999
```

On Windows (PowerShell), from the folder of this repository:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
$env:MACCREADY_KIT = "C:\path\to\maccready_race_kit_0.5.0"
Push-Location $env:MACCREADY_KIT; pip install -r requirements.txt; Pop-Location
pip install -r code\requirements.txt
```

The `python` commands above then work unchanged. Running an experiment part again replaces its old rows in `logs/`.

Training uses seeds >= 1 000 000 only. Design choices were made on courses 2 000 000 - 2 000 999; courses 0-999 are
only used to report results.

## Files

| Path | Content |
|---|---|
| `agent/` | the submission: `agent.py` and its tables `plan.npz` |
| `code/collect.py`, `weather_model.py`, `plan.py`, `train.py` | the final agent, step by step |
| `code/qlearn.py` | tabular n-step Q-learning |
| `code/experiments.py`, `analyse.py`, `plots.py` | experiments, analysis and figures |
| `logs/` | learning curves and final scores of every run |
| `report/` | the report |
