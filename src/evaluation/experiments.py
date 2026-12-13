"""Allocation experiments for RQ2 and RQ3.

    python -m src.evaluation.experiments tune       # settings for B and C, development seeds
    python -m src.evaluation.experiments compare    # RQ2: A, B and C on new seeds
    python -m src.evaluation.experiments noise      # RQ3: C with better and worse forecasts

Rules fixed before the comparison was run:
- B and C get the same tuning effort: 24 random settings each on development seeds 1000-1005.
- Tuning goal: mean minutes from call or arrival to bed, plus 30 minutes per transfer made.
- The comparison uses seeds 0-29, which tuning never saw. All strategies face the same patients.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd
import yaml

from src.agents.policies import STRATEGIES, ForecastAware, Nearest, Reactive, Settings
from src.forecasting.dataset import HISTORY, ROOT
from src.simulation.city import City
from src.simulation.demand import SCENARIOS, generate
from src.simulation.engine import Simulation
from src.simulation.forecaster import Forecaster, NoisyForecaster, PerfectForecaster, load_model

TABLES = ROOT / "results/tables"
SETTINGS = ROOT / "config/strategies.yaml"
DEV, TEST, NOISE = range(1000, 1006), range(30), range(20)
METRICS = ["wait_mean", "wait_p95", "wait_urgent", "waited_over_60_pct", "time_to_bed", "transfers", "overflow_events",
           "occupancy_imbalance", "ambulance_minutes"]
_state = {}


def setup():
    if not _state:
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            pass
        _state.update(city=City(), model=None)
    if _state["model"] is None and (ROOT / "models/forecasting/chosen.json").exists():
        _state["model"] = load_model()
    return _state["city"], _state["model"]


def load_settings():
    d = yaml.safe_load(SETTINGS.read_text()) if SETTINGS.exists() else {}
    return {k: Settings(**d.get(k, {})) for k in ("B", "C")}


def make_policy(name, settings):
    return Nearest() if name == "A" else STRATEGIES[name](settings[name])


def parallel(f, jobs, workers=3):
    out = []
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(f, jobs), 1):
            out += r
            print(f"  {k}/{len(jobs)}", flush=True)
    return pd.DataFrame(out)


# ---- tuning -----------------------------------------------------------------
def candidates():
    rng = np.random.default_rng(42)
    pick = lambda v: v[int(rng.integers(len(v)))]
    shared = lambda: {"wait_weight": pick([0.25, 0.5, 1.0, 2.0]), "reserve_share": pick([0.0, 0.05]),
                      "move_limit": pick([0, 1, 2, 4])}
    b, c = [], []
    while len(b) < 24:
        s = Settings(**shared())
        b += [s] if s not in b else []
    while len(c) < 24:
        s = Settings(**shared(), look_ahead=pick([1, 2, 4, 6]), risk=pick([0.0, 0.5]))
        c += [s] if s not in c else []
    return b, c


def tune_job(job):
    scenario, seed, names = job
    city = setup()[0]
    d = generate(city, scenario, seed)
    f = Forecaster(city, d, setup()[1]) if "C" in names else None
    rows = []
    for name, cls, group in zip("BC", (Reactive, ForecastAware), candidates()):
        if name not in names:
            continue
        for k, s in enumerate(group):
            m = Simulation(city, d, cls(s), f).run()
            rows.append({"strategy": name, "option": k, "scenario": scenario, "seed": seed, **asdict(s), **m,
                         "goal": m["time_to_bed"] + 30 * m["transfers"] / m["patients"]})
    return rows


def tune(names="BC", workers=3):
    """Results per strategy are saved, so B can be tuned before the forecasting models exist."""
    parts = []
    for n in names:
        path = ROOT / f"cache/tuning_{n}.csv"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            parallel(tune_job, [(s, k, n) for s in SCENARIOS for k in DEV], workers).to_csv(path, index=False)
        parts.append(pd.read_csv(path))
    if set(names) != set("BC"):
        return
    r = pd.concat(parts, ignore_index=True)
    keys = ["strategy", "option", "wait_weight", "reserve_share", "move_limit", "look_ahead", "risk"]
    t = r.groupby(keys)[["goal", *METRICS]].mean().reset_index().sort_values(["strategy", "goal"])
    t.round(3).to_csv(TABLES / "allocation_tuning.csv", index=False)
    b, c = candidates()
    best = {n: asdict(g[int(t[t.strategy == n].option.iloc[0])]) for n, g in (("B", b), ("C", c))}
    SETTINGS.write_text("# Chosen by `python -m src.evaluation.experiments tune` on development seeds.\n" + yaml.safe_dump(best))
    print(t.groupby("strategy").head(4).round(2).to_string(index=False))


# ---- RQ2 --------------------------------------------------------------------
def compare_job(job):
    scenario, seed = job
    city, model = setup()
    d, settings = generate(city, scenario, seed), load_settings()
    f = Forecaster(city, d, model)
    return [{"scenario": scenario, "seed": seed, "strategy": n, **Simulation(city, d, make_policy(n, settings), f).run()}
            for n in "ABC"]


def paired(r, a, b, by, reps=10000):
    """Mean difference a - b over seeds, with a 95% bootstrap interval."""
    rows, rng = [], np.random.default_rng(0)
    for scenario, g in r.groupby("scenario", sort=False):
        for m in METRICS:
            w = g.pivot(index="seed", columns=by, values=m)
            diff = (w[a] - w[b]).values
            boot = diff[rng.integers(0, len(diff), (reps, len(diff)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"scenario": scenario, "comparison": f"{a} - {b}", "metric": m, "difference": diff.mean(), "ci_low": lo,
                         "ci_high": hi, "percent": 100 * diff.mean() / w[b].mean(), "clear": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def compare():
    r = parallel(compare_job, [(s, k) for s in SCENARIOS for k in TEST])
    r.round(4).to_csv(TABLES / "allocation_runs.csv", index=False)
    s = r.drop(columns="seed").groupby(["scenario", "strategy"], sort=False).mean().round(2).reset_index()
    s.to_csv(TABLES / "allocation_comparison.csv", index=False)
    p = pd.concat([paired(r, "C", "A", "strategy"), paired(r, "C", "B", "strategy"), paired(r, "B", "A", "strategy")])
    p.round(3).to_csv(TABLES / "allocation_differences.csv", index=False)
    print(s[["scenario", "strategy", *METRICS]].to_string(index=False))
    print(p.round(2).to_string(index=False))


# ---- RQ3 --------------------------------------------------------------------
LEVELS = {"perfect": None, "model": (0, 1), "noise 10%": (0.1, 1), "noise 25%": (0.25, 1), "noise 50%": (0.5, 1),
          "noise 100%": (1.0, 1), "50% too low": (0, 0.5), "25% too low": (0, 0.75), "25% too high": (0, 1.25), "50% too high": (0, 1.5)}


def forecast_error(f, city, d):
    """Average percentage error of 24-hour totals against the true expected demand."""
    hours = np.arange(city.cfg["timing"]["warmup_days"] * 24, (city.cfg["timing"]["warmup_days"] + 3) * 24, 3)
    e = []
    for h in hours:
        truth = d.expected[:, HISTORY + h:HISTORY + h + 24].sum(axis=1)
        e.append(np.abs(f.at(h)["mean"][:, :24].sum(axis=1) - truth) / truth)
    return 100 * float(np.mean(e))


def noise_job(job):
    scenario, seed = job
    city, model = setup()
    d, settings = generate(city, scenario, seed), load_settings()
    base = Forecaster(city, d, model)
    rows = [{"scenario": scenario, "seed": seed, "forecast": "none (B)", "forecast_error": np.nan,
             **Simulation(city, d, make_policy("B", settings), None).run()}]
    for name, v in LEVELS.items():
        f = PerfectForecaster(city, d) if v is None else NoisyForecaster(base, *v, seed=seed)
        rows.append({"scenario": scenario, "seed": seed, "forecast": name, "forecast_error": forecast_error(f, city, d),
                     **Simulation(city, d, make_policy("C", settings), f).run()})
    return rows


def noise():
    r = parallel(noise_job, [(s, k) for s in SCENARIOS for k in NOISE])
    r.round(4).to_csv(TABLES / "noise_runs.csv", index=False)
    s = r.drop(columns="seed").groupby(["scenario", "forecast"], sort=False).mean().round(2).reset_index()
    s.to_csv(TABLES / "noise_comparison.csv", index=False)
    p = pd.concat([paired(r, n, "model", "forecast") for n in r.forecast.unique() if n != "model"])
    p.round(3).to_csv(TABLES / "noise_differences.csv", index=False)
    print(s[["scenario", "forecast", "forecast_error", *METRICS]].to_string(index=False))


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    for step in sys.argv[1:]:
        {"tune": tune, "tune-B": lambda: tune("B", 1), "compare": compare, "noise": noise}[step]()
