"""Feeds simulated hospital histories to the trained model, as would happen in real use.

The model only ever sees arrivals before the current hour. Because first-contact demand
does not depend on the strategy, forecasts are computed once per demand and reused.
"""
import json

import numpy as np
import pandas as pd

from src.forecasting import baselines
from src.forecasting.dataset import HISTORY, HORIZON, ROOT, make_series

MODELS = ROOT / "models/forecasting"


def load_model(name=None):
    """Returns f(series, origins) -> (mean, p10, p90) for the model chosen on validation."""
    name = name or json.loads((MODELS / "chosen.json").read_text())["isfahan"]
    if name == "xgboost":
        from src.forecasting.gbm import GBM
        return GBM.load(MODELS / "isfahan").predict
    if name in ("lstm", "tft"):
        from src.forecasting.neural import Neural
        return Neural.load(MODELS / f"isfahan/{name}.pt").predict
    f = {"naive": baselines.seasonal_naive, "average": baselines.moving_average}[name]
    def simple(s, origins):
        m = f(s, origins)                           # band: normal approximation to Poisson
        return m, np.maximum(m - 1.28 * np.sqrt(m), 0), m + 1.28 * np.sqrt(m)
    return simple


class Forecaster:
    def __init__(self, city, demand, model, every=None):
        every = every or city.cfg["timing"]["forecast_hours"]
        t = city.cfg["timing"]
        self.hours = np.arange(0, (t["warmup_days"] + t["evaluation_days"] + 1) * 24, every)
        index = pd.date_range(demand.start - pd.Timedelta(hours=HISTORY), periods=demand.counts.shape[1], freq="h")
        self.mean, self.low, self.high = [], [], []
        for y in demand.counts:
            s = make_series("sim", y, index, "PK", index[HISTORY], index[HISTORY])
            m, a, b = model(s, self.hours + HISTORY)
            self.mean.append(m); self.low.append(a); self.high.append(b)
        self.mean, self.low, self.high = (np.array(v) for v in (self.mean, self.low, self.high))

    def at(self, hour):
        k = int(np.searchsorted(self.hours, hour, side="right") - 1)
        return {"hour": int(self.hours[k]), "mean": self.mean[:, k], "low": self.low[:, k], "high": self.high[:, k]}


class PerfectForecaster(Forecaster):
    """Knows the true expected arrivals (not the random draws, and not the incident)."""
    def __init__(self, city, demand):
        t = city.cfg["timing"]
        self.hours = np.arange(0, (t["warmup_days"] + t["evaluation_days"] + 1) * 24, t["forecast_hours"])
        self.mean = np.stack([demand.expected[:, HISTORY + h:HISTORY + h + HORIZON] for h in self.hours], axis=1)
        self.low = np.maximum(self.mean - 1.28 * np.sqrt(self.mean), 0)
        self.high = self.mean + 1.28 * np.sqrt(self.mean)


class NoisyForecaster:
    """RQ3: multiplies each hospital's forecast by a random factor with a given spread.

    The factor is drawn afresh at each refresh and applies to the whole horizon, so it does
    not average out. `bias` shifts every forecast the same way (0.8 = always 20% too low).
    """
    def __init__(self, base, sd=0.0, bias=1.0, seed=0):
        self.base = base
        rng = np.random.default_rng([seed, 777])
        z = rng.normal(size=base.mean.shape[:2])
        self.factor = bias * np.exp(sd * z - sd ** 2 / 2)

    def at(self, hour):
        f = self.base.at(hour)
        k = int(np.searchsorted(self.base.hours, hour, side="right") - 1)
        return {"hour": f["hour"], **{n: f[n] * self.factor[:, k][:, None] for n in ("mean", "low", "high")}}
