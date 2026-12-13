"""Simulated demand with patterns learned from the Isfahan data.

Expected arrivals per hour = hospital size x hour-and-weekday pattern x slow level changes
x a day effect x the scenario. Actual arrivals are drawn at random around that.
All patients are drawn BEFORE a run, so every strategy faces exactly the same people.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.forecasting.dataset import HISTORY, HORIZON, ROOT, SPLITS

SCENARIOS = ("normal", "peak", "mass_casualty")


@dataclass
class Patient:
    id: int
    time: float            # minutes from simulation start: call time or walk-in arrival
    home: int              # hospital whose area the patient comes from
    ambulance: bool
    zone: int              # call location, -1 for walk-ins
    grade: int             # 1 most urgent ... 4
    icu: bool
    stay: float            # minutes of treatment
    incident: bool = False


@dataclass
class Demand:
    scenario: str
    seed: int
    start: pd.Timestamp    # start of warm-up
    expected: np.ndarray   # (hospitals, hours) from HISTORY hours before start to end + HORIZON
    counts: np.ndarray     # same shape, simulated arrivals including any incident
    patients: list
    incident_zone: int = -1


_learned = None


def learned_patterns():
    """Hour-by-weekday shape and slow level changes, from Isfahan training data only."""
    global _learned
    if _learned is None:
        d = pd.read_csv(ROOT / "data/processed/isfahan_hourly.csv", parse_dates=["timestamp"])
        y = d.set_index("timestamp").arrivals[:pd.Timestamp(SPLITS["isfahan"][0]) - pd.Timedelta(hours=1)]
        hour = y.groupby(y.index.hour).mean() / y.mean()
        week = y.groupby(y.index.day_of_week).mean() / y.mean()
        # Level changes come from before COVID-19, so "normal" means normal.
        daily = y[:"2020-02-15"].resample("D").mean()
        level = daily.rolling(15, center=True, min_periods=8).mean().dropna().values
        _learned = hour.values, week.values, level
    return _learned


def generate(city, scenario, seed):
    cfg, n = city.cfg, len(city.ids)
    # Fixed scenario number keeps draws independent between scenarios and repeatable.
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario)])
    hour, week, level = learned_patterns()
    t = cfg["timing"]
    run_days = t["warmup_days"] + t["evaluation_days"]
    days = HISTORY // 24 + run_days + 1 + HORIZON // 24       # +1: the closing day of a run
    start = pd.Timestamp("2021-11-01") + pd.Timedelta(days=int(rng.integers(0, 100)))
    index = pd.date_range(start - pd.Timedelta(hours=HISTORY), periods=days * 24, freq="h")
    base = cfg["city"]["arrivals_per_day"] / 24 * city.share
    shape = hour[index.hour] * week[index.day_of_week]

    c, sd = cfg["city"], cfg["city"]["day_effect_sd"]
    def day_effect():
        e = np.zeros(days)
        e[0] = rng.normal()
        for k in range(1, days):
            e[k] = c["day_effect_memory"] * e[k - 1] + np.sqrt(1 - c["day_effect_memory"] ** 2) * rng.normal()
        return e * sd
    shared = day_effect()
    expected = np.zeros((n, days * 24))
    for i in range(n):
        a = rng.integers(0, len(level) - days)
        slow = level[a:a + days] / level[a:a + days].mean()
        e = np.sqrt(c["shared_day_effect"]) * shared + np.sqrt(1 - c["shared_day_effect"]) * day_effect()
        expected[i] = base[i] * shape * np.repeat(slow * np.exp(e - sd ** 2 / 2), 24)
    if scenario == "peak":
        s = cfg["scenarios"]["peak"]
        day = np.arange(days) - (HISTORY // 24 + t["warmup_days"])      # 0 = first evaluated day
        ramp = np.clip((day + s["ramp_days"]) / s["ramp_days"], 0, 1)
        expected *= np.repeat(1 + (s["multiplier"] - 1) * ramp, 24)
    counts = rng.poisson(expected)

    patients, p = [], cfg["patients"]
    zones_of = [np.flatnonzero(city.nearest == i) for i in range(n)]

    def add(time, home, ambulance, zone, shares, incident=False):
        g = rng.choice(4, p=shares)
        icu = rng.random() < p["icu_share"][g]
        mean = p["icu_mean_stay_hours"] if icu else p["mean_stay_hours"][g]
        s2 = np.log(1 + p["stay_cv"] ** 2)
        stay = 60 * rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2))
        patients.append(Patient(0, float(time), int(home), bool(ambulance), int(zone), int(g) + 1, bool(icu), float(stay), incident))

    for i in range(n):
        for h in range(run_days * 24):
            for _ in range(counts[i, HISTORY + h]):
                amb = rng.random() < c["ambulance_share"]
                add(h * 60 + rng.random() * 60, i, amb, rng.choice(zones_of[i]) if amb else -1, p["grade_share"])
    counts, zone = counts.astype(float), -1
    if scenario == "mass_casualty":
        s = cfg["scenarios"]["mass_casualty"]
        zone = int(rng.integers(0, len(city.zones)))
        t0 = (t["warmup_days"] * 24 + s["start_hour"]) * 60
        for _ in range(s["patients"]):
            # Added to the hour it happens, so forecasts only see it afterwards.
            amb = rng.random() < s["ambulance_share"]
            when = t0 + rng.random() * s["spread_minutes"]
            home = city.nearest[zone]
            counts[home, HISTORY + int(when // 60)] += 1
            # Those not taken by ambulance reach the nearest hospital by private car.
            add(when if amb else when + city.to_hospital[zone, home], home, amb, zone if amb else -1, s["grade_share"], True)
    patients.sort(key=lambda x: x.time)
    for k, x in enumerate(patients):
        x.id = k
    return Demand(scenario, seed, start, expected, counts, patients, zone)
