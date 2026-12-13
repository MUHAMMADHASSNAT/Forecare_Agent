"""Shared data handling, so every model sees the same past and is scored on the same hours.

A forecast is made at an "origin": the model may use arrivals strictly before the
origin and predicts the next 72 hours. Calendar facts about those hours are known ahead.
"""
from dataclasses import dataclass
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from hijridate import Gregorian

ROOT = Path(__file__).resolve().parents[2]
HORIZON = 72
HISTORY = 24 * 28      # every model may look back at most this far for its features
# Fixed time-based splits: parameters are learned on train, choices (early stopping,
# settings, interval calibration) on validation, and test is only used for scoring.
SPLITS = {"isfahan": ("2021-03-21", "2021-09-21"), "iowa": ("2017-01-01", "2017-07-01")}
COUNTRY = {"isfahan": "IR", "iowa": "US"}


def calendar_features(index, country):
    """Facts known in advance for each hour. Ramadan and Eid only apply to Iran here."""
    hour, dow, doy = index.hour, index.day_of_week, index.day_of_year
    f = pd.DataFrame(index=index)
    for k in (1, 2, 3):
        f[f"hour_sin{k}"] = np.sin(2 * np.pi * k * hour / 24)
        f[f"hour_cos{k}"] = np.cos(2 * np.pi * k * hour / 24)
    f["year_sin"], f["year_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    for d in range(7):
        f[f"dow_{d}"] = (dow == d).astype(float)
    days = index.normalize().unique()
    public = holidays.country_holidays(country, years=sorted(set(days.year)))
    off = {d: float(d.date() in public) for d in days}
    f["holiday"] = index.normalize().map(off).astype(float)
    ramadan, eid = {}, {}
    for d in days:
        _, m, day = Gregorian(d.year, d.month, d.day).to_hijri().datetuple()
        muslim = country in ("IR", "PK")
        ramadan[d] = float(muslim and m == 9)
        eid[d] = float(muslim and ((m == 10 and day <= 3) or (m == 12 and 10 <= day <= 12)))
    f["ramadan"] = index.normalize().map(ramadan).astype(float)
    f["eid"] = index.normalize().map(eid).astype(float)
    return f.astype("float32")


def fill_causal(y):
    """Fill missing hours using the past only: mean of the same hour on the 28 days before."""
    filled = np.array(y, dtype="float64")
    for i in np.flatnonzero(np.isnan(filled)):
        past = filled[i % 24 if i < HISTORY else i - HISTORY:i:24]
        past = past[~np.isnan(past)]
        filled[i] = past.mean() if len(past) else np.nanmean(filled[:i]) if i else 0.0
    return filled


@dataclass
class Series:
    name: str
    index: pd.DatetimeIndex
    y: np.ndarray          # raw arrivals, NaN where missing: used for scoring
    filled: np.ndarray     # gap-free arrivals: used as model input
    calendar: pd.DataFrame
    val_start: int
    test_start: int

    def origins(self, split, step=24):
        """Origins whose full 72-hour target lies inside the split."""
        lo, hi = {"train": (HISTORY, self.val_start), "val": (self.val_start, self.test_start),
                  "test": (self.test_start, len(self.y))}[split]
        return np.arange(lo, hi - HORIZON + 1, step)

    def targets(self, origins):
        return self.y[np.asarray(origins)[:, None] + np.arange(HORIZON)]

    def scale(self, origins):
        """Mean hourly arrivals in the 7 days before each origin (at least 0.2)."""
        c = np.concatenate([[0.0], np.cumsum(self.filled)])
        o = np.asarray(origins)
        return np.maximum((c[o] - c[o - 168]) / 168, 0.2)


def make_series(name, y, index, country, val_start, test_start):
    return Series(name, index, np.asarray(y, "float64"), fill_causal(y),
                  calendar_features(index, country),
                  index.get_loc(pd.Timestamp(val_start)), index.get_loc(pd.Timestamp(test_start)))


def load_series(name):
    d = pd.read_csv(ROOT / f"data/processed/{name}_hourly.csv", parse_dates=["timestamp"])
    return make_series(name, d.arrivals.values, pd.DatetimeIndex(d.timestamp), COUNTRY[name], *SPLITS[name])
