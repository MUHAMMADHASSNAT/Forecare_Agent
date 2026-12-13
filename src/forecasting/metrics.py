"""Accuracy metrics. Forecast arrays have shape (origins, 72)."""
import numpy as np
import pandas as pd

DAYS = {"1-24h": slice(0, 24), "25-48h": slice(24, 48), "49-72h": slice(48, 72), "all 72h": slice(0, 72)}


def _errors(y, p):
    e = (p - y)[~np.isnan(y)]
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "bias": e.mean()}


def daily_totals(x):
    """Sum each 24-hour block; a block with any missing hour becomes NaN."""
    return x.reshape(len(x), 3, 24).sum(axis=2)


def score(y, mean, lo, hi):
    """Hourly and daily-total metrics per horizon. Coverage should be near 80%."""
    rows = []
    for i, (label, s) in enumerate(DAYS.items()):
        ok = ~np.isnan(y[:, s])
        inside = (y[:, s] >= lo[:, s]) & (y[:, s] <= hi[:, s])
        row = {"horizon": label, **{f"hourly_{k}": v for k, v in _errors(y[:, s], mean[:, s]).items()},
               "hourly_coverage": inside[ok].mean() * 100, "hourly_width": (hi - lo)[:, s][ok].mean()}
        t, p = daily_totals(y), daily_totals(mean)
        if i < 3:
            t, p = t[:, i], p[:, i]
        row |= {f"daily_{k}": v for k, v in _errors(t, p).items()}
        good = ~np.isnan(t)
        row["daily_MAPE"] = (np.abs(p - t)[good] / t[good]).mean() * 100
        rows.append(row)
    return pd.DataFrame(rows)


def daily_abs_error(y, mean):
    """Mean absolute daily-total error per origin."""
    with np.errstate(all="ignore"):
        e = np.abs(daily_totals(mean) - daily_totals(y))
        n = (~np.isnan(e)).sum(axis=1)
        return np.where(n > 0, np.nansum(e, axis=1) / np.maximum(n, 1), np.nan)


def hourly_abs_error(y, mean):
    e = np.abs(mean - y)
    n = (~np.isnan(e)).sum(axis=1)
    return np.where(n > 0, np.nansum(e, axis=1) / np.maximum(n, 1), np.nan)


def bootstrap_difference(err_a, err_b, block=14, reps=5000, seed=0):
    """Mean of a - b with a 95% interval; resamples 14-day blocks as nearby days are related."""
    d = err_a - err_b
    n, rng = len(d), np.random.default_rng(seed)
    starts = rng.integers(0, n, (reps, int(np.ceil(n / block))))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    means = np.nanmean(d[idx], axis=1)
    return np.nanmean(d), *np.percentile(means, [2.5, 97.5])
