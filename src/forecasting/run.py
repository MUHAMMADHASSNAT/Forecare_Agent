"""Train and compare all forecasting models (RQ1).

    python -m src.forecasting.run                 # both datasets, about 1-3 hours on a laptop CPU
    python -m src.forecasting.run --quick         # smoke test with tiny training, results not saved

Rules fixed before looking at any test score:
- main metric: MAE of daily totals over 72 hours (the agents plan with totals);
- forecasts are issued once a day at midnight;
- LSTM and TFT are trained with 3 seeds and we report the average of their scores;
- the model used later is the one with the best VALIDATION score, never test.
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd

from src.forecasting import baselines, metrics
from src.forecasting.dataset import ROOT, SPLITS, load_series
from src.forecasting.gbm import GBM
from src.forecasting.neural import Neural

TABLES, MODELS, CACHE = ROOT / "results/tables", ROOT / "models/forecasting", ROOT / "cache/forecasting"
LABELS = {"naive": "Seasonal naive", "average": "28-day average*", "sarima": "SARIMA",
          "xgboost": "XGBoost", "lstm": "LSTM", "tft": "TFT"}
SIZES = {"lstm": (32, 64), "tft": (16, 32)}


def point_models(s, val, test, tuning):
    """Models with a single forecast; their band comes from validation errors."""
    t0 = time.time()
    sarima = baselines.Sarima().fit(s)
    tuning += [{"dataset": s.name, "model": "sarima", "setting": f"{r['order']}{r['seasonal']}", "val_score": r["val_MAE"]}
               for r in sarima.table]
    for name, f in {"naive": baselines.seasonal_naive, "average": baselines.moving_average,
                    "sarima": sarima.predict}.items():
        pv, pt = f(s, val), f(s, test)
        yv = s.targets(val)
        yield name, 0, (pv, *baselines.residual_interval(yv, pv, pv)), (pt, *baselines.residual_interval(yv, pv, pt))
    print(f"  simple models and SARIMA: {time.time() - t0:.0f} s", flush=True)


def xgboost_model(s, val, test, tuning, quick):
    t0 = time.time()
    g = GBM().fit(s)
    g.save(MODELS / s.name) if not quick else None
    tuning += [{"dataset": s.name, "model": "xgboost", "setting": f"depth={r['max_depth']} min_child={r['min_child_weight']} trees={r['trees']}",
                "val_score": r["val_loss"]} for r in g.table]
    yield "xgboost", 0, g.predict(s, val), g.predict(s, test)
    print(f"  xgboost: {time.time() - t0:.0f} s", flush=True)


def neural_models(kind, s, val, test, tuning, quick):
    opts = {"epochs": 1, "per_epoch": 256} if quick else {}
    sizes = SIZES[kind]
    t0 = time.time()
    first = [Neural(kind, d).fit(s, 0, **opts) for d in sizes]
    tuning += [{"dataset": s.name, "model": kind, "setting": f"hidden={m.d}", "val_score": m.val_loss} for m in first]
    best = min(first, key=lambda m: m.val_loss)
    runs = [best] + [Neural(kind, best.d).fit(s, seed, **opts) for seed in ((1,) if quick else (1, 2))]
    if not quick:
        min(runs, key=lambda m: m.val_loss).save(MODELS / s.name)
    for seed, m in enumerate(runs):
        yield kind, seed, m.predict(s, val), m.predict(s, test)
    print(f"  {kind}: {time.time() - t0:.0f} s", flush=True)


def cached(name, key, make, quick):
    """Save each finished model's forecasts, so an interrupted run continues where it stopped."""
    path = CACHE / f"{name}_{key}.pkl"
    if not quick and path.exists():
        return pickle.loads(path.read_bytes())
    out = make()
    if not quick:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(out))
    return out


def run(name, quick=False):
    s = load_series(name)
    val, test = s.origins("val"), s.origins("test")
    print(f"{name}: {len(s.origins('train', 1)):,} training, {len(val)} validation, {len(test)} test origins", flush=True)
    yv, yt = s.targets(val), s.targets(test)
    scores, forecasts, errors = [], {}, {}
    rows = cached(name, "simple", lambda: (list(point_models(s, val, test, t := [])), t), quick)
    results, tuning = rows[0], list(rows[1])
    rows = cached(name, "xgboost", lambda: (list(xgboost_model(s, val, test, t := [], quick)), t), quick)
    results += rows[0]; tuning += rows[1]
    for kind in SIZES:
        rows = cached(name, kind, lambda: (list(neural_models(kind, s, val, test, t := [], quick)), t), quick)
        results += rows[0]; tuning += rows[1]
    for model, seed, pv, pt in results:
        for split, y, p in (("val", yv, pv), ("test", yt, pt)):
            assert np.isfinite(np.stack(p)).all(), f"{model} produced invalid numbers"
            scores.append(metrics.score(y, *p).assign(dataset=name, split=split, model=model, seed=seed))
        forecasts[f"{model}_{seed}"] = np.stack(pt).astype("float32")
        errors.setdefault(model, []).append((metrics.daily_abs_error(yt, pt[0]), metrics.hourly_abs_error(yt, pt[0])))
    scores = pd.concat(scores, ignore_index=True)
    main = scores[(scores.horizon == "all 72h") & (scores.split == "val")].groupby("model").daily_MAE.mean()
    chosen = main.idxmin()
    diffs = []
    for a in errors:                                # every model against the simple average baseline
        if a == "average":
            continue
        for i, level in enumerate(("daily", "hourly")):
            ea, eb = (np.mean([e[i] for e in errors[m]], axis=0) for m in (a, "average"))
            d, lo, hi = metrics.bootstrap_difference(ea, eb)
            diffs.append({"dataset": name, "model": a, "level": level, "MAE_minus_average": d, "ci_low": lo, "ci_high": hi})
    if not quick:
        np.savez_compressed(ROOT / f"results/forecasts_{name}.npz", origins=s.index[test].values.astype("datetime64[h]").astype("int64"),
                            actual=yt, **forecasts)
    return scores, pd.DataFrame(tuning), pd.DataFrame(diffs), chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(SPLITS))
    a = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    out, chosen = [], {}
    for name in a.datasets:
        *tables, chosen[name] = run(name, a.quick)
        out.append(tables)
    scores, tuning, diffs = (pd.concat(t, ignore_index=True) for t in zip(*out))
    summary = (scores.drop(columns="seed").groupby(["dataset", "split", "model", "horizon"], sort=False).mean().reset_index())
    if not a.quick:
        scores.to_csv(TABLES / "forecast_scores_all_seeds.csv", index=False)
        summary.round(3).to_csv(TABLES / "forecast_comparison.csv", index=False)
        tuning.round(4).to_csv(TABLES / "forecast_tuning.csv", index=False)
        diffs.round(3).to_csv(TABLES / "forecast_vs_average.csv", index=False)
        (MODELS / "chosen.json").write_text(json.dumps(chosen, indent=2))
    cols = ["dataset", "split", "model", "hourly_MAE", "hourly_RMSE", "hourly_coverage", "daily_MAE", "daily_RMSE", "daily_MAPE", "daily_bias"]
    print(summary[summary.horizon == "all 72h"][cols].round(3).to_string(index=False))
    print(diffs.round(3).to_string(index=False))
    print("chosen on validation:", chosen)


if __name__ == "__main__":
    main()
