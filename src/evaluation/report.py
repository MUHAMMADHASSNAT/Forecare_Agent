"""Collect result tables for the website and draw the report figures.

    python -m src.evaluation.report

Reads only results/tables/*.csv. The written answers come from results/findings.json.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.forecasting.dataset import ROOT
from src.forecasting.run import LABELS

T, FIG = ROOT / "results/tables", ROOT / "results/figures"
COLORS = {"A": "#f47230", "B": "#00b894", "C": "#257de0"}
NAMES = {"A": "A Nearest", "B": "B Reactive", "C": "C Forecast-aware"}
SCEN = {"normal": "Normal", "peak": "Seasonal peak", "mass_casualty": "Mass casualty"}
SHOW = {"wait_mean": "Average wait (min)", "wait_urgent": "Wait, most urgent (min)", "transfers": "Transfers",
        "overflow_events": "Overflow events", "occupancy_imbalance": "Occupancy imbalance (points)", "ambulance_minutes": "Ambulance time (min)"}


def ci(runs, by, metric):
    g = runs.groupby(["scenario", by], sort=False)[metric]
    return g.mean(), 1.96 * g.std() / g.count() ** 0.5


def figures(f, runs, noise):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
                         "grid.color": "#e7e7e7", "grid.linewidth": .6, "axes.axisbelow": True, "axes.titlelocation": "left",
                         "axes.titlesize": 10, "legend.frameon": False, "font.size": 9})
    t = f[(f.split == "test") & (f.horizon == "all 72h")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for ax, (name, g) in zip(axes, t.groupby("dataset", sort=False)):
        g = g.sort_values("daily_MAE", ascending=False)
        bars = ax.barh([LABELS[m] for m in g.model], g.daily_MAE, color="#257de0", height=.6)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=f"{name.title()}: error in daily arrivals (MAE, test)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "forecast_comparison.png", dpi=150)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (m, title) in zip(axes.flat, SHOW.items()):
        mean, err = ci(runs, "strategy", m)
        for k, s in enumerate("ABC"):
            ax.bar([x + (k - 1) * .27 for x in range(3)], [mean[c, s] for c in SCEN], .25, color=COLORS[s], label=NAMES[s],
                   yerr=[err[c, s] for c in SCEN], error_kw={"elinewidth": 1, "ecolor": "#191919"})
        ax.set(title=title, xticks=range(3), xticklabels=SCEN.values())
        ax.grid(axis="x", visible=False)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "allocation_comparison.png", dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (c, title) in zip(axes, SCEN.items()):
        mean, err = ci(noise[noise.scenario == c], "forecast", "time_to_bed")
        mean, err = mean[c], err[c]
        ax.errorbar(mean.values, range(len(mean)), xerr=err.values, fmt="o", color="#257de0", ecolor="#84b9f3")
        ax.axvline(mean["model"], color="#666666", lw=1, ls="--")
        ax.set(title=f"{title}: minutes to a bed", yticks=range(len(mean)), yticklabels=mean.index)
        ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(FIG / "forecast_error_effect.png", dpi=150)


def main():
    f = pd.read_csv(T / "forecast_comparison.csv")
    runs, noise = pd.read_csv(T / "allocation_runs.csv"), pd.read_csv(T / "noise_runs.csv")
    figures(f, runs, noise)
    records = lambda d: json.loads(d.to_json(orient="records"))
    f["label"] = f.model.map(LABELS)
    findings = json.loads((ROOT / "results/findings.json").read_text(encoding="utf-8"))
    out = {"findings": findings, "forecast": records(f[f.split == "test"]),
           "chosen": json.loads((ROOT / "models/forecasting/chosen.json").read_text()),
           "allocation": records(pd.read_csv(T / "allocation_comparison.csv")),
           "differences": records(pd.read_csv(T / "allocation_differences.csv")),
           "noise": records(pd.read_csv(T / "noise_comparison.csv"))}
    (ROOT / "dashboard/public/data/results.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
