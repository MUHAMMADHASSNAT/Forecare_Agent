"""Turns one simulation run into a compact replay for the website.

    python -m src.simulation.replay        # writes forecasts and replays for the demo

The website and API then need neither PyTorch nor XGBoost: forecasts for the demo seeds
are stored in models/demo_forecasts.npz.
"""
import json

import numpy as np

from src.agents.graph import facts
from src.agents.policies import STRATEGIES, ForecastAware, Nearest, Settings
from src.forecasting.dataset import ROOT
from src.simulation.demand import SCENARIOS, generate
from src.simulation.engine import Simulation

PACK = ROOT / "models/demo_forecasts.npz"
STATIC = ROOT / "dashboard/public/data"
DEMO_SEEDS = range(3)
LOOK = 6                                     # hours ahead shown as "predicted load"


class StoredForecaster:
    """Forecasts computed in advance (first 24 hours of each)."""
    def __init__(self, scenario, seed, pack=None):
        pack = np.load(PACK) if pack is None else pack
        self.hours = pack["hours"]
        self.mean, self.low, self.high = pack[f"{scenario}_{seed}"].astype(float)

    def at(self, hour):
        k = int(np.searchsorted(self.hours, hour, side="right") - 1)
        return {"hour": int(self.hours[k]), "mean": self.mean[:, k], "low": self.low[:, k], "high": self.high[:, k]}


class ReplaySimulation(Simulation):
    """Also records the predicted load, for display. It does not affect any decision."""
    viewer = ForecastAware(Settings(look_ahead=LOOK))
    viewer_high = ForecastAware(Settings(look_ahead=LOOK, risk=1.0))

    def sample(self):
        s = super().sample()
        if 0 <= s["minute"] <= self.t1 - self.t0:
            n = range(len(self.h))
            s["predicted"] = [round(self.viewer.outlook(self, i, False)[-1], 1) for i in n]
            s["predicted_high"] = [round(self.viewer_high.outlook(self, i, False)[-1], 1) for i in n]
        return s


def make_policy(strategy, settings):
    return Nearest() if strategy == "A" else STRATEGIES[strategy](settings[strategy])


def build(city, scenario, strategy, seed, settings, forecaster):
    d = generate(city, scenario, seed)
    sim = ReplaySimulation(city, d, make_policy(strategy, settings), forecaster)
    metrics = sim.run()
    end = sim.t1 - sim.t0
    shown = [x for x in sim.decisions if 0 <= x["minute"] < end]
    keep = []
    for x in shown:
        keep.append({k: x[k] for k in ("minute", "agent", "kind", "source", "target", "patient", "grade", "zone") if k in x} | {"text": facts(x)})
    events = [{"minute": round(t - sim.t0, 1), "hospital": city.ids[i], "kind": k} for t, i, k in sim.overflow_events if 0 <= t - sim.t0 < end]
    z = city.zones
    used = sorted({x["zone"] for x in keep if "zone" in x} | ({d.incident_zone} - {-1}))
    return {"scenario": scenario, "strategy": strategy, "seed": seed, "simulated": True,
            "metrics": {k: round(float(v), 2) for k, v in metrics.items()},
            "samples": [s for s in sim.samples if 0 <= s["minute"] <= end], "decisions": keep, "overflow": events,
            "zones": {int(k): [round(float(z.lat[k]), 5), round(float(z.lon[k]), 5)] for k in used},
            "incident": None if d.incident_zone < 0 else {"zone": d.incident_zone, "minute": city.cfg["scenarios"]["mass_casualty"]["start_hour"] * 60}}


def hospitals(city):
    return [{"id": h["id"], "name": h["name"], "lat": h["lat"], "lon": h["lon"], "beds": b, "icu": i, "ambulances": a,
             "reported_total_beds": h["reported_total_beds"]} for h, b, i, a in zip(city.hospitals, city.beds, city.icu, city.ambulances)]


def main():
    from src.evaluation.experiments import load_settings, setup
    from src.simulation.forecaster import Forecaster
    city, model = setup()
    pack = {}
    for scenario in SCENARIOS:
        for seed in DEMO_SEEDS:
            f = Forecaster(city, generate(city, scenario, seed), model)
            pack["hours"] = f.hours
            pack[f"{scenario}_{seed}"] = np.stack([f.mean, f.low, f.high])[..., :24].astype("float32")
    np.savez_compressed(PACK, **pack)
    STATIC.mkdir(parents=True, exist_ok=True)
    (STATIC / "hospitals.json").write_text(json.dumps(hospitals(city)))
    for scenario in SCENARIOS:
        for seed in DEMO_SEEDS:
            for strategy in "ABC":
                r = build(city, scenario, strategy, seed, load_settings(), StoredForecaster(scenario, seed, pack))
                p = STATIC / f"replay_{scenario}_{strategy}_{seed}.json"
                p.write_text(json.dumps(r, separators=(",", ":")))
                print(p.name, f"{p.stat().st_size / 1000:.0f} KB", flush=True)


if __name__ == "__main__":
    main()
