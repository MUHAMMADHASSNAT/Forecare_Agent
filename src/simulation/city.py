"""Call locations: 300 random road points in the city and driving times to each hospital.

    python -m src.simulation.city

Road points are denser where the city is denser, so they stand in for population.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.travel_times import load_config, load_graph

ROOT = Path(__file__).resolve().parents[2]
ZONES = ROOT / "data/processed/zones.csv"


def build(n=300, seed=0):
    import networkx as nx
    import osmnx as ox
    cfg = load_config()
    g = load_graph(cfg["bbox"])
    nodes = np.random.default_rng(seed).choice(np.array(g.nodes), n, replace=False)
    table = pd.DataFrame({"zone": range(n), "lat": [g.nodes[k]["y"] for k in nodes],
                          "lon": [g.nodes[k]["x"] for k in nodes]})
    back = g.reverse(copy=False)
    for h in cfg["hospitals"]:
        node = ox.nearest_nodes(g, h["lon"], h["lat"])
        to_h = nx.single_source_dijkstra_path_length(back, node, weight="travel_time")
        from_h = nx.single_source_dijkstra_path_length(g, node, weight="travel_time")
        table[f"to_{h['id']}"] = [round(to_h[k] / 60, 2) for k in nodes]
        table[f"from_{h['id']}"] = [round(from_h[k] / 60, 2) for k in nodes]
    table.to_csv(ZONES, index=False)
    return table


class City:
    """Hospitals, capacities and travel times in minutes (traffic factor applied)."""

    def __init__(self):
        self.cfg = yaml.safe_load((ROOT / "config/simulation.yaml").read_text(encoding="utf-8"))
        self.hospitals = load_config()["hospitals"]
        self.ids = [h["id"] for h in self.hospitals]
        f = self.cfg["city"]["traffic_factor"]
        z = pd.read_csv(ZONES)
        self.zones = z
        self.to_hospital = z[[f"to_{i}" for i in self.ids]].values * f
        self.from_hospital = z[[f"from_{i}" for i in self.ids]].values * f
        m = pd.read_csv(ROOT / "data/processed/hospital_travel_times.csv")
        self.between = m.pivot(index="origin", columns="destination", values="minutes").loc[self.ids, self.ids].values * f
        self.nearest = self.to_hospital.argmin(axis=1)
        total = np.array([h["reported_total_beds"] for h in self.hospitals], float)
        self.share = total / total.sum()
        self.beds, self.icu = self._capacity()
        self.ambulances = [self.cfg["capacity"]["ambulances"][i] for i in self.ids]

    def _capacity(self):
        p, c = self.cfg["patients"], self.cfg["capacity"]
        g, icu = np.array(p["grade_share"]), np.array(p["icu_share"])
        per_hour = self.cfg["city"]["arrivals_per_day"] / 24
        self.icu_fraction = float((g * icu).sum())
        self.mean_stay = float((g * (1 - icu) * np.array(p["mean_stay_hours"])).sum() / (g * (1 - icu)).sum())
        bed_load = per_hour * (1 - self.icu_fraction) * self.mean_stay
        icu_load = per_hour * self.icu_fraction * p["icu_mean_stay_hours"]
        beds = np.ceil(bed_load / c["target_bed_use"] * self.share).astype(int)
        units = np.maximum(np.ceil(icu_load / c["target_icu_use"] * self.share), 2).astype(int)
        return beds.tolist(), units.tolist()


if __name__ == "__main__":
    build()
    c = City()
    print(pd.DataFrame({"hospital": c.ids, "demand_share": c.share.round(3), "beds": c.beds, "icu": c.icu,
                        "ambulances": c.ambulances, "zones_nearest": np.bincount(c.nearest, minlength=5)}).to_string(index=False))
