"""Download Islamabad's road network and compute hospital-to-hospital driving times.

    python -m src.data.travel_times

Times are FREE-FLOW: road length / speed limit, with OSMnx filling in missing
limits by road type. Traffic and ambulance priority are not modelled.
"""
from pathlib import Path

import networkx as nx
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
GRAPH = ROOT / "data/raw/osm/islamabad_drive.graphml"
OUT = ROOT / "data/processed/hospital_travel_times.csv"


def load_config(path=ROOT / "config" / "hospitals.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_graph(bbox):
    """Load the saved road graph, downloading it the first time."""
    import osmnx as ox                    # heavy, and not needed by the hosted API
    if not GRAPH.exists():
        GRAPH.parent.mkdir(parents=True, exist_ok=True)
        ox.settings.cache_folder = ROOT / "cache"
        g = ox.graph_from_bbox((bbox["west"], bbox["south"], bbox["east"], bbox["north"]),
                               network_type="drive")
        # Keep only roads that can all reach each other, so every trip has a route.
        g = ox.truncate.largest_component(g, strongly=True)
        g = ox.add_edge_travel_times(ox.add_edge_speeds(g))
        ox.save_graphml(g, GRAPH)
    return ox.load_graphml(GRAPH)


def travel_matrix(graph, nodes):
    """Long table of minutes and km; nodes maps hospital id -> road node."""
    rows = []
    for a, na in nodes.items():
        for b, nb in nodes.items():
            path = nx.shortest_path(graph, na, nb, weight="travel_time")
            legs = [min(graph[u][v].values(), key=lambda e: e["travel_time"])
                    for u, v in zip(path, path[1:])]
            rows.append({"origin": a, "destination": b,
                         "minutes": round(sum(e["travel_time"] for e in legs) / 60, 2),
                         "km": round(sum(e["length"] for e in legs) / 1000, 2)})
    return pd.DataFrame(rows)


def build():
    import osmnx as ox
    cfg = load_config()
    g = load_graph(cfg["bbox"])
    nodes = {}
    for h in cfg["hospitals"]:
        node, dist = ox.nearest_nodes(g, h["lon"], h["lat"], return_dist=True)
        print(f"{h['id']}: nearest road node is {dist:.0f} m away")
        nodes[h["id"]] = node
    table = travel_matrix(g, nodes)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"{len(g):,} road nodes, {g.number_of_edges():,} edges -> {OUT.name}")
    print(table.pivot(index="origin", columns="destination", values="minutes"))
    return table


if __name__ == "__main__":
    build()
