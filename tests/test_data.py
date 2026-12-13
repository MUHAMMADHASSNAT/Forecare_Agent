import networkx as nx

from src.data.download import bad_checksums, find_files, load_sources
from src.data.travel_times import load_config, travel_matrix


def test_hospitals_are_five_unique_and_inside_map():
    cfg = load_config()
    hs, box = cfg["hospitals"], cfg["bbox"]
    assert len({h["id"] for h in hs}) == 5
    for h in hs:
        assert box["south"] < h["lat"] < box["north"]
        assert box["west"] < h["lon"] < box["east"]


def test_manual_sources_have_instructions():
    for s in load_sources().values():
        assert s["method"] != "manual" or (s["click"] and s["page"].startswith("https://"))


def test_find_files_and_checksum(tmp_path):
    src = {"folder": "x", "patterns": ["*.csv"], "md5": {"a.csv": "wrong"}}
    (tmp_path / "x").mkdir()
    assert find_files(src, tmp_path) == []
    (tmp_path / "x" / "a.csv").write_text("1")
    files = find_files(src, tmp_path)
    assert bad_checksums(src, files) == ["a.csv"]


def test_travel_matrix_uses_fastest_not_shortest_route():
    g = nx.MultiDiGraph()
    g.add_edge(1, 2, travel_time=600, length=1000)
    g.add_edge(1, 3, travel_time=60, length=2000)
    g.add_edge(3, 2, travel_time=60, length=2000)
    g.add_edge(2, 1, travel_time=300, length=1000)
    t = travel_matrix(g, {"a": 1, "b": 2}).set_index(["origin", "destination"])
    assert t.loc[("a", "b"), "minutes"] == 2
    assert t.loc[("a", "b"), "km"] == 4
    assert t.loc[("b", "a"), "minutes"] == 5
    assert t.loc[("a", "a"), "minutes"] == 0
