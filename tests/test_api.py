import pytest
from fastapi.testclient import TestClient

from src.simulation.replay import PACK

if not PACK.exists():
    pytest.skip("run python -m src.simulation.replay first", allow_module_level=True)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from api import main
    monkeypatch.setattr(main, "DB", str(tmp_path / "t.db"))
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    return TestClient(main.app)


def test_run_is_stored_and_explained(client):
    q = {"scenario": "peak", "strategy": "C", "seed": 0}
    a = client.post("/api/run", json=q).json()
    assert a["simulated"] and len(a["samples"]) == 145 and a["decisions"]
    assert client.post("/api/run", json=q).json() == a
    assert len(client.get("/api/runs").json()) == 1
    e = client.post("/api/explain", json={**q, "decision": 0}).json()
    assert e == {"text": a["decisions"][0]["text"], "source": "template"}
    assert client.post("/api/explain", json={**q, "decision": 10**6}).status_code == 404


def test_bad_input_is_rejected(client):
    assert client.post("/api/run", json={"scenario": "war", "strategy": "C"}).status_code == 422
    assert client.post("/api/run", json={"scenario": "peak", "strategy": "C", "seed": 99}).status_code == 422
    assert len(client.get("/api/hospitals").json()) == 5
