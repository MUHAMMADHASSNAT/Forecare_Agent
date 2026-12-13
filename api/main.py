"""REST API: runs demo scenarios, explains decisions and serves the website.

    uvicorn api.main:app --port 8000        # API docs at /docs
"""
import json
import os
import sqlite3
import threading
from contextlib import closing
from typing import Literal

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agents import llm
from src.agents.policies import Settings
from src.simulation.city import ROOT, City
from src.simulation.replay import DEMO_SEEDS, StoredForecaster, build, hospitals

DB = os.getenv("DATABASE_PATH", str(ROOT / "data/forecare.db"))
app = FastAPI(title="ForeCare-Agents API", description="Simulated data only. Not for medical use.")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
city = City()
_chosen = ROOT / "config/strategies.yaml"           # written by the tuning experiment
settings = {k: Settings(**v) for k, v in (yaml.safe_load(_chosen.read_text()) if _chosen.exists() else {"B": {}, "C": {}}).items()}
one_at_a_time = threading.Lock()             # free hosting has little CPU


def db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS runs (scenario TEXT, strategy TEXT, seed INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP,"
                " metrics TEXT, replay TEXT, PRIMARY KEY (scenario, strategy, seed))")
    return con


class RunRequest(BaseModel):
    scenario: Literal["normal", "peak", "mass_casualty"]
    strategy: Literal["A", "B", "C"]
    seed: int = Field(0, ge=0, lt=len(DEMO_SEEDS))


class ExplainRequest(RunRequest):
    decision: int = Field(ge=0, description="Position in the replay's decision list")


@app.get("/api/health")
def health():
    return {"status": "ok", "llm": llm.config()["provider"]}


@app.get("/api/hospitals")
def get_hospitals():
    return hospitals(city)


@app.post("/api/run")
def run(q: RunRequest):
    """Simulate three days. Results are stored in SQLite, so repeats are instant."""
    key = (q.scenario, q.strategy, q.seed)
    with one_at_a_time, closing(db()) as con:
        row = con.execute("SELECT replay FROM runs WHERE scenario=? AND strategy=? AND seed=?", key).fetchone()
        if row:
            return json.loads(row[0])
        replay = build(city, *key, settings, StoredForecaster(q.scenario, q.seed))
        with con:
            con.execute("INSERT INTO runs (scenario, strategy, seed, metrics, replay) VALUES (?,?,?,?,?)",
                        (*key, json.dumps(replay["metrics"]), json.dumps(replay)))
        return replay


@app.post("/api/explain")
def explain(q: ExplainRequest):
    """Plain-language text for one decision. Only our own stored facts ever reach the LLM."""
    d = run(q)["decisions"]
    if q.decision >= len(d):
        raise HTTPException(404, "No such decision")
    text, source = llm.explain(d[q.decision]["text"])
    return {"text": text, "source": source}


@app.get("/api/runs")
def runs():
    with closing(db()) as con:
        return [{"scenario": a, "strategy": b, "seed": c, "metrics": json.loads(m)}
                for a, b, c, m in con.execute("SELECT scenario, strategy, seed, metrics FROM runs ORDER BY 1, 2, 3")]


if (ROOT / "dashboard/dist").exists():
    app.mount("/", StaticFiles(directory=ROOT / "dashboard/dist", html=True), name="website")
