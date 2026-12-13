import httpx
import pytest

from src.agents import llm
from src.agents.graph import AgentTeam, facts
from src.agents.policies import ForecastAware, Reactive
from src.simulation.city import City
from src.simulation.demand import generate
from src.simulation.engine import Simulation
from src.simulation.forecaster import PerfectForecaster

FACTS = "Ambulance sent to Shifa. Reason: 4 min further, waiting 0 instead of 35 min."


@pytest.mark.parametrize("policy", [Reactive, ForecastAware])
def test_langgraph_agents_decide_exactly_like_the_plain_strategy(policy):
    city = City()
    city.cfg["timing"].update(warmup_days=1, evaluation_days=1)
    d = generate(city, "peak", 5)
    runs = [Simulation(city, d, p, PerfectForecaster(city, d)) for p in (policy(), AgentTeam(policy()))]
    results = [s.run() for s in runs]
    key = lambda s: sorted((x["minute"], x["agent"], x["text"]) for x in s.decisions)
    assert results[0] == results[1] and key(runs[0]) == key(runs[1])


def reply(monkeypatch, text=None, error=None):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "test")

    def post(url, **k):
        if error:
            raise error
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]}, request=httpx.Request("POST", url))
    monkeypatch.setattr(llm.httpx, "post", post)


def test_no_provider_uses_template(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm.explain(FACTS) == (FACTS, "template")


def test_llm_text_is_used_when_numbers_match(monkeypatch):
    reply(monkeypatch, "Shifa is 4 minutes further but avoids a 35 minute wait.")
    assert llm.explain(FACTS)[1] == "test"


def test_invented_number_or_failure_falls_back(monkeypatch):
    reply(monkeypatch, "Shifa avoids a 50 minute wait.")
    assert llm.explain(FACTS) == (FACTS, "template")
    reply(monkeypatch, error=httpx.ConnectError("down"))
    assert llm.explain(FACTS) == (FACTS, "template")
    reply(monkeypatch, None)
    assert llm.explain(FACTS) == (FACTS, "template")


def test_facts_reads_naturally():
    t = facts({"kind": "transfer", "source": "cda", "target": "pims", "patient": 7, "grade": 3, "text": "cda has 14 patients for 12 beds; pims has room"})
    assert t == ("Transfer from Capital Hospital to PIMS for patient 7 (urgency 3 of 4, 1 is most urgent). "
                 "Reason: Capital Hospital has 14 patients for 12 beds; PIMS has room.")
