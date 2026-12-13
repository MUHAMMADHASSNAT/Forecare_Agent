"""The agents as LangGraph workflows.

    planning (every 30 min):   hospital agents (one node each, in parallel) -> coordinator agent
    each emergency call:       routing agent -> explain

Nodes call the deterministic tools in policies.py and tools.py. `AgentTeam` can be given to
the simulation like any strategy and returns exactly the same decisions as the plain
strategy (tested), so the large experiments use the plain version for speed.
"""
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents import llm
from src.agents.policies import ForecastAware

NAMES = {"pims": "PIMS", "polyclinic": "Polyclinic", "cda": "Capital Hospital", "shifa": "Shifa", "qih": "Quaid-e-Azam"}


class PlanState(TypedDict):
    sim: Any
    peaks: Annotated[list, operator.add]       # (hospital index, load planned for)
    moves: list


class CallState(TypedDict):
    sim: Any
    patient: Any
    choice: int
    reason: str
    explanation: str
    source: str


def facts(decision):
    """Template explanation of one logged decision, also the only input the LLM gets."""
    text = decision["text"]
    for k, v in NAMES.items():
        text = text.replace(k, v)
    to, who = NAMES.get(decision.get("target"), ""), f"patient {decision.get('patient')} (urgency {decision.get('grade')} of 4, 1 is most urgent)"
    if decision["kind"] == "route":
        need = "an ICU bed" if decision.get("icu") else "an emergency bed"
        return f"Ambulance sent to {to} with {who}, who needs {need}. Reason: {text}."
    if decision["kind"] == "transfer":
        return f"Transfer from {NAMES[decision['source']]} to {to} for {who}. Reason: {text}."
    return f"{to}: {text}."


def planning_graph(policy, n_hospitals):
    g = StateGraph(PlanState)

    def hospital(i):
        return lambda s: {"peaks": [(i, policy.reserve(s["sim"], i))]}

    def coordinator(s):
        return {"moves": policy.coordinate(s["sim"], [p for _, p in sorted(s["peaks"])])}

    g.add_node("coordinator", coordinator)
    names = [f"hospital_{i}" for i in range(n_hospitals)]
    for i, name in enumerate(names):
        g.add_node(name, hospital(i))
        g.add_edge(START, name)
    g.add_edge(names, "coordinator")           # waits for every hospital agent
    g.add_edge("coordinator", END)
    return g.compile()


def call_graph(policy, use_llm):
    g = StateGraph(CallState)

    def routing(s):
        i, reason = policy.route(s["patient"], s["sim"])
        return {"choice": i, "reason": reason}

    def explain(s):
        p = s["patient"]
        t = facts({"kind": "route", "text": s["reason"], "patient": p.id, "grade": p.grade, "icu": p.icu,
                   "target": s["sim"].city.ids[s["choice"]]})
        text, source = llm.explain(t) if use_llm else (t, "template")
        return {"explanation": text, "source": source}

    g.add_node("routing", routing)
    g.add_node("explain", explain)
    g.add_edge(START, "routing")
    g.add_edge("routing", "explain")
    g.add_edge("explain", END)
    return g.compile()


class AgentTeam:
    """Runs a strategy (B or C) through the LangGraph workflows."""

    def __init__(self, policy=None, n_hospitals=5, use_llm=False):
        self.policy = policy or ForecastAware()
        self.name = self.policy.name
        self.planner, self.caller = planning_graph(self.policy, n_hospitals), call_graph(self.policy, use_llm)

    def plan(self, sim):
        return self.planner.invoke({"sim": sim, "peaks": [], "moves": []})["moves"]

    def route(self, p, sim):
        s = self.caller.invoke({"sim": sim, "patient": p})
        self.last = {"explanation": s["explanation"], "source": s["source"]}
        return s["choice"], s["reason"]
