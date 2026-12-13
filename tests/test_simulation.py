import numpy as np
import pytest

from src.agents import tools
from src.agents.policies import ForecastAware, Nearest, Reactive, Settings
from src.simulation.city import City
from src.simulation.demand import generate
from src.simulation.engine import Simulation
from src.simulation.forecaster import Forecaster, PerfectForecaster, load_model


@pytest.fixture(scope="module")
def city():
    return City()


@pytest.mark.parametrize("policy", [Nearest, Reactive, ForecastAware])
@pytest.mark.parametrize("scenario", ["peak", "mass_casualty"])
def test_run_is_repeatable_and_respects_capacity(city, policy, scenario):
    d = generate(city, scenario, 1)
    results = []
    for _ in range(2):
        sim = Simulation(city, d, policy(), PerfectForecaster(city, d))
        results.append(sim.run())
        for s in sim.samples:
            assert all(a <= b for a, b in zip(s["beds"], city.beds))
            assert all(a <= b for a, b in zip(s["icu"], city.icu))
        ids = [k for h in sim.h for k in [*h.in_beds, *h.in_icu, *(q[2].patient.id for q in h.queue)]]
        assert len(ids) == len(set(ids))                       # nobody is in two places
        assert len(sim.records) == len(d.patients)             # nobody is lost
        assert sum(sim.fleet) <= sum(city.ambulances)
        for r in sim.records:
            assert r.bed_at is None or r.bed_at >= r.arrived >= r.patient.time
    assert results[0] == results[1]


def test_demand_is_repeatable_and_mass_casualty_adds_patients(city):
    a, b = generate(city, "mass_casualty", 3), generate(city, "mass_casualty", 3)
    assert [p.time for p in a.patients] == [p.time for p in b.patients]
    assert sum(p.incident for p in a.patients) == city.cfg["scenarios"]["mass_casualty"]["patients"]


def test_forecast_does_not_see_the_incident_before_it_happens(city):
    d = generate(city, "mass_casualty", 2)
    hour = 10 * 24 + 18
    before = Forecaster(city, d, load_model("average")).at(hour)["mean"].copy()
    d.counts[:, 24 * 28 + hour:] = 500
    assert np.array_equal(before, Forecaster(city, d, load_model("average")).at(hour)["mean"])


def test_tools_by_hand():
    assert tools.expected_wait(5, 10, 6) == 0
    assert tools.expected_wait(10, 10, 6) == 36                # one too many, a bed frees every 36 min
    assert tools.projected_load(10, [0, 0], 1e9) == pytest.approx([10, 10, 10])
    assert tools.projected_load(0, [2], 1e9)[1] == pytest.approx(2)
    assert tools.patients_to_move(12.2, 10, 2) == 2 and tools.patients_to_move(9, 10, 2) == 0
    assert tools.beds_to_reserve(19, 20, .95, .05) == 1 and tools.beds_to_reserve(18, 20, .95, .05) == 0


def test_c_without_arrivals_or_lookahead_equals_b(city):
    d = generate(city, "peak", 4)
    b = Simulation(city, d, Reactive(Settings()), None).run()
    c = Simulation(city, d, ForecastAware(Settings(look_ahead=0)), PerfectForecaster(city, d)).run()
    assert b == c
