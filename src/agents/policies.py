"""The three strategies compared in RQ2.

A  Nearest         ambulances go to the nearest hospital, no coordination
B  Reactive        agents act on the CURRENT load of every hospital
C  ForecastAware   the same agents and rules, acting on the PREDICTED load

B and C share all code except `outlook`, so any difference between them comes from the forecast.
"""
from dataclasses import dataclass

from src.agents import tools


@dataclass(frozen=True)
class Settings:
    wait_weight: float = 1.0       # minutes of driving accepted per minute of expected waiting
    reserve_share: float = 0.05    # share of beds held for grade 1 patients at peak
    reserve_trigger: float = 0.95
    move_limit: int = 2            # stable patients moved per hospital and round, 0 = never
    look_ahead: int = 4            # C only: hours of forecast used
    risk: float = 0.0              # C only: 0 = plan for the mean, 1 = for the 90th percentile


class Nearest:
    name = "A"

    def route(self, p, sim):
        i = int(sim.city.to_hospital[p.zone].argmin())
        return i, f"{sim.city.ids[i]} is the nearest hospital"

    def plan(self, sim):
        return []


class Reactive:
    name = "B"

    def __init__(self, settings=Settings()):
        self.s = settings

    def present(self, sim, i, icu):
        h = sim.h[i]
        return (len(h.in_icu if icu else h.in_beds) + h.waiting(icu)
                + sum(r.patient.icu == icu for r in h.inbound.values()))

    def stay(self, sim, icu):
        return sim.city.cfg["patients"]["icu_mean_stay_hours"] if icu else sim.city.mean_stay

    def outlook(self, sim, i, icu):
        """Loads the agents plan with. Reactive: only the present."""
        return [float(self.present(sim, i, icu))]

    def options(self, p, sim):
        """Routing tool: one row per hospital, best first."""
        rows = []
        for i, name in enumerate(sim.city.ids):
            cap = sim.h[i].icu if p.icu else sim.h[i].beds
            load = self.outlook(sim, i, p.icu)
            wait = sum(tools.expected_wait(x, cap, self.stay(sim, p.icu)) for x in load) / len(load)
            travel = float(sim.city.to_hospital[p.zone][i])
            rows.append({"index": i, "hospital": name, "travel": travel, "wait": wait, "load": load, "capacity": cap,
                         "score": tools.route_score(travel, wait, p.grade, self.s.wait_weight)})
        return sorted(rows, key=lambda r: r["score"])

    def route(self, p, sim):
        rows = self.options(p, sim)
        best, near = rows[0], min(rows, key=lambda r: r["travel"])
        if best is near:
            text = f"{best['hospital']} is nearest ({best['travel']:.0f} min) and expected waiting is {best['wait']:.0f} min"
        else:
            text = (f"{best['hospital']} is {best['travel'] - near['travel']:.0f} min further than {near['hospital']}, "
                    f"but expected waiting is {best['wait']:.0f} instead of {near['wait']:.0f} min")
        return best["index"], text

    def reserve(self, sim, i):
        """Hospital agent: hold beds for the most urgent patients when the hospital is (or will be) full."""
        h, peak = sim.h[i], max(self.outlook(sim, i, False))
        new = tools.beds_to_reserve(peak, h.beds, self.s.reserve_trigger, self.s.reserve_share)
        if new != h.reserved:
            word = "Predicted" if self.name == "C" else "Current"
            sim.log(f"hospital {sim.city.ids[i]}", "reserve",
                    f"{word} load is {peak:.0f} for {h.beds} beds: " + (f"hold {new} for the most urgent patients" if new else "release held beds"),
                    target=sim.city.ids[i], reserved=new)
        h.reserved = new
        return peak

    def coordinate(self, sim, peaks):
        """Coordinator agent: move stable patients from hospitals that are (or will be) over capacity."""
        moves, idle = [], sum(sim.fleet) - 3                  # keep 3 ambulances for new calls
        room = [h.beds - h.reserved - 1 - pk for h, pk in zip(sim.h, peaks)]
        for i in sorted(range(len(sim.h)), key=lambda k: peaks[k] - sim.h[k].beds, reverse=True):
            h = sim.h[i]
            n = tools.patients_to_move(peaks[i], h.beds, self.s.move_limit)
            if n == 0:
                continue
            stable = [q[2] for q in h.queue if q[0] >= 3 and not q[2].patient.icu and not q[2].moving]
            stable += sorted((r for r in h.in_beds.values() if r.patient.grade >= 3 and not r.moving
                              and r.transfers == 0 and sim.now - r.bed_at < 120), key=lambda r: -r.bed_at)
            for r in stable[:n]:
                ok = [j for j in range(len(sim.h)) if j != i and room[j] >= 1 and sim.spare(j, r.patient) > 0]
                if not ok or idle <= 0:
                    break
                j = min(ok, key=lambda k: sim.city.between[i, k])
                word = "is predicted to reach" if self.name == "C" else "has"
                moves.append((r, j, f"{sim.city.ids[i]} {word} {peaks[i]:.0f} patients for {h.beds} beds; {sim.city.ids[j]} has room"))
                room[j] -= 1
                idle -= 1
        return moves

    def plan(self, sim):
        return self.coordinate(sim, [self.reserve(sim, i) for i in range(len(sim.h))])


class ForecastAware(Reactive):
    name = "C"

    def outlook(self, sim, i, icu):
        """Loads the agents plan with: now and each of the next hours, using the forecast."""
        f = sim.forecast
        a = int(sim.now // 60) - f["hour"]                    # hours since the forecast was made
        mean, high = f["mean"][i][a:a + self.s.look_ahead], f["high"][i][a:a + self.s.look_ahead]
        share = sim.city.icu_fraction if icu else 1 - sim.city.icu_fraction
        arrivals = [(m + self.s.risk * max(u - m, 0)) * share for m, u in zip(mean, high)]
        return tools.projected_load(self.present(sim, i, icu), arrivals, self.stay(sim, icu))


STRATEGIES = {"A": Nearest, "B": Reactive, "C": ForecastAware}
