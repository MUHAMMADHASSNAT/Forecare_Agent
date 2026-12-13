"""Discrete-event simulation of five hospitals and their ambulances (SimPy).

A policy makes the choices:
    policy.route(patient, sim) -> (hospital index, reason)      for each ambulance call
    policy.plan(sim)           -> list of transfers             every 30 minutes
Everything else (queues, treatment, ambulances, the 60-minute rescue transfer) is the same
for every policy.
"""
import bisect
from dataclasses import dataclass, field

import numpy as np
import simpy


@dataclass
class Record:
    patient: object
    hospital: int = -1            # where the patient is now or is heading
    arrived: float = None         # first arrival at any hospital
    bed_at: float = None          # treatment starts
    ambulance_minutes: float = 0  # dispatch to first hospital arrival
    call_wait: float = 0          # call to ambulance dispatched
    transfers: int = 0
    moving: bool = False
    leaves_at: float = None
    found_full: bool = False
    queued_at: float = None
    requeue: float = 0            # waiting again after a transfer out of a bed
    release: object = None        # SimPy event that frees the bed early on a transfer


@dataclass
class Hospital:
    beds: int
    icu: int
    in_beds: dict = field(default_factory=dict)
    in_icu: dict = field(default_factory=dict)
    queue: list = field(default_factory=list)      # sorted: most urgent, then first come
    inbound: dict = field(default_factory=dict)    # patients on their way: id -> record
    reserved: int = 0                              # beds held for grade 1 patients

    def free(self, icu):
        return self.icu - len(self.in_icu) if icu else self.beds - len(self.in_beds)

    def waiting(self, icu):
        return sum(r.patient.icu == icu for _, _, r in self.queue)

    def can_take(self, p):
        free = self.free(p.icu)
        return free > (0 if p.icu or p.grade == 1 else self.reserved)


class Simulation:
    def __init__(self, city, demand, policy, forecaster=None, on_event=None):
        self.city, self.demand, self.policy = city, demand, policy
        self.env = simpy.Environment()
        self.h = [Hospital(b, i) for b, i in zip(city.beds, city.icu)]
        self.fleet = list(city.ambulances)                # idle ambulances per base
        self.calls = []                                   # jobs waiting for an ambulance
        self.records, self.samples, self.decisions = [], [], []
        self.overflow = [[False, False] for _ in self.h]
        self.overflow_events = []
        self.forecaster, self.forecast = forecaster, None
        self.on_event = on_event
        t = city.cfg["timing"]
        self.t0 = t["warmup_days"] * 1440
        self.t1 = self.t0 + t["evaluation_days"] * 1440

    # ---- helpers -------------------------------------------------------------
    @property
    def now(self):
        return self.env.now

    def log(self, agent, kind, text, **data):
        d = {"minute": round(self.now - self.t0, 1), "agent": agent, "kind": kind, "text": text, **data}
        self.decisions.append(d)
        if self.on_event:
            self.on_event(d)

    def _check_overflow(self, i):
        """An overflow event starts when someone waits because all beds (or ICU) are taken."""
        for k, icu in enumerate((False, True)):
            full = self.h[i].free(icu) <= 0 and self.h[i].waiting(icu) > 0
            if full and not self.overflow[i][k]:
                self.overflow_events.append((self.now, i, "icu" if icu else "beds"))
            self.overflow[i][k] = full

    # ---- treatment -----------------------------------------------------------
    def _arrive(self, r, i):
        h = self.h[i]
        h.inbound.pop(r.patient.id, None)
        r.hospital, r.moving, r.queued_at = i, False, self.now
        if r.arrived is None:
            r.arrived = self.now
            r.found_full = not h.can_take(r.patient)
        bisect.insort(h.queue, (r.patient.grade, r.arrived, r), key=lambda q: q[:2])
        self._fill(i)
        if r.bed_at is None:
            self.env.process(self._rescue(r))

    def _fill(self, i):
        """Give free beds to waiting patients, most urgent first."""
        h = self.h[i]
        for q in list(h.queue):
            if h.can_take(q[2].patient):
                h.queue.remove(q)
                self._treat(q[2], i)
        self._check_overflow(i)

    def _treat(self, r, i):
        p = r.patient
        left = p.stay if r.leaves_at is None else r.leaves_at
        if r.bed_at is None:
            r.bed_at = self.now
        else:
            r.requeue += self.now - r.queued_at
        (self.h[i].in_icu if p.icu else self.h[i].in_beds)[p.id] = r
        r.release = self.env.event()
        self.env.process(self._stay(r, i, left))

    def _stay(self, r, i, minutes):
        start = self.now
        yield self.env.timeout(minutes) | r.release
        (self.h[i].in_icu if r.patient.icu else self.h[i].in_beds).pop(r.patient.id)
        if r.release.triggered:
            r.leaves_at = max(minutes - (self.now - start), 1.0)      # treatment left after a transfer
        self._fill(i)

    def _rescue(self, r):
        here = r.hospital
        yield self.env.timeout(self.city.cfg["rescue"]["wait_before_transfer_minutes"])
        while r.bed_at is None and not r.moving and r.hospital == here:
            options = [j for j in range(len(self.h)) if j != here and self.spare(j, r.patient) > 0]
            if options and sum(self.fleet) > 0:
                j = min(options, key=lambda k: self.city.between[here, k])
                self.transfer(r, j, "Waited an hour without a bed", "rescue rule")
                return
            yield self.env.timeout(10)

    def spare(self, j, p):
        """Free places at j after those waiting there and on their way."""
        h = self.h[j]
        hold = 0 if p.icu or p.grade == 1 else h.reserved
        return h.free(p.icu) - hold - h.waiting(p.icu) - sum(x.patient.icu == p.icu for x in h.inbound.values())

    # ---- ambulances ----------------------------------------------------------
    def transfer(self, r, j, reason, agent="coordinator"):
        i = r.hospital
        r.moving = True
        r.transfers += 1
        self.h[j].inbound[r.patient.id] = r
        self.log(agent, "transfer", reason,
                 patient=r.patient.id, grade=r.patient.grade, source=self.city.ids[i], target=self.city.ids[j])
        self.env.process(self._move(r, i, j, r.bed_at is None))

    def _leave(self, r, i):
        """Take the patient out of the queue or bed when the ambulance is ready."""
        h = self.h[i]
        for q in h.queue:
            if q[2] is r:
                h.queue.remove(q)
                break
        else:
            if r.release is not None and not r.release.triggered:
                r.release.succeed()
        self._check_overflow(i)

    def _take_ambulance(self, minutes_from_base):
        """Send the closest idle ambulance; wait if all are busy."""
        while sum(self.fleet) == 0:
            gate = self.env.event()
            self.calls.append(gate)
            yield gate
        base = min((b for b in range(len(self.fleet)) if self.fleet[b]), key=lambda b: minutes_from_base[b])
        self.fleet[base] -= 1
        return base

    def _return_ambulance(self, i):
        """The crew is free at hospital i after handover and waits there for the next call."""
        yield self.env.timeout(self.city.cfg["ambulance"]["handover_minutes"])
        self.fleet[i] += 1
        if self.calls:
            self.calls.pop(0).succeed()

    def _move(self, r, i, j, was_waiting):
        base = yield from self._take_ambulance(self.city.between[:, i])
        yield self.env.timeout(self.city.between[base, i])
        queued = any(q[2] is r for q in self.h[i].queue)
        active = r.patient.id in self.h[i].in_beds or r.patient.id in self.h[i].in_icu
        if (not queued and not active) or (was_waiting and not queued):   # already has a bed, or gone
            self.h[j].inbound.pop(r.patient.id, None)
            r.moving, r.transfers = False, r.transfers - 1
            yield from self._return_ambulance(i)
            return
        self._leave(r, i)
        yield self.env.timeout(self.city.between[i, j])
        self._arrive(r, j)
        yield from self._return_ambulance(j)

    def _call(self, r):
        p, a = r.patient, self.city.cfg["ambulance"]
        base = yield from self._take_ambulance(self.city.from_hospital[p.zone])
        r.call_wait = self.now - p.time
        sent = self.now
        yield self.env.timeout(a["dispatch_minutes"] + self.city.from_hospital[p.zone][base] + a["scene_minutes"])
        i, reason = self.policy.route(p, self)              # hospital chosen when leaving the scene
        r.hospital = i
        self.h[i].inbound[p.id] = r
        self.log("routing", "route", reason, patient=p.id, grade=p.grade, icu=p.icu, zone=p.zone, target=self.city.ids[i])
        yield self.env.timeout(self.city.to_hospital[p.zone][i])
        r.ambulance_minutes = self.now - sent
        self._arrive(r, i)
        yield from self._return_ambulance(i)

    # ---- processes -----------------------------------------------------------
    def _arrivals(self):
        for p in self.demand.patients:
            yield self.env.timeout(p.time - self.now)
            r = Record(p)
            self.records.append(r)
            if p.ambulance:
                self.env.process(self._call(r))
            else:
                self._arrive(r, p.home)

    def _clock(self):
        t = self.city.cfg["timing"]
        step = 0
        while True:
            if self.forecaster and step % (t["forecast_hours"] * 60 // t["decision_minutes"]) == 0:
                self.forecast = self.forecaster.at(int(self.now // 60))
            for r, j, reason in self.policy.plan(self) or []:
                self.transfer(r, j, reason)
            for i in range(len(self.h)):
                self._fill(i)                               # reservations may have changed
            self.samples.append(self.sample())
            step += 1
            yield self.env.timeout(t["decision_minutes"])

    def sample(self):
        return {"minute": self.now - self.t0, "beds": [len(h.in_beds) for h in self.h],
                "icu": [len(h.in_icu) for h in self.h], "queue": [len(h.queue) for h in self.h],
                "reserved": [h.reserved for h in self.h], "idle_ambulances": sum(self.fleet)}

    def run(self):
        self.env.process(self._arrivals())
        self.env.process(self._clock())
        self.env.run(until=self.t1 + 1440)                  # one more day so late patients are seen
        return self.metrics()

    def metrics(self):
        rs = [r for r in self.records if self.t0 <= r.patient.time < self.t1]
        end = self.now
        wait = np.array([(r.bed_at if r.bed_at is not None else end) - (r.arrived if r.arrived is not None else end) + r.requeue for r in rs])
        total = np.array([(r.bed_at if r.bed_at is not None else end) - r.patient.time + r.requeue for r in rs])
        urgent = np.array([r.patient.grade == 1 for r in rs])
        amb = np.array([r.patient.ambulance for r in rs])
        sm = [s for s in self.samples if 0 <= s["minute"] < self.t1 - self.t0]
        use = np.array([s["beds"] for s in sm]) / np.array(self.city.beds)
        events = [e for e in self.overflow_events if self.t0 <= e[0] < self.t1]
        return {"patients": len(rs), "wait_mean": wait.mean(), "wait_p95": np.percentile(wait, 95),
                "wait_urgent": wait[urgent].mean(), "waited_over_60_pct": (wait > 60).mean() * 100,
                "time_to_bed": total.mean(), "transfers": sum(r.transfers for r in rs),
                "overflow_events": len(events), "overflow_icu": sum(e[2] == "icu" for e in events),
                "found_full_pct": np.mean([r.found_full for r in rs]) * 100,
                "occupancy": use.mean() * 100, "occupancy_imbalance": use.std(axis=1).mean() * 100,
                "ambulance_minutes": np.mean([r.ambulance_minutes for r in rs if r.patient.ambulance]),
                "ambulance_call_wait": np.mean([r.call_wait for r in rs if r.patient.ambulance]),
                "unserved": int(sum(r.bed_at is None for r in rs))}
