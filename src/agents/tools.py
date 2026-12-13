"""Deterministic tools. Every number behind an agent decision is computed here, never by an LLM."""
import math


def projected_load(present, arrivals, mean_stay):
    """Expected patients needing a bed now and at the end of each coming hour.

    present: in beds + waiting + on their way. arrivals: expected arrivals per coming hour.
    Patients are assumed to leave at a constant rate of 1 / mean_stay per hour.
    """
    keep = math.exp(-1 / mean_stay)
    load = [float(present)]
    for a in arrivals:
        load.append(load[-1] * keep + a * (1 + keep) / 2)
    return load


def expected_wait(load, capacity, mean_stay):
    """Minutes until a bed frees up for one more patient, if the load exceeds capacity."""
    return max(0.0, load + 1 - capacity) * mean_stay * 60 / capacity


def route_score(travel, wait, grade, wait_weight):
    """Lower is better. Travel counts double for the most urgent patients."""
    return travel * (2 if grade == 1 else 1) + wait_weight * wait


def beds_to_reserve(peak_load, beds, trigger, share):
    """Beds held back for grade 1 patients when load is at or above the trigger."""
    return max(1, round(share * beds)) if share > 0 and peak_load >= trigger * beds else 0


def patients_to_move(peak_load, beds, limit):
    """How many stable patients to move out, at most `limit` per planning round."""
    return min(limit, max(0, math.ceil(peak_load - beds)))
