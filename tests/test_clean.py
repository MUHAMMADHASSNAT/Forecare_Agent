import numpy as np
import pandas as pd

from src.data.clean import tidy_iowa, tidy_isfahan


def test_tidy_iowa_blanks_and_month_end():
    n = np.nan
    sheet = pd.DataFrame([
        [n] * 6, [n] * 6,
        [n, "<1/1/14", "29-Jan", "29-Jan Total", "30-Jan", "31-Jan"],
        ["Row Labels", n, "Jan", n, "Jan", "Jan"],
        ["2014", n, 5, 5, 3, 1],
        ["12 AM", n, 5, 5, n, 1],
        ["1 PM", n, n, n, 3, n]], dtype=object)
    s = tidy_iowa(sheet, min_daily=0).set_index("timestamp")["arrivals"]
    assert s["2014-01-29 00:00"] == 5
    assert s["2014-01-29 13:00"] == 0          # blank hour on a recorded day
    assert s["2014-01-30 13:00"] == 3
    assert s["2014-01-31"].isna().all()        # month-end is missing, not 0
    strict = tidy_iowa(sheet, min_daily=4).set_index("timestamp")["arrivals"]
    assert strict["2014-01-29"].sum() == 5
    assert strict["2014-01-30"].isna().all()   # too few arrivals: incomplete day


def test_tidy_isfahan_duplicates_and_outages():
    # 40 days, 2 visits every hour, except none from 01:00 to 03:00 each night.
    hours = [h for h in pd.date_range("2018-01-01", periods=40 * 24, freq="h")
             if h.hour not in (1, 2, 3)]
    visits = pd.DataFrame({"ts": np.repeat(hours, 2)})
    visits["triage_code"] = 13970101000 + np.arange(len(visits))
    outage = visits.ts.between("2018-01-20 08:00", "2018-01-20 17:00")
    visits = visits[~outage]
    visits = pd.concat([visits, visits.head(1)])              # one repeated record
    for k in ("year", "month", "day", "hour"):
        visits[f"admission_{k}"] = getattr(visits.ts.dt, k)
    h, d = tidy_isfahan(visits)
    h, d = h.set_index("timestamp")["arrivals"], d.set_index("timestamp")["arrivals"]
    assert h["2018-01-01 00:00"] == 2                         # repeat not counted
    assert h["2018-01-05 02:00"] == 0                         # quiet night hour stays 0
    assert h["2018-01-20 08:00":"2018-01-20 17:00"].isna().all()
    assert h.isna().sum() == 10
    assert d.isna().sum() == 1 and pd.isna(d["2018-01-20"])
