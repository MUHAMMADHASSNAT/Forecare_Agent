"""Turn raw downloads into tidy tables in data/processed.

    python -m src.data.clean

Covers Isfahan and Iowa; NHS is added once its files are available.
"""
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"


def tidy_iowa(sheet, min_daily=10):
    """Unpivot the Iowa sheet (days across, year and hour down) to one row per hour.

    - Blank hour on a recorded day = no arrivals = 0.
    - The last day of every month is absent or holds only a few stray counts in the
      source, so all month-end days are set to missing, never to 0.
    - Days under min_daily arrivals are incomplete records, also set to missing.
      (Only 2016-07-30, with 1 arrival; the next lowest day has 54.)
    """
    header = sheet.iloc[2]
    days = [c for c in sheet.columns[1:] if pd.notna(header[c])
            and "Total" not in str(header[c]) and "<" not in str(header[c])]
    records, year = {}, None
    for r in range(4, len(sheet)):
        label = str(sheet.iat[r, 0])
        if label.isdigit() and len(label) == 4:
            year, year_row = label, r
        elif year and label.endswith(("AM", "PM")):
            hour = pd.to_datetime(label, format="%I %p").hour
            for c in days:
                if pd.notna(sheet.at[year_row, c]):  # this day exists in this year
                    ts = pd.to_datetime(f"{header[c]}-{year}", format="%d-%b-%Y")
                    value = sheet.iat[r, c]
                    records[ts + pd.Timedelta(hours=hour)] = 0 if pd.isna(value) else value
    s = pd.Series(records, dtype="float64").sort_index()
    full = pd.date_range(s.index.min().normalize(),
                         s.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
    s = s.reindex(full)
    s[s.index.is_month_end] = float("nan")
    s[s.groupby(s.index.normalize()).transform("sum") < min_daily] = float("nan")
    return s.rename_axis("timestamp").rename("arrivals").reset_index()


def read_isfahan(table):
    """Read ED_triage or ED_admission straight from the downloaded zip."""
    with zipfile.ZipFile(RAW / "isfahan/isfahan_ed.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(f"/{table}.csv"))
        with z.open(name) as f:
            return pd.read_csv(f, low_memory=False)


def mark_outages(hourly, min_expected=12):
    """Set recording outages to missing.

    An empty hour at 4 am is normal; ten empty hours in the afternoon are not. For each
    run of empty hours we add up the arrivals expected from the hour of day and the
    surrounding four weeks. If 12 or more were expected, seeing none by chance is about
    a 1-in-160,000 event (Poisson), so the run is treated as missing, not as zero.
    """
    by_hour = hourly.groupby(hourly.index.hour).transform("mean")
    level = hourly.rolling(24 * 29, center=True, min_periods=24).mean() / hourly.mean()
    empty = hourly == 0
    run = (empty != empty.shift()).cumsum()
    expected = (by_hour * level).groupby(run).transform("sum")
    return hourly.mask(empty & (expected >= min_expected))


def tidy_isfahan(triage, min_expected=12):
    """Count recorded ED stays per hour. Returns (hourly, daily).

    Repeated triage codes are the same visit, so only the first is kept.
    A day touched by a recording outage has no reliable total and is missing.
    highest_serial is the largest value of the last 3 digits of triage_code that day.
    """
    t = triage.drop_duplicates("triage_code")
    ts = pd.to_datetime(pd.DataFrame({k: t[f"admission_{k}"]
                                      for k in ("year", "month", "day", "hour")}))
    hours = pd.date_range(ts.min().normalize(),
                          ts.max().normalize() + pd.Timedelta(hours=23), freq="h")
    counts = ts.value_counts().reindex(hours, fill_value=0).astype(float)
    hourly = mark_outages(counts, min_expected).rename_axis("timestamp").rename("arrivals")
    daily = hourly.resample("D").sum(min_count=24).to_frame()
    daily["highest_serial"] = (t["triage_code"] % 1000).groupby(ts.dt.normalize()).max()
    return hourly.reset_index(), daily.reset_index()


def clean_isfahan():
    hourly, daily = tidy_isfahan(read_isfahan("ED_triage"))
    OUT.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(OUT / "isfahan_hourly.csv", index=False)
    daily.to_csv(OUT / "isfahan_daily.csv", index=False)
    return hourly, daily


def clean_iowa():
    sheet = pd.read_excel(RAW / "iowa/Supplementary file 1.xlsx", header=None)
    hourly = tidy_iowa(sheet)
    daily = (hourly.set_index("timestamp")["arrivals"].resample("D").sum(min_count=24)
             .reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(OUT / "iowa_hourly.csv", index=False)
    daily.to_csv(OUT / "iowa_daily.csv", index=False)
    return hourly, daily


if __name__ == "__main__":
    for name, clean in (("Isfahan", clean_isfahan), ("Iowa", clean_iowa)):
        h, d = clean()
        missing = d.loc[d.arrivals.isna(), "timestamp"]
        print(f"{name}: {h.timestamp.min()} to {h.timestamp.max()}, {len(h):,} hours, "
              f"{int(h.arrivals.sum()):,} arrivals, {int(h.arrivals.isna().sum())} missing hours, {len(missing)} missing days, "
              f"daily mean {d.arrivals.mean():.1f} (min {d.arrivals.min():.0f}, max {d.arrivals.max():.0f})")
        if len(missing) < 30:
            print("  missing:", ", ".join(missing.dt.strftime("%Y-%m-%d")))
