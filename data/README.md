# Data

Run `python -m src.data.download` to see what is present and what is missing.
Links, licences and folders are in [config/data_sources.yaml](../config/data_sources.yaml).

| Dataset | Granularity | How to get it |
|---|---|---|
| Isfahan ED (main) | 143,582 stays, one hospital, Mar 2017 - Mar 2022 | Browser: host blocks scripts |
| Iowa ED (Dryad) | Hourly, one hospital, Jan 2014 - Dec 2017 | Automatic (Zenodo copy, same DOI) |
| California ED | Counts per facility, 2012 - 2025 | Not obtained: host blocks scripts and our browser |
| NHS England A&E | Monthly, per provider | Browser: host blocks scripts |
| OpenStreetMap | Islamabad roads | Automatic |

`raw/` holds untouched downloads and is not committed. `processed/` holds generated files.

## Known limits
- **No Pakistani ED data is public.** Demand patterns come from other countries.
- **Isfahan has recording outages.** 592 hours in long empty runs are marked missing, affecting 55 days.
  236 repeated triage codes are removed.
- **Isfahan may not include every triaged patient.** Daily serial numbers run well above the number of
  stays in 2018-2020. The authors do not explain why.
- **Isfahan length of stay is in whole days.** The discharge hour is 0 in every record.
- **Isfahan and Iowa are single hospitals.** Per-hospital series for Islamabad will be simulated.
- **Iowa month-ends are missing.** The source omits the last day of each month or holds only stray
  counts, so those days are marked missing. The file runs to 30 Dec 2017, though its abstract says August.
- **Isfahan covers COVID-19**, when the hospital was a main treatment centre.
- **Road travel times are free-flow**: no traffic, no ambulance priority.
- **Bed counts are whole-hospital figures** of mixed age (see `config/hospitals.yaml`).
