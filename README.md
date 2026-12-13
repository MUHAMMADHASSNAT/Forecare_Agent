# ForeCare-Agents

Forecast-driven multi-agent coordination of hospital and emergency resources.
Final Year Project, BS Computer Science.

A model forecasts emergency department (ED) arrivals 24-72 hours ahead. Software agents use
the forecasts to share emergency beds, ICU places and ambulances between five Islamabad
hospitals before they overflow. Everything is evaluated in a simulation, not in a live hospital.

**Open the website:** double-click `start_website.bat` (needs Node), or see [Run it locally](#run-it-locally).

## Research questions and answers
1. **RQ1. Which model best forecasts short-term ED demand?** XGBoost had the lowest validation error on both datasets. On the test months its daily totals were off by 6.8 patients a day in Isfahan (9.6%) and 9.2 in Iowa (8.0%). LSTM and TFT were close, and on Isfahan's test months the LSTM was slightly better (6.7). XGBoost beat a simple 28-day average by 0.6 (Isfahan) and 1.1 (Iowa) patients a day.
2. **RQ2. Do forecast-aware agents help?** Coordination helped a lot: compared with nearest-hospital routing (A), agents cut average waiting by 37% on normal days, 11% at a seasonal peak and 27% after a mass-casualty incident. They also halved transfers at the peak and after the incident. Adding forecasts (C rather than B) gave no clear change in waiting. Overflow events fell by 5-7%, but transfers rose by 7-8% on normal days and after the incident.
3. **RQ3. How does forecast error matter?** Very little for waiting time: even about 75-80% random error added under 2 minutes, but it made transfers 28-45% more frequent. Forecasts that were too low raised overflow events by 6-11%, and forecasts that were too high lowered them by 8-19%.

All numbers: [results/tables](results/tables), figures in [results/figures](results/figures),
written answers and limits in [results/findings.json](results/findings.json), and the website's Results page.

| File | Content |
|---|---|
| `forecast_comparison.csv` | RQ1: all models, both datasets, validation and test, by horizon |
| `forecast_vs_average.csv` | RQ1: each model against the 28-day average, with 95% intervals |
| `allocation_comparison.csv`, `allocation_differences.csv` | RQ2: 30 runs per scenario, paired differences with 95% intervals |
| `noise_comparison.csv`, `noise_differences.csv` | RQ3: 20 runs per scenario and forecast quality |
| `*_tuning.csv` | Settings tried, on validation data or development seeds only |

## How it works
| Part | What it does | Code |
|---|---|---|
| Data | Downloads, checks and cleans two real ED datasets and the Islamabad road network | [src/data](src/data) |
| Forecasting | Six models, the same inputs and the same scoring; 10th-90th percentile ranges | [src/forecasting](src/forecasting) |
| Simulation | SimPy model of 5 hospitals, ambulances and 3 scenarios | [src/simulation](src/simulation) |
| Agents | Hospital, routing and coordinator agents in LangGraph | [src/agents](src/agents) |
| Evaluation | Tuning, RQ2 and RQ3 experiments, tables and figures | [src/evaluation](src/evaluation) |
| API | FastAPI + SQLite: runs scenarios, explains decisions | [api](api) |
| Website | React + Leaflet, works without a server | [dashboard](dashboard) |

Every number behind a decision is computed by tested Python functions ([tools.py](src/agents/tools.py)).
A language model is optional and may only reword an explanation. If it is unavailable, or
states a number that is not in the facts, a template explanation is used.

## Data
| Dataset | Use | Access |
|---|---|---|
| Isfahan ED, Data in Brief 2024 (143,582 stays, 2017-2022) | Main training and testing data | Browser download, see below |
| Iowa hourly ED arrivals, Dryad (2014-2017) | Second test of the forecasts | Automatic |
| OpenStreetMap, Islamabad | Roads and driving times | Automatic |
| NHS England A&E | Not used: monthly totals only | Optional |
| California ED encounters | Not used: the site blocks access from Pakistan | - |

Details and known data problems: [data/README.md](data/README.md).

**Isfahan file:** open <https://data.mendeley.com/datasets/vhzyyktrz5/1>, click **Download All**
and save the zip, unopened, as `data/raw/isfahan/isfahan_ed.zip`.

## Run it locally
Windows, Python 3.12 and Node 20 or newer. About 1 GB to download.
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.data.download              # Iowa + roads; lists missing files
.venv\Scripts\python -m src.data.clean                 # tidy hourly and daily tables
.venv\Scripts\python -m src.simulation.city            # call locations and driving times
.venv\Scripts\python -m src.forecasting.run            # RQ1: 1-3 hours on a laptop CPU
.venv\Scripts\python -m src.evaluation.experiments tune compare noise   # RQ2 and RQ3
.venv\Scripts\python -m src.simulation.replay          # data for the website
.venv\Scripts\python -m src.evaluation.report          # figures and results.json
.venv\Scripts\python -m pytest                         # tests
```
On Linux or Mac use `.venv/bin/python`. An interrupted forecasting run continues where it stopped.

Website:
```powershell
cd dashboard
npm install
npm run dev            # http://localhost:5173
```
Optional API, for LLM explanations: `.venv\Scripts\python -m uvicorn api.main:app --port 8000`.

### LLM settings (optional)
| Variable | Example |
|---|---|
| `LLM_PROVIDER` | `ollama`, `openai` (any compatible API, such as Groq), or `none` |
| `LLM_MODEL` | `llama3.2:3b` |
| `LLM_BASE_URL` | only for `openai`, for example `https://api.groq.com/openai/v1` |
| `LLM_API_KEY` | only for hosted providers |

## Important limits
- **No public Pakistani ED data exists.** Forecasts are trained and tested on data from Iran and the USA.
- **Emergency beds, ICU places and ambulances are assumptions** ([config/simulation.yaml](config/simulation.yaml)). Only whole-hospital bed counts were found, some from 2015-16.
- **Driving times ignore traffic**, apart from a fixed factor of 1.5.
- **Patients on the website are simulated.** Hospital names and locations are real.

## Layout
```
config/      hospitals, data sources, simulation assumptions, chosen agent settings
data/        raw downloads (not committed) and processed tables
notebooks/   01_eda.ipynb
src/         data, forecasting, simulation, agents, evaluation
models/      trained forecasting models and demo forecasts
results/     tables and figures
api/         FastAPI backend
dashboard/   React website
tests/
```

## Licences
Code: MIT. Isfahan data: CC BY 4.0 (BaniHassan et al., 2024). Iowa data: Choudhury & Urena,
Dryad. Map data © OpenStreetMap contributors, ODbL.
