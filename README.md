# County Climate-Health Explorer

Massachusetts, 2018-2024: air quality and heat exposure next to modeled respiratory prevalence, for all 14 counties.

**Live demo:** [https://climate-health-explorer.streamlit.app/](https://climate-health-explorer.streamlit.app/)

Air quality and temperature are measured every day. The health outcome used here, CDC PLACES prevalence of adult asthma and COPD, is published once per county per year, and it is a model estimate, not a count of events. There is no honest way to line up a daily exposure with an annual outcome, so this project does not try. Daily data stays daily and is only shown as exposure over time. Anything compared with an outcome is first aggregated to county-year (days with AQI above 100, hot days, median AQI, and so on). Every table, metric, chart and query answer states its grain, and the database carries a `meta_grain` table that says the same thing in a form the app and the SQL assistant can read.

## Screenshots

![Overview: county map and table](docs/01-overview.png)
*Overview. County-year map and sortable table for one year. Missing data shows as n/a, never imputed.*

![Exposure over time](docs/02-exposure-over-time.png)
*Exposure over time. County-day AQI or TMAX with a 30-day rolling mean. Exposure only.*

![Exposure vs outcome](docs/03-exposure-vs-outcome.png)
*Exposure vs outcome. One point per county-year, OLS line, Pearson r and Spearman rho, with the caveat box always visible.*

![Ask the data](docs/04-ask-the-data.png)
*Ask the data. Generated SQL, result table, grain note and a warning when daily and annual tables are mixed.*

## Data sources

| Source | What | Grain | Period | Link |
|---|---|---|---|---|
| EPA AirData, `daily_aqi_by_county` | Daily AQI, category and defining pollutant per county (Massachusetts rows only) | county-day | 2018-2024 | [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html) |
| NOAA GHCN-Daily | Daily TMAX from 55 Massachusetts stations, mapped to counties by point-in-polygon | station-day, averaged to county-day | 2018-2024 | [NCEI GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) |
| CDC PLACES, county data releases 2020-2025 | Current asthma and COPD among adults, crude and age-adjusted prevalence with 95% CI. Model-based, **not ED visits** | county-year | BRFSS data years 2018-2023 | [CDC PLACES](https://www.cdc.gov/places/), [data.cdc.gov](https://data.cdc.gov) |
| plotly/datasets `geojson-counties-fips.json` | US county polygons keyed by FIPS (Census-derived); the 14 Massachusetts counties are kept | county | static | [plotly/datasets](https://github.com/plotly/datasets) |

GHCN values with a quality flag and missing values (-9999) are dropped. A county's daily TMAX is the mean of the stations that reported that day.

## Grain model and caveats

From `meta_grain` in the built database:

| Object | Type | Grain | Period |
|---|---|---|---|
| `dim_county` | table | county | latest release |
| `fact_aqi_daily` | table | county-day | 2018-2024 |
| `fact_temp_daily` | table | county-day | 2018-2024 |
| `fact_exposure_county_year` | table | county-year | 2018-2024 |
| `fact_outcome_county_year` | table | county-year | 2018-2023 |
| `v_county_year` | view | county-year | 2018-2023 |

`meta_grain` also has one row per queryable metric (`aqi`, `tmax_f`, `days_aqi_over_100`, `pct_days_aqi_over_100`, `median_aqi`, `hot_days_90f`, `value_pct`), each with its grain, source and caveat.

**The rule:** daily exposure is aggregated to county-year in `fact_exposure_county_year` before it meets outcomes. `v_county_year` joins the two on `fips` and `year`, so both sides are county-year. The Exposure vs outcome tab reads from that view only. The Ask the data tab shows a "Mixes grains" warning if a query references both a county-day and a county-year table.

**Limitations**

- **PLACES is modeled prevalence, not ED visits.** These are small-area estimates of adult prevalence derived from BRFSS survey data. They are not diagnoses counted at hospitals. The CDC Environmental Public Health Tracking API, which would provide ED visit rates, was rate limited when this was built, so ED rates are a natural extension rather than part of this version.
- **Each PLACES release uses a different model vintage.** Year-to-year change across releases is not a clean trend.
- **Nantucket has no AQI monitor.** All 7 of its county-years show n/a for AQI metrics. It is excluded from AQI scatter plots and drawn as an outline on the map.
- **AQI monitors are sparse and urban-biased.** Not every county has a monitor every day, so `aqi_days_observed` is kept and shown. Compare `pct_days_aqi_over_100` when coverage differs.
- **Temperature is station TMAX, not heat index.** A hot day is a day when the county mean TMAX is at least 90F. Humidity is not considered.
- **Few stations per county.** Counties have between 1 and 8 reporting stations (Nantucket has 1), and the station mix can change from day to day.
- **Ecological, 14 counties.** Results describe counties, not people. Correlation is not causation. County-years from the same county are not independent, so r and n are descriptive, not a significance test.
- **Pollen is not included.**

## Architecture

```
data/raw/ (EPA zips, GHCN .dly, PLACES csv, county geojson)
        |
   build_db.py   filter, point-in-polygon, daily -> county-year aggregation
        |
data/climate_health.duckdb
  dim_county, fact_aqi_daily, fact_temp_daily,
  fact_exposure_county_year, fact_outcome_county_year,
  v_county_year, meta_grain
        |
   app.py (Streamlit, 4 tabs) ---- nlsql.py
                                     |
        question -> LLM (schema + meta_grain + rules in prompt)
                 -> guard() -> read-only DuckDB -> table
        no API key -> match question to an example query -> same guard and executor

   evals/  tasks.yaml (40 questions) -> run_question() -> grade result rows -> report.md
```

`build_db.py` makes no network calls and overwrites the database each run. `scripts/fetch_data.sh` documents how the raw files were downloaded (EPA, NOAA, CDC Socrata, plotly/datasets). I have not re-run it end to end.

**The guard** (`nlsql.guard`) is a regex check, not a SQL parser, so it is one layer among several:

- SELECT or WITH only, exactly one statement, comments stripped
- forbidden keywords: insert, update, delete, drop, alter, create, attach, detach, copy, export, import, install, load, pragma, call, set, truncate, replace, merge, grant, vacuum, checkpoint, glob, httpfs
- blocked: `read_*`, `duckdb_*`, `pg_*` and `sqlite_*` functions, `information_schema`, file paths after FROM or JOIN, and table functions
- tables after FROM and JOIN must be in the allowlist of the seven objects above (CTE names are allowed)
- results are wrapped in `SELECT * FROM (...) LIMIT 500`
- 10 second timeout, after which the query is interrupted
- the database connection is read-only with `enable_external_access` set to false

If the SQL fails, the LLM gets the error back once and retries. If the question is outside the data (ED visits, deaths, children, other states, forecasts, causes), the model replies `CANNOT_ANSWER` and the app says so instead of running a query. Without an API key, the app shows only the example-question buttons and no free-text box, so it never invents SQL. The library function `nlsql.run_question` still matches free text to the example questions by token overlap and fuzzy matching.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The built `data/climate_health.duckdb` and `data/ma_counties.geojson` are committed, so the app runs without downloading anything. To rebuild from scratch:

```bash
bash scripts/fetch_data.sh   # downloads into data/raw/
python build_db.py           # prints row counts and coverage gaps
```

Free-text questions are optional and need an LLM key. Install the extra packages and set one of these before launching:

```bash
pip install -r requirements-llm.txt
export ANTHROPIC_API_KEY=...   # used first if set (default model claude-haiku-4-5)
export OPENAI_API_KEY=...      # otherwise (default model gpt-4o-mini)
export NL_MODEL=...            # optional model override for either provider
```

With no key, the app answers the built-in example questions only. Tests run against the real database and need no key:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Evals

`evals/` measures how well the LLM path answers: 40 questions (30 with a reference SQL answer, 10 it must refuse), graded by comparing result rows, run several times per question to report pass@k and pass^k, refusal rates, how often the retry rescues a failed first attempt, latency and cost. See [evals/README.md](evals/README.md).

```bash
python evals/run_evals.py --provider reference                     # suite is sound, no key
python evals/run_evals.py --provider anthropic --trials 5          # real model
```

## Example questions

These are the built-in example questions, each with hand-written SQL:

1. Which counties had the most days with AQI above 100 in 2023?
2. Top 5 counties by hot days (TMAX >= 90F) in 2022
3. Average age-adjusted adult asthma prevalence by county in 2023, highest first
4. Is there a relationship between hot days and COPD prevalence?
5. How did median AQI change in Suffolk county from 2018 to 2024?
6. Which county-years had the worst 30-day rolling AQI peaks?
7. Which counties have no AQI monitoring data?
8. Which data tables are county-day vs county-year?
9. Which counties have the highest COPD prevalence in 2023?
10. How many temperature stations does each county have?

## What I would add next

- ED visit rates from the CDC Environmental Public Health Tracking API, using an API token to get past the rate limit
- Pollen data
- A heat index (temperature with humidity) in place of plain TMAX
- Census tract level, using PLACES tract data, to reduce the ecological averaging

## Deploy on Streamlit Community Cloud

1. Create a new app from the GitHub repo `Paritosh25102000/climate-health-explorer`.
2. Branch: `main`. Main file path: `app.py`.
3. In advanced settings, choose Python 3.13.
4. No secrets are needed.

The public build has no LLM key, so the Ask the data tab answers the built-in example questions only. `requirements.txt` holds only what the app needs. For local free-text questions, install `requirements-llm.txt` and set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (see How to run).

## Author

Paritosh Raikar
