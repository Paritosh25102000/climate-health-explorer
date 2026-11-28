"""Build data/climate_health.duckdb from the files in data/raw/ (see scripts/fetch_data.sh)."""
import csv, glob, json, os, zipfile
from datetime import date
import duckdb
import pandas as pd
from shapely.geometry import Point, shape

RAW, OUT = "data/raw", "data/climate_health.duckdb"
YEARS = range(2018, 2025)

# ---- PLACES: county names/FIPS, outcomes ----
places = []
for rel in range(2020, 2026):
    df = pd.read_csv(f"{RAW}/places_county_rel{rel}.csv", dtype=str)
    df["release"] = rel
    places.append(df)
places = pd.concat(places)
name_to_fips = (places.dropna(subset=["locationid"]).drop_duplicates("locationname")
                .set_index("locationname")["locationid"].to_dict())  # rel2020 has no locationid
places["fips"] = places["locationname"].map(name_to_fips)
assert places["fips"].notna().all()
for c in ["data_value", "low_confidence_limit", "high_confidence_limit", "totalpopulation"]:
    places[c] = pd.to_numeric(places[c])
places["year"] = places["year"].astype(int)
latest = places[places.release == places.release.max()]
pop = latest.drop_duplicates("fips").set_index("fips")["totalpopulation"]
fips_name = {v: k for k, v in name_to_fips.items()}

# ---- counties geojson (MA only) ----
gj = json.load(open(f"{RAW}/counties.geojson"))
feats = [f for f in gj["features"] if f["id"].startswith("25")]
for f in feats:
    f["properties"] = {"fips": f["id"], "county_name": fips_name[f["id"]]}
json.dump({"type": "FeatureCollection", "features": feats}, open("data/ma_counties.geojson", "w"))
polys = [(f["id"], shape(f["geometry"])) for f in feats]

# ---- AQI ----
frames = []
for z in sorted(glob.glob(f"{RAW}/*aqi*.zip")):
    with zipfile.ZipFile(z) as zf:
        df = pd.read_csv(zf.open(zf.namelist()[0]))
    frames.append(df[df["State Name"] == "Massachusetts"])
aqi = pd.concat(frames)
aqi = pd.DataFrame({
    "fips": aqi["State Code"].astype(str).str.zfill(2) + aqi["County Code"].astype(str).str.zfill(3),
    "date": pd.to_datetime(aqi["Date"]), "aqi": aqi["AQI"], "category": aqi["Category"],
    "defining_parameter": aqi["Defining Parameter"], "n_sites": aqi["Number of Sites Reporting"]})
aqi = aqi[aqi.date.dt.year.isin(YEARS)]
assert not aqi.duplicated(["fips", "date"]).any()

# ---- GHCN-Daily TMAX ----
rows = []
for s in csv.DictReader(open(f"{RAW}/ma_tmax_stations.csv")):
    pt = Point(float(s["lon"]), float(s["lat"]))
    fips = next((k for k, p in polys if p.covers(pt)), None)
    if fips is None:
        print("dropping station outside MA counties:", s["id"], s["name"])
        continue
    for line in open(f"{RAW}/ghcnd/{s['id']}.dly"):
        year, month = int(line[11:15]), int(line[15:17])
        if line[17:21] != "TMAX" or year not in YEARS:
            continue
        for d in range(31):
            blk = line[21 + 8 * d: 29 + 8 * d]
            val = int(blk[:5])
            if val == -9999 or blk[6] != " ":  # missing, or any quality flag
                continue
            try:
                dt = date(year, month, d + 1)
            except ValueError:
                continue
            rows.append((s["id"], fips, dt, val / 10))
st = pd.DataFrame(rows, columns=["station", "fips", "date", "tmax_c"])
temp = st.groupby(["fips", "date"]).agg(tmax_c=("tmax_c", "mean"), n_stations=("station", "nunique")).reset_index()
temp["tmax_f"] = temp.tmax_c * 9 / 5 + 32
n_st = st.groupby("fips")["station"].nunique()

# ---- write DB ----
if os.path.exists(OUT):
    os.remove(OUT)
con = duckdb.connect(OUT)
cdim = pd.DataFrame({"fips": [f for f, _ in polys]})
cdim["county_name"] = cdim.fips.map(fips_name)
cdim["population"] = cdim.fips.map(pop).astype("Int64")
cdim["n_stations"] = cdim.fips.map(n_st).fillna(0).astype(int)
con.register("cdim", cdim); con.register("aqi", aqi); con.register("temp", temp)
con.execute("CREATE TABLE dim_county AS SELECT * FROM cdim ORDER BY fips")
con.execute("""CREATE TABLE fact_aqi_daily AS
  SELECT fips, CAST(date AS DATE) AS date, CAST(aqi AS INTEGER) AS aqi, category, defining_parameter,
         CAST(n_sites AS INTEGER) AS n_sites FROM aqi ORDER BY fips, date""")
con.execute("""CREATE TABLE fact_temp_daily AS
  SELECT fips, CAST(date AS DATE) AS date, ROUND(tmax_c, 2) AS tmax_c, ROUND(tmax_f, 2) AS tmax_f,
         CAST(n_stations AS INTEGER) AS n_stations FROM temp ORDER BY fips, date""")
con.execute(f"""CREATE TABLE fact_exposure_county_year AS
  WITH grid AS (SELECT c.fips, y.year FROM dim_county c, (SELECT unnest(range({YEARS[0]}, {YEARS[-1] + 1})) AS year) y),
  a AS (SELECT fips, year(date) AS year, count(*) AS n, count(*) FILTER (aqi > 100) AS o100,
               count(*) FILTER (aqi > 150) AS o150, median(aqi) AS med, quantile_cont(aqi, 0.9) AS p90
        FROM fact_aqi_daily GROUP BY ALL),
  t AS (SELECT fips, year(date) AS year, count(*) AS n, count(*) FILTER (tmax_f >= 90) AS hot,
               quantile_cont(tmax_f, 0.95) AS p95 FROM fact_temp_daily GROUP BY ALL)
  SELECT g.fips, g.year,
         coalesce(a.n, 0) AS aqi_days_observed, a.o100 AS days_aqi_over_100, a.o150 AS days_aqi_over_150,
         ROUND(100.0 * a.o100 / a.n, 2) AS pct_days_aqi_over_100, a.med AS median_aqi, ROUND(a.p90, 1) AS p90_aqi,
         coalesce(t.n, 0) AS tmax_days_observed, t.hot AS hot_days_90f, ROUND(t.p95, 2) AS tmax_f_p95
  FROM grid g LEFT JOIN a USING (fips, year) LEFT JOIN t USING (fips, year) ORDER BY fips, year""")
con.execute("UPDATE fact_exposure_county_year SET tmax_days_observed = NULL WHERE tmax_days_observed = 0")  # no station data
out = places[["fips", "year", "measureid", "measure", "data_value_type", "data_value",
              "low_confidence_limit", "high_confidence_limit"]]
out.columns = ["fips", "year", "measure_id", "measure_label", "value_type", "value_pct", "ci_low", "ci_high"]
con.register("outc", out)
con.execute("CREATE TABLE fact_outcome_county_year AS SELECT * FROM outc ORDER BY fips, year, measure_id, value_type")
con.execute("""CREATE VIEW v_county_year AS
  SELECT e.fips, c.county_name, e.year, e.aqi_days_observed, e.days_aqi_over_100, e.days_aqi_over_150,
         e.pct_days_aqi_over_100, e.median_aqi, e.p90_aqi, e.tmax_days_observed, e.hot_days_90f, e.tmax_f_p95,
         o.measure_id, o.measure_label, o.value_type, o.value_pct, o.ci_low, o.ci_high
  FROM fact_exposure_county_year e JOIN dim_county c USING (fips)
  JOIN fact_outcome_county_year o ON o.fips = e.fips AND o.year = e.year""")

# ---- metadata ----
no_temp = con.sql("SELECT county_name FROM dim_county WHERE n_stations = 0 ORDER BY 1").fetchall()
no_temp = ", ".join(r[0] for r in no_temp) or "none"
no_aqi = con.sql("""SELECT county_name FROM dim_county WHERE fips NOT IN (SELECT fips FROM fact_aqi_daily)
                    ORDER BY 1""").fetchall()
no_aqi = ", ".join(r[0] for r in no_aqi) or "none"
EPA, GHCN, PL = ("EPA AirData daily_aqi_by_county", "NOAA NCEI GHCN-Daily (TMAX)", "CDC PLACES county data")
EPA_U = "https://aqs.epa.gov/aqsweb/airdata/download_files.html"
GHCN_U = "https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily"
PL_U = "https://www.cdc.gov/places/"
PLACES_CAV = ("MODEL-BASED small-area estimates of adult (18+) PREVALENCE from BRFSS, not ED visits or diagnoses counts. "
              "Each PLACES release uses a different model vintage, so year-over-year change is not a clean trend. "
              "Ecological county data: correlation, not causation.")
AQI_CAV = (f"Monitors are sparse and urban-biased; not every county has a monitor every day (see aqi_days_observed). "
           f"Counties with no AQI rows: {no_aqi}. Ecological data: correlation, not causation.")
TMP_CAV = (f"Station coverage is incomplete; counties with no temperature data: {no_temp}. County value is the mean "
           f"of reporting stations, so the station mix can change day to day. Rows with a quality flag are dropped.")
CY, CD = "county-year", "county-day"
meta = [
 ("dim_county", "table", "county", "none", "county", "MA counties with latest PLACES population and number of GHCN stations with TMAX data.", f"{PL}; {GHCN}", PL_U, "latest release", "Population is PLACES totalpopulation from the latest release (data year 2023)."),
 ("fact_aqi_daily", "table", CD, "day", "county", "Daily county AQI with category and defining pollutant.", EPA, EPA_U, "2018-2024", AQI_CAV),
 ("fact_temp_daily", "table", CD, "day", "county", "Daily county max temperature, mean of reporting GHCN stations.", GHCN, GHCN_U, "2018-2024", TMP_CAV),
 ("fact_exposure_county_year", "table", CY, "year", "county", "Yearly exposure summaries aggregated from the daily AQI and TMAX tables, one row per county and year.", f"{EPA}; {GHCN}", EPA_U, "2018-2024", "Temperature columns are NULL where a county-year has no station data; AQI event columns are NULL where there are no AQI days. " + AQI_CAV + " " + TMP_CAV),
 ("fact_outcome_county_year", "table", CY, "year", "county", "PLACES adult prevalence of current asthma (CASTHMA) and COPD, crude and age-adjusted, with 95% CI.", PL, PL_U, "2018-2023 (BRFSS data years)", PLACES_CAV),
 ("v_county_year", "view", CY, "year", "county", "Exposure joined to outcomes on fips and year; one row per county-year per measure and value_type. Both sides are county-year.", "derived", "", "2018-2023 (years with outcomes)", "Inherits the caveats of both sides. " + PLACES_CAV),
 ("aqi", "metric", CD, "day", "county", "Daily county Air Quality Index (fact_aqi_daily.aqi).", EPA, EPA_U, "2018-2024", AQI_CAV),
 ("tmax_f", "metric", CD, "day", "county", "Daily maximum temperature in deg F, mean across reporting stations (fact_temp_daily.tmax_f; tmax_c is the same in deg C).", GHCN, GHCN_U, "2018-2024", TMP_CAV),
 ("days_aqi_over_100", "metric", CY, "year", "county", "Days in the year with county AQI above 100 (unhealthy for sensitive groups or worse). Compare using pct_days_aqi_over_100 when aqi_days_observed differs.", EPA, EPA_U, "2018-2024", AQI_CAV),
 ("pct_days_aqi_over_100", "metric", CY, "year", "county", "Share of observed AQI days above 100, in percent.", EPA, EPA_U, "2018-2024", AQI_CAV),
 ("median_aqi", "metric", CY, "year", "county", "Median daily AQI over observed days in the year (p90_aqi is the 90th percentile).", EPA, EPA_U, "2018-2024", AQI_CAV),
 ("hot_days_90f", "metric", CY, "year", "county", "Days in the year with county mean TMAX of at least 90 deg F; counts only observed days (see tmax_days_observed). tmax_f_p95 is the 95th percentile of daily TMAX.", GHCN, GHCN_U, "2018-2024", TMP_CAV),
 ("value_pct", "metric", CY, "year", "county", "Adult prevalence in percent (fact_outcome_county_year.value_pct); ci_low and ci_high are the 95% confidence limits.", PL, PL_U, "2018-2023", PLACES_CAV),
]
con.execute("""CREATE TABLE meta_grain (object_name VARCHAR, object_type VARCHAR, grain VARCHAR, time_unit VARCHAR,
  geography VARCHAR, description VARCHAR, source VARCHAR, source_url VARCHAR, period VARCHAR, caveat VARCHAR)""")
con.executemany("INSERT INTO meta_grain VALUES (?,?,?,?,?,?,?,?,?,?)", meta)

# ---- summary ----
print("\nRow counts:")
for t in ["dim_county", "fact_aqi_daily", "fact_temp_daily", "fact_exposure_county_year", "fact_outcome_county_year", "v_county_year", "meta_grain"]:
    print(f"  {t}: {con.execute(f'SELECT count(*) FROM {t}').fetchall()[0][0]}")
print("Counties with no temperature data:", no_temp)
print("Counties with no AQI data:", no_aqi)
print("AQI dates:", con.execute("SELECT min(date), max(date) FROM fact_aqi_daily").fetchall()[0])
print("TMAX dates:", con.execute("SELECT min(date), max(date) FROM fact_temp_daily").fetchall()[0])
print("Outcome years:", con.execute("SELECT min(year), max(year) FROM fact_outcome_county_year").fetchall()[0])
print("County-years missing AQI:", con.sql("""SELECT c.county_name, e.year FROM fact_exposure_county_year e
      JOIN dim_county c USING (fips) WHERE aqi_days_observed = 0 ORDER BY 1, 2""").fetchall() or "none")
print("County-years missing TMAX:", con.execute("SELECT count(*) FROM fact_exposure_county_year WHERE tmax_days_observed IS NULL").fetchall()[0][0])
print("Low AQI coverage (<300 days):", con.sql("""SELECT c.county_name, e.year, e.aqi_days_observed FROM fact_exposure_county_year e
      JOIN dim_county c USING (fips) WHERE aqi_days_observed BETWEEN 1 AND 299 ORDER BY 1, 2""").fetchall() or "none")
con.close()
