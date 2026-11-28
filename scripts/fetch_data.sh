#!/usr/bin/env bash
# Reproduces the downloads in data/raw/. build_db.py does not download anything.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
mkdir -p "$RAW/ghcnd"

# EPA AirData daily AQI by county, 2018-2024 (https://aqs.epa.gov/aqsweb/airdata/download_files.html)
curl -fL -o "$RAW/daily_aqi_by_county_2018.zip" https://aqs.epa.gov/aqsweb/airdata/daily_aqi_by_county_2018.zip
for y in 2019 2020 2021 2022 2023 2024; do
  curl -fL -o "$RAW/aqi_$y.zip" "https://aqs.epa.gov/aqsweb/airdata/daily_aqi_by_county_$y.zip"
done

# NOAA GHCN-Daily station inventory and per-station files (stations listed in data/raw/ma_tmax_stations.csv)
curl -fL -o "$RAW/ghcnd-stations.txt" https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt
tail -n +2 "$RAW/ma_tmax_stations.csv" | cut -d, -f1 | while read -r id; do
  curl -fL -o "$RAW/ghcnd/$id.dly" "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/$id.dly"
done

# US county polygons keyed by 5-digit FIPS
curl -fL -o "$RAW/counties.geojson" https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json

# CDC PLACES county data (Socrata, MA, asthma and COPD). Release year -> dataset id.
places() {
  curl -fL -G -o "$RAW/places_county_rel$1.csv" "https://data.cdc.gov/resource/$2.csv" \
    --data-urlencode "stateabbr=MA" \
    --data-urlencode "\$where=measureid in('CASTHMA','COPD')" \
    --data-urlencode "\$limit=50000"
}
places 2020 dv4u-3x3q
places 2021 pqpp-u99h
places 2022 duw2-7jbt
places 2023 h3ej-a9ec
places 2024 fu4u-a9bh
places 2025 swc5-untb
