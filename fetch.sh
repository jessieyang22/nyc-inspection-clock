#!/bin/sh
# NYC DOHMH Restaurant Inspection Results, NYC Open Data dataset 43nn-pn8j (one row per violation).
mkdir -p data
curl -sS -o data/raw.csv "https://data.cityofnewyork.us/resource/43nn-pn8j.csv?\$limit=500000"
wc -l data/raw.csv
