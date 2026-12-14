#!/bin/sh
set -e
[ -f data/raw.csv ] || ./fetch.sh
python3 src/prep.py
python3 src/clock.py
python3 src/repeat.py
python3 -m pytest -q tests
