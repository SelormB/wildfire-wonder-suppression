#!/usr/bin/env python3
"""Wildfire step 7a: county monthly mean temperature from NOAA NCEI nClimDiv (public), Colorado and Utah.

Source: https://www.ncei.noaa.gov/pub/data/cirs/climdiv/  file climdiv-tmpccy-v1.0.0-YYYYMMDD
Each line: NCEI state code (2) + county FIPS (3) + element 02 (2) + year (4), then 12 monthly means (deg F),
-99.99 = missing. NCEI state codes are not FIPS: Colorado = 05 (FIPS 08), Utah = 42 (FIPS 49).
Writes data/derived/county_month_temp.csv with fips, ym, tmean_f."""
import os, re, urllib.request
import numpy as np, pandas as pd

ROOT = os.environ.get("WILDFIRE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
URL = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/"
NCEI_TO_FIPS = {"05": "08", "42": "49"}
raw = os.path.join(ROOT, "data", "raw", "noaa"); os.makedirs(raw, exist_ok=True)
listing = urllib.request.urlopen(URL, timeout=120).read().decode()
names = sorted(set(re.findall(r"climdiv-tmpccy-v[0-9.]+-\d{8}", listing)))
if not names:
    raise SystemExit("county temperature file not found in the NCEI listing")
fn = names[-1]; dst = os.path.join(raw, fn)
if not os.path.exists(dst):
    urllib.request.urlretrieve(URL + fn, dst)
print("using", fn, flush=True)
rows = []
for line in open(dst):
    st, cty, el, yr = line[0:2], line[2:5], line[5:7], int(line[7:11])
    if st not in NCEI_TO_FIPS or el != "02" or yr < 2005:
        continue
    vals = [float(v) for v in line[11:].split()]
    for m, v in enumerate(vals[:12], 1):
        if v > -99:
            rows.append((NCEI_TO_FIPS[st] + cty, f"{yr}-{m:02d}", v))
d = pd.DataFrame(rows, columns=["fips", "ym", "tmean_f"])
out = os.path.join(ROOT, "data", "derived", "county_month_temp.csv"); d.to_csv(out, index=False)
print(f"{len(d):,} county-months, {d.fips.nunique()} counties, {d.ym.min()} to {d.ym.max()} -> {out}", flush=True)
