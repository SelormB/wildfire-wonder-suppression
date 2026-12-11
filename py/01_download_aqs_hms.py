#!/usr/bin/env python3
"""
Download exposure inputs for the wildfire project (public, no login):

  1. EPA AQS daily PM2.5 (pre-generated files)
       88101 = FRM/FEM regulatory PM2.5
       88502 = non-FRM PM2.5 (more sites, incl. rural)
     -> filtered to Colorado, Utah and neighbouring states (spatial buffer)
  2. NOAA HMS daily smoke-plume shapefiles (kept raw; subset later)

Usage (test one year first):
  python 01_download_aqs_hms.py --what aqs --years 2020 2020
  python 01_download_aqs_hms.py --what hms --years 2020 2020
Full:
  python 01_download_aqs_hms.py --what both --years 2006 2025

Skips files already downloaded; failures are written to download_failures.txt.
"""
import argparse, datetime as dt, io, os, sys, time, zipfile
import requests
import pandas as pd

AQS_URL = "https://aqs.epa.gov/aqsweb/airdata/daily_{param}_{year}.zip"
HMS_URL = ("https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Smoke_Polygons/"
           "Shapefile/{y:04d}/{m:02d}/hms_smoke{y:04d}{m:02d}{d:02d}.zip")
# CO, UT + neighbours (AZ, ID, NV, NM, WY, NE, KS, OK) for a spatial buffer
STATES = {8: "CO", 49: "UT", 4: "AZ", 16: "ID", 32: "NV", 35: "NM",
          56: "WY", 31: "NE", 20: "KS", 40: "OK"}


def get(url, tries=4, timeout=120):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"failed after {tries} tries: {url}")


def aqs(years, out, fails):
    os.makedirs(out, exist_ok=True)
    for y in years:
        for param in ("88101", "88502"):
            dest = os.path.join(out, f"aqs_{param}_{y}_CO_UT_buffer.csv.gz")
            if os.path.exists(dest):
                print("skip", dest); continue
            url = AQS_URL.format(param=param, year=y)
            try:
                raw = get(url)
                if raw is None:
                    print("not found", url); fails.write(f"404 {url}\n"); continue
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    name = z.namelist()[0]
                    df = pd.read_csv(z.open(name), low_memory=False)
                df["State Code"] = pd.to_numeric(df["State Code"], errors="coerce")
                df = df[df["State Code"].isin(STATES)]
                df.to_csv(dest, index=False, compression="gzip")
                print(f"AQS {param} {y}: {len(df):,} rows, "
                      f"{df[['State Code','County Code','Site Num']].drop_duplicates().shape[0]} sites -> {dest}")
            except Exception as e:
                print("FAIL", url, e); fails.write(f"FAIL {url} {e}\n")


def hms(years, out, fails):
    for y in years:
        d0, d1 = dt.date(y, 1, 1), min(dt.date(y, 12, 31), dt.date.today())
        ydir = os.path.join(out, str(y)); os.makedirs(ydir, exist_ok=True)
        n_ok = n_miss = 0
        d = d0
        while d <= d1:
            dest = os.path.join(ydir, f"hms_smoke{d:%Y%m%d}.zip")
            if not os.path.exists(dest):
                url = HMS_URL.format(y=d.year, m=d.month, d=d.day)
                try:
                    raw = get(url, timeout=60)
                    if raw is None:
                        n_miss += 1; fails.write(f"404 {url}\n")
                    else:
                        open(dest, "wb").write(raw); n_ok += 1
                except Exception as e:
                    n_miss += 1; fails.write(f"FAIL {url} {e}\n")
            d += dt.timedelta(days=1)
        print(f"HMS {y}: downloaded {n_ok}, missing {n_miss}, files now {len(os.listdir(ydir))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["aqs", "hms", "both"], default="both")
    ap.add_argument("--years", nargs=2, type=int, default=[2006, 2025])
    ap.add_argument("--raw", default=os.path.expandvars("/scratch/alpine/$USER/wildfire/raw"))
    a = ap.parse_args()
    years = range(a.years[0], a.years[1] + 1)
    os.makedirs(a.raw, exist_ok=True)
    with open(os.path.join(a.raw, "download_failures.txt"), "a") as fails:
        if a.what in ("aqs", "both"):
            aqs(years, os.path.join(a.raw, "aqs"), fails)
        if a.what in ("hms", "both"):
            hms(years, os.path.join(a.raw, "hms"), fails)
    print("DONE downloads")


if __name__ == "__main__":
    sys.exit(main())
