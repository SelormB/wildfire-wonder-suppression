#!/usr/bin/env python3
"""
Wildfire step 2: monitor sites, county population centres, and daily HMS smoke-plume cover.

Inputs (from step 1 and the Census Bureau, public):
  data/raw/aqs/aqs_{88101,88502}_{year}_CO_UT_buffer.csv.gz   EPA AQS daily PM2.5
  data/raw/hms/{year}/hms_smoke{yyyymmdd}.zip                    NOAA HMS smoke polygons
  Census 2020 county centres of population (downloaded here if missing)
Outputs (data/derived/):
  sites.csv            one row per AQS site: site_id, lat, lon, state
  counties.csv         Colorado and Utah counties: fips, name, lat, lon (population-weighted centre), pop2020
  site_pm.parquet      site x day PM2.5 (ug/m3), averaged over instruments; exceptional-event days kept
  hms_points.parquet   point x day HMS class: 0 none, 1 light, 2 medium, 3 heavy, 4 smoke of unknown density
                       (points = sites and county centres)
"""
import argparse, glob, io, os, sys, time, zipfile, urllib.request
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = os.environ.get("WILDFIRE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW = os.path.join(ROOT, "data", "raw"); DER = os.path.join(ROOT, "data", "derived")
BBOX = (-121.0, 29.0, -98.0, 47.0)                      # lon/lat box around CO, UT and the buffer states
CENPOP = "https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO.txt"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ AQS
def load_aqs():
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "aqs", "aqs_*_CO_UT_buffer.csv.gz"))):
        d = pd.read_csv(f, low_memory=False)
        d["Event Type"] = d["Event Type"].fillna("None").astype(str)   # pandas reads the string "None" as missing
        d = d[d["Event Type"].isin(["None", "Included"])]          # keep smoke events; drop "Excluded" copies
        d["site_id"] = (d["State Code"].astype(int).astype(str).str.zfill(2) + "-" +
                        d["County Code"].astype(int).astype(str).str.zfill(3) + "-" +
                        d["Site Num"].astype(int).astype(str).str.zfill(4))
        d = d.drop_duplicates(["site_id", "POC", "Date Local", "Sample Duration", "Event Type"])
        rows.append(d[["site_id", "State Code", "Latitude", "Longitude", "Date Local", "Arithmetic Mean",
                       "Parameter Code"]])
    a = pd.concat(rows, ignore_index=True)
    a = a[a["Arithmetic Mean"].notna() & (a["Arithmetic Mean"] > -5)]
    sites = a.groupby("site_id").agg(lat=("Latitude", "first"), lon=("Longitude", "first"),
                                     state=("State Code", "first")).reset_index()
    pm = (a.groupby(["site_id", "Date Local"])["Arithmetic Mean"].mean().clip(lower=0).rename("pm")
          .reset_index().rename(columns={"Date Local": "date"}))
    return sites, pm


# ------------------------------------------------------------------ counties
def load_counties():
    f = os.path.join(RAW, "census", "CenPop2020_Mean_CO.txt")
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        urllib.request.urlretrieve(CENPOP, f)
    c = pd.read_csv(f, dtype=str, encoding="utf-8-sig"); c.columns = c.columns.str.strip().str.upper()
    c = c[c.STATEFP.isin(["08", "49"])]
    return pd.DataFrame({"fips": c.STATEFP + c.COUNTYFP, "name": c.COUNAME + ", " + c.STNAME,
                         "lat": c.LATITUDE, "lon": c.LONGITUDE, "pop2020": c.POPULATION})


# ------------------------------------------------------------------ HMS
DENS = {"light": 1, "medium": 2, "heavy": 3, "5": 1, "5.0": 1, "5.000": 1, "16": 2, "16.0": 2,
        "16.000": 2, "27": 3, "27.0": 3, "27.000": 3}


def hms_day(args):
    """One day's zip -> int8 vector of HMS class at each point (or None if the file is missing/bad)."""
    path, lon, lat = args
    import shapefile, warnings
    warnings.filterwarnings("ignore")
    from shapely.geometry import shape, Point, box
    from shapely.strtree import STRtree
    try:
        z = zipfile.ZipFile(path)
        names = z.namelist()
        shp = [n for n in names if n.lower().endswith(".shp")][0]
        stem = shp[:-4]
        r = shapefile.Reader(shp=io.BytesIO(z.read(shp)), dbf=io.BytesIO(z.read(stem + ".dbf")),
                             shx=io.BytesIO(z.read(stem + ".shx")) if stem + ".shx" in names else None)
        fields = [f[0].lower() for f in r.fields[1:]]
        di = fields.index("density") if "density" in fields else None
        region = box(*BBOX); geoms, cls = [], []
        for sr in r.iterShapeRecords():
            if not sr.shape.points:
                continue
            g = shape(sr.shape.__geo_interface__)
            if not g.is_valid:
                g = g.buffer(0)
            if not g.intersects(region):
                continue
            k = 4
            if di is not None:
                k = DENS.get(str(sr.record[di]).strip().lower(), 4)
            geoms.append(g); cls.append(k)
    except Exception:
        return None
    out = np.zeros(len(lon), np.int8)
    if not geoms:
        return out
    tree = STRtree(geoms)
    for i, (x, y) in enumerate(zip(lon, lat)):
        p = Point(x, y)
        for j in tree.query(p, predicate="intersects"):
            k = cls[j]
            # max density; class 4 (unknown density) only if nothing with a known density covers the point
            if out[i] == 0 or (k != 4 and (out[i] == 4 or k > out[i])):
                out[i] = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--years", nargs=2, type=int, default=[2006, 2025])
    a = ap.parse_args()
    os.makedirs(DER, exist_ok=True)
    say("reading AQS"); sites, pm = load_aqs()
    sites.to_csv(os.path.join(DER, "sites.csv"), index=False)
    pm.to_parquet(os.path.join(DER, "site_pm.parquet"), index=False)
    say(f"{len(sites)} sites, {len(pm):,} site-days")
    cty = load_counties(); cty.to_csv(os.path.join(DER, "counties.csv"), index=False)
    say(f"{len(cty)} counties (CO {int((cty.fips.str[:2]=='08').sum())}, UT {int((cty.fips.str[:2]=='49').sum())})")
    pts = pd.concat([pd.DataFrame({"point": "S:" + sites.site_id, "lon": sites.lon, "lat": sites.lat}),
                     pd.DataFrame({"point": "C:" + cty.fips, "lon": cty.lon, "lat": cty.lat})], ignore_index=True)
    days = pd.date_range(f"{a.years[0]}-01-01", f"{a.years[1]}-12-31")
    jobs = [(os.path.join(RAW, "hms", f"{d.year}", f"hms_smoke{d:%Y%m%d}.zip"), pts.lon.values, pts.lat.values)
            for d in days]
    t0 = time.time(); res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(hms_day, jobs, chunksize=16)):
            res.append(r)
            if (k + 1) % 1000 == 0:
                say(f"  {k+1:,}/{len(days):,} days ({time.time()-t0:.0f}s)")
    ok = np.array([r is not None for r in res])
    M = np.stack([r if r is not None else np.full(len(pts), -1, np.int8) for r in res])     # [days, points]
    out = pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), len(pts)),
                        "point": np.tile(pts.point.values, len(days)), "hms": M.ravel()})
    out.to_parquet(os.path.join(DER, "hms_points.parquet"), index=False)
    say(f"HMS: {ok.sum():,} of {len(days):,} days read; missing days coded -1; "
        f"share of site-days under any plume {np.mean(M[ok][:, :len(sites)] > 0):.3f}")
    for k, lab in [(1, "light"), (2, "medium"), (3, "heavy"), (4, "unknown density")]:
        say(f"  {lab:16s} {np.mean(M[ok] == k):.4f}")


if __name__ == "__main__":
    main()
