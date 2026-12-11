"""Assemble the county-month panel: WONDER deaths (with hidden cells), population, and smoke exposure."""
import os
import numpy as np
import pandas as pd
from wonder_io import load_wonder, constraints
from health_core import Groups

ROOT = os.environ.get("WILDFIRE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DER = os.path.join(ROOT, "data", "derived"); RAW = os.path.join(ROOT, "data", "raw")
Y0, Y1 = 2006, 2025


def load_exposure():
    """Point estimate (county x month) and ensemble [B, county, month] from step 4."""
    d = pd.read_parquet(os.path.join(DER, "county_day_smoke.parquet"))
    d["ym"] = pd.to_datetime(d.date).dt.to_period("M").astype(str)
    pt = d.groupby(["fips", "ym"]).smoke_pm.mean().rename("smoke").reset_index()
    z = np.load(os.path.join(DER, "county_month_ensemble.npz"), allow_pickle=True)
    return pt, z["smoke"], [str(f) for f in z["fips"]], [str(m) for m in z["months"]]


def rcs(x, knots):
    """Restricted cubic spline basis (Harrell): linear term plus len(knots) - 2 nonlinear terms."""
    k = np.asarray(knots, float); t = k[-1] - k[-2]; s = (k[-1] - k[0]) ** 2
    pos = lambda u: np.maximum(u, 0) ** 3
    cols = [x]
    for j in range(len(k) - 2):
        cols.append((pos(x - k[j]) - pos(x - k[-2]) * (k[-1] - k[j]) / t + pos(x - k[-1]) * (k[-2] - k[j]) / t) / s)
    return cols


def temperature_columns(p):
    """Same-month county mean temperature as a 4-knot restricted cubic spline, plus previous-month temperature."""
    t = pd.read_csv(os.path.join(DER, "county_month_temp.csv"), dtype={"fips": str})
    s = pd.Series(t.tmean_f.values, index=pd.MultiIndex.from_frame(t[["fips", "ym"]]))
    cur = s.reindex(pd.MultiIndex.from_arrays([p.fips, p.ym])).values
    prev = (pd.to_datetime(p.ym) - pd.DateOffset(months=1)).dt.strftime("%Y-%m")
    lag = s.reindex(pd.MultiIndex.from_arrays([p.fips, prev])).values
    miss = np.isnan(cur).sum()
    if miss > 0.01 * len(cur):
        raise SystemExit(f"{miss} county-months lack temperature; check county_month_temp.csv")
    cur = np.where(np.isnan(cur), np.nanmean(cur), cur); lag = np.where(np.isnan(lag), cur, lag)
    knots = np.quantile(cur, [0.05, 0.35, 0.65, 0.95])
    return rcs(cur, knots) + [lag]


class Panel:
    def __init__(self, wonder_dir, exposure_point):
        p = load_wonder(wonder_dir)
        p = p[(p.year >= Y0) & (p.year <= Y1)].reset_index(drop=True)
        p["ym"] = p.year.astype(str) + "-" + p.month.astype(str).str.zfill(2)
        p = p.merge(exposure_point, on=["fips", "ym"], how="left")
        if p.smoke.isna().any():
            raise SystemExit(f"{int(p.smoke.isna().sum())} county-months have no exposure; check fips/months")
        self.df = p
        self.fips = sorted(p.fips.unique()); fi = {f: i for i, f in enumerate(self.fips)}
        self.cluster = p.fips.map(fi).values
        self.months = sorted(p.ym.unique()); self.mi = {m: i for i, m in enumerate(self.months)}
        c = constraints(p); self.cons = c
        key = pd.MultiIndex.from_frame(p[["fips", "year"]]); ck = pd.MultiIndex.from_frame(c[["fips", "year"]])
        gid = ck.get_indexer(key)
        self.hidden = (p.status != "shown").values
        self.yobs = p.deaths.fillna(0).values.astype(float)
        self.G = Groups(gid, self.hidden, c.lo.values, c.hi.values)
        self.G_interval = Groups(gid, self.hidden, np.where(c.k > 0, c.k, 0), 9 * c.k.values)  # ignores annual totals
        self.off = np.log(p["pop"].values / 12.0)
        # fixed effects: intercept, county, state x calendar month, year
        cols = [np.ones(len(p))]
        cols += [(self.cluster == i).astype(float) for i in range(1, len(self.fips))]
        st = p.fips.str[:2].values
        for s in sorted(set(st)):
            for m in range(2, 13):
                cols.append(((st == s) & (p.month.values == m)).astype(float))
        for y in range(Y0 + 1, Y1 + 1):
            cols.append((p.year.values == y).astype(float))
        self.temp = os.environ.get("WF_TEMP") == "1"
        if self.temp:
            cols += temperature_columns(p)
        self.F = np.column_stack(cols)
        self.set_exposure(p.smoke.values)

    def lagged(self, smoke):
        """Same-month and previous-month smoke (January 2006 uses its own month for the lag)."""
        p = self.df
        s = pd.Series(smoke, index=pd.MultiIndex.from_arrays([p.fips, p.ym]))
        prev = (pd.to_datetime(p.ym) - pd.DateOffset(months=1)).dt.strftime("%Y-%m")
        lag = s.reindex(pd.MultiIndex.from_arrays([p.fips, prev])).values
        lag = np.where(np.isnan(lag), smoke, lag)
        return np.column_stack([smoke, lag])

    def set_exposure(self, smoke):
        self.E = self.lagged(np.asarray(smoke, float))
        self.X = np.column_stack([self.E, self.F])          # beta[0] = same month, beta[1] = previous month

    def exposure_from_ensemble(self, ens, efips, emonths, b):
        fi = {f: i for i, f in enumerate(efips)}; mi = {m: i for i, m in enumerate(emonths)}
        ci = self.df.fips.map(fi).values; ti = self.df.ym.map(mi).values
        return ens[b][ci, ti]
