"""Read CDC WONDER county-month and county-year respiratory-death exports (final 1999-2020, provisional 2021+).

WONDER hides death counts of 1-9 ("Suppressed"). For the EM we keep, for every county-year:
  the shown monthly counts, which months are suppressed (each then known to be 1..9), and the annual total
  (shown -> the hidden months must add up to annual - shown; suppressed -> the year's total is 1..9).
Terms of use: counts of 9 or fewer, and rates built on them, are never written out by this code.
"""
import glob, os
import numpy as np
import pandas as pd


def _read(f):
    d = pd.read_csv(f, sep="\t", dtype=str, quotechar='"')
    if "Notes" in d.columns:
        d = d[d["Notes"].isna() | (d["Notes"].str.strip() == "")]          # drop the notes footer
    code = [c for c in d.columns if c.endswith("County Code") or c.endswith("Code") and "County" in c][0]
    d = d.rename(columns={code: "fips"})
    d = d[d.fips.notna() & d.fips.str.fullmatch(r"\d{5}")]
    return d


def load_wonder(folder):
    mon = pd.concat([_read(f) for f in sorted(glob.glob(os.path.join(folder, "*county_month*.txt")))])
    yr = pd.concat([_read(f) for f in sorted(glob.glob(os.path.join(folder, "*county_year*.txt")))])
    mon = mon.assign(year=mon["Month Code"].str[:4].astype(int), month=mon["Month Code"].str[5:7].astype(int))
    mon["status"] = np.where(mon.Deaths == "Suppressed", "supp", np.where(mon.Deaths == "Missing", "missing", "shown"))
    mon["deaths"] = pd.to_numeric(mon.Deaths, errors="coerce")
    yr = yr.assign(year=yr["Year Code"].astype(int))
    yr["annual_status"] = np.where(yr.Deaths == "Suppressed", "supp", np.where(yr.Deaths == "Missing", "missing", "shown"))
    yr["annual"] = pd.to_numeric(yr.Deaths, errors="coerce")
    yr["pop"] = pd.to_numeric(yr.Population, errors="coerce")
    mon = mon[["fips", "year", "month", "status", "deaths"]].drop_duplicates(["fips", "year", "month"])
    yr = yr[["fips", "year", "annual_status", "annual", "pop"]].drop_duplicates(["fips", "year"])
    return mon.merge(yr, on=["fips", "year"], how="left").sort_values(["fips", "year", "month"]).reset_index(drop=True)


def constraints(panel):
    """Per county-year: allowed range [lo, hi] for the SUM of the suppressed months.
    Rows with status 'missing' void the annual constraint for that county-year (then each month is only 1..9)."""
    g = panel.groupby(["fips", "year"])
    out = g.agg(k=("status", lambda s: int((s == "supp").sum())),
                nmiss=("status", lambda s: int((s == "missing").sum())),
                shown=("deaths", lambda s: float(np.nansum(s))),
                annual_status=("annual_status", "first"), annual=("annual", "first"),
                nmonths=("month", "size")).reset_index()
    lo = out.k.astype(float); hi = 9.0 * out.k
    exact = (out.annual_status == "shown") & (out.nmiss == 0) & (out.nmonths == 12)
    rem = out.annual - out.shown
    ok_exact = exact & (rem >= out.k) & (rem <= 9 * out.k)
    lo = np.where(ok_exact, rem, lo); hi = np.where(ok_exact, rem, hi)
    sup = (out.annual_status == "supp") & (out.nmiss == 0) & (out.nmonths == 12)
    hi = np.where(sup, np.minimum(hi, 9 - out.shown), hi)
    lo = np.where(sup, np.maximum(lo, 1 - out.shown), lo)
    out["lo"] = lo.astype(int); out["hi"] = hi.astype(int)
    out["kind"] = np.where(ok_exact, "exact sum", np.where(sup, "total 1-9", "months 1-9 only"))
    out.loc[exact & ~ok_exact & (out.k > 0), "kind"] = "inconsistent annual (months 1-9 only)"
    out.loc[out.k == 0, "kind"] = "nothing hidden"
    return out
