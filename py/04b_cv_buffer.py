#!/usr/bin/env python3
"""
Wildfire step 4b: does the plume map help where monitors are sparse?

Leave-one-monitor-out CV at monitor sites favours monitor-only interpolation, because a held-out
monitor usually has a neighbour nearby. Rural counties do not. This script repeats the CV with a
buffer: for each held-out Colorado/Utah monitor, every monitor within R km is removed as well
(R = 0, 25, 50, 100, 200 km), both from the kernel correction and from the same-day plume-class
mean, so the prediction can only use what a monitor-free county would have.

Models compared at each R (identical held-out data):
  plume + monitors (fixed)   settings chosen in step 4 at R = 0 (honest: not re-tuned on the test)
  plume + monitors (best)    best grid setting at that R (optimistic; reported for reference)
  plume class only           same-day class mean, no monitor correction
  inverse distance           monitors only, 1/d^2, no plume information
Also: results at R = 0 broken down by the held-out monitor's distance to its nearest other monitor.
Outputs: results/04b_cv_buffer.csv, results/04b_cv_buffer.txt
"""
import importlib.util, os, time
import numpy as np
import pandas as pd
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ce", os.path.join(HERE, "04_county_ensemble.py"))
ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
say = ce.say

RADII = [0, 25, 50, 100, 200]
GRID = [(h, lam, eps) for h in [25, 50, 100, 250, 400] for lam in [0.0, 1.0, 2.0] for eps in [0.1, 1.0]]
NEAR_BINS = [(0, 25), (25, 50), (50, 100), (100, np.inf)]


def main():
    os.makedirs(ce.RES, exist_ok=True)
    sites, cty, days, X, Q, A, Hs, Hc = ce.load()
    D, S = X.shape
    Xs = Q * X
    g = np.array([Xs[(A > 0) & (Hs == j)].mean() if ((A > 0) & (Hs == j)).any() else 0.0 for j in range(6)],
                 np.float32)
    gj = jnp.asarray(g)
    dSS = ce.haversine(sites.lat.values, sites.lon.values, sites.lat.values, sites.lon.values)
    tgt = np.where(sites.state.isin([8, 49]).values)[0]
    T = len(tgt); ones = jnp.ones(S)
    dT = dSS[tgt]                                                         # [T, S]
    dnear = np.where(np.arange(S)[None] == tgt[:, None], np.inf, dT).min(1)
    month = pd.to_datetime(pd.Series(days)).dt.to_period("M")
    months = pd.Index(sorted(month.unique())); mi = months.get_indexer(month)
    Mn = len(months); Moh = np.eye(Mn, dtype=np.float32)[mi]
    chunks = [slice(t0, min(D, t0 + 64)) for t0 in range(0, D, 64)]
    say(f"{D:,} days, {S} monitors, {T} CO/UT held-out monitors")
    say("nearest other monitor (km): " + ", ".join(
        f"{lo:.0f}-{hi:.0f}: {((dnear >= lo) & (dnear < hi)).sum()}" for lo, hi in NEAR_BINS))

    # fixed settings from step 4 (R = 0 choice)
    cv0 = pd.read_csv(os.path.join(ce.RES, "04_cv.csv"))
    b0 = cv0[cv0.model == "plume + monitors"].sort_values("rmse_month").iloc[0]
    fixed = (float(b0.h_km), float(b0.lam), float(b0.eps))
    say(f"fixed setting from step 4: h={fixed[0]:.0f} km, lam={fixed[1]:.0f}, eps={fixed[2]}")

    def run(predfn):
        """Per-target accumulators -> (se_day [T], n_day [T], month error matrix [M,T], month counts [M,T])."""
        se = np.zeros(T); n = np.zeros(T); Pm = np.zeros((Mn, T)); Om = np.zeros((Mn, T)); Nm = np.zeros((Mn, T))
        for sl in chunks:
            p = np.asarray(predfn(sl)); obs = Xs[sl][:, tgt]; av = A[sl][:, tgt]
            se += ((p - obs) ** 2 * av).sum(0); n += av.sum(0)
            Pm += Moh[sl].T @ (p * av); Om += Moh[sl].T @ (obs * av); Nm += Moh[sl].T @ av
        return se, n, (Pm - Om) / np.maximum(Nm, 1), Nm

    def summarise(acc, keep):
        se, n, Em, Nm = acc
        ok = (Nm >= 10) & keep[None]
        return (np.sqrt(se[keep].sum() / max(n[keep].sum(), 1)),
                np.sqrt((Em ** 2)[ok].mean()) if ok.any() else np.nan, int(keep.sum()))

    rows, near_rows = [], []
    for R in RADII:
        E = (dT <= R) | (np.arange(S)[None] == tgt[:, None])             # excluded monitors per target [T,S]
        keep_t = (~E).any(1)
        t0 = time.time()

        def loo(sl):
            """Same-day class-mean contributions of the excluded monitors, matched to the target's class."""
            Ct = Hs[sl][:, tgt]; Cs = Hs[sl]; Av = A[sl]; Xv = Xs[sl]
            M = (Cs[:, None, :] == Ct[:, :, None]) & E[None] & (Av[:, None, :] > 0)
            return (jnp.asarray((M * Xv[:, None, :]).sum(-1), dtype=jnp.float32),
                    jnp.asarray(M.sum(-1), dtype=jnp.float32))
        LOO = {sl.start: loo(sl) for sl in chunks}

        def plume(h, lam, eps):
            Kt = jnp.asarray(np.where(E, 0.0, np.exp(-(dT / h) ** 2)).astype(np.float32))
            return lambda sl: ce.predict(Kt, jnp.asarray(Hs[sl][:, tgt]), jnp.asarray(Hs[sl]), jnp.asarray(A[sl]),
                                         jnp.asarray(Xs[sl]), ones, lam, eps, gj, *LOO[sl.start])

        res = {}
        res["plume + monitors (fixed)"] = run(plume(*fixed))
        best = None
        for h, lam, eps in GRID:
            acc = run(plume(h, lam, eps)); r = summarise(acc, keep_t)
            if best is None or r[1] < best[0][1]:
                best = (r, acc, (h, lam, eps))
        res["plume + monitors (best)"] = best[1]
        res["plume class only"] = run(plume(25.0, 0.0, 1e9))
        Kidw = jnp.asarray(np.where(E, 0.0, 1.0 / np.maximum(dT, 1.0) ** 2).astype(np.float32))
        res["inverse distance"] = run(lambda sl: ce.predict_idw(Kidw, jnp.asarray(A[sl]), jnp.asarray(Xs[sl])))
        for name, acc in res.items():
            rd, rm, nt = summarise(acc, keep_t)
            extra = f" (h={best[2][0]:.0f}, lam={best[2][1]:.0f}, eps={best[2][2]})" if "best" in name else ""
            rows.append(dict(buffer_km=R, model=name + extra, held_out=nt, rmse_day=rd, rmse_month=rm))
        if R == 0:
            for lo, hi in NEAR_BINS:
                kb = keep_t & (dnear >= lo) & (dnear < hi)
                for name in ["plume + monitors (fixed)", "plume class only", "inverse distance"]:
                    rd, rm, nt = summarise(res[name], kb)
                    near_rows.append(dict(nearest_km=f"{lo:.0f}-{hi:.0f}", model=name, held_out=nt,
                                          rmse_day=rd, rmse_month=rm))
        say(f"  buffer {R:3d} km done ({time.time() - t0:.0f}s)")

    cv = pd.DataFrame(rows); nb = pd.DataFrame(near_rows)
    cv.to_csv(os.path.join(ce.RES, "04b_cv_buffer.csv"), index=False)
    lines = ["Buffered leave-one-monitor-out CV (CO/UT monitors). RMSE in ug/m3 smoke PM2.5.",
             "Monitors within R km of the held-out monitor are removed from the kernel and the class mean.", "",
             cv.round(4).to_string(index=False), "",
             "Improvement of plume + monitors (fixed) over inverse distance, monthly RMSE:"]
    for R in RADII:
        s = cv[cv.buffer_km == R].set_index("model")
        f = s.loc["plume + monitors (fixed)", "rmse_month"]; i = s.loc["inverse distance", "rmse_month"]
        lines.append(f"  R = {R:3d} km: {100 * (i - f) / i:+.1f}%  (plume {f:.3f} vs IDW {i:.3f})")
    lines += ["", "R = 0, by distance from the held-out monitor to its nearest other monitor:",
              nb.round(4).to_string(index=False)]
    txt = "\n".join(lines); print(txt)
    open(os.path.join(ce.RES, "04b_cv_buffer.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
