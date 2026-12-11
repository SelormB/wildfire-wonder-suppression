#!/usr/bin/env python3
"""
Wildfire step 4 (GPU, JAX): daily smoke PM2.5 for every Colorado and Utah county, including counties
without a monitor, with an ensemble that carries the uncertainty forward.

Prediction at a target point (county population centre, or a held-out monitor) on day t:
    smoke_hat = m_t(c) + sum_s w_s (x_st - m_t(c_s)) / (sum_s w_s + eps),   floored at 0
    w_s     = K(d_s / h) exp(-lam |c - c_s|) a_st,   K Gaussian in distance (km), bandwidth h
    m_t(c)  same-day mean smoke over monitors in the target's HMS plume class c, shrunk toward the
            all-days class mean with weight KSHR (the held-out monitor is removed in cross-validation)
    c       HMS class on a 0-3 scale (unknown density = 1.5, no file = 0.75); a_st = 1 if monitor s
            reported on day t; x_st = smoke PM2.5 at monitor s (EM)
So the plume map sets the level and nearby monitors correct it; eps controls how far they can pull.
Tuning: leave-one-monitor-out cross-validation over (h, lam, eps) for every Colorado/Utah monitor,
scored on monitor-month means (the scale of the health analysis); baselines: plume class only
(same-day class mean), and inverse-distance weighting of monitors without plume information.
Ensemble (B members): each member reweights monitors (Poisson(1) bootstrap) and draws each
monitor-day's surface-smoke state from its EM posterior.
Outputs: data/derived/county_day_smoke.parquet (point estimate), data/derived/county_month_ensemble.npz
[B, county, month], results/04_cv.csv, results/04_county_year_exceedance.csv, results/04_ensemble.txt
"""
import argparse, os, time
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

ROOT = os.environ.get("WILDFIRE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DER = os.path.join(ROOT, "data", "derived"); RES = os.path.join(ROOT, "results")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2[None] - lat1[:, None]) * p / 2) ** 2 + np.cos(lat1[:, None] * p) * np.cos(lat2[None] * p)
         * np.sin((lon2[None] - lon1[:, None]) * p / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def load():
    sm = pd.read_parquet(os.path.join(DER, "site_smoke.parquet"))
    sites = pd.read_csv(os.path.join(DER, "sites.csv"))
    cty = pd.read_csv(os.path.join(DER, "counties.csv"), dtype={"fips": str})
    hms = pd.read_parquet(os.path.join(DER, "hms_points.parquet"))
    sites = sites[sites.site_id.isin(sm.site_id.unique())].reset_index(drop=True)
    days = pd.Index(sorted(hms.date.unique()))
    si = {s: i for i, s in enumerate(sites.site_id)}
    D, S, C = len(days), len(sites), len(cty)
    X = np.zeros((D, S), np.float32); Q = np.zeros((D, S), np.float32); A = np.zeros((D, S), np.float32)
    di = days.get_indexer(sm.date); ii = sm.site_id.map(si).values
    ok = di >= 0
    X[di[ok], ii[ok]] = sm.excess.values[ok]; Q[di[ok], ii[ok]] = sm.q.values[ok]; A[di[ok], ii[ok]] = 1
    hs = hms[hms.point.str.startswith("S:")]; hc = hms[hms.point.str.startswith("C:")]
    Hs = np.full((D, S), 5, np.int32); Hc = np.full((D, C), 5, np.int32)          # class 5 = no HMS file
    j = hs.point.str[2:].map(si); m = j.notna().values
    Hs[days.get_indexer(hs.date[m]), j[m].astype(int).values] = hs.hms[m].map(CLS).values
    ci = {f: i for i, f in enumerate(cty.fips)}
    j = hc.point.str[2:].map(ci); m = j.notna().values
    Hc[days.get_indexer(hc.date[m]), j[m].astype(int).values] = hc.hms[m].map(CLS).values
    return sites, cty, days, X, Q, A, Hs, Hc


CLS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, -1: 5}       # HMS code -> class index
SCALE = jnp.array([0.0, 1.0, 2.0, 3.0, 1.5, 0.75])
KSHR = 5.0


@jax.jit
def predict(Kts, Ct, Cs, A, X, wsite, lam, eps, g, loo_x, loo_a):
    """Kts [P,S] kernel; Ct [T,P], Cs [T,S] class index; A, X [T,S]; wsite [S]; g [6] all-days class means;
    loo_x, loo_a [T,P]: the target's own value/availability to remove from its class mean (0 for counties)."""
    W = A * wsite[None]
    Oh = jax.nn.one_hot(Cs, 6)                                           # [T,S,6]
    sums = jnp.einsum("ts,tsk->tk", W * X, Oh); cnt = jnp.einsum("ts,tsk->tk", W, Oh)
    msite = (jnp.take_along_axis(sums, Cs, 1) + KSHR * g[Cs]) / (jnp.take_along_axis(cnt, Cs, 1) + KSHR)
    mt = ((jnp.take_along_axis(sums, Ct, 1) - loo_x + KSHR * g[Ct])
          / (jnp.take_along_axis(cnt, Ct, 1) - loo_a + KSHR))
    w = Kts[None] * jnp.exp(-lam * jnp.abs(SCALE[Ct][:, :, None] - SCALE[Cs][:, None, :])) * W[:, None, :]
    corr = (w * (X - msite)[:, None, :]).sum(-1) / (w.sum(-1) + eps)
    return jnp.maximum(mt + corr, 0.0)


@jax.jit
def predict_idw(Kts, A, X):
    w = Kts[None] * A[:, None, :]
    return (w * X[:, None, :]).sum(-1) / jnp.maximum(w.sum(-1), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--group", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=64); ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    say("devices:", jax.devices())
    sites, cty, days, X, Q, A, Hs, Hc = load()
    D, S, C = X.shape[0], X.shape[1], len(cty)
    Xs = Q * X                                                            # EM posterior-mean smoke
    g = np.array([Xs[(A > 0) & (Hs == j)].mean() if ((A > 0) & (Hs == j)).any() else 0.0 for j in range(6)],
                 np.float32)
    gj = jnp.asarray(g)
    say(f"{D:,} days, {S} monitors, {C} counties; monitor-days {int(A.sum()):,}")
    say("all-days mean smoke by HMS class (none, light, medium, heavy, unknown, no file): " + ", ".join(f"{v:.2f}" for v in g))
    dSS = haversine(sites.lat.values, sites.lon.values, sites.lat.values, sites.lon.values)
    dCS = haversine(cty.lat.values, cty.lon.values, sites.lat.values, sites.lon.values)
    tgt = np.where(sites.state.isin([8, 49]).values)[0]                   # CV targets: CO and UT monitors
    T = len(tgt); ones = jnp.ones(S)
    month = pd.to_datetime(pd.Series(days)).dt.to_period("M")
    months = pd.Index(sorted(month.unique())); mi = months.get_indexer(month)
    Mn = len(months); Moh = np.eye(Mn, dtype=np.float32)[mi]               # [D, M]
    chunks = [slice(t0, min(D, t0 + a.chunk)) for t0 in range(0, D, a.chunk)]

    def score(fn):
        """fn(slice) -> predictions [t, T] for the CV targets; returns daily and monitor-month RMSE."""
        se = 0.0; n = 0.0; Pm = np.zeros((Mn, T)); Om = np.zeros((Mn, T)); Nm = np.zeros((Mn, T))
        for sl in chunks:
            p = np.asarray(fn(sl)); obs = Xs[sl][:, tgt]; av = A[sl][:, tgt]
            se += float(((p - obs) ** 2 * av).sum()); n += float(av.sum())
            Pm += Moh[sl].T @ (p * av); Om += Moh[sl].T @ (obs * av); Nm += Moh[sl].T @ av
        ok = Nm >= 10
        return np.sqrt(se / n), np.sqrt((((Pm - Om) / np.maximum(Nm, 1)) ** 2)[ok].mean())

    def cv_fn(Kt, lam, eps):
        Kt = jnp.asarray(Kt)
        return lambda sl: predict(Kt, jnp.asarray(Hs[sl][:, tgt]), jnp.asarray(Hs[sl]), jnp.asarray(A[sl]),
                                  jnp.asarray(Xs[sl]), ones, lam, eps, gj,
                                  jnp.asarray(Xs[sl][:, tgt] * A[sl][:, tgt]), jnp.asarray(A[sl][:, tgt]))

    # ---------------- leave-one-monitor-out CV
    rows = []
    for h in [25, 50, 100, 150, 250, 400]:
        Kt = np.exp(-(dSS[tgt] / h) ** 2); Kt[np.arange(T), tgt] = 0.0          # hold the target out
        for lam in [0.0, 1.0, 2.0]:
            for eps in [0.1, 1.0]:
                rd, rm = score(cv_fn(Kt, lam, eps))
                rows.append(dict(model="plume + monitors", h_km=h, lam=lam, eps=eps, rmse_day=rd, rmse_month=rm))
                say(f"  CV h={h:3d} km lam={lam:.0f} eps={eps}: RMSE day {rd:.3f}, month {rm:.3f}")
    rd, rm = score(cv_fn(np.zeros((T, S)), 0.0, 1.0))
    rows.append(dict(model="plume class only", rmse_day=rd, rmse_month=rm))
    Kidw = 1.0 / np.maximum(dSS[tgt], 1.0) ** 2; Kidw[np.arange(T), tgt] = 0.0; Kj = jnp.asarray(Kidw)
    rd, rm = score(lambda sl: predict_idw(Kj, jnp.asarray(A[sl]), jnp.asarray(Xs[sl])))
    rows.append(dict(model="inverse-distance (monitors only)", rmse_day=rd, rmse_month=rm))
    cv = pd.DataFrame(rows); cv.to_csv(os.path.join(RES, "04_cv.csv"), index=False)
    for r in rows[-2:]:
        say(f"  baseline {r['model']}: RMSE day {r['rmse_day']:.3f}, month {r['rmse_month']:.3f}")
    best = cv[cv.model == "plume + monitors"].sort_values("rmse_month").iloc[0]
    h, lam, eps = float(best.h_km), float(best.lam), float(best.eps)
    if cv.loc[cv.model == "plume class only", "rmse_month"].iloc[0] < best.rmse_month:
        eps = 1e9                                                          # monitors do not help: plume class only
        say("plume class alone beats every kernel setting in CV; using it (monitor correction switched off)")
    say(f"chosen h = {h:.0f} km, lam = {lam:.0f}, eps = {eps:g}")

    # ---------------- point estimate, county x day
    Kc = jnp.asarray(np.exp(-(dCS / h) ** 2)); zc = jnp.zeros((a.chunk, C))
    P = np.zeros((D, C), np.float32)
    for sl in chunks:
        nt = sl.stop - sl.start
        P[sl] = np.asarray(predict(Kc, jnp.asarray(Hc[sl]), jnp.asarray(Hs[sl]), jnp.asarray(A[sl]),
                                   jnp.asarray(Xs[sl]), ones, lam, eps, gj, zc[:nt], zc[:nt]))
    pd.DataFrame({"date": np.repeat(days.values, C), "fips": np.tile(cty.fips.values, D),
                  "smoke_pm": P.ravel(), "hms_class": Hc.ravel()}).to_parquet(
        os.path.join(DER, "county_day_smoke.parquet"), index=False)

    # ---------------- ensemble on the GPU
    key = jax.random.PRNGKey(a.seed)
    Bm = np.zeros((a.B, C, Mn), np.float32); Ex = np.zeros((a.B, C, Mn), np.float32)

    def member(k, kday, Cs_c, A_c, X_c, Q_c, Ct, Mo, z):
        wsite = jax.random.poisson(k, 1.0, (S,)).astype(jnp.float32)     # same monitor weights all days
        Z = (jax.random.uniform(kday, Q_c.shape) < Q_c).astype(jnp.float32)
        p = predict(Kc, Ct, Cs_c, A_c, Z * X_c, wsite, lam, eps, gj, z, z)
        return Mo.T @ p, Mo.T @ (p >= 35.0).astype(jnp.float32)
    vm = jax.jit(jax.vmap(member, in_axes=(0, 0, None, None, None, None, None, None, None)))
    t_g = time.time()
    for g0 in range(0, a.B, a.group):
        nb = min(a.group, a.B - g0)
        kg = jax.random.split(jax.random.fold_in(key, g0), nb)
        acc = jnp.zeros((nb, Mn, C)); acc2 = jnp.zeros((nb, Mn, C))
        for sl in chunks:
            nt = sl.stop - sl.start
            kd = jax.vmap(lambda k: jax.random.fold_in(k, sl.start + 1))(kg)
            s1, s2 = vm(kg, kd, jnp.asarray(Hs[sl]), jnp.asarray(A[sl]), jnp.asarray(X[sl]), jnp.asarray(Q[sl]),
                        jnp.asarray(Hc[sl]), jnp.asarray(Moh[sl]), zc[:nt])
            acc = acc + s1; acc2 = acc2 + s2
        ndays = Moh.sum(0)[None, :, None]
        Bm[g0:g0 + nb] = np.transpose(np.asarray(acc) / ndays, (0, 2, 1))
        Ex[g0:g0 + nb] = np.transpose(np.asarray(acc2), (0, 2, 1))
        say(f"  ensemble members {g0 + nb}/{a.B} ({time.time() - t_g:.0f}s)")
    np.savez_compressed(os.path.join(DER, "county_month_ensemble.npz"), smoke=Bm, exceed35_days=Ex,
                        fips=cty.fips.values, months=months.astype(str).values)
    yrs = np.array([int(m[:4]) for m in months.astype(str)])
    rows = []
    for y in np.unique(yrs):
        e = Ex[:, :, yrs == y].sum(-1)                                     # [B, C] county-days >= 35 in year y
        for c in range(C):
            rows.append(dict(fips=cty.fips[c], name=cty.name[c], year=int(y), days_ge35_mean=e[:, c].mean(),
                             q05=np.percentile(e[:, c], 5), q95=np.percentile(e[:, c], 95)))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "04_county_year_exceedance.csv"), index=False)
    pm_ = Bm.mean(0); sd_ = Bm.std(0)
    pt = (Moh.T @ P).T / Moh.sum(0)[None]
    txt = (f"chosen h = {h:.0f} km, lam = {lam:.0f}, eps = {eps:g}; ensemble B = {a.B}\n"
           f"county-month smoke PM2.5: point estimate mean {pt.mean():.3f}; ensemble mean {pm_.mean():.3f}, "
           f"max {pm_.max():.2f} ug/m3; median ensemble sd {np.median(sd_):.3f}, 95th pct sd {np.percentile(sd_, 95):.3f}\n"
           f"county-days with smoke PM2.5 >= 35 (point estimate): {int((P >= 35).sum()):,}\n"
           f"ensemble time {time.time() - t_g:.0f}s on {jax.devices()[0]}\n\n"
           + cv.round(4).to_string())
    print(txt); open(os.path.join(RES, "04_ensemble.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
