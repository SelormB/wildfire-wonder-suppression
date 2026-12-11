#!/usr/bin/env python3
"""
Wildfire step 6: simulation on the real design - does the EM recover a known smoke effect when CDC WONDER
hides counts of 1-9, and do the common shortcuts?

Design: the real 93 counties, 240 months, populations and smoke exposure (point estimate from step 4).
Truth: county, state x month and year effects taken from the EM fit to the real deaths; smoke effects
(same month, previous month) set to null (0, 0) or effect (0.02, 0.01) on the log scale per 1 ug/m3.
Each replicate draws Poisson deaths, hides monthly counts of 1-9 and annual totals of 1-9 exactly as WONDER
does, then estimates with: full data (oracle), EM with annual totals, EM months only, drop hidden, hidden = 5.
EM confidence intervals come from multiple imputation (M = 10); the others use cluster-robust SEs.
Reports bias, RMSE, 95% CI coverage and the share of hidden cells, per method and scenario.
"""
import argparse, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from health_core import Groups, em_fit, poisson_fit, robust_vcov, model_vcov, draw, rubin
from health_data import Panel, load_exposure, ROOT, RAW

RES = os.path.join(ROOT, "results")
_P = None


def init(wonder):
    global _P
    pt, *_ = load_exposure()
    _P = Panel(wonder, pt)


def suppress(P, y, rng_unused=None):
    """Apply WONDER's rule to simulated counts; return hidden mask and Groups (annual-total and months-only)."""
    d = P.df
    key = d.fips.values + "_" + d.year.astype(str).values
    u, gid = np.unique(key, return_inverse=True)
    hidden = (y >= 1) & (y <= 9)
    annual = np.bincount(gid, y); k = np.bincount(gid, hidden.astype(float)).astype(int)
    shown = np.bincount(gid, np.where(hidden, 0, y))
    ann_hidden = (annual >= 1) & (annual <= 9)
    lo = np.where(ann_hidden, np.maximum(k, 1 - shown), annual - shown)
    hi = np.where(ann_hidden, np.minimum(9 * k, 9 - shown), annual - shown)
    lo = np.where(k == 0, 0, lo); hi = np.where(k == 0, 0, hi)
    return hidden, Groups(gid, hidden, lo, hi), Groups(gid, hidden, k, 9 * k)


def one(args):
    rep, beta_true, seed, M = args
    P = _P; rng = np.random.default_rng([seed, rep])
    mu = np.exp(P.X @ beta_true + P.off)
    y = rng.poisson(mu).astype(float)
    hidden, G, Gi = suppress(P, y)
    yobs = np.where(hidden, 0, y)
    out = {}

    def ci(b, V):
        se = np.sqrt(np.diag(V)[:2]); tot = b[0] + b[1]; st = np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1])
        return [b[0], se[0], tot, st]
    b = poisson_fit(P.X, y, P.off); out["full data (oracle)"] = ci(b, robust_vcov(P.X, y, P.off, b, P.cluster))
    w = (~hidden).astype(float)
    b = poisson_fit(P.X, yobs, P.off, w=w); out["drop hidden"] = ci(b, robust_vcov(P.X, yobs, P.off, b, P.cluster, w=w))
    y5 = np.where(hidden, 5.0, y)
    b = poisson_fit(P.X, y5, P.off); out["hidden = 5"] = ci(b, robust_vcov(P.X, y5, P.off, b, P.cluster))
    for name, GG in [("EM, annual totals", G), ("EM, months only", Gi)]:
        bh, yc, _ = em_fit(P.X, yobs, P.off, hidden, GG)
        V = model_vcov(P.X, yc, P.off, bh)
        ests, vs = [], []
        for m in range(M):
            bs = rng.multivariate_normal(bh, V, method="cholesky")
            yy = yobs.copy(); yy[GG.rows] = draw(GG, np.exp(P.X @ bs + P.off), rng)
            bm = poisson_fit(P.X, yy, P.off, beta=bh)
            Vm = robust_vcov(P.X, yy, P.off, bm, P.cluster)
            ests.append([bm[0], bm[0] + bm[1]]); vs.append([Vm[0, 0], Vm[0, 0] + Vm[1, 1] + 2 * Vm[0, 1]])
        q, T, _ = rubin(ests, vs)
        out[name] = [q[0], np.sqrt(T[0]), q[1], np.sqrt(T[1])]
    return rep, hidden.mean(), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200); ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--wonder", default=os.path.join(RAW, "wonder"))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(RES, exist_ok=True)
    init(a.wonder); P = _P
    b0, _, _ = em_fit(P.X, P.yobs, P.off, P.hidden, P.G)                 # realistic fixed effects
    rows = []
    for scen, eff in [("null", (0.0, 0.0)), ("effect", (0.02, 0.01))]:
        bt = b0.copy(); bt[:2] = eff
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.wonder,)) as ex:
            for rep, hshare, out in ex.map(one, [(r, bt, a.seed, a.M) for r in range(a.reps)]):
                for meth, (e0, s0, et, st) in out.items():
                    rows.append(dict(scenario=scen, rep=rep, method=meth, hidden_share=hshare,
                                     est_same=e0, se_same=s0, est_total=et, se_total=st,
                                     true_same=eff[0], true_total=eff[0] + eff[1]))
        print(time.strftime("%H:%M:%S"), f"{scen}: {a.reps} replicates in {time.time() - t0:.0f}s", flush=True)
    r = pd.DataFrame(rows); r.to_csv(os.path.join(RES, "06_sim_reps.csv"), index=False)
    s = []
    for (sc, m), g in r.groupby(["scenario", "method"], sort=False):
        d = {"scenario": sc, "method": m}
        for t in ["same", "total"]:
            err = g[f"est_{t}"] - g[f"true_{t}"]
            d[f"{t}: bias x100"] = 100 * err.mean(); d[f"{t}: RMSE x100"] = 100 * np.sqrt((err ** 2).mean())
            d[f"{t}: coverage"] = (np.abs(err) <= 1.96 * g[f"se_{t}"]).mean()
            d[f"{t}: mean SE / SD"] = g[f"se_{t}"].mean() / g[f"est_{t}"].std()
        s.append(d)
    s = pd.DataFrame(s); s.to_csv(os.path.join(RES, "06_sim_summary.csv"), index=False)
    txt = (f"{a.reps} replicates per scenario; hidden share of county-months {r.hidden_share.mean():.1%}\n"
           "log-scale smoke coefficients; bias and RMSE x100; 'mean SE / SD' near 1 means honest standard errors\n\n"
           + s.round(3).to_string(index=False))
    print(txt); open(os.path.join(RES, "06_sim.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
