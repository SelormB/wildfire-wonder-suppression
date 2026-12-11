#!/usr/bin/env python3
"""
Wildfire step 5: smoke PM2.5 and monthly respiratory deaths (ICD-10 J00-J98), Colorado and Utah counties,
2006-2025, with CDC WONDER's hidden counts (1-9) handled by EM.

Model: deaths_cm ~ Poisson, log mean = log population + county + state x calendar month + year
       + b0 smoke_cm + b1 smoke_c,m-1      (smoke = county-month mean smoke PM2.5, ug/m3)
Causal reading: within a county, comparing months with more smoke to the same calendar month in other years,
after removing statewide year-to-year changes. Smoke timing is set by distant fires and wind, not by local
health, which is what makes this credible; temperature is not yet adjusted for (see results notes).

Methods for the hidden counts, compared:
  EM (annual totals)   hidden months are 1-9 AND add up to the published annual total (proposed)
  EM (months only)     hidden months are 1-9, annual totals ignored
  drop                 hidden county-months removed (common practice)
  midpoint             hidden counts set to 5
Inference for the EM: multiple imputation (M draws). Each draw uses a different exposure-ensemble member,
refits the EM, draws the parameters from their approximate posterior, draws the hidden counts exactly, and
refits; Rubin's rules combine. Run twice (point exposure / ensemble exposure) to show how much uncertainty
comes from the counts and how much from the exposure. Standard errors are cluster-robust by county.
Nothing here writes a count of 9 or fewer (WONDER terms of use).
"""
import argparse, os, time
import numpy as np
import pandas as pd
from scipy.stats import norm
from health_core import em_fit, poisson_fit, robust_vcov, model_vcov, draw, rubin
from health_data import Panel, load_exposure, ROOT, RAW

RES = os.path.join(ROOT, "results")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def summarize(name, b, V):
    se = np.sqrt(np.diag(V)[:2]); tot = b[0] + b[1]; setot = np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1])
    r = dict(method=name)
    for lab, est, s in [("same month", b[0], se[0]), ("previous month", b[1], se[1]), ("total", tot, setot)]:
        r[f"{lab} RR"] = np.exp(est); r[f"{lab} lo"] = np.exp(est - 1.96 * s); r[f"{lab} hi"] = np.exp(est + 1.96 * s)
        r[f"{lab} p"] = 2 * norm.sf(abs(est / s))
    return r


def mi(P, beta_hat, M, ens, efips, emonths, rng, label):
    ests, vars_ = [], []
    beta_m = beta_hat
    for m in range(M):
        if ens is not None:
            P.set_exposure(P.exposure_from_ensemble(ens, efips, emonths, m))
            beta_m, ycomp, _ = em_fit(P.X, P.yobs, P.off, P.hidden, P.G, beta=beta_hat)
        elif m == 0:
            _, ycomp, _ = em_fit(P.X, P.yobs, P.off, P.hidden, P.G, beta=beta_hat)
        V = model_vcov(P.X, ycomp, P.off, beta_m)
        bstar = rng.multivariate_normal(beta_m, V, method="cholesky")
        y = P.yobs.copy(); y[P.G.rows] = draw(P.G, np.exp(P.X @ bstar + P.off), rng)
        b = poisson_fit(P.X, y, P.off, beta=beta_m)
        ests.append(b[:2]); vars_.append(robust_vcov(P.X, y, P.off, b, P.cluster)[:2, :2])
        if (m + 1) % 10 == 0:
            say(f"  {label}: imputation {m + 1}/{M}")
    q, T, fmi = rubin(ests, [np.diag(v) for v in vars_])
    W = np.mean(vars_, 0)
    # full 2x2 covariance from Rubin's rules (for the total effect)
    E = np.asarray(ests); Bc = np.cov(E.T, ddof=1); Tm = W + (1 + 1 / M) * Bc
    return q, Tm, fmi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=50); ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--wonder", default=os.path.join(RAW, "wonder"))
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True); rng = np.random.default_rng(a.seed)
    pt, ens, efips, emonths = load_exposure()
    P = Panel(a.wonder, pt)
    d, c = P.df, P.cons
    lines = [f"Panel: {len(d):,} county-months, {d.fips.nunique()} counties, {d.year.min()}-{d.year.max()}",
             f"hidden (suppressed) county-months: {int((d.status == 'supp').sum()):,} "
             f"({(d.status == 'supp').mean():.1%}); missing: {int((d.status == 'missing').sum())}",
             "county-years by what the annual total tells us about the hidden months:"]
    lines += [f"  {k:40s} {v:5d}" for k, v in c.kind.value_counts().items()]
    lines.append(f"county-month smoke PM2.5: mean {d.smoke.mean():.2f}, 95th pct {d.smoke.quantile(.95):.2f}, "
                 f"max {d.smoke.max():.2f} ug/m3")
    for l in lines:
        say(l)

    rows = []
    t0 = time.time()
    b_em, ycomp, it = em_fit(P.X, P.yobs, P.off, P.hidden, P.G)
    say(f"EM (annual totals): {it} iterations, {time.time() - t0:.0f}s")
    rows.append(summarize("EM, annual totals (point exposure, naive SE)", b_em, robust_vcov(P.X, ycomp, P.off, b_em, P.cluster)))
    b_i, yi, it = em_fit(P.X, P.yobs, P.off, P.hidden, P.G_interval)
    rows.append(summarize("EM, months only (naive SE)", b_i, robust_vcov(P.X, yi, P.off, b_i, P.cluster)))
    w = (~P.hidden).astype(float)
    b_d = poisson_fit(P.X, P.yobs, P.off, w=w)
    rows.append(summarize("drop hidden months", b_d, robust_vcov(P.X, P.yobs, P.off, b_d, P.cluster, w=w)))
    y5 = P.yobs.copy(); y5[P.hidden] = 5.0
    b_5 = poisson_fit(P.X, y5, P.off)
    rows.append(summarize("hidden = 5", b_5, robust_vcov(P.X, y5, P.off, b_5, P.cluster)))
    say("multiple imputation, point exposure (count uncertainty only)")
    q1, T1, f1 = mi(P, b_em, a.M, None, efips, emonths, rng, "counts")
    rows.append(summarize(f"EM + MI (M={a.M}), point exposure", q1, T1)); rows[-1]["FMI same month"] = f1[0]
    say("multiple imputation, ensemble exposure (count + exposure uncertainty)")
    q2, T2, f2 = mi(P, b_em, a.M, ens, efips, emonths, rng, "counts+exposure")
    rows.append(summarize(f"EM + MI (M={a.M}), ensemble exposure [MAIN]", q2, T2)); rows[-1]["FMI same month"] = f2[0]
    out = pd.DataFrame(rows)
    tag = "_temp" if P.temp else ""
    out.to_csv(os.path.join(RES, f"05_health{tag}.csv"), index=False)
    fmt = out[["method", "same month RR", "same month lo", "same month hi", "previous month RR", "total RR",
               "total lo", "total hi", "total p"]].copy()
    txt = "\n".join(lines) + "\n\nRate ratio per 1 ug/m3 of monthly mean smoke PM2.5 (95% CI)\n" + fmt.round(4).to_string(index=False)
    txt += (f"\n\nfraction of missing information, same-month effect: counts only {f1[0]:.3f}; counts + exposure {f2[0]:.3f}"
            + ("\nAdjusted for county monthly mean temperature (4-knot restricted cubic spline) and previous-month "
               "temperature, plus county, state x calendar month and year effects." if P.temp else
               "\nNot yet adjusted for temperature; county, state x calendar month and year effects only."))
    print(txt); open(os.path.join(RES, f"05_health{tag}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
