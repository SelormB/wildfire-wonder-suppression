#!/usr/bin/env python3
"""
Wildfire step 3: separate wildfire smoke from ordinary PM2.5 at each monitor with an EM algorithm.

At site s on day t, y = log(PM2.5 + 1) and r = y - b, where b is the site's smoke-free background for
that calendar month (median of y on days with no HMS plume overhead, years t-1..t+1). A satellite plume
overhead does not always mean smoke at the ground, and ground smoke is sometimes missed (cloud), so the
surface-smoke state Z is latent:
    P(Z = 1 | HMS class d) = pi_d                          d = none, light, medium, heavy, unknown, no file
    r | Z = 0 ~ N(m0, s0^2)                                ordinary day-to-day variation
    r | Z = 1 ~ N(m0 + mu_d, s1^2),  mu_d >= 0.05          extra PM2.5 from smoke, by plume density
EM gives every site-day q = P(Z = 1 | r, d). Smoke PM2.5 at the site-day:
    excess = max(PM - background_level, 0),   smoke = q * excess
Inputs: data/derived/{site_pm.parquet, hms_points.parquet}. Output: data/derived/site_smoke.parquet and
results/03_smoke_em.txt (parameters, checks).
"""
import os, time
import numpy as np
import pandas as pd

ROOT = os.environ.get("WILDFIRE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DER = os.path.join(ROOT, "data", "derived"); RES = os.path.join(ROOT, "results")
CLASSES = {0: "none", 1: "light", 2: "medium", 3: "heavy", 4: "unknown density", -1: "no HMS file"}


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def background(d):
    """Smoke-free background b (site x year x month) from clear days in years y-1..y+1."""
    clear = d[d.hms == 0]
    g = clear.groupby(["site_id", "month", "year"]).y.agg(["median", "size"]).reset_index()
    parts = []
    for dy in (-1, 0, 1):
        h = g.copy(); h["year"] = h["year"] - dy; parts.append(h)
    h = pd.concat(parts)
    h["w"] = h["size"]; h["wm"] = h["median"] * h["w"]
    b = h.groupby(["site_id", "month", "year"]).agg(wm=("wm", "sum"), w=("w", "sum")).reset_index()
    b["b"] = b.wm / b.w
    d = d.merge(b[["site_id", "month", "year", "b", "w"]], on=["site_id", "month", "year"], how="left")
    sm = clear.groupby(["site_id", "month"]).y.median().rename("b_sm")      # fallback: site x month, all years
    d = d.merge(sm, on=["site_id", "month"], how="left")
    use = d.b.isna() | (d.w < 10)
    d.loc[use, "b"] = d.loc[use, "b_sm"]
    return d.drop(columns=["b_sm", "w"])


def em(r, k, iters=5000, tol=1e-10):
    """r: residuals; k: class index 0..5. Returns pi[6], mu[6], m0, s0, s1, q."""
    K = 6
    pi = np.array([0.02, 0.3, 0.5, 0.7, 0.3, 0.05]); mu = np.full(K, 0.5)
    m0, s0, s1 = 0.0, r.std(), r.std()
    ll_old = -np.inf
    for it in range(iters):
        f0 = np.exp(-0.5 * ((r - m0) / s0) ** 2) / s0
        f1 = np.exp(-0.5 * ((r - m0 - mu[k]) / s1) ** 2) / s1
        num = pi[k] * f1; den = num + (1 - pi[k]) * f0
        q = num / np.maximum(den, 1e-300)
        ll = np.log(np.maximum(den, 1e-300)).sum()
        # M-step
        for j in range(K):
            sel = k == j
            if sel.any():
                pi[j] = np.clip(q[sel].mean(), 1e-4, 1 - 1e-4)
                w = q[sel]
                if w.sum() > 1:
                    mu[j] = max((w * (r[sel] - m0)).sum() / w.sum(), 0.05)
        w0 = 1 - q
        m0 = ((w0 * r).sum() + (q * (r - mu[k])).sum()) / len(r)
        s0 = np.sqrt((w0 * (r - m0) ** 2).sum() / w0.sum())
        s1 = np.sqrt((q * (r - m0 - mu[k]) ** 2).sum() / max(q.sum(), 1e-9))
        if abs(ll - ll_old) < tol * abs(ll):
            break
        ll_old = ll
    return pi, mu, m0, s0, s1, q, it + 1, ll


def main():
    os.makedirs(RES, exist_ok=True)
    pm = pd.read_parquet(os.path.join(DER, "site_pm.parquet"))
    hms = pd.read_parquet(os.path.join(DER, "hms_points.parquet"))
    hms = hms[hms.point.str.startswith("S:")].assign(site_id=lambda x: x.point.str[2:]).drop(columns="point")
    d = pm.merge(hms, on=["site_id", "date"], how="left")
    d["hms"] = d.hms.fillna(-1).astype(int)
    dt = pd.to_datetime(d.date); d["year"] = dt.dt.year; d["month"] = dt.dt.month
    d["y"] = np.log(d.pm + 1)
    d = background(d)
    d = d[d.b.notna()].reset_index(drop=True)
    d["r"] = d.y - d.b
    k = d.hms.map({0: 0, 1: 1, 2: 2, 3: 3, 4: 4, -1: 5}).values
    say(f"EM on {len(d):,} site-days from {d.site_id.nunique()} sites")
    pi, mu, m0, s0, s1, q, it, ll = em(d.r.values, k)
    d["q"] = q
    level = np.exp(d.b + m0) - 1                                    # background PM2.5 level, ug/m3
    d["excess"] = np.maximum(d.pm - level, 0)
    d["smoke"] = d.q * d.excess
    d[["site_id", "date", "pm", "hms", "b", "q", "excess", "smoke"]].to_parquet(
        os.path.join(DER, "site_smoke.parquet"), index=False)
    lines = [(f"EM converged in {it} iterations" if it < 5000 else "EM STOPPED at 5000 iterations without converging")
             + f"; log-likelihood {ll:.1f}",
             f"ordinary variation: m0 = {m0:.3f}, sd = {s0:.3f} (log scale); smoke component sd = {s1:.3f}",
             "class               P(surface smoke)   smoke multiplies PM2.5 by   site-days   mean smoke PM2.5"]
    for j, c in enumerate([0, 1, 2, 3, 4, -1]):
        sel = k == j
        lines.append(f"{CLASSES[c]:18s} {pi[j]:10.3f} {np.exp(mu[j]):22.2f} {int(sel.sum()):14,d} {d.smoke[sel].mean():12.2f}")
    sm = d.groupby("year").agg(days=("smoke", "size"), smoke_mean=("smoke", "mean"),
                               smoky_share=("q", lambda v: (v > 0.5).mean()), pm_mean=("pm", "mean"))
    lines += ["", "by year (all sites):", sm.round(3).to_string()]
    txt = "\n".join(lines); print(txt)
    open(os.path.join(RES, "03_smoke_em.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
