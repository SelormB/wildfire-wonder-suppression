#!/usr/bin/env python3
"""Wildfire paper figures and quoted numbers, from saved results (run on Alpine after steps 4b, 5, 6, 7).
Writes figures/fig1_smoke_years, fig2_cv_buffer, fig3_simulation, fig4_health (.pdf/.png) and figures/numbers.txt."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("WILDFIRE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
num = []


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig); print("wrote", name, flush=True)


# Figure 1: smoke by year and state
d = pd.read_parquet(os.path.join(ROOT, "data", "derived", "county_day_smoke.parquet"))
d["year"] = pd.to_datetime(d.date).dt.year; d["state"] = d.fips.astype(str).str[:2].map({"08": "Colorado", "49": "Utah"})
y = d.groupby(["state", "year"]).agg(mean=("smoke_pm", "mean"), high=("smoke_pm", lambda s: (s >= 35).mean())).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
for st, col in (("Colorado", "#0072B2"), ("Utah", "#D55E00")):
    q = y[y.state == st]
    ax[0].plot(q.year, q["mean"], "o-", ms=3, color=col, label=st)
    ax[1].plot(q.year, 1000 * q.high, "o-", ms=3, color=col, label=st)
ax[0].set_ylabel("Mean county-day smoke PM2.5 (µg/m³)"); ax[0].legend(frameon=False)
ax[0].set_title("a  Average smoke contribution", loc="left")
ax[1].set_ylabel("County-days ≥ 35 µg/m³ per 1,000"); ax[1].set_title("b  Heavy-smoke days", loc="left")
for a_ in ax:
    a_.set_xticks(range(2006, 2026, 3)); a_.set_xlabel("Year")
save(fig, "fig1_smoke_years")
yy = d.groupby("year").smoke_pm.mean()
num.append(f"county-days {len(d):,}, counties {d.fips.nunique()}, years {d.year.min()}-{d.year.max()}; "
           f"highest-mean years {', '.join(str(i) for i in yy.sort_values().index[-3:][::-1])}; "
           f"county-days >= 35: {int((d.smoke_pm >= 35).sum())}")

# Figure 2: buffered cross-validation
cv = pd.read_csv(os.path.join(RES, "04b_cv_buffer.csv"))
cv["m"] = cv.model.str.replace(r" \(h=.*", "", regex=True)
fig, ax = plt.subplots(figsize=(5, 3.2))
sty = {"plume + monitors (fixed)": ("#0072B2", "o-"), "plume + monitors (best)": ("#56B4E9", "s--"),
       "plume class only": ("#999999", "^:"), "inverse distance": ("#D55E00", "D-")}
for m, (c, s) in sty.items():
    q = cv[cv.m == m].sort_values("buffer_km")
    ax.plot(q.buffer_km, q.rmse_month, s, color=c, ms=4,
            label={"plume + monitors (fixed)": "Plume + monitors (chosen settings)",
                   "plume + monitors (best)": "Plume + monitors (best setting, optimistic)",
                   "plume class only": "Plume class only", "inverse distance": "Monitors only (inverse distance)"}[m])
ax.set_xlabel("Monitors removed within R km of the held-out monitor"); ax.set_ylabel("Monthly RMSE (µg/m³)")
ax.legend(frameon=False, fontsize=7)
save(fig, "fig2_cv_buffer")
for R in sorted(cv.buffer_km.unique()):
    q = cv[cv.buffer_km == R].set_index("m")
    num.append(f"CV R={R:.0f} km monthly RMSE: fixed {q.loc['plume + monitors (fixed)', 'rmse_month']:.3f}, "
               f"best {q.loc['plume + monitors (best)', 'rmse_month']:.3f}, plume only {q.loc['plume class only', 'rmse_month']:.3f}, "
               f"IDW {q.loc['inverse distance', 'rmse_month']:.3f}")

# Figure 3: simulation
s = pd.read_csv(os.path.join(RES, "06_sim_summary.csv"), keep_default_na=False)
e = s[s.scenario == "effect"].set_index("method")
meths = ["full data (oracle)", "drop hidden", "hidden = 5", "EM, months only", "EM, annual totals"]
lab = ["Full data\n(oracle)", "Drop hidden", "Hidden = 5", "EM, months\nonly", "EM, annual\ntotals"]
cols = ["#999999", "#E69F00", "#CC79A7", "#56B4E9", "#0072B2"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
truth = {"same": 2.0, "total": 3.0}
x = np.arange(len(meths))
for k, t in enumerate(("same", "total")):
    ax[0].bar(x + (k - 0.5) * 0.38, [100 * e.loc[m, f"{t}: bias x100"] / truth[t] for m in meths], 0.36,
              color=cols, alpha=1.0 if k else 0.55, label={"same": "same month", "total": "total (two months)"}[t])
    ax[1].bar(x + (k - 0.5) * 0.38, [e.loc[m, f"{t}: coverage"] for m in meths], 0.36, color=cols, alpha=1.0 if k else 0.55)
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_ylabel("Bias (% of true effect)"); ax[0].legend(frameon=False, fontsize=7)
ax[1].axhline(0.95, color="k", ls="--", lw=0.8); ax[1].set_ylim(0.7, 1.0); ax[1].set_ylabel("95% CI coverage")
for a_ in ax:
    a_.set_xticks(x); a_.set_xticklabels(lab, fontsize=7)
ax[0].set_title("a  Bias, true effect 2% (same month), 3% (total)", loc="left", fontsize=9)
ax[1].set_title("b  Coverage", loc="left", fontsize=9)
save(fig, "fig3_simulation")
for sc in ("null", "effect"):
    q = s[s.scenario == sc].set_index("method")
    for m in meths:
        num.append(f"sim {sc} {m}: total bias x100 {q.loc[m, 'total: bias x100']:+.3f}, RMSE x100 {q.loc[m, 'total: RMSE x100']:.3f}, "
                   f"coverage {q.loc[m, 'total: coverage']:.3f}, SE/SD {q.loc[m, 'total: mean SE / SD']:.2f}; same bias x100 "
                   f"{q.loc[m, 'same: bias x100']:+.3f}, coverage {q.loc[m, 'same: coverage']:.3f}")

# Figure 4: health results with and without temperature
h0 = pd.read_csv(os.path.join(RES, "05_health.csv")); h0["adj"] = "no temperature"
frames = [h0]
if os.path.exists(os.path.join(RES, "05_health_temp.csv")):
    h1 = pd.read_csv(os.path.join(RES, "05_health_temp.csv")); h1["adj"] = "temperature-adjusted"; frames.append(h1)
H = pd.concat(frames, ignore_index=True)
order = list(h0.method)
fig, ax = plt.subplots(figsize=(8, 3.6))
for k, (adj, col) in enumerate((("no temperature", "#999999"), ("temperature-adjusted", "#0072B2"))):
    q = H[H.adj == adj].set_index("method")
    if q.empty:
        continue
    yv = np.arange(len(order)) + (k - 0.5) * 0.3
    est = q.loc[order, "total RR"].values; lo = q.loc[order, "total lo"].values; hi = q.loc[order, "total hi"].values
    ax.errorbar(100 * (est - 1), yv, xerr=[100 * (est - lo), 100 * (hi - est)], fmt="o", ms=3, color=col, label=adj)
ax.axvline(0, color="k", lw=0.6); ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("% change in respiratory deaths per 1 µg/m³ of smoke PM2.5 (two-month total, 95% CI)")
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
save(fig, "fig4_health")
for _, r in H.iterrows():
    num.append(f"health [{r.adj}] {r.method}: total RR {r['total RR']:.4f} ({r['total lo']:.4f}-{r['total hi']:.4f}), p {r['total p']:.3f}; "
               f"same RR {r['same month RR']:.4f} ({r['same month lo']:.4f}-{r['same month hi']:.4f})")
open(os.path.join(FIG, "numbers.txt"), "w").write("\n".join(num) + "\n")
print("\n".join(num))
