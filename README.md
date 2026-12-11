# Recovering Suppressed CDC WONDER Death Counts in Exposure–Response Analysis

**An EM algorithm with annual-total constraints, evaluated on a real design and applied to wildfire smoke in Colorado and Utah**

**Author:** Selorm Buaka, PhD Student, Applied Statistics and Research Methods, University of Northern Colorado ([ORCID 0009-0005-3991-4859](https://orcid.org/0009-0005-3991-4859))

**Compute:** CU Boulder Alpine (RMACC): CPU nodes and an NVIDIA A100 slice · **Language:** Python 3 (NumPy, pandas, SciPy, JAX) · **Seed:** 100

**Final report:** [`wildfire_final_report.pdf`](wildfire_final_report.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex))

---

## Contents

1. [Summary](#summary)
2. [Research questions](#research-questions)
3. [Main findings](#main-findings)
4. [Data](#data)
5. [Methods](#methods)
6. [Results: suppression bias (simulation)](#results-suppression-bias-simulation)
7. [Results: smoke exposure](#results-smoke-exposure)
8. [Results: smoke and respiratory deaths](#results-smoke-and-respiratory-deaths)
9. [Limitations](#limitations)
10. [Reproducing the study](#reproducing-the-study)
11. [Repository layout](#repository-layout)
12. [How to cite](#how-to-cite)
13. [References](#references)
14. [Data use](#data-use)

---

## Summary

CDC WONDER hides county death counts between 1 and 9. In county-month exposure studies this can remove half the data: here, 46% of county-months. The usual responses are to drop the hidden cells or set them to a constant. This project shows those shortcuts bias an exposure effect, and fixes it with an EM algorithm that treats each hidden count as an integer from 1 to 9, constrained to add up to the published annual total when one is shown.

- **Health model:** Poisson regression with county, state × calendar-month and year fixed effects, smoke in the same and previous month, and temperature (restricted cubic spline).
- **EM for hidden counts:** given the current mean, the hidden months of a county-year are truncated Poisson variables conditioned on their sum. Expectations and exact draws come from short convolutions.
- **Inference:** multiple imputation (M = 50) carrying both count uncertainty and exposure uncertainty (a 500-member smoke ensemble); cluster-robust standard errors.
- **Evaluation:** a simulation built on the real design, and a buffered cross-validation of the smoke exposure.
- **Application:** wildfire smoke and monthly respiratory deaths in all 93 Colorado and Utah counties, 2006–2025.

**On the real design, dropping hidden months shrank a true smoke effect by 6% and setting them to 5 by 9%, with poor interval coverage; the EM was unbiased with near-nominal coverage. In the application, smoke was not associated with monthly respiratory deaths after temperature adjustment.**

![Simulation: bias and coverage by method](figures/fig3_simulation.png)

---

## Research questions

1. How large is the bias in an exposure–response coefficient when hidden county-months are dropped or replaced by a constant, on a realistic design?
2. Does an EM that treats hidden counts as constrained latent data remove that bias and give honest intervals, and do the annual totals add information?
3. For counties without monitors, does a satellite smoke-plume map improve on interpolating nearby monitors?
4. Is monthly wildfire smoke associated with respiratory deaths in Colorado and Utah counties, 2006–2025?

---

## Main findings

1. **Common shortcuts are biased.** With a true effect of 2% (same month) and 3% (two-month total) per µg/m³, dropping hidden months biased the total effect by −6% and setting them to 5 by −9%. 95% coverage fell to 0.88 and 0.86.
2. **The EM fixes it.** Bias +0.4%, coverage 0.93 (same month 0.95), close to the full-data analysis. With no true effect, no method invented one.
3. **Annual totals add little here.** They fix the hidden sum in 877 county-years, but the EM with and without them gave the same bias and coverage: with fixed effects absorbing county and season, the 1–9 bound already carries most of the information.
4. **The satellite plume map did not help where it was meant to.** Far from monitors, the plume-plus-monitor model at its chosen settings did worse than plain inverse-distance interpolation (monthly RMSE 1.119 vs 0.968 at 50 km). A better-tuned version gained 5–8%, but only when tuned on the test data.
5. **No detectable smoke effect at monthly county resolution.** Temperature-adjusted rate ratio 1.0024 per µg/m³ (95% CI 0.9963 to 1.0085). The interval excludes effects larger than about 0.9% per µg/m³.

---

## Data

All public.

| Data | Source | Use |
|---|---|---|
| Respiratory deaths (ICD-10 J00–J98), county × month and county × year, 2006–2025 | CDC WONDER: Underlying Cause of Death 1999–2020 (2006–2020); Provisional Mortality (2021–2025) | outcome, with suppressed cells |
| Daily PM2.5 (parameters 88101 and 88502) | EPA AQS pre-generated files, Colorado, Utah and a buffer | smoke estimation |
| Daily smoke plumes (light, medium, heavy) | NOAA Hazard Mapping System | smoke estimation |
| County monthly mean temperature | NOAA NCEI nClimDiv | confounder |
| County population centres | Census 2020 | exposure location |

**The suppression problem in this panel:** 22,320 county-months in 93 counties; **10,321 (46.2%) hidden**. Of 1,860 county-years, 877 have a published annual total that fixes the hidden sum, 739 have a suppressed total (1–9) and 244 have nothing hidden.

WONDER tables are not redistributed here (see [Data use](#data-use)); `py/wonder_io.py` documents the exact query and file format.

---

## Methods

**Smoke at monitors (`py/03_smoke_em.py`).** At each monitor-day, log PM2.5 minus the site's smoke-free background is a two-component normal mixture; the chance of surface smoke depends on the HMS class overhead. EM gives a posterior probability of smoke; smoke PM2.5 is that probability times the excess over background. 947,895 monitor-days; smoke multiplied PM2.5 by 1.35 (light), 2.19 (medium) and 4.18 (heavy plumes).

**Smoke for every county (`py/04_county_ensemble.py`, GPU).** Same-day mean smoke over monitors in the same plume class, corrected by a kernel-weighted average of nearby monitors; settings by leave-one-monitor-out cross-validation. A 500-member ensemble (monitor bootstrap plus draws of each monitor-day's smoke state) carries exposure uncertainty.

**Buffered cross-validation (`py/04b_cv_buffer.py`).** Each of 106 Colorado and Utah monitors is held out together with every monitor within R = 0–200 km, to mimic monitor-free rural counties.

**Health EM (`py/health_core.py`, `py/05_health_em.py`).** Poisson fixed-effects model. Each hidden month lies in 1–9; a county-year's hidden months sum to [lo, hi] (exact when the annual total is shown). The E-step computes each hidden count's conditional expectation by prefix and suffix convolutions over at most 12 months × 108 deaths; the M-step refits the Poisson model. Multiple imputation (M = 50): each imputation uses one exposure-ensemble member, draws the parameters, draws the hidden counts exactly, and refits; Rubin's rules combine. Temperature (`py/07_get_temperature.py`): 4-knot restricted cubic spline of the same month plus the previous month.

**Simulation (`py/06_sim_suppression.py`).** The real design with fixed effects from the EM fit; smoke effects null or (0.02, 0.01) on the log scale; counts of 1–9 hidden exactly as WONDER does; 200 replicates per scenario; methods: full data (oracle), EM with and without annual totals, drop hidden, hidden = 5.

---

## Results: suppression bias (simulation)

True effect present, 200 replicates (`results/06_sim_summary.csv`).

| Method | Bias, two-month total (% of truth) | RMSE ×100 | 95% coverage |
|---|---|---|---|
| Full data (oracle) | +0.1% | 0.263 | 0.945 |
| Drop hidden months | **−6.1%** | 0.338 | 0.880 |
| Hidden set to 5 | **−9.2%** | 0.386 | 0.860 |
| EM, months only | +0.4% | 0.285 | 0.935 |
| **EM, annual totals** | **+0.4%** | **0.281** | **0.930** |

Same-month effect: −6.7% (drop), −10.7% (set to 5), +0.3% (EM). With no true effect, every method was essentially unbiased.

---

## Results: smoke exposure

![Smoke by year](figures/fig1_smoke_years.png)

Highest smoke years: 2021, 2020, 2018. Of 679,365 county-days, 537 reached 35 µg/m³ of smoke PM2.5. Monthly county means were low: mean 0.69, 95th percentile 2.99 µg/m³.

![Buffered cross-validation](figures/fig2_cv_buffer.png)

| Monitors removed within | Plume + monitors (chosen) | Plume + monitors (best, optimistic) | Plume only | Inverse distance |
|---|---|---|---|---|
| 0 km | **0.738** | 0.738 | 1.136 | 0.750 |
| 25 km | 0.929 | **0.879** | 1.149 | 0.893 |
| 50 km | 1.119 | **0.922** | 1.163 | 0.968 |
| 100 km | 1.185 | **1.028** | 1.185 | 1.118 |
| 200 km | 1.208 | **1.194** | 1.208 | 1.271 |

Monthly RMSE (µg/m³) at held-out Colorado and Utah monitors (`results/04b_cv_buffer.csv`). Satellite plumes say smoke is overhead, not how much reaches the ground.

---

## Results: smoke and respiratory deaths

![Rate ratios by method](figures/fig4_health.png)

| Method | No temperature | Temperature-adjusted |
|---|---|---|
| Drop hidden months | 0.9997 (0.9946–1.0048) | 1.0016 (0.9965–1.0066) |
| Hidden set to 5 | 1.0013 (0.9956–1.0070) | 1.0023 (0.9966–1.0080) |
| EM, months only | 1.0007 (0.9957–1.0058) | 1.0019 (0.9969–1.0069) |
| EM, annual totals | 1.0005 (0.9953–1.0058) | 1.0016 (0.9964–1.0068) |
| EM + MI, point exposure | 1.0007 (0.9948–1.0067) | 1.0016 (0.9956–1.0076) |
| **EM + MI, ensemble exposure (main)** | 1.0011 (0.9950–1.0072) | **1.0024 (0.9963–1.0085)** |

Rate ratio per 1 µg/m³, two-month total, 95% CI (`results/05_health.csv`, `results/05_health_temp.csv`). Fraction of missing information for the same-month effect: 0.125 (counts), 0.131 (counts + exposure).

---

## Limitations

1. **Not a new class of method.** Substitution and Bayesian approaches to WONDER suppression exist (Tiwari et al., 2014; Quick, 2019). This work's additions are the annual-total constraint (which added little here) and the evaluation on an exposure–response coefficient with count and exposure uncertainty combined.
2. The simulation used one effect size and the model without temperature.
3. The null result is at **monthly county** resolution with low exposure; it does not contradict daily studies of acute smoke effects.
4. County analysis is ecological; population centres may misplace exposure in large rural counties.
5. Provisional 2021–2025 deaths may still be revised.
6. The exposure model's chosen kernel was too narrow for monitor-sparse counties; a distance-adaptive bandwidth tuned with buffered cross-validation would be better.
7. Residual confounding (for example by ozone) remains possible.

---

## Reproducing the study

Run on Alpine from `/projects/$USER/wildfire`; `slurm/env.sh` finds the Python environment.

| Step | Script | Output |
|---|---|---|
| Download AQS and HMS | `slurm/01_download.sh` (`py/01_download_aqs_hms.py`) | `data/raw/` |
| Monitors, counties, plume cover; smoke EM at monitors | `slurm/02_exposure.sh` (`py/02_points_and_hms.py`, `py/03_smoke_em.py`) | `data/derived/`, `results/03_smoke_em.txt` |
| County smoke ensemble (GPU) | `slurm/04_county_gpu.sh` (`py/04_county_ensemble.py`) | `results/04_*` |
| Buffered cross-validation (GPU) | `slurm/04b_cv_gpu.sh` | `results/04b_cv_buffer.*` |
| Health EM and simulation | `slurm/05_health.sh` (`py/05_health_em.py`, `py/06_sim_suppression.py`) | `results/05_health.*`, `results/06_sim*` |
| Temperature, adjusted model, figures | `slurm/07_temp_figs.sh` (`py/07_get_temperature.py`, `py/08_figures.py`) | `results/05_health_temp.*`, `figures/` |

WONDER files go in `data/raw/wonder/` (four tab-delimited exports: county × month and county × year, final 2006–2020 and provisional 2021–2025, with zero and suppressed rows shown). `figures/numbers.txt` holds every number quoted in the report.

---

## Repository layout

```
py/          data, smoke EM, exposure ensemble, health EM, simulation, temperature, figures
slurm/       Alpine job scripts and env.sh
results/     result tables (no counts of 9 or fewer)
figures/     cluster-generated figures and numbers.txt
logs/        job logs
paper/       LaTeX source, with code/ for the appendix listing
wildfire_final_report.pdf
CITATION.cff
```

---

## How to cite

> Buaka, S. (2026). *Recovering Suppressed CDC WONDER Death Counts in Exposure–Response Analysis: An EM Algorithm with Annual-Total Constraints, Evaluated on a Real Design and Applied to Wildfire Smoke in Colorado and Utah.* GitHub repository, https://github.com/SelormB/wildfire-wonder-suppression

---

## References

- Bradbury, J., et al. (2018). JAX: composable transformations of Python+NumPy programs. https://github.com/jax-ml/jax
- Brey, S. J., Ruminski, M., Atwood, S. A., & Fischer, E. V. (2018). Connecting smoke plumes to sources using Hazard Mapping System (HMS) smoke and fire location data over North America. *Atmospheric Chemistry and Physics*, 18(3), 1745–1761.
- Burke, M., Driscoll, A., Heft-Neal, S., Xue, J., Burney, J., & Wara, M. (2021). The changing risk and burden of wildfire in the United States. *PNAS*, 118(2), e2011048118.
- Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*, 50(2), 317–372.
- Childs, M. L., et al. (2022). Daily local-level estimates of ambient wildfire smoke PM2.5 for the contiguous US. *Environmental Science & Technology*, 56(19), 13607–13621.
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS B*, 39(1), 1–38.
- Harrell, F. E. (2015). *Regression Modeling Strategies* (2nd ed.). Springer.
- Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley.
- Morris, T. P., White, I. R., & Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine*, 38(11), 2074–2102.
- Quick, H. (2019). Estimating county-level mortality rates using highly censored data from CDC WONDER. *Preventing Chronic Disease*, 16, 180441.
- Reid, C. E., et al. (2016). Critical review of health impacts of wildfire smoke exposure. *Environmental Health Perspectives*, 124(9), 1334–1343.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592.
- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.
- Tiwari, C., Beyer, K., & Rushton, G. (2014). The impact of data suppression on local mortality rates: the case of CDC WONDER. *American Journal of Public Health*, 104(8), 1386–1388.
- Vose, R. S., et al. (2014). Improved historical temperature and precipitation time series for U.S. climate divisions. *Journal of Applied Meteorology and Climatology*, 53(5), 1232–1251.

---

## Data use

CDC WONDER data are used under its data use restrictions: they are for health statistics only, no attempt is made to identify individuals, and **no count of 9 or fewer, or any figure derived from one, is published here**. The raw WONDER exports are therefore not included; they are free to download from wonder.cdc.gov with the query described above. All other inputs are public domain US government data.
