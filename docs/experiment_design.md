# Causal Imputation-for-Forecasting Benchmark: Experiment Design v3.1

*Revised 2026-12-12: replaced `MOMENT` with `TabPFN-TS (TabPFN-3.5)`, upgraded `TS-ICL` to v2, added a `512`-context `Chronos-2` arm to remove the RQ4a context-length confound, aligned RQ confirmatory/exploratory labels with §6.3, and closed the RQ5b tail-support gap.*

**Purpose:** Measure how missing-data handling—spanning statistical baselines, classical multivariate regression, supervised deep learning (including generative/probabilistic), zero-shot Time-Series Foundation Models (TSFMs), and native `NaN` handling—affects downstream point accuracy, probabilistic distribution quality, and calibration under a strictly causal protocol on real-world data.

---

## 0. Key Changes from v3 → v3.1

| Area | Change | Why |
|---|---|---|
| **Zero-shot TSFMs** | Replaced `MOMENT` with **`TabPFN-TS` (`TabPFN-3.5`, Sept 2026)** and bumped `TS-ICL` from v1 → **v2** (`tsicl-v2.ckpt`, Dec 2026). | Adds a **multivariate, synthetic-prior (zero real-data contamination)** zero-shot imputer—breaking the collinearity between *model family* and *channel use* in RQ3—and uses the current `TS-ICL` release. |
| **RQ4a length confound** | Added **`Chronos-2 (univariate, ctx=512)`** arm alongside `ctx=2048`. | Matches `PatchTST` and `iTransformer`'s `input_size=512`, separating zero-shot-vs-supervised sensitivity from context-length advantage. |
| **RQ inferential scope** | Explicitly labeled **Confirmatory** vs. **Exploratory** RQs in §1. | Aligns §1 claims strictly with what §6.3's pre-registered Holm family licenses. |
| **RQ5b mixture tails** | Replaced 9-quantile tail clipping with **`DistributionLoss('StudentT')`** (exact unbounded CDF) for `PatchTST` in RQ5b, and **99-quantile grid `[0.01..0.99]`** (explicitly bounded at `[0.01, 0.99]`) for `Chronos-2`. | Makes CDF-mixture inversion at `q0.1` and `q0.9` mathematically well-defined instead of relying on unobserved tails outside `[0.1, 0.9]`. |

---

## 1. Research Questions (Confirmatory vs. Exploratory Scope)

- **Confirmatory (Holm–Bonferroni adjusted on the $N=5$ hourly Tier-1 primary endpoint, §6.3):**
  - **RQ2 (Do We Need an Imputer for Chronos-2?):** Does the best explicit imputer beat passing raw `NaN`s natively into `Chronos-2`? *(Scoped to Chronos-2: TimesFM 2.5 linearly interpolates interior NaNs internally, and the other forecasters require filled inputs.)*
  - **RQ3 (Imputer Families vs. Linear):** How do zero-shot TSFM imputers (`TSPulse` [uni], `TS-ICL v2` [uni], `TabPFN-TS` [multivariate]), supervised multivariate DL imputers (`SAITS`, `TimesNet`, `GP-VAE`), and statistical baselines (`Seasonal-Median`, `MICE`) perform relative to `Linear`? *(Note: family and channel use remain partially confounded across the 2 univariate TSFMs vs. 3 multivariate DL models; `TabPFN-TS` and `MICE` serve as cross-family multivariate bridges, and we interpret family-level comparisons accordingly.)*
- **Exploratory (effect sizes + bootstrap CIs, no hypothesis-test p-values):**
  - **RQ1 (Dose–Response & Mechanism):** How does forecast quality degrade across measured context missingness (`8% → 48%`) and structured failures (`B1–B7`) relative to MCAR at 16%?
  - **RQ4a (Forecaster Sensitivity — exploratory):** At matched `512`-step context (`Chronos-2 [ctx=512]` vs. `PatchTST` / `iTransformer`) and full `2,048`-step context (`Chronos-2 [2048]`, `TimesFM`, `AutoETS`/`MSTL`), how does imputation sensitivity vary across forecaster families, and how much does 4× longer context (`2048` vs. `512`) buffer `Chronos-2`?
  - **RQ4b (Cross-Channel Rescue — exploratory):** Under partial-channel degradation (`B6`), how much accuracy does `Chronos-2 (group mode)` recover on degraded channels relative to `Chronos-2 (univariate)`—both with explicit imputation and with `Native NaN`? (`iTransformer` vs. `PatchTST` reported as a secondary comparison.)
  - **RQ5a (Imputation-to-Forecast Coupling — exploratory):** Does lower Stage-1 imputation error correlate with lower downstream forecast error (globally vs. at the forecast boundary on `B4`)?
  - **RQ5b (Calibration & Multiple Imputation — exploratory):** Does deterministic single-point imputation cause interval overconfidence (`ΔPICP-80` + `ΔWidth-80`), and does $K=10$ multiple imputation (`GP-VAE` + `TS-ICL v2` via CDF-mixture inversion) repair it?
  - **RQ5c (Practitioner Decision Map — exploratory):** Across `(rate p, gap length L, periodicity)`, in which regimes does explicit imputation beat vs. lose to `Chronos-2 (Native NaN)`?

---

## 2. Dataset Suite (8 Sources, 10 Evaluation Sets, 3 Domains)

### 2.1 Overview

| # | Source | Domain | Eval Set(s) | Freq ($m$) | Approx. Rows | Channels Used | Slice | Main Challenge |
|---|---|---|---|---|---:|---:|---|---|
| 1 | **EIA-930 US Grid** | Energy | Tier 1 | 1h (24) | ~17,500 | ~30 | 2024–2026 | Multi-scale seasonality, renewable ramps |
| 2 | **ENTSO-E Transparency** | Energy | Tier 1 | 1h (24) | ~17,500 | ~30 | 2024–2026 | Cross-country coupling, wind/solar swings |
| 3 | **BDG2 Buildings** | Energy | Tier 1 (clean) + Tier 2 (dirty) | 1h (24) | 17,544 | 40 + 40 | 2016–2017 | Meter comms dropouts, flatlines |
| 4 | **USGS NWIS Streamflow** | Environment | Tier 1 | 1h (24) | ~35,000 | ~20 | 2022–2026 | Skewed flood spikes; upstream→downstream causality |
| 5 | **Beijing Multi-Site AQ (UCI)** | Environment | Tier 2 | 1h (24) | 35,064 | 72 (12×6) | 2013–2017 | Spiky non-Gaussian pollution + real multi-day gaps |
| 6 | **NOAA NDBC Buoys** | Environment | Tier 2 | 1h (24) | ~35,000 | ~40–50 | 2022–2026 | Storm-correlated MNAR telemetry blackouts |
| 7 | **NYC TLC Trips (zone-hour)** | Mobility | Tier 1 | 1h (24, 168) | ~26,000 | ~40 high-vol | 2023–2026 | Rush hours, holidays; exclude zero-inflated zones |
| 8 | **PeMS-BAY / METR-LA** | Mobility | Tier 1 / Tier 2 *(separate 5m regime)* | 5m (288) | 52,116 / 34,272 | 100 of 325 / 207 | 2012, 2017 | Correlated loop-detector block failures |

*Exact row and retained-channel counts are logged after Phase 0.*

### 2.2 Tier-1 "Clean" Selection Rule
Over the **evaluation region** (`t_1 - 2048` through the final test end):
1. Retain only channels with **zero native `NaN`s**.
2. Drop channels flagged as provider-imputed or estimated (EIA-930 / USGS quality flags). Where flags are absent (e.g., PeMS-BAY upstream Caltrans fills), document this explicitly.
3. Drop flatline channels whose seasonal scale is `< 1e-8` in any evaluation context.
4. Native gaps in the **training** region are permitted and handled via masks (§5). Log channel counts dropped by each filter.

### 2.3 Tier-2 (Natural Missingness) Protocol
1. **Missingness decoding:** Decode `0.0 → NaN` on `METR-LA` (standard DCRNN/PyPOTS convention for dead loop detectors) and verify zero/flatline outage conventions on `BDG2-dirty`.
2. **Per-channel target filter:** Score a `(window, channel)` pair iff ≥90% of `y_test` is observed (compute loss on observed `y_test` entries only). Log retained pair counts.
3. **Context-missingness stratification (prevents 0%-NaN dilution):** Exclude `(window, channel)` pairs with **0% context missingness** from imputer rankings. Report Tier-2 metrics stratified by observed context missingness: `(0%, 5%]`, `(5%, 20%]`, `>20%`, and `last-24h missing`.
4. **Reference & scales:** Reference is **`Linear`** (no clean ceiling exists), plus `Chronos-2 Native NaN` vs. imputers. Compute `scales[uid]` over observed seasonal pairs `|y_t - y_{t-m}|` requiring **≥100 valid pairs** in context (else fall back to the training-split observed seasonal scale). No Stage-1 ground-truth error in Tier 2.

---

## 3. Missingness Scenarios (Tier 1)

**Rate rule:** Every synthetic missingness rate is enforced **directly inside each 2,048-step context** to within `±0.5` percentage points, drawn independently per window. Log both overall context missingness % and recency missingness % (final 24h and final `H` steps).

| ID | Scenario | Context Rate | Seeds | What It Tests |
|---|---|---:|---:|---|
| **A1** | MCAR | 8% | 1 | Low-to-moderate random loss |
| **A2** | MCAR *(anchor)* | 16% | **3** | Baseline random loss + mask-seed variance |
| **A3** | MCAR | 32% | 1 | High random loss |
| **A4** | MCAR *(stress anchor)* | 48% | **3** | Heavy stress regime (~NB2 density) + mask-seed variance |
| **B1** | Per-channel block outages, $L = 6\text{h}$ | 16% | 1 | Sub-seasonal bursts (72 steps on 5-min) |
| **B2** | Per-channel block outages, $L = 24\text{h}$ | 16% | 1 | Single-season outage (288 steps on 5-min) |
| **B3** | Per-channel block outages, $L = 168\text{h}$ ($72\text{h}$ on 5-min) | 16% | 1 | Multi-season blackout (breaks simple lag-$m$ fill) |
| **B4** | Boundary gap $48\text{h}$ ($4\text{h}$ on 5-min) + MCAR elsewhere | 16% total | 1 | Forecast-origin artifact test (fully masks boundary zone) |
| **B5** | Simultaneous cross-channel blocks, $L = 24\text{h}$ | 16% | 1 | Total station blackout (eliminates peer rescue) |
| **B6** | Partial-channel: random half of channels get 32% blocks ($L=24\text{h}$), half intact | 16% overall | 1 | Peer-channel rescue (`RQ4b`); score degraded & intact halves separately |
| **B7** | Peak-MNAR: cells above channel's context 80th percentile are 3× more likely masked ($L=6\text{h}$ blocks) | 16% | 1 | Value-dependent missingness; tests peak underestimation bias |

**Exact context count:** Sweep A = `1 + 3 + 1 + 3 = 8` configs; Sweep B = `7` configs → **`15` configs per Tier-1 dataset**.
- Tier 1: `15 configs × 10 windows × 6 datasets` = **`900` contexts**
- Tier 2: `1 natural realization × 10 windows × 4 datasets` = **`40` contexts**
- **Grand total: `940` contexts.**

---

## 4. Model Matrix

### 4.1 Stage 1: 9 Imputers (3 × 3 Families) + 1 Native NaN Reference Arm

| Family | Model | Multivariate? | Context / Windowing | Implementation Details |
|---|---|---|---|---|
| **Reference** | `Native NaN` | N/A | Full 2,048 | Passed raw to `Chronos-2` (`ctx=2048` uni/group + `ctx=512` uni) only |
| **Statistical** | `Linear` | No | Full 2,048 | `interpolate(limit_direction="both")`; Tier-2 reference |
| **Statistical** | `Seasonal-Median + Residual Linear` | No | Full 2,048 | Compute observed-only per-hour-of-week (or hour-of-day) median, subtract, linearly interpolate residuals, add back. Non-circular and ~100× faster than iterative STL |
| **Statistical** | `MICE (Ridge)` | **Yes** | Fit on context | `IterativeImputer(Ridge(), n_nearest_features=20, max_iter=5)` using contemporaneous peers + cyclical time features (sin/cos hour, day-of-week) + each channel's own lag-1 and lag-$m$ |
| **Supervised DL** | `SAITS` *(ESWA 2023)* | **Yes** | 256h / 288 (5m), 50% overlap | `PyPOTS`; diagonally-masked self-attention Transformer |
| **Supervised DL** | `TimesNet` *(ICLR 2023)* | **Yes** | 256h / 288 (5m), 50% overlap | `PyPOTS`; 2D multi-period FFT + CNN |
| **Supervised DL** | `GP-VAE` *(AISTATS 2020)* | **Yes** | 256h / 288 (5m), 50% overlap | `PyPOTS`; Gaussian-process latent prior VAE. Posterior mean/median for main sweep + **`n_sampling_times=10`** for RQ5b |
| **Zero-Shot TSFM** | **`TabPFN-TS` (`TabPFN-3.5`)** *(PriorLabs, Sept 2026)* | **Yes** | Full 2,048 (per-channel ICL table) | `tabpfn-time-series` v1.3+ (`Prior-Labs/tabpfn_3_5`, synthetic prior → **zero real-data pretraining contamination**). Features: calendar + auto-seasonal Fourier features + top-20 correlated contemporaneous peer channels (TabPFN handles NaNs inside peer features natively!). Median (`q=0.5`) for main sweep |
| **Zero-Shot TSFM** | `TSPulse-r1` *(IBM, ICLR 2026)* | **No** *(verified)* | 512, 50% overlap | Verified `mode="common_channel"` in HF `config.json`; enforce explicit 50% stride |
| **Zero-Shot TSFM** | **`TS-ICL v2`** *(EDF-Lab, Dec 2026)* | No | 1,024, 50% overlap | `pip install tsicl`, checkpoint `tsicl-v2.ckpt` (`taharnbl/TS-ICL`). Median (`q=0.5`) for main sweep + 10 draws for RQ5b |

**Unified windowing rule:** All windowed imputers (`SAITS`, `TimesNet`, `GP-VAE`, `TSPulse`, `TS-ICL v2`) use **50% overlapping windows averaged over overlaps**. Full-context imputers (`Linear`, `Seasonal-Median`, `MICE`, `TabPFN-TS`) ingest all 2,048 rows directly.

### 4.2 Stage 2: 7 Active Forecaster Arms + 1 Clean-Only Reference Floor

All active arms output 9 quantiles `[0.1, 0.2, ..., 0.9]` over horizon `H = 192`; **`q=0.5` median** is used for `MASE` across every model.

| Family | Model | Channel Use | Context (`input_size`) | Quantiles / Implementation |
|---|---|---|---|---|
| **Clean Floor** | `SeasonalNaive` | Univariate | 2,048 *(clean contexts only)* | `statsforecast`, `level=[20,40,60,80]` — **not** run × 9 imputers |
| **Statistical** | `AutoETS` *(hourly)* / `MSTL(288) + AutoETS` *(5-min)* | Univariate | 2,048 | `statsforecast`, `level=[20,40,60,80]` |
| **Supervised DL** | `PatchTST` *(ICLR 2023)* | Channel-independent | **512** | `neuralforecast`, `MQLoss([0.1..0.9])` *(+ `DistributionLoss('StudentT')` in RQ5b)* |
| **Supervised DL** | `iTransformer` *(ICLR 2024)* | **Multivariate** | **512** | `neuralforecast`, `n_series=C`, `MQLoss([0.1..0.9])` |
| **Zero-Shot TSFM** | **`Chronos-2 (uni, ctx=512)`** | Univariate | **512** | Matched-context control arm for RQ4a (`PatchTST`/`iTransformer` parity) |
| **Zero-Shot TSFM** | `Chronos-2 (uni, ctx=2048)` | Univariate *(1 series/group)* | 2,048 | Native 9 quantiles *(99 quantiles `[0.01..0.99]` in RQ5b)*; pin HF revision |
| **Zero-Shot TSFM** | `Chronos-2 (group, ctx=2048)` | **Multivariate** *(1 group = window channels)* | 2,048 | Native 9 quantiles; explicit per-(scenario, window) `group_ids` |
| **Zero-Shot TSFM** | `TimesFM` | Univariate | 2,048 | Native 9 quantiles; pin exact checkpoint & verify NaN interpolation |

**Cells per context:** `9 imputers × 7 active arms` (63) + `Native NaN × Chronos-2 (3 arms)` (3) = **66 cells/context**, plus 8 cached clean-context arms (computed once per dataset × window).

---

## 5. Strict Causal Protocol & Training Rules

```
|<---------- Training Region ---------->|<---------------- Evaluation Region ---------------->|
0                        T_train_end = t1 - 2048                                         end
  Fit SAITS, TimesNet, GP-VAE            | ctx(w1) | test(w1) ...  ctx(w10) | test(w10)
  Fit PatchTST, iTransformer             |   (zero rows here ever touch training/validation)
  Validation = last max(3H, 10%) of train
```

1. **Leakage-safe boundary:** `T_train_end = t_1 - 2048`. No row from any evaluation context or test window ever touches fitting, scaling, validation, or early stopping.
2. **Causal imputation:** Window `w_k` receives only `[t_k - 2048, t_k)`. Hard assertions verify `len == 2048`, identical timestamps, and `max(ctx.ds) < min(test.ds)`.
3. **Rolling windows:** `N_WINDOWS = 10`, `H = 192`, spaced over the final 20% of each series (`STRIDE = max(H, (span - H) // 9)` → ~367 steps on 17.5k-row sets [~82% overlap], ~756 steps on 35k-row sets [~63% overlap]). Modeled as **dependent** (§6.3).
4. **Stage-1 DL training (`SAITS`, `TimesNet`, `GP-VAE`):** Train one generalist model per dataset on the training region using **mixed artificial masks** (MCAR + 6h/24h/168h blocks) on observed cells only. In Tier 2, natural NaNs are excluded from loss natively by `PyPOTS`.
5. **Stage-2 DL training (`PatchTST`, `iTransformer`, `input_size=512`):**
   - **Tier 1:** Trained on clean pre-test history.
   - **Tier 2:** Trained on **Linear-imputed pre-test history** (avoids `neuralforecast` `available_mask` zero-filling encoder inputs).
6. **Training seeds:** 1 seed in main sweep + **3 training seeds on 2 anchor datasets** (`EIA-930` hourly + `PeMS-BAY` 5-min).
7. **Multiple-imputation ablation (RQ5b — clean tail handling):**
   - Run on **3 datasets** (`EIA-930`, `USGS`, `Beijing-AQ`) × **2 forecasters** (`Chronos-2 uni`, `PatchTST`) using $K = 10$ draws from **`GP-VAE`** (`n_sampling_times=10`, non-overlapping chunks so overlap averaging doesn't halve variance) and **`TS-ICL v2`** (10 quantile/sample draws).
   - **Exact tail resolution:**
     - **`PatchTST`:** Train a dedicated **`DistributionLoss('StudentT')`** head for RQ5b, yielding an **exact, unbounded analytical CDF** $F_k(y)$ on $(-\infty, +\infty)$ with **zero tail clipping**; invert $\bar{F}(y) = \frac{1}{K}\sum_k F_k(y)$ numerically for $q \in \{0.1..0.9\}$.
     - **`Chronos-2`:** Request a **99-quantile grid** (`[0.01, 0.02, ..., 0.99]`) for each of the $K=10$ draws and invert the piecewise-linear mixture CDF $\bar{F}(y)$; explicitly accept bounded support at `[0.01, 0.99]` (which sits far outside the evaluated `[0.1, 0.9]` endpoints, logging any rare case where $\bar{F}^{-1}(0.1)$ or $\bar{F}^{-1}(0.9)$ touches a boundary).
8. **Engineering rules:** Cache clean forecasts once; load each TSFM once per process and batch contexts per dataset; enforce explicit per-window `group_ids` in Chronos-2; use an explicit `FREQ` dict instead of `pd.infer_freq`.

---

## 6. Metrics & Statistical Analysis

### 6.1 Stage 1 — Imputation Quality (Tier 1, Masked Cells Only)
- **`Imp-sMAE` (primary):** Per-channel MAE on masked cells divided by clean-context `scales[uid]`, macro-averaged across channels.
- **`Imp-sRMSE`:** Per-channel RMSE on masked cells divided by the same `scales[uid]`.
- **Boundary `Imp-sMAE`:** Computed **exclusively on `B4` (48h/4h boundary gap)** where the final zone is 100% masked.
- **Peak `Imp-sMAE` & Peak Signed Bias (`B7`):** Error and signed bias (`mean(y_hat - y) / scales[uid]`) on masked top-20% cells.
- **Efficiency:** Wall-clock seconds per 1,000 channel-steps, peak GPU VRAM (GB), and fallback-NaN count.

### 6.2 Stage 2 — Downstream Forecasting Quality (Observed `y_test`)
- **`sWQL` (primary probabilistic, approx. CRPS):** Macro-averaged across channels of `(2 × mean pinball loss across 9 quantiles) / scales[uid]`. Labeled as an approximation to CRPS (tails outside `[0.1, 0.9]` omitted). *(Aggregate `WQL` saved in CSVs only.)*
- **`MASE` (primary point):** Macro-averaged across channels of `MAE(y, q50) / scales[uid]`.
- **Calibration & Sharpness:** **`ΔPICP-80`** (`PICP80_imp − PICP80_clean`, vs. `Linear` in Tier 2) paired with **`ΔWidth-80`** (`log(mean(q90 − q10)_imp / mean(q90 − q10)_clean)`).
- **Peak Target Signed Bias (`B7`):** Scaled signed error on `y_test` points above the training 80th percentile.
- **Horizon slices (physical time):** Hourly (`0–24h`, `24–96h`, `96–192h`); 5-min (`0–2h`, `2–8h`, `8–16h`). **Reported strictly separately, never pooled.**
- **RQ5a & RQ5c Diagnostics:** Within-dataset **Spearman $\rho(\text{Imp-sMAE}, \Delta\text{sWQL})$** (global vs. boundary on `B4`) and a **win/loss regime heatmap** of best imputer vs. `Chronos-2 (Native NaN)` across `(rate p, gap length L, seasonal strength)`.

### 6.3 Statistical Inference
- **Effect size:** Paired **log-ratio** `log(metric_imp / metric_clean)` (Tier 1) or `log(metric_imp / metric_linear)` (Tier 2), summarized as geometric means. Channels with `scales[uid] < 1e-8` are excluded and counted.
- **Primary analysis population:** Strictly the **$N = 5$ hourly Tier-1 datasets** (`EIA-930`, `ENTSO-E`, `BDG2-clean`, `USGS`, `NYC-TLC`). `PeMS-BAY` (5-min) and Tier-2 sets are analyzed separately.
- **Pre-registered primary endpoint:** `sWQL` log-ratio on `Chronos-2 (uni, ctx=2048)` pooled over `A2 (16% MCAR)` and `B1–B7`.
- **Primary Holm–Bonferroni family (9 confirmatory tests):** Each of the 8 non-Linear imputers vs. `Linear` (8 tests) + best imputer vs. `Native NaN` (1 test). All other RQs (`RQ1`, `RQ4a`, `RQ4b`, `RQ5`) are **exploratory** and reported with CIs only, no p-values.
- **Model & Visualization:** Linear mixed-effects model (`imputer × scenario` fixed effects; random intercepts for `dataset` and `window-within-dataset`) + cluster bootstrap resampling datasets then windows. Display results with **paired forest / dot-and-CI plots** (no CD diagrams at $N=5$).

---

## 7. Caveats & Threats to Validity

1. **Zero-shot vs. in-domain & channel-use partial confounding:** Supervised DL models are 3/3 multivariate and trained in-domain; zero-shot TSFMs are 2 univariate (`TSPulse`, `TS-ICL v2`) + 1 multivariate (`TabPFN-TS`). Use `TabPFN-TS` and `MICE` to separate family vs. channel effects, and frame comparisons as generalists vs. specialists.
2. **Pretraining contamination (reduced, not eliminated):** `TabPFN-3.5` is pretrained purely on synthetic data (zero contamination); for all other TSFMs, tabulate release dates/cutoffs against test-window dates and report recent (2024–2026) vs. legacy subsets separately.
3. **Clean-data selection & hidden upstream fills:** Selecting zero-NaN Tier-1 channels favors well-maintained sensors; `PeMS-BAY` may contain upstream Caltrans fills.
4. **Tier-2 MNAR target filter:** Requiring ≥90% observed `y_test` slightly under-samples the most severe storm periods on `NOAA-Buoys`.
5. **GP-VAE smoothing bias & non-overlapping multi-sample chunks:** `GP-VAE`'s smooth Gaussian prior may under-represent heavy-tailed spikes (`USGS`, `Beijing`, `B7`); multi-sample RQ5b chunks are non-overlapping to avoid halving overlap variance.
6. **TabPFN-TS feature capping on high-channel sets:** Capping peer covariates at top-20 correlated channels keeps `PeMS-BAY` (100 ch) fast and within TabPFN's optimal feature regime; verify latency during Phase 1.
7. **Supervised forecaster staleness:** `PatchTST` and `iTransformer` are not retrained across the 5–10 month test span; `Chronos-2 (ctx=512)` controls for input length but not staleness.
8. **Limited dataset-level power ($N = 5$ hourly Tier-1):** Dataset-level CIs will be wide; exploratory RQs are framed strictly as effect-size estimates rather than confirmatory hypothesis tests.
9. **Phase-1 smoke-test checklist (must pass before full sweep):** Verify `TabPFN-TS (TabPFN-3.5)` peer-covariate imputation speed/NaN handling, `TS-ICL v2` (`tsicl-v2.ckpt`) API & quantiles, `iTransformer + MQLoss` + `PatchTST + DistributionLoss('StudentT')` in `neuralforecast`, exact `timesfm-3.0-pytorch` NaN behavior, and `Chronos-2` 99-quantile output + `ctx=512`/`2048` + `group_ids`.
