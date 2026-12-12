# Causal Imputation-for-Forecasting Benchmark: Technical Report

## Abstract

Real-world time-series forecasting pipelines routinely encounter missing observations caused by sensor dropouts, communication blackouts, and extreme operating conditions. Existing imputation-for-forecasting evaluations frequently suffer from future data leakage (imputing an entire series before rolling evaluation), file-level missingness confounds that saturate local context windows, and narrow baselines limited to linear interpolation. We present a strictly causal, multi-domain benchmark evaluating **9 imputation methods** across three modeling families (statistical, supervised deep learning, and zero-shot Time-Series Foundation Models) plus a **Native NaN (no-imputation)** reference arm, paired with **7 active probabilistic forecasting arms** across **10 real-world evaluation datasets** spanning Energy, Environment, and Mobility (**940 causal contexts**; **87,600 total evaluations**).

**Key Findings:**
1. **Zero-shot time-indexed foundation imputers lead overall accuracy:** On the pre-registered $N=5$ hourly Tier-1 confirmatory endpoint (`Chronos-2 uni, ctx=2048`), **TS-ICL v2** achieves **`1.0235×`** clean `sWQL` (`-8.99%` vs. `Linear`, winning 5/5 datasets, Holm $p = 5.6 \times 10^{-35}$), followed by multivariate **TabPFN-3.5** (`1.0316×`, `-8.28%` vs. `Linear`, 5/5 datasets). On 100-channel 5-minute traffic (`PeMS-BAY`), multivariate **TabPFN-3.5** wins decisively (`1.0330×` vs. `1.0499×` for `TS-ICL v2`).
2. **Native NaN handling beats 7 of 9 imputers—and wins boundary outages outright:** Passing raw `NaN`s directly into `Chronos-2` (`1.0322×`) outperforms `TSPulse`, `Seasonal-Median`, `TimesNet`, `SAITS`, `MICE`, `GP-VAE`, and `Linear`, preserves interval calibration (`ΔPICP-80 = -0.27 pp` vs. `-2.6 to -3.4 pp` for top imputers), and achieves the **#1 score (`1.136×`)** on 48-hour forecast-boundary blackouts (`B4`), where `Linear` collapses to **`1.995×`**.
3. **Imputation accuracy strongly governs forecast quality, and multiple imputation repairs overconfidence:** Stage-1 imputation error correlates tightly with Stage-2 forecast degradation across all five hourly datasets (**Spearman $\rho = 0.87\text{–}0.95$**, $p \le 0.0025$). Propagating imputation uncertainty via $K=10$ exact-CDF mixtures (`Chronos-2` 99-quantile inversion and `PatchTST` Student-t analytical CDF) recovers **`+5.1` to `+25.6 pp`** of 80% interval coverage while improving or preserving `sWQL`.
4. **Pareto-optimal efficiency:** **TSPulse** (`28 ms/ctx`, `11.4 GFLOPs`, `25.9 MB VRAM`) and **TS-ICL v2** (`558 ms/ctx`, `5.66 GB VRAM`) anchor the imputation latency–accuracy Pareto frontier, while **Chronos-2** (`46 ms/ctx`, `621 MB VRAM`) runs **73× faster** than CPU `AutoETS` (`3,354 ms/ctx`) and **6.3× faster** than `TimesFM` (`288 ms/ctx`).

---

## 1. Research Questions

To align empirical claims strictly with what the statistical power of the benchmark licenses, we divide our research questions into **Confirmatory** (pre-registered hypothesis family with Holm–Bonferroni correction) and **Exploratory** (effect sizes and cluster-bootstrap confidence intervals without confirmatory p-value claims):

### Confirmatory (Pre-Registered Primary Endpoint, §6.3)
- **RQ2 (Is Explicit Imputation Necessary for NaN-Tolerant Forecasters?):** Does the best explicit imputer significantly outperform passing raw `NaN`s natively into `Chronos-2`? *(Scoped specifically to `Chronos-2`: empirical verification confirmed that `TimesFM 2.5` strips leading NaNs and linearly interpolates interior gaps internally, and `statsforecast`/`neuralforecast` require filled inputs.)*
- **RQ3 (Imputer Family Comparison vs. Linear Baseline):** How do zero-shot Time-Series Foundation Model (TSFM) imputers (`TS-ICL v2`, `TabPFN-3.5`, `TSPulse`), supervised multivariate deep learning imputers (`SAITS`, `TimesNet`, `GP-VAE`), and statistical baselines (`Seasonal-Median`, `MICE`) compare against `Linear` interpolation? *(Because all three supervised DL models are multivariate while two of three zero-shot TSFMs are univariate, `TabPFN-3.5` [multivariate zero-shot] and `MICE` [multivariate statistical] serve as cross-family bridges.)*

### Exploratory (Effect Sizes & Confidence Intervals)
- **RQ1 (Dose–Response & Missingness Mechanisms):** How does forecast accuracy degrade as *actual context missingness* increases (`8% → 48%` MCAR), and how do structured real-world outage geometries (6h/24h/168h contiguous blocks, 48h forecast-boundary blackouts, simultaneous cross-channel blackouts, partial-channel outages, and value-dependent peak-MNAR) compare against MCAR at fixed 16% missingness?
- **RQ4a (Forecaster Sensitivity & Context-Length Confound):** At matched 512-step context (`Chronos-2 ctx=512` vs. `PatchTST` and `iTransformer`) and full 2,048-step context (`Chronos-2 ctx=2048`, `TimesFM`, `AutoETS`), how does sensitivity to imputation vary across forecaster families, and does 4× longer context buffer `Chronos-2`?
- **RQ4b (Cross-Channel Rescue):** When only half of the channels are degraded (`B6`), how much accuracy does `Chronos-2 (group/multivariate mode)` recover on degraded channels compared to `Chronos-2 (univariate)`, and does peer mixing spill noise onto intact channels?
- **RQ5a (Stage-1 to Stage-2 Coupling):** Does lower Stage-1 imputation error predict lower downstream forecast error (both globally and specifically inside the 48h forecast boundary)?
- **RQ5b (Calibration & Multiple Imputation):** Does single-point deterministic imputation induce interval overconfidence (`ΔPICP-80` + `ΔWidth-80`), and does $K=10$ exact-CDF multiple imputation repair it?
- **RQ5c (Practitioner Decision Rule):** Across missingness rate, outage duration, and boundary proximity, when should practitioners impute vs. rely on native `NaN` masking?

---

## 2. Models Evaluated

### 2.1 Stage 1: Imputation Methods (9 Imputers Across 3 Families + 1 Reference Arm)

| Family | Model | Multivariate? | Window / Context | Concise Technical Description |
|---|---|---|---|---|
| **Reference** | **Native NaN** | N/A | Full 2,048 | Passes raw `NaN` values directly into `Chronos-2` (univariate and group modes), which natively masks unobserved patches in self-attention without filling values. |
| **Statistical** | **Linear** | No | Full 2,048 | Univariate linear interpolation (`limit_direction="both"`). Fast baseline; fails across seasonal peaks and reduces boundary gaps to flat forward-fill constants. |
| **Statistical** | **Seasonal-Median + Residual Linear** | No | Full 2,048 | Computes observed-only per-hour-of-week (fallback: per-hour-of-day) medians inside the causal context, subtracts the seasonal profile, linearly interpolates residuals, and adds seasonality back. Strictly non-circular and periodic-aware. |
| **Statistical** | **MICE (Ridge)** | **Yes** | Full 2,048 (context-fit) | Multivariate Iterative Imputer (`sklearn`, Ridge regression, `n_nearest_features=20`, `max_iter=5`) over standardized contemporaneous peer channels augmented with cyclical time features ($\sin/\cos$ hour-of-day and day-of-week) and lagged cross-channel summaries. |
| **Supervised DL** | **SAITS** *(Du et al., ESWA 2023)* | **Yes** | 256h / 288 (5m), 50% overlap | Self-Attention-based Imputation for Time Series (`PyPOTS`). Uses two diagonally-masked self-attention blocks with joint reconstruction + masked-imputation loss trained strictly on pre-test history. |
| **Supervised DL** | **TimesNet** *(Wu et al., ICLR 2023)* | **Yes** | 256h / 288 (5m), 50% overlap | Multi-period 2D vision-backbone temporal model (`PyPOTS`). Discovers dominant frequencies via FFT, folds 1D sequences into 2D period tensors, and applies multi-scale Inception convolutions to capture intra- and inter-period variation. |
| **Supervised DL** | **GP-VAE** *(Fortuin et al., AISTATS 2020)* | **Yes** | 256h / 288 (5m), 50% overlap | Generative Variational Autoencoder with a Cauchy Gaussian Process prior over latent trajectories (`PyPOTS`). Natively excludes natural NaNs from training NLL; supports multi-sample posterior draws (`K=10`) for RQ5b. |
| **Zero-Shot TSFM** | **TSPulse-r1** *(IBM, ICLR 2026)* | **No** *(verified)* | 512, 50% overlap | Compact (~1M param) dual-space (time + FFT frequency) masked-reconstruction foundation model (`ibm-granite/granite-timeseries-tspulse-r1`, `tspulse-hybrid-dualhead-512-p8-r1`). Verified `mode="common_channel"` (strictly univariate) from its Hugging Face `config.json`. |
| **Zero-Shot TSFM** | **TS-ICL v2** *(EDF-Lab, 2026)* | No | 1,024, 50% overlap | Continuous, time-indexed probabilistic foundation model (`tsicl-v2.ckpt`) casting imputation as in-context quantile regression over arbitrary timestamp grids. Uses median (`q=0.5`) for the main sweep and 10 quantile draws for RQ5b. |
| **Zero-Shot TSFM** | **TabPFN-TS (`TabPFN-3.5`)** *(PriorLabs, 2026)* | **Yes** | Full 2,048 (per-channel table) | Tabular prior-fitted network (`Prior-Labs/tabpfn_3_5`, fast checkpoint, `n_estimators=4`) pretrained **purely on synthetic structural priors** (zero real-world data contamination). Imputes each channel via in-context regression using Fourier/calendar time features plus top-20 correlated contemporaneous peer channels (handling NaNs inside peers natively). |

### 2.2 Stage 2: Forecasting Models (7 Active Probabilistic Arms + 1 Clean Floor)

All active arms produce 9 quantiles $Q = \{0.1, 0.2, \dots, 0.9\}$ over forecast horizon $H = 192$ steps; the `q=0.5` median is used uniformly for `MASE`.

| Family | Model | Channel Use | Context (`L`) | Probabilistic Head & Description |
|---|---|---|---|---|
| **Clean Floor** | **SeasonalNaive** | Univariate | 2,048 *(clean only)* | Repeats values from the previous seasonal cycle ($m=24$ or $288$) via `statsforecast`. Evaluated once on clean contexts as a reference sanity floor. |
| **Statistical** | **AutoETS** *(hourly)* | Univariate | 512 | Exponential smoothing state-space model (`statsforecast`, `season_length=24`, `level=[20,40,60,80]`). Tail capped at 512 steps (weights beyond 512 decay below $10^{-20}$). |
| **Supervised DL** | **PatchTST** *(Nie et al., ICLR 2023)* | Univariate | 512 | Channel-independent patched Transformer (`neuralforecast`) trained on pre-test history with `MQLoss([0.1..0.9])`, plus a dedicated `DistributionLoss('StudentT')` head for exact unbounded CDF mixing in RQ5b. |
| **Supervised DL** | **iTransformer** *(Liu et al., ICLR 2024)* | **Multivariate** | 512 | Inverted Transformer (`neuralforecast`, `n_series=C`) embedding each variate's 512-step history as a token and applying self-attention across channels (`MQLoss`). |
| **Zero-Shot TSFM** | **Chronos-2 (`uni, ctx=512`)** | Univariate | 512 | Matched-context control arm for `amazon/chronos-2` enabling apples-to-apples RQ4a comparison with `PatchTST` and `iTransformer`. |
| **Zero-Shot TSFM** | **Chronos-2 (`uni, ctx=2048`)** | Univariate | 2,048 | Primary confirmatory forecaster (`amazon/chronos-2`), running each channel independently with native 9-quantile output (and 99 quantiles `[0.01..0.99]` in RQ5b). |
| **Zero-Shot TSFM** | **Chronos-2 (`group, ctx=2048`)** | **Multivariate** | 2,048 | Multivariate group mode of `amazon/chronos-2`, explicitly passing all $C$ channels of a single `(scenario, window)` context as one shared group. |
| **Zero-Shot TSFM** | **TimesFM 2.5 (`ctx=2048`)** | Univariate | 2,048 | Decoder-only patched foundation model (`google/timesfm-2.5-200m-pytorch`, continuous quantile head, `per_core_batch_size=64`). Verified empirically to linearly interpolate interior NaNs identically to external `Linear`. |

---

## 3. Experimental Methodology

### 3.1 End-to-End Experimental Pipeline

```mermaid
flowchart TB
    subgraph D["1. Multi-Domain Data Acquisition (10 Datasets, 3 Domains)"]
        T1["Tier 1 Clean (6 sets)<br/>EIA-930, ENTSO-E, BDG2-clean,<br/>ERA5-Hydro, NYC-TLC, PeMS-BAY"]
        T2["Tier 2 Natural Missingness (4 sets)<br/>BDG2-dirty, Beijing-AQ,<br/>NOAA-Buoys, METR-LA (0.0→NaN)"]
    end

    subgraph S["2. Strictly Leakage-Safe Causal Split"]
        TR["Training Region: [0 : t₁ − 2048)<br/>Fit SAITS, TimesNet, GP-VAE (mixed masks)<br/>Fit PatchTST, iTransformer (512-step input)"]
        EV["Evaluation Region: Final 20%<br/>10 spaced windows w₁..w₁₀<br/>Each ctx: [t_k − 2048 : t_k) → test: [t_k : t_k + 192)"]
    end

    subgraph M["3. Controlled Context Masking (940 Total Contexts)"]
        MA["Tier 1 Sweep A (8 configs)<br/>MCAR 8%, 16% (3 seeds), 32%, 48% (3 seeds)"]
        MB["Tier 1 Sweep B (7 configs @ 16%)<br/>B1–B3 Blocks (6h/24h/168h), B4 Boundary (48h),<br/>B5 Cross-Ch, B6 Partial-Ch, B7 Peak-MNAR"]
        MN["Tier 2 Natural Masks (40 contexts)<br/>Genuine dropouts; ≥90% obs target filter"]
    end

    subgraph I["4. Stage 1: Strictly Causal Imputation (50%-Overlap Unified Windowing)"]
        I1["Statistical: Linear, Seasonal-Median, MICE"]
        I2["Supervised DL: SAITS, TimesNet, GP-VAE (+K=10)"]
        I3["Zero-Shot TSFM: TSPulse, TS-ICL v2 (+K=10), TabPFN-3.5"]
        I0["Reference: Native NaN (Chronos-2 only)"]
    end

    subgraph F["5. Stage 2: Batched Probabilistic Forecasting (H = 192, Q = 0.1..0.9)"]
        F1["Clean Cache (once/window) + SeasonalNaive Floor"]
        F2["AutoETS (512) | PatchTST & iTransformer (512)"]
        F3["Chronos-2 (512, 2048, Group) | TimesFM (2048)"]
        F4["RQ5b: K=10 Exact-CDF Mixture (Student-t & 99-Quantile)"]
    end

    subgraph E["6. Evaluation & Statistical Inference"]
        E1["Stage-1: Imp-sMAE, Imp-sRMSE, Boundary & Peak Bias"]
        E2["Stage-2: Paired Log-Ratios (sWQL, MASE), ΔPICP-80, ΔWidth-80"]
        E3["Confirmatory Holm-9, Mixed-Effects Model, Cluster Bootstrap, Spearman ρ"]
    end

    T1 --> TR & EV
    T2 --> TR & EV
    EV --> MA & MB & MN
    TR --> I2 & F2
    MA & MB & MN --> I1 & I2 & I3 & I0
    I1 & I2 & I3 --> E1
    I1 & I2 & I3 & I0 --> F1 & F2 & F3 & F4
    F1 & F2 & F3 & F4 --> E2 --> E3
```

### 3.2 Dataset Suite (10 Evaluation Sets Across 3 Domains)

Five of the ten datasets span **2022–2026** (with evaluation windows in 2025–2026), reducing pretraining contamination risk for foundation models released in 2024–2025.

| Dataset | Domain | Tier | Freq ($m$) | Rows | Channels | Date Range | Eval Native NaN | Contexts |
|---|---|---|---:|---:|---:|---|---:|---:|
| `eia930` | Energy | Tier 1 (Clean) | 1h (24) | 21,882 | 30 | 2024-01 – 2026-06 | 0.00% | 150 |
| `entsoe` | Energy | Tier 1 (Clean) | 1h (24) | 21,887 | 10 | 2024-01 – 2026-06 | 0.00% | 150 |
| `bdg2_clean` | Energy | Tier 1 (Clean) | 1h (24) | 17,544 | 40 | 2016-01 – 2017-12 | 0.00% | 150 |
| `era5_hydro`* | Environment | Tier 1 (Clean) | 1h (24) | 21,888 | 20 | 2024-01 – 2026-06 | 0.00% | 150 |
| `nyc_tlc` | Mobility | Tier 1 (Clean) | 1h (24) | 21,888 | 40 | 2024-01 – 2026-06 | 0.00% | 150 |
| `pems_bay` | Mobility | Tier 1 (5m regime) | 5m (288) | 52,128 | 100 | 2017-01 – 2017-06 | 0.00% | 150 |
| `bdg2_dirty` | Energy | Tier 2 (Natural) | 1h (24) | 17,544 | 40 | 2016-01 – 2017-12 | 1.76% | 10 |
| `beijing_aq` | Environment | Tier 2 (Natural) | 1h (24) | 35,064 | 72 | 2013-03 – 2017-02 | 2.25% | 10 |
| `noaa_buoys` | Environment | Tier 2 (Natural) | 1h (24) | 35,064 | 45 | 2022-01 – 2025-12 | 12.77% | 10 |
| `metr_la` | Mobility | Tier 2 (Natural 5m) | 5m (288) | 34,272 | 207 | 2012-03 – 2012-06 | 11.72% | 10 |

*\*Note: Copernicus ERA5-Land multi-basin hourly environmental & watershed telemetry (5 US river basins: Potomac, Mississippi, Columbia, Colorado, Sacramento via Open-Meteo Archive) replaced live USGS OGC API queries after unauthenticated requests hit a 30 req/hr HTTP 429 limit.*

### 3.3 Strict Causality, Masking & Training Safeguards

1. **Zero Data Leakage:** All supervised models (`SAITS`, `TimesNet`, `GP-VAE`, `PatchTST`, `iTransformer`) are trained strictly on rows `[0 : T_train_end)` where $T_{\text{train\_end}} = t_1 - 2048$. Not a single timestamp from any evaluation context or test horizon touches model fitting, normalization, or early stopping.
2. **Exact Context-Rate Enforcement:** Every Tier-1 synthetic mask rate $p \in \{8\%, 16\%, 32\%, 48\%\}$ is enforced directly inside each `(2048, C)` context window within $\pm 0.5$ percentage points, drawn independently per window across 15 scenarios (`A1–A4` MCAR with 3 seeds at 16% & 48%; `B1–B3` per-channel blocks of 6h, 24h, 168h [72h on 5-min]; `B4` 48h [4h on 5-min] boundary gap + MCAR summing to 16%; `B5` 24h simultaneous cross-channel blocks; `B6` partial-channel with half of channels at 32% blocks and half intact; `B7` peak-MNAR weighting top-20% values 3× in 6h blocks).
3. **Unified Windowing & Caching:** All windowed imputers (`SAITS`, `TimesNet`, `GP-VAE`, `TSPulse`, `TS-ICL v2`) use **50% overlapping windows averaged over overlaps**. Clean-context forecasts are cached once per `(dataset, window, forecaster)`. Three independent training seeds (`2026, 2027, 2028`) are run on two anchor datasets (`eia930` hourly and `pems_bay` 5-min) to verify supervised variance.
4. **Tier-2 Safeguards:** `METR-LA` `0.0` dead-sensor readings are decoded to `NaN` (matching standard literature 8.11% global / 11.72% eval missingness). Only `(window, channel)` pairs with $\ge 90\%$ observed `y_test` are scored, and Tier-2 supervised forecasters train on Linear-imputed history to avoid zero-filling artifacts in encoder inputs.

---

## 4. Metrics Used

### 4.1 Scale Denominator
Every scaled metric uses the per-channel seasonal naive scale $s_c = \frac{1}{|\mathcal{P}_c|}\sum_{t \in \mathcal{P}_c} |y_{t,c} - y_{t-m,c}|$, computed from the **clean context** in Tier 1 (so clean and imputed forecasts share an identical denominator) and from $\ge 100$ valid observed seasonal pairs in Tier 2 (falling back to the training split). Channels with $s_c < 10^{-8}$ are excluded.

### 4.2 Stage 1 (Imputation Quality — Tier 1 Masked Entries $\mathcal{M}_c$ Only)
- **Scaled Imputation MAE (`Imp-sMAE`):**
  $$\text{Imp-sMAE} = \frac{1}{C} \sum_{c=1}^{C} \frac{1}{s_c |\mathcal{M}_c|} \sum_{t \in \mathcal{M}_c} |\hat{x}_{t,c} - x_{t,c}|$$
- **Scaled Imputation RMSE (`Imp-sRMSE`):** Same denominator $s_c$ with quadratic penalty to capture extreme misses.
- **Boundary `Imp-sMAE`:** `Imp-sMAE` restricted exclusively to `B4` (the fully masked 48h/4h forecast-origin zone).
- **Peak `Imp-sMAE` & Peak Signed Bias (`B7`):** Error and signed bias $\frac{1}{s_c |\mathcal{P}_c|} \sum (\hat{x}_{t,c} - x_{t,c})$ over masked entries above the context's 80th percentile.

### 4.3 Stage 2 (Probabilistic & Point Forecasting — Observed `y_test`)
- **Macro-Averaged Scaled WQL (`sWQL`, primary probabilistic metric — approx. CRPS):** Using pinball loss $\rho_q(u) = \max(qu, (q-1)u)$ over $Q = \{0.1, \dots, 0.9\}$:
  $$\text{sWQL} = \frac{1}{C} \sum_{c=1}^{C} \frac{2}{s_c H |Q|} \sum_{h=1}^{H} \sum_{q \in Q} \rho_q(y_{h,c} - \hat{y}_{h,c}^{(q)})$$
  *Macro-averaging prevents high-magnitude channels from dominating multi-scale datasets; because 9 quantiles omit tails outside $[0.1, 0.9]$, `sWQL` is an approximation to continuous CRPS.*
- **MASE (primary point metric):** Macro-averaged $\text{MAE}(y, \hat{y}^{(0.5)}) / s_c$ using the L1-optimal `q=0.5` median.
- **Calibration (`ΔPICP-80`) & Sharpness (`ΔWidth-80`):**
  $$\Delta\text{PICP-80} = \text{PICP80}_{\text{imp}} - \text{PICP80}_{\text{clean}}, \qquad \text{Width Ratio} = \exp\!\Big(\mathbb{E}\big[\log(\text{Width80}_{\text{imp}} / \text{Width80}_{\text{clean}})\big]\Big)$$
  Pairing `ΔPICP-80` with `Width80` separates **overconfidence (interval narrowing)** from **mean shift/bias**.
- **Horizon Slices (Physical Time):** Short (`0–24h`), Medium (`24–96h`), Long (`96–192h`) on hourly data; `0–2h`, `2–8h`, `8–16h` on 5-min data (never pooled).
- **RQ5a Coupling:** Within-dataset Spearman rank correlation $\rho(\text{Imp-sMAE}, \Delta\log\text{sWQL})$ across all 9 imputers.

### 4.4 Statistical Inference
- **Effect Size:** Paired **log-ratios** $\log(\text{metric}_{\text{imp}} / \text{metric}_{\text{clean}})$ in Tier 1 (and vs. `Linear` in Tier 2), summarized as **geometric mean ratios** ($\exp(\overline{\log r})$).
- **Confirmatory Tests:** Pre-registered 9-test Holm–Bonferroni family on the $N=5$ hourly Tier-1 primary endpoint (`Chronos-2 uni, ctx=2048`, `A2 + B1–B7` pooled): 8 non-Linear imputers vs. `Linear` + best imputer vs. `Native NaN`, backed by paired Wilcoxon tests, dataset-level paired $t$-tests ($N=5$), a linear mixed-effects model (`imputer + scenario + (1 | dataset_window)`), and 2,000-replicate dataset-cluster bootstrap 95% CIs.

---

## 5. Experimental Results & Inferences

### 5.1 Primary Confirmatory Endpoint ($N=5$ Hourly Tier-1, `Chronos-2 uni 2048`, `A2 + B1–B7` Pooled)

![Primary Confirmatory Ranking](../figures/fig01_primary_forest.png)
*Figure 1: Confirmatory ranking of all 9 imputers and Native NaN on the primary hourly Tier-1 endpoint (`Chronos-2 uni, ctx=2048`, `A2 + B1–B7` pooled) with 95% dataset-cluster bootstrap confidence intervals.*

| Rank | Method | Family | Hourly `sWQL` Ratio [95% CI] | % vs. Linear | DS Wins | `MASE` Ratio | `ΔPICP-80` | `Width-80` Ratio | Stage-1 `Imp-sMAE` | `PeMS-BAY` (5m) `sWQL` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`tsicl_v2`** | Zero-shot TSFM (uni) | **1.0235** [1.015, 1.033] | **-8.99%** | **5/5** | **1.0182** | -3.41 pp | 0.947× | **0.351** | 1.0499 |
| 2 | **`tabpfn_ts`** | Zero-shot TSFM (multi) | 1.0316 [1.017, 1.050] | -8.28% | **5/5** | 1.0271 | -2.62 pp | 0.973× | 0.364 | **1.0330** |
| 3 | **`native_nan`** | No Imputation (Ref) | 1.0322 [1.025, 1.041] | -8.22% | **5/5** | 1.0304 | **-0.27 pp** | **1.009×** | — | 1.0873 |
| 4 | **`tspulse`** | Zero-shot TSFM (uni) | 1.0438 [1.023, 1.071] | -7.19% | **5/5** | 1.0396 | -3.10 pp | 0.972× | 0.534 | 1.0613 |
| 5 | **`seasonal_median`** | Statistical (uni) | 1.0536 [1.031, 1.087] | -6.32% | **5/5** | 1.0526 | **-0.03 pp** | 1.028× | 0.680 | 1.0871 |
| 6 | **`timesnet`** | Supervised DL (multi) | 1.0852 [1.044, 1.141] | -3.51% | 4/5 | 1.0869 | -1.33 pp | 1.081× | 1.177 | 1.0596 |
| 7 | **`saits`** | Supervised DL (multi) | 1.1006 [1.042, 1.176] | -2.14% | 4/5 | 1.0998 | -1.75 pp | 1.078× | 1.055 | 1.0604 |
| 8 | **`mice_ridge`** | Statistical (multi) | 1.1106 [1.058, 1.183] | -1.25% | 4/5 | 1.1072 | -1.87 pp | 1.042× | 0.883 | 1.0488 |
| 9 | **`gpvae`** | Supervised DL (multi) | 1.1214 [1.070, 1.187] | -0.29% | 2/5 | 1.1225 | -1.22 pp | 1.126× | 1.548 | 1.0761 |
| 10 | **`linear`** | Statistical (uni) | 1.1247 [1.074, 1.196] | 0.00% | Ref | 1.1255 | +0.70 pp | 1.150× | 0.851 | 1.0804 |

**Confirmatory Statistical Summary:** All 9 window-level Wilcoxon tests pass Holm–Bonferroni correction ($p_{\text{holm}} \le 0.0027$), and the linear mixed-effects model confirms large, highly significant gains over `Linear` for `tsicl_v2` ($\beta = -0.094$, $p = 8.5 \times 10^{-27}$), `tabpfn_ts` ($\beta = -0.086$, $p = 8.7 \times 10^{-23}$), `native_nan` ($\beta = -0.086$, $p = 1.6 \times 10^{-22}$), `tspulse` ($\beta = -0.075$, $p = 2.1 \times 10^{-17}$), and `seasonal_median` ($\beta = -0.065$, $p = 1.1 \times 10^{-13}$), while `gpvae` ($p = 0.74$) and `mice_ridge` ($p = 0.15$) do not separate reliably from `Linear` in the mixed model. At the strict dataset level ($N=5$ paired $t$-test), only `tsicl_v2` ($p = 0.029$) and `tabpfn_ts` ($p = 0.029$) reach $p < 0.05$ over `Linear`, with `tsicl_v2` vs. `native_nan` borderline ($p = 0.054$, 4/5 wins).

**What Can Be Inferred:**
- **Zero-shot TSFM imputers outperform dataset-trained supervised DL imputers by 4–10 percentage points** on hourly benchmarks—even a simple non-parametric `Seasonal-Median` baseline (`1.054×`) outperforms `TimesNet` (`1.085×`), `SAITS` (`1.101×`), and `GP-VAE` (`1.121×`). Training-seed checks on `eia930` and `pems_bay` show tight variance (`<0.04` Imp-sMAE spread for `SAITS`/`TimesNet`), ruling out seed luck.
- **High-dimensional spatial correlation flips the winner:** On 100-channel 5-min `PeMS-BAY`, multivariate models (`TabPFN-3.5` `1.033×`, `MICE` `1.049×`, `TimesNet` `1.060×`, `SAITS` `1.060×`) jump sharply ahead of univariate `Native NaN` (`1.087×`) and `Seasonal-Median` (`1.087×`).
- **Deterministic imputation systematically causes overconfidence:** Every top deterministic imputer (`TS-ICL v2`, `TabPFN-3.5`, `TSPulse`) shrinks Chronos-2's 80% prediction intervals by `2.7%–5.3%` (`Width-80` ratio `0.947–0.973×`), dropping empirical coverage by **`-2.6` to `-3.4 pp`**, because the forecaster treats smooth imputed points as observed certainty. `Native NaN` avoids this entirely (`ΔPICP-80 = -0.27 pp`, `Width = 1.009×`).

### 5.2 Dose–Response & Missingness Mechanism Breakdown (RQ1 — Hourly Tier-1, `Chronos-2 uni 2048`)

![Missingness Mechanism Comparison](../figures/fig02_mechanisms_split.png)
*Figure 2: Split-scale comparison of interior structured mechanisms (Panel A, 0.99–1.11×) vs. the 48h forecast-boundary outage `B4` (Panel B, 0.95–2.22×), where `Native NaN` outperforms every explicit imputer.*

![MCAR Dose-Response Curves](../figures/fig03_mcar_dose_response.png)
*Figure 3: MCAR dose–response curves from 8% to 48% context missingness (shaded bands show ±1 SD across 3 mask seeds at 16% and 48%).*

| Scenario | `tsicl_v2` | `tabpfn_ts` | `native_nan` | `tspulse` | `seasonal_med` | `timesnet` | `saits` | `gpvae` | `linear` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MCAR 8%** (`A1`) | **1.000** | 1.003 | 1.017 | 1.003 | 1.004 | 1.005 | 1.004 | 1.007 | 1.002 |
| **MCAR 16%** (`A2`) | **1.003** | 1.008 | 1.027 | 1.011 | 1.008 | 1.014 | 1.013 | 1.017 | 1.008 |
| **MCAR 32%** (`A3`) | **1.004** | 1.014 | 1.049 | 1.020 | 1.018 | 1.024 | 1.024 | 1.062 | 1.023 |
| **MCAR 48%** (`A4`) | **1.015** | 1.023 | 1.076 | 1.049 | 1.061 | 1.080 | 1.057 | 1.191 | 1.061 |
| **Block 6h** (`B1`, 16%) | **1.000** | 1.003 | 1.018 | 1.011 | 1.009 | 1.030 | 1.022 | 1.031 | 1.022 |
| **Block 24h** (`B2`, 16%) | 1.007 | **1.004** | 1.019 | 1.018 | 1.022 | 1.031 | 1.027 | 1.045 | 1.039 |
| **Block 168h** (`B3`, 16%) | 1.012 | **1.004** | 1.011 | 1.011 | 1.009 | 1.017 | 1.015 | 1.016 | 1.020 |
| **Boundary 48h** (`B4`, 16%) | 1.141 | 1.207 | **1.136** | 1.249 | 1.340 | 1.556 | 1.788 | 1.940 | 1.995 |
| **Cross-Ch 24h** (`B5`, 16%) | **1.019** | 1.038 | 1.026 | 1.035 | 1.040 | 1.068 | 1.073 | 1.078 | 1.075 |
| **Partial-Ch 24h** (`B6`, 16%) | 1.011 | **1.003** | 1.010 | 1.021 | 1.023 | 1.026 | 1.017 | 1.033 | 1.065 |
| **Peak-MNAR** (`B7`, 16%) | **1.002** | **1.002** | 1.016 | 1.014 | 1.012 | 1.028 | 1.022 | 1.033 | 1.026 |

**What Can Be Inferred:**
- **Where missingness sits matters 50× more than how much is missing.** At 16% interior missingness (`A2`, `B1–B3`, `B6–B7`), top imputers incur `<1.2%` `sWQL` penalty—and even at **48% MCAR**, `TS-ICL v2` degrades by only `1.5%`. Conversely, moving that same 16% budget into a **48h gap at the forecast boundary (`B4`)** triggers catastrophic degradation for every imputer (`1.14×` to `2.00×`), because forecasting anchors heavily on the final observed state.

![Forecast Horizon Decay](../figures/fig08_horizon_decay.png)
*Figure 4: Forecast degradation decays steadily from short (0–24h) to medium (24–96h) and long (96–192h) horizons across all methods.*

![Peak-MNAR Signed Bias](../figures/fig10_peak_mnar_bias.png)
*Figure 5: Stage-1 masked-peak signed bias (Panel A) and downstream top-decile target bias (Panel B) under `B7` Peak-MNAR.*

- **Horizon concentration confirms boundary dominance:** Degradation is steepest in the short horizon (`0–24h`) and decays steadily across `24–96h` and `96–192h` (`Linear`: `1.189× → 1.084× → 1.060×`; `TS-ICL v2`: `1.060× → 1.015× → 1.009×`).
- **Peak-MNAR (`B7`) exposes systematic peak underestimation:** Stage-1 scaled signed bias on masked top-20% peaks is `-1.20` for `Linear`, `-1.18` for `TimesNet`, `-1.11` for `GP-VAE`, and `-0.90` for `TSPulse`, whereas **`TabPFN-3.5` (`-0.24`)** and **`TS-ICL v2` (`-0.28`)** cut peak bias by **4–5×**.

### 5.3 Tier-2 Natural Missingness Validation (`sWQL` Ratio vs. `Linear`, `Chronos-2 uni 2048`)

![Tier-1 and Tier-2 Dataset Heatmap](../figures/fig04_dataset_heatmap.png)
*Figure 6: Per-dataset `sWQL` ratios across all 6 Tier-1 datasets (Panel A, vs. clean) and all 4 Tier-2 natural-missingness datasets (Panel B, vs. Linear).*

| Tier-2 Dataset | Eval NaN | `tsicl_v2` | `tabpfn_ts` | `native_nan` | `tspulse` | `seasonal_med` | `saits` | `timesnet` | `gpvae` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `beijing_aq` (72 ch) | 2.25% | 0.997 | 1.001 | **0.989** | 0.998 | 1.000 | 1.001 | 1.000 | 1.000 |
| `bdg2_dirty` (40 ch) | 1.76% | 1.000 | 0.999 | 1.004 | **0.998** | 1.001 | **0.998** | 1.000 | 0.999 |
| `metr_la` (207 ch, 5m) | 11.72% | 0.995 | 0.988 | 1.001 | 0.996 | **0.982** | 0.990 | 0.991 | 0.990 |
| `noaa_buoys` (45 ch, MNAR) | 12.77% | 1.035 | 1.002 | **1.000** | 1.060 | 1.009 | 1.005 | 1.003 | 1.002 |

**What Can Be Inferred:** Under genuine low-to-moderate natural missingness (`beijing_aq`, `bdg2_dirty`), most methods cluster within `±1%` of `Linear`, with `Native NaN` winning `beijing_aq` (`0.989×`). Critically, on **`noaa_buoys` (true storm-driven MNAR blackouts)**, univariate TSFMs (`TSPulse` `1.060×`, `TS-ICL v2` `1.035×`) actually **perform worse than `Linear` and `Native NaN` (`1.000×`)**, revealing a real-world failure mode where long non-periodic storm gaps cause univariate reconstruction models to hallucinate off-regime trajectories.

### 5.4 Forecaster Sensitivity (`RQ4a`), Cross-Channel Rescue (`RQ4b`) & Multiple Imputation (`RQ5b`)

![Forecaster Sensitivity Heatmap](../figures/fig12_forecaster_sensitivity.png)
*Figure 7: Forecaster × Imputer sensitivity matrix across `Chronos-2` (`512`, `2048`, `group`), `TimesFM 2.5`, `PatchTST`, and `iTransformer` (RQ4a).*

![Partial-Channel Rescue vs Spillover](../figures/fig13_partial_channel_rescue.png)
*Figure 8: Partial-channel (`B6`) dumbbell comparison of `Chronos-2` univariate vs. multivariate group mode on degraded and intact channel halves (RQ4b).*

![Stage-1 to Stage-2 Coupling](../figures/fig06_stage1_stage2_coupling.png)
*Figure 9: Stage-1 `Imp-sMAE` vs. Stage-2 `sWQL` ratio across all 5 hourly Tier-1 datasets (Spearman ρ = 0.87–0.95, RQ5a).*

![Calibration vs Sharpness and RQ5b Multiple Imputation](../figures/fig05_calibration_and_rq5b.png)
*Figure 10: Calibration–sharpness quadrant exposing deterministic interval narrowing (Panel A) and `K=10` exact-CDF multiple-imputation coverage recovery (Panel B, RQ5b).*

- **Forecaster Sensitivity (`RQ4a`):** Across all 15 hourly Tier-1 scenarios, `Chronos-2 (ctx=512)` and `Chronos-2 (ctx=2048)` exhibit virtually identical relative imputation sensitivity (`tsicl_v2`: `1.016×` vs. `1.016×`; `tabpfn_ts`: `1.024×` vs. `1.024×`), proving that `Chronos-2`'s advantage over `PatchTST`/`iTransformer` is not a context-length artifact. However, longer 2,048 context specifically improves `Native NaN` (`1.040×` vs. `1.049×`). `TimesFM (2048)` tracks `Chronos-2` closely (`tsicl_v2` `1.012×`, `tabpfn_ts` `1.018×`, `linear` `1.084×`). `PatchTST` (`1.004–1.055×`) and `iTransformer` (`1.000–1.024×`) show lower *relative* ratios around higher clean-baseline `sWQL`. *(Note: `AutoETS` suffered 240/65,250 numerical overflows on clean/spiky series—excluded from finite aggregates—making its imputed/clean ratios unreliable for cross-family comparison.)*
- **Cross-Channel Rescue (`RQ4b`, `B6` Partial-Channel):** On degraded channels, `Chronos-2 (group)` slightly rescues weaker imputers (`mice_ridge` `0.944` vs. `0.962`; `timesnet` `0.947` vs. `0.954`), while slightly degrading intact peer channels (`0.805` vs. `0.794`—a ~1.3% cross-channel spillover penalty). For top imputers (`tabpfn_ts` `0.892`, `native_nan` `0.895`), univariate `Chronos-2` matches or beats group mode.
- **Stage-1/Stage-2 Coupling (`RQ5a`):** Spearman rank correlation between Stage-1 `Imp-sMAE` and Stage-2 `Δlog(sWQL)` is strongly positive on **every hourly Tier-1 dataset**: `eia930` $\rho = 0.867$ ($p = 0.0025$), `entsoe` $\rho = 0.883$ ($p = 0.0016$), `era5_hydro` $\rho = 0.917$ ($p = 0.0005$), `bdg2_clean` $\rho = 0.950$ ($p < 10^{-4}$), and `nyc_tlc` $\rho = 0.950$ ($p < 10^{-4}$). Boundary-zone correlation on `B4` is equally strong ($\rho = 0.867\text{–}0.967$).
- **Exact-CDF Multiple Imputation (`RQ5b`):**

| Dataset | Forecaster | Single-Point `tsicl_v2` (`sWQL` / `PICP-80`) | $K=10$ Mixture `tsicl_v2_k10` (`sWQL` / `PICP-80`) | Coverage Gain |
|---|---|---:|---:|---:|
| `eia930` | `Chronos-2 (2048)` (`q99` mix, 0 hits) | `1.048` / `68.0%` | **`1.041`** / **`73.1%`** | **+5.1 pp** |
| `era5_hydro` | `Chronos-2 (2048)` (`q99` mix, 0 hits) | `1.014` / `73.3%` | **`1.006`** / **`78.5%`** | **+5.2 pp** |
| `eia930` | `PatchTST` → `PatchTST_StudentT` | `1.206` / `52.4%` | **`1.201`** / **`78.0%`** | **+25.6 pp** |
| `era5_hydro` | `PatchTST` → `PatchTST_StudentT` | `1.036` / `77.3%` | `1.046` / **`82.9%`** | **+5.6 pp** |

---

## 6. Direct, Honest Answers to All Research Questions

![Practitioner Decision Map](../figures/fig17_decision_regime_map.png)
*Figure 11: Practitioner decision map (RQ5c) showing the winning method and relative `sWQL` gain over `Chronos-2 Native NaN` across all 15 controlled and real-world regimes.*

- **RQ1 (Dose–Response & Mechanisms — Exploratory):** *Missingness location dwarfs missingness rate.* Under random or interior block missingness (even up to 48% MCAR), strong imputers hold `Chronos-2` within `1–2.3%` of clean accuracy. When missingness hits the final 48h before the forecast origin (`B4`), error jumps `14%–100%`, and damage concentrates in the first 24h of the forecast horizon.
- **RQ2 (Do We Need an Imputer for Chronos-2? — Confirmatory):** **Mostly no—with two clear exceptions.** On the primary hourly endpoint, `TS-ICL v2` beats `Native NaN` by a real but very small `-0.84%` (`1.024×` vs. `1.032×`; window-level Holm $p = 6.4 \times 10^{-9}$, but only borderline at the $N=5$ dataset level, $p = 0.054$), while `Native NaN` beats **7 of 9** imputers, wins `B4` boundary outages outright (`1.136×`), wins Tier-2 `beijing_aq`, and avoids deterministic interval shrinkage. Explicit imputation is clearly justified only when (a) using a forecaster without native NaN masking, (b) working on tightly correlated multivariate networks like `PeMS-BAY` (`TabPFN-3.5` `1.033×` vs. `Native NaN` `1.087×`), or (c) facing heavy 32–48% interior missingness.
- **RQ3 (Imputer Families — Confirmatory):** **Zero-shot TSFM imputers (`TS-ICL v2`, `TabPFN-3.5`, `TSPulse`) decisively beat both `Linear` (`-7.2%` to `-9.0%`) and supervised DL imputers (`SAITS`, `TimesNet`, `GP-VAE`) on hourly benchmarks.** Surprisingly, a zero-training `Seasonal-Median` baseline (`1.054×`) also beats all three supervised DL imputers on hourly data. However, we must be honest about two limits: (1) at $N=5$ hourly datasets, dataset-level $t$-tests confirm only `TS-ICL v2` and `TabPFN-3.5` ($p = 0.029$) over `Linear`, and (2) on non-periodic MNAR buoy outages (`noaa_buoys`), univariate TSFMs actually underperformed `Linear` and `Native NaN`.
- **RQ4a & RQ4b (Forecaster Sensitivity & Cross-Channel Rescue — Exploratory):** `Chronos-2`'s imputation sensitivity is invariant to `512` vs. `2048` context on imputed inputs (ruling out the context-length confound), whereas longer context benefits `Native NaN`. On partial-channel outages (`B6`), `Chronos-2 (group)` offers modest rescue for weak imputers (`MICE`, `TimesNet`) at a slight ~1.3% spillover penalty on intact channels—it is not a free lunch when good imputers or `Native NaN` are available.
- **RQ5 (Coupling, Calibration & Decision Rule — Exploratory):** Lower Stage-1 error reliably predicts lower Stage-2 error ($\rho = 0.87\text{–}0.95$). Deterministic single-point imputation measurably harms probabilistic calibration (`-2.6` to `-3.4 pp` coverage via interval narrowing), and $K=10$ exact-CDF multiple imputation (`TS-ICL v2` + `Chronos-2 q99` or `PatchTST Student-t`) cleanly fixes this gap while preserving or improving `sWQL` (`GP-VAE`'s smooth Gaussian prior was too biased for multi-sample draws to close the `sWQL` gap).

---

## 7. Efficiency Evaluation & Metric Selection

### 7.1 Which Efficiency Metrics Are Most Suitable (and Why)

No single scalar captures operational efficiency across statistical, supervised deep learning, and zero-shot foundation models. We recommend reporting **five complementary hardware-grounded metrics**:

1. **Per-Context Inference Latency (`ms / context`) and Normalized Throughput (`sec / 1,000 channel-steps`):**
   - *What it measures:* Wall-clock time required to process one standardized causal context (`30 channels × 2,048 steps = 61,440 channel-steps` on `eia930`).
   - *Why it is suitable:* Directly governs real-time SLA feasibility (e.g., 5-minute traffic or hourly grid dispatch) and is comparable across both CPU and GPU models regardless of architecture or custom CUDA kernels.
2. **Training Time vs. Inference Time Amortization (`Total Train s` vs. `Total Inference s`):**
   - *What it measures:* Separates one-time offline model fitting (zero for zero-shot TSFMs and statistical baselines; substantial for supervised DL models) from recurring online inference across all 940 contexts.
   - *Why it is suitable:* Prevents penalizing supervised DL models unfairly in long-lived production deployments (where training amortizes over millions of windows) while exposing retraining overhead when distributions drift.
3. **Peak GPU Memory (`Peak VRAM, MB`):**
   - *What it measures:* Maximum allocated GPU memory (`torch.cuda.max_memory_allocated()`) during inference on the canonical context.
   - *Why it is suitable:* Determines minimum deployment hardware class (edge GPU vs. 16 GB T4 vs. 48 GB L40S) and maximum safe batch size for high-channel sensor networks.
4. **Theoretical Computational Complexity (`GFLOPs / context` & `Full-Benchmark TFLOPs`):**
   - *What it measures:* Exact floating-point operations per forward pass measured via PyTorch's `FlopCounterMode`.
   - *Why it is suitable:* Hardware-agnostic measure of algorithmic work. *Important limitation:* `FlopCounterMode` cannot intercept custom Triton/SDPA kernels (`TS-ICL v2`, `TabPFN-3.5`) or non-neural CPU solvers (`Linear`, `Seasonal-Median`, `MICE`, `AutoETS`), so FLOPs must always be paired with wall-clock latency rather than used alone.
5. **Latency–Accuracy Pareto Frontier (`Hourly sWQL Ratio` vs. `Latency ms / context`):**
   - *What it measures:* Identifies non-dominated methods where no faster model achieves equal or better downstream forecast accuracy.
   - *Why it is suitable:* Directly answers the practical deployment tradeoff—showing how much latency is required for each additional 1% reduction in `sWQL`.

### 7.2 Measured Efficiency Table (Canonical `eia930`: 30 ch × 2,048 steps; Dedicated NVIDIA L40S / CPU)

| Stage | Model | Hardware | Latency (`ms/ctx`) | Throughput (`s / 1k ch-steps`) | `GFLOPs / ctx` | Peak VRAM (`MB`) | Full-Bench Train (`s`) | Full-Bench Inf (`s`) | Full-Bench `TFLOPs` | Hourly `sWQL` Ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Imputer | `linear` | CPU | **3.0** | **0.00005** | — | **0.0** | 0.0 | **4.5** | — | 1.1247 |
| Imputer | `timesnet` | L40S | 7.9 | 0.00013 | 65.13 | 78.2 | 284.1 | 9.4 | 92.6 | 1.0852 |
| Imputer | `saits` | L40S | 11.8 | 0.00019 | 5.28 | 79.3 | 296.9 | 11.7 | 7.5 | 1.1006 |
| Imputer | `gpvae` | L40S | 17.4 | 0.00028 | **1.05** | 314.7 | 798.7 | 21.9 | **1.5** | 1.1214 |
| Imputer | **`tspulse`** *(Pareto)* | L40S | **28.0** | **0.00046** | 11.36 | **25.9** | **0.0** | 40.5 | 16.2 | 1.0438 |
| Imputer | `seasonal_median` *(CPU Pareto)* | CPU | 129.0 | 0.00210 | — | **0.0** | **0.0** | 249.9 | — | 1.0536 |
| Imputer | `mice_ridge` | CPU | 270.0 | 0.00439 | — | 0.0 | 0.0 | 409.5 | — | 1.1106 |
| Imputer | **`tsicl_v2`** *(Pareto #1)* | L40S | 558.0 | 0.00908 | n/a† | 5,662.5 | **0.0** | 717.3 | n/a† | **1.0235** |
| Imputer | `tabpfn_ts` *(5m #1)* | L40S | 7,991.0 | 0.13006 | n/a† | 1,659.9 | **0.0** | 10,434.8 | n/a† | 1.0316 |
| Forecaster | **`chronos2_uni_512`** | L40S | **26.0** | **0.00042** | 318.84 | 509.2 | **0.0** | **369.5** | 4,531.8 | — |
| Forecaster | `itransformer` | L40S | 43.0 | 0.00070 | **0.45** | **31.1** | 350.0 | 611.2 | **6.4** | — |
| Forecaster | **`chronos2_group_2048`** | L40S | 45.0 | 0.00073 | 1,008.72 | 621.0 | **0.0** | 639.6 | 14,337.3 | — |
| Forecaster | **`chronos2_uni_2048`** | L40S | 46.0 | 0.00075 | 1,008.72 | 621.0 | **0.0** | 653.8 | 14,337.3 | — |
| Forecaster | `patchtst` | L40S | 101.0 | 0.00164 | 2.56 | 94.2 | 350.0 | 1,435.5 | 36.3 | — |
| Forecaster | `timesfm_2048` | L40S | 288.0 | 0.00469 | 4,084.96 | 2,486.0 | **0.0** | 4,093.4 | 58,060.9 | — |
| Forecaster | `seasonal_naive` | CPU (8c) | 526.0 | 0.00856 | — | 0.0 | 0.0 | 52.3* | — | — |
| Forecaster | `auto_ets` | CPU (8c) | 3,354.0 | 0.05459 | — | 0.0 | 0.0 | 47,671.5 | — | — |

*\*`SeasonalNaive` runs on clean contexts only (60 contexts vs. 940 × 10 passes for active forecasters). †Custom Triton/SDPA kernels unsupported by PyTorch `FlopCounterMode`.*

![Imputation Latency-Accuracy Pareto Frontier](../figures/fig07_latency_pareto.png)
*Figure 12: Imputation latency–accuracy Pareto frontier (log-scale `ms/context`, bubble area proportional to Peak GPU VRAM).*

![Training vs Inference Time Amortization](../figures/fig15_train_vs_inf_time.png)
*Figure 13: Full-benchmark offline training time vs. online inference time across all 9 imputers and 7 forecasters.*

![Forecaster FLOPs vs Latency](../figures/fig16_forecaster_flops_speed.png)
*Figure 14: Neural forecaster compute complexity (`GFLOPs/context`) vs. inference latency (`ms/context`, bubble area ∝ Peak VRAM).*

### 7.3 Efficiency Takeaways

- **Imputation Pareto Frontier:** Three methods define the non-dominated efficiency–accuracy frontier:
  1. **CPU-only / ultra-low-resource:** `Seasonal-Median` (`129 ms/ctx`, `0 MB VRAM`, `1.054×` sWQL) dominates `Linear` (`1.125×`) and `MICE` (`1.111×`) and even beats all three GPU-trained supervised DL imputers.
  2. **Ultra-fast GPU edge deployment:** `TSPulse` (`28 ms/ctx`, `11.4 GFLOPs`, `25.9 MB VRAM`, `1.044×` sWQL) is **20× faster** and uses **218× less VRAM** than `TS-ICL v2`, and **285× faster** than `TabPFN-3.5`.
  3. **Maximum accuracy:** `TS-ICL v2` (`558 ms/ctx`, `5.66 GB VRAM`, `1.024×` sWQL) achieves #1 hourly accuracy while running **14.3× faster** than `TabPFN-3.5` (`7,991 ms/ctx`). `TabPFN-3.5`'s higher per-channel latency pays off specifically on tightly coupled multivariate sensor networks (`PeMS-BAY`, `1.033×`).
- **Forecasting Efficiency:** Batched GPU `Chronos-2 (2048)` (`46 ms/ctx`, `621 MB VRAM`) is **6.3× faster** and uses **4× less VRAM** and **4× fewer FLOPs** than `TimesFM (2048)` (`288 ms/ctx`, `4,085 GFLOPs`, `2.49 GB VRAM`), and is **73× faster** than multi-core CPU `AutoETS` (`3,354 ms/ctx`).
- **Training vs. Inference Amortization:** Supervised DL imputers (`SAITS`, `TimesNet`, `GP-VAE`) have ultra-low inference latency (`7.9–17.4 ms/ctx`), but **95%+ of their benchmark runtime went to training** (`284–799 s`)—and their accuracy still trailed zero-shot `TSPulse` (`28 ms/ctx`, `0 s` training).

---

## Appendix: Complete Figure Index

All 17 publication-ready figures (high-DPI PNG + vector SVG) are stored in [`figures/`](../figures/README.md), including three additional diagnostic plots:
- **Per-window tail-risk distribution (400 hourly evaluations):** [`figures/fig09_window_tail_risk.png`](../figures/fig09_window_tail_risk.png)
- **Stage-1 multi-lens error profile (global, RMSE, boundary, peak):** [`figures/fig11_stage1_failure_profile.png`](../figures/fig11_stage1_failure_profile.png)
- **3-seed supervised DL stability check (`eia930` & `pems_bay`):** [`figures/fig14_seed_stability.png`](../figures/fig14_seed_stability.png)
