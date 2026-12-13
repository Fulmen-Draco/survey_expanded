# Causal Imputation-for-Forecasting Benchmark (v3.1): Technical Report

[Repository](../README.md) · [Figure Gallery](../figures/README.md) · [Planned Protocol](experiment_design.md) · [Analysis Tables](../results/analysis/) · [Per-Window Scores](../results/raw_parquets/)

> **Document status:** Technical report accompanying a benchmark codebase and a manuscript in preparation. Sections 2–5 specify the protocol as executed, Sections 6–7 present the empirical findings and computational efficiency profiles, and Section 8 documents deviations, methodological caveats, and reproducibility boundaries.

---

## Abstract

Real-world time series arriving at operational forecasting pipelines are routinely incomplete, yet missing-value imputation is commonly evaluated in isolation by reconstruction accuracy rather than by its downstream effect on probabilistic forecasting. This report presents a two-stage empirical benchmark spanning **10 real-world multivariate datasets** across three domains (energy, environment, and mobility), **9 explicit imputation methods** from three methodological families (statistical, locally trained deep learning, and pretrained zero-shot), and **native missing-value masking** inside the forecaster. All strategies are compared under a paired, **causal-at-the-origin** protocol ($L = 2{,}048$ history steps, $H = 192$ forecast steps): imputers may use the entire historical context preceding each forecast origin, but never post-origin targets, and every strategy is evaluated on identical held-out observations.

On the primary 5-dataset hourly benchmark with univariate Chronos-2 ($L = 2{,}048$), `TS-ICL v2` attains the lowest geometric-mean scaled weighted quantile loss (sWQL), adding **+2.35%** loss relative to clean history. However, passing missing values directly to Chronos-2 (`Native NaN`) ranks third overall (**+3.22%**), outperforming 7 of 9 explicit imputers and trailing `TS-ICL v2` by only **0.84%**. Missingness placement dominates missingness quantity: at a fixed 16% budget, shifting gaps into a 48-hour outage immediately preceding the forecast origin (`B4`) raises linear interpolation's forecast penalty from **+0.83%** to **+99.51%**, while `Native NaN` (+13.58%) and `TS-ICL v2` (+14.09%) remain close. Across datasets, Stage-1 reconstruction rankings correlate strongly with Stage-2 forecasting rankings ($\rho = 0.87\text{–}0.95$), yet deterministic fills narrow 80% prediction intervals and reduce empirical coverage relative to clean history and native masking. Under naturally occurring missingness (4 additional datasets) and 5-minute traffic (`PeMS-BAY`), rankings shift across domains, reinforcing that imputation choice should be validated against the target deployment's gap geometry rather than treated as a universal preprocessing step.

---

## 1. Introduction & Research Questions

Time-series imputation and time-series forecasting are typically benchmarked as separate tasks. Imputation papers optimize point reconstruction metrics (MAE, RMSE) over masked entries, whereas forecasting papers evaluate models on complete histories. In deployment, practitioners face a coupled decision: **given a fixed downstream forecaster and an incomplete history window, does explicit imputation improve forecast accuracy and uncertainty calibration, and when is native missing-value handling sufficient?**

To answer this question without post-origin leakage, we organize the benchmark around five research questions:

| ID | Status | Research Question |
|---|---|---|
| **RQ1** | Exploratory | How do missingness rate (8%–48% MCAR) and gap geometry (block duration, origin-boundary outage, simultaneous cross-channel loss, peak-weighted MNAR) affect downstream forecast degradation? |
| **RQ2** | Planned primary *(descriptive)* | Does the best explicit imputer outperform passing missing values directly into a native-masking foundation forecaster (`Native NaN`)? |
| **RQ3** | Planned primary *(descriptive)* | Which explicit imputation families and methods reliably outperform simple linear interpolation? |
| **RQ4a** | Exploratory | How sensitive are different forecasting architectures (zero-shot vs. supervised) and context lengths (512 vs. 2,048) to upstream imputation errors? |
| **RQ4b** | Exploratory | Under partial-channel outages (`B6`), does cross-channel grouping in the forecaster rescue degraded channels or spill errors into intact peers? |
| **RQ5a** | Exploratory | How closely do Stage-1 reconstruction metrics (including peak bias) track Stage-2 downstream forecast performance? |
| **RQ5b** | Exploratory | Does propagating multiple imputation paths recover the prediction-interval coverage lost by deterministic single-point fills? |
| **RQ5c** | Exploratory | Which imputation or native-masking strategy is most appropriate for each missingness regime and compute budget? |

*Note on inferential scope:* **RQ2** and **RQ3** were pre-specified as the primary comparisons, while **RQ1**, **RQ4a/b**, and **RQ5a/b/c** are exploratory. Because evaluation contexts overlap and share test windows across masks (Section 6.3), all cross-method rankings in this report are interpreted descriptively.

---

## 2. Experimental Protocol

### 2.1 Causal-at-the-Origin Evaluation

At each forecast origin $t_0$, the pipeline extracts a historical context window $[t_0 - L, t_0)$ of length $L = 2{,}048$ and predicts the subsequent $H = 192$ future steps $[t_0, t_0 + H)$. An imputer repairing missing cells inside $[t_0 - L, t_0)$ may condition on observations both earlier and later than a gap *within that history*, but never on any observation at or after $t_0$. This mirrors offline batch forecasting at decision time $t_0$; it is distinct from strictly online filtering at every historical timestamp.

### 2.2 End-to-End Pipeline

```mermaid
flowchart TD
    A[Pre-evaluation history: train and validate supervised models once] --> B[Select rolling forecast origin t0 in final 20%]
    B --> C[Extract causal context window of L = 2,048 steps]
    C --> D[Clean reference history - Tier 1 only]
    C --> E[Apply controlled mask A1-A4 / B1-B7 or retain natural NaNs]
    E --> F[Stage 1: Explicit imputation by 9 methods]
    E --> G[Bypass: Native NaN passed directly to Chronos-2]
    F --> H[Stage 2: Probabilistic forecasting over H = 192 steps]
    D --> H
    G --> H
    H --> I[Score paired forecasts on identical observed targets]
    F --> J[Score masked reconstruction where ground truth exists]
```

Four design principles govern the pipeline:

1. **Strict temporal separation:** Training and validation splits end strictly before the earliest evaluation context begins ($T_{\text{train\_end}} \le t_1 - L$). Locally trained imputers and forecasters are fit once per dataset and held fixed across all 10 rolling origins spaced across the final 20% of each series. All context-level operations (interpolation, seasonal medians, peer selection, normalization) use the pre-origin window only.
2. **Paired context design:** Within each `(dataset, window, scenario)` cell, every strategy receives the exact same binary missingness mask and is scored on the exact same observed future targets. Six controlled datasets × 15 configurations × 10 windows plus four naturally incomplete datasets × 10 windows yield **900 controlled + 40 natural = 940 evaluation contexts**.
3. **Two-stage evaluation:** Stage 1 scores reconstruction accuracy over artificially masked historical cells (Tier 1 only, where ground truth is known). Stage 2 scores downstream probabilistic and point forecast quality over held-out future targets.
4. **Resolution and tier separation:** A 192-step horizon spans **8 days** on hourly data versus **16 hours** on 5-minute data. Accordingly, the 5 hourly controlled datasets form the primary comparison, while 5-minute `PeMS-BAY` and the 4 naturally incomplete datasets (Tier 2) are reported separately without pooling.

---

## 3. Datasets and Missingness Mechanisms

### 3.1 Benchmark Datasets

| Domain | Tier 1 — Controlled Masking (clean eval history) | Tier 2 — Natural Missingness (real gaps retained) |
|---|---|---|
| **Energy** | `eia930` (30 ch, hourly, 2024–2026)<br>`entsoe` (10 ch, hourly, 2024–2026)<br>`bdg2_clean` (40 ch, hourly, 2016–2017) | `bdg2_dirty` (40 disjoint meters, hourly, 1.8% eval NaN) |
| **Environment** | `era5_hydro` (20 ch, hourly, 2024–2026, Open-Meteo weather/soil) | `beijing_aq` (72 ch, hourly, 2.2% eval NaN)<br>`noaa_buoys` (45 ch, hourly, 12.8% eval NaN) |
| **Mobility** | `nyc_tlc` (40 ch, hourly, 2024–2026)<br>`pems_bay` (100 ch, 5-min, 2017) | `metr_la` (207 ch, 5-min, 11.7% eval NaN) |

**Dataset caveats documented for transparency:**
- Tier-1 evaluation regions contain zero recorded NaNs after preprocessing, but this does not rule out upstream provider-side filling prior to public archive release.
- `era5_hydro` replaced the originally planned USGS stream-gauge dataset after API access limits; it contains Open-Meteo hourly weather and soil variables across five US locations (not river discharge), and the archive query did not pin a single reanalysis model.
- In `nyc_tlc`, empty hourly pickup bins (including daylight-saving gaps) were reindexed to zero counts rather than treated as missing.
- In `noaa_buoys`, sentinel missingness values were decoded to NaN; no external outage logs exist, so we do not claim its gaps are proven to be storm-driven MNAR.

### 3.2 Controlled Missingness Suite (Tier 1)

| Config IDs | Pattern inside the $L = 2{,}048$ Context | Target Rate | Diagnostic Purpose |
|---|---|---:|---|
| `A1–A4` | Uniformly scattered MCAR gaps (3 mask seeds at 16% and 48%; 1 seed at 8% and 32%) | 8%, 16%, 32%, 48% | Missingness dose–response and mask-placement dispersion |
| `B1–B3` | Independent per-channel contiguous blocks (nominally 6 h, 24 h, 168 h hourly) | 16% | Sensitivity to contiguous outage duration |
| `B4` | Terminal outage over the final 48 steps on all channels (4 h on 5-min) + scattered gaps earlier | 16% | Loss of most recent observations at the forecast boundary |
| `B5` | Contemporaneous 24 h blocks aligned across all channels simultaneously | 16% | Elimination of simultaneous cross-channel peers |
| `B6` | Roughly half of channels masked in 24 h blocks (~32% each); remaining half left intact | 16% | Cross-channel peer rescue vs. error spillover |
| `B7` | 6 h blocks with placement weights favoring high values ($\ge$ context 80th percentile weighted $3\times$) | 16% | Value-dependent peak censoring and directional bias |

All `B1–B7` configurations target a 16% within-context missingness budget ($\pm 0.5$ pp). Because blocks may overlap or truncate to meet the budget, labels denote nominal placement intent rather than exact realized run lengths. On 5-minute `PeMS-BAY`, the 16% budget (~328 steps/channel) caps `B3` at 328 steps (27 h 20 min) rather than the nominal 72 hours. Similarly, `B7` weights candidate block starts by cell weights rather than guaranteeing an exact $3\times$ marginal masking probability for every peak entry.

---

## 4. Models Evaluated

### 4.1 Stage 1 — Imputation Strategies

| Strategy | Family | Mechanism Summary | Cross-Channel? | Context / Window |
|---|---|---|---|---|
| **Linear** | Statistical | Piecewise linear interpolation; nearest-value carry at window edges. | No | Full 2,048 |
| **Seasonal median** | Statistical | Observed-only hour-of-week (or hour-of-day) median profile + linear interpolation of residuals. | No | Full 2,048 |
| **MICE (Ridge)** | Statistical | Iterative Ridge regression (`n_nearest_features=20`, 5 iterations) on peers, calendar encodings, and lagged cross-channel means. | Yes | Full 2,048 |
| **SAITS** | Supervised DL | Masked self-attention neural imputer (PyPOTS), trained per dataset on pre-eval windows with synthetic masks (60 epochs). | Yes | 256 (h) / 288 (5m) |
| **TimesNet** | Supervised DL | FFT-based dominant-period folding with 2D intra-/inter-period convolutions (PyPOTS, 60 epochs). | Yes | 256 (h) / 288 (5m) |
| **GP-VAE** | Supervised DL | Variational autoencoder with Gaussian-process latent trajectory prior (PyPOTS, 60 epochs). | Yes | 256 (h) / 288 (5m) |
| **TSPulse** | Zero-shot TSFM | Pretrained hybrid time–frequency masked-patch encoder–decoder (`common_channel` wrapper). | No | 512 |
| **TS-ICL v2** | Zero-shot TSFM | Pretrained in-context univariate retriever/predictor (`tsicl-v2.ckpt`); median over conditional quantiles for single fills. | No | 1,024 |
| **TabPFN-3.5** | Zero-shot Tabular | Pretrained tabular prior (`tabpfn-v3.5-fast`, 4 estimators) cast as per-channel regression on Fourier calendar features + top-20 correlated peers (top-15 on PeMS-BAY). | Yes | Full 2,048 |
| **Native NaN** | Bypass reference | Passes the masked context directly to Chronos-2 without imputation (no Stage-1 score). | — | Full 2,048 |

Windowed neural imputers (`SAITS`, `TimesNet`, `GP-VAE`, `TSPulse`, `TS-ICL v2`) reconstructed the 2,048-step context using 50% overlapping sliding windows averaged over masked entries, while observed entries were always restored verbatim. The three zero-shot methods required no dataset-specific weight training.

### 4.2 Stage 2 — Downstream Forecasters

| Forecaster | Family | Mechanism Summary | Lookback | Coverage in Archived Results |
|---|---|---|---:|---|
| **Chronos-2 (univariate)** | Zero-shot TSFM | Channel-independent probabilistic transformer with native NaN masking. | 2,048 *(primary)* & 512 *(control)* | Complete (all 10 datasets) |
| **Chronos-2 (grouped)** | Zero-shot TSFM | Cross-channel attention across series in the same context window. | 2,048 | Complete (all 10 datasets) |
| **TimesFM 2.5** | Zero-shot TSFM | Pretrained patch decoder (`google/timesfm-2.5-200m-pytorch`); internal preprocessing interpolates gaps. | 2,048 | Complete (9 explicit imputers) |
| **PatchTST** | Supervised DL | Channel-independent patched transformer (NeuralForecast, multi-quantile loss; separate Student-t head for RQ5b). | 512 | Complete (9 explicit imputers) |
| **iTransformer** | Supervised DL | Attention across inverted channel tokens (NeuralForecast, multi-quantile loss). | 512 | Complete (9 explicit imputers) |
| **AutoETS** | Statistical | Automated exponential smoothing with prediction intervals. | 512 / 2,048 *(mixed)* | **Incomplete** — overflows & missing arms; excluded from rankings |
| **Seasonal naïve** | Statistical | Repeats last seasonal cycle (clean reference floor). | Last cycle | Reference only |

Locally trained forecasters (`PatchTST`, `iTransformer`) were fit on pre-evaluation history with residual native gaps linearly pre-filled. No 5-minute `MSTL` forecasting outputs were archived, and `AutoETS` produced non-finite scores and mixed lookbacks; both statistical forecasting baselines are therefore omitted from all cross-model rankings.

---

## 5. Evaluation Metrics

The primary downstream metric is the **scaled weighted quantile loss (sWQL)** evaluated across nine decile quantiles $q \in \{0.1, 0.2, \dots, 0.9\}$. It is a discrete 9-quantile scaled pinball loss, not an exact continuous ranked probability score (CRPS). The companion point metric is **MASE**, computed on the median forecast ($q = 0.5$). Lower values are better for both.

For each channel $c$, the seasonal scale $s_c$ is the mean absolute seasonal difference $|y_t - y_{t-m}|$ ($m = 24$ hourly, $m = 288$ five-minute). Tier-1 runs compute $s_c$ on the clean context; Tier-2 runs use observed context pairs, falling back to training history if fewer than 100 valid pairs exist. Channels with $s_c < 10^{-8}$ or fewer than 90% observed horizon targets are excluded; scores are averaged within each channel first and macro-averaged equally across eligible channels.

<details>
<summary><strong>Formal metric definitions</strong></summary>

For forecast residual $u_{h,q} = y_h - \hat{y}_{h,q}$ and pinball loss $\rho_q(u) = \max(qu, (q-1)u)$:

$$\mathrm{sWQL}_c = \frac{2}{s_c}\,\mathrm{mean}_{h,\,q}\!\left[\rho_q(y_{h,c} - \hat{y}_{h,c,q})\right], \qquad \mathrm{MASE}_c = \frac{1}{s_c}\,\mathrm{mean}_h\!\left|y_{h,c} - \hat{y}_{h,c,0.5}\right|.$$

- **Paired geometric ratio:** Within each `(dataset, window, scenario, forecaster)` tuple, we form $r = \mathrm{sWQL}_{\text{strategy}} / \mathrm{sWQL}_{\text{ref}}$ (where `ref` is `clean` in Tier 1 and `linear` in Tier 2), average $\log r$, and exponentiate. A ratio of `1.12` is reported as **+12.0%** extra loss. Note that the clean-history reference is an empirical baseline, not a theoretical lower bound.
- **Stage-1 `Imp-sMAE` / `Imp-sRMSE`:** Mean absolute error and root mean squared error divided by $s_c$, computed strictly over artificially masked cells. `bound_imp_smae` restricts to masked cells in the final 48 steps of `B4`; `peak_imp_smae` restricts to masked entries at or above the context 80th percentile in `B7`.
- **Signed peak bias:** Mean signed error $(\text{prediction} - \text{truth}) / s_c$ on masked context peaks (Stage 1, $\ge$ context 80th percentile) or high forecast targets (Stage 2, $\ge$ training 80th percentile). Negative values indicate systematic underestimation.
- **Interval calibration (`PICP-80`) and sharpness (`Width-80`):** `PICP-80` is the fraction of observed targets falling inside $[\hat{y}_{0.1}, \hat{y}_{0.9}]$ (nominal target: 80%). Changes relative to clean history ($\Delta\mathrm{PICP\text{-}80}$) are reported in percentage points (pp). `Width-80` is $\mathrm{mean}_h(\hat{y}_{h,0.9} - \hat{y}_{h,0.1}) / s_c$; narrower intervals are desirable only if calibration is preserved.
- **Rank coupling (Spearman $\rho$):** Within-dataset Spearman rank correlation across the 9 explicit imputers between mean Stage-1 `Imp-sMAE` and mean Stage-2 sWQL ratio.

</details>

---

## 6. Empirical Results

### 6.1 RQ1 — Missingness Mechanism vs. Missingness Rate *(Exploratory)*

**Where values are missing matters far more than how many are missing.** At a fixed 16% missingness budget on hourly `Chronos-2` (`L = 2,048`), scattered gaps (`A2_mcar16_s0`) add only **+0.83%** forecast loss for linear interpolation. Moving that same 16% budget into a 48-hour outage directly preceding the forecast origin (`B4_bound48h`) pushes linear interpolation to **+99.51%** extra loss, because piecewise linear interpolation degenerates into flat carry-forward without a right-hand anchor. Under the exact same boundary shock, `Native NaN` (**+13.58%**) and `TS-ICL v2` (**+14.09%**) incur roughly an order-of-magnitude smaller penalty and differ by only half a percentage point.

![Scattered missingness versus 48-hour boundary outage at equal 16% missingness.](../figures/fig02_mechanisms_split.png)

**Figure 2 · Matched rate (16%), different placement.** Left: scattered MCAR (`A2_mcar16_s0`). Right: 48-hour terminal boundary outage (`B4_bound48h`). Panels use distinct horizontal scales so small interior differences remain legible; compare the labeled percentages directly.

Across purely scattered MCAR missingness (`8% → 48%`), degradation increases monotonically and separation widens at high missingness. At 48% MCAR, `TS-ICL v2` adds **+1.55%** and `TabPFN-3.5` adds **+2.33%**, versus **+6.14%** for linear interpolation and **+7.57%** for `Native NaN`.

![MCAR dose-response curve from 8% to 48% missingness.](../figures/fig03_mcar_dose_response.png)

**Figure 3 · Random missingness dose–response (hourly Chronos-2).** Points average all available mask seeds; vertical whiskers show the observed span across the three mask seeds replicated at 16% and 48% only (no replication at 8% or 32%).

Downstream penalties are concentrated in the near-term forecast horizon and decay as the origin recedes: across all 15 configurations, linear interpolation's extra sWQL drops from **+18.9%** in hours 1–24 to **+8.4%** in hours 25–96 and **+6.0%** in hours 97–192, while `TS-ICL v2` declines from **+6.0%** to **+1.5%** and **+0.9%**. Per-window distributions are right-skewed: while median ratios cluster near `1.00×`, 95th-percentile ratios reach `1.16×` for `TS-ICL v2` and `Native NaN` versus `1.93×` for linear interpolation and `2.11×` for `GP-VAE`.

- Supplementary figures: [Figure 08 — Horizon decay](../figures/fig08_horizon_decay.png) · [Figure 09 — Per-window tail risk](../figures/fig09_window_tail_risk.png) · [Full mechanism table (CSV)](../results/analysis/rq1_mechanisms.csv)

---

### 6.2 RQ2 & RQ3 — Native Masking and Explicit Imputers vs. Linear Interpolation *(Primary, Descriptive)*

**Table 1 · Primary Hourly Endpoint (Univariate Chronos-2, $L = 2{,}048$; 5 datasets × 10 windows × 8 configs = 400 paired cases/method).**

| Input Strategy | Family | Extra sWQL vs. Clean | Extra MASE vs. Clean | sWQL Change vs. Linear | $\Delta$PICP-80 | Width-80 Ratio |
|---|---|---:|---:|---:|---:|---:|
| **TS-ICL v2** | Zero-shot | **+2.35%** | **+1.82%** | −8.99% | −3.41 pp | 0.947× |
| **TabPFN-3.5** | Zero-shot | +3.16% | +2.71% | −8.28% | −2.62 pp | 0.973× |
| **Native NaN** | In-forecaster | +3.22% | +3.04% | −8.22% | −0.27 pp | 1.009× |
| **TSPulse** | Zero-shot | +4.38% | +3.96% | −7.19% | −3.10 pp | 0.972× |
| **Seasonal median** | Statistical | +5.36% | +5.26% | −6.32% | −0.03 pp | 1.028× |
| **TimesNet** | Supervised DL | +8.52% | +8.69% | −3.51% | −1.33 pp | 1.081× |
| **SAITS** | Supervised DL | +10.06% | +9.98% | −2.14% | −1.75 pp | 1.078× |
| **MICE (Ridge)** | Statistical | +11.06% | +10.72% | −1.25% | −1.87 pp | 1.042× |
| **GP-VAE** | Supervised DL | +12.14% | +12.25% | −0.29% | −1.22 pp | 1.126× |
| **Linear** | Statistical | +12.47% | +12.55% | Reference | +0.70 pp | 1.150× |

![Primary hourly ranking showing mean loss increase and observed five-dataset range.](../figures/fig01_primary_forest.png)

**Figure 1 · Primary hourly comparison.** Dots mark the five-dataset geometric mean; horizontal bars span the lowest and highest per-dataset means (e.g., `TS-ICL v2` ranges from +1.14% on `entsoe` to +3.50% on `bdg2_clean`). Bars represent observed cross-dataset spread, not confidence intervals.

- **RQ2 (Does Chronos-2 need an explicit imputer?):** Not routinely. `Native NaN` outperforms 7 of 9 explicit imputers overall and leads outright on `eia930` (+2.46%). The best explicit method (`TS-ICL v2`) improves on `Native NaN` by only **0.84%** on average (beating it on 4 of 5 hourly datasets), while `TabPFN-3.5` differs from `Native NaN` by just **0.06%**.
- **RQ3 (Which methods beat linear interpolation?):** `TS-ICL v2`, `TabPFN-3.5`, `TSPulse`, and `Seasonal median` each improve over linear interpolation on all 5 hourly datasets. Notably, simple `Seasonal median` (+5.36%) outperforms all three locally trained deep imputers (`TimesNet` +8.52%, `SAITS` +10.06%, `GP-VAE` +12.14%) on the pooled hourly metric. Note that family membership, pretraining corpus, channel access, and window length co-vary across implementations, so this estimates their combined effect rather than isolated architectural merit.
- **Sensitivity to the boundary condition:** Excluding `B4_bound48h` from the 8-configuration primary set shrinks `TS-ICL v2`'s advantage over linear interpolation from **−8.99%** to **−2.74%** (and shrinks `Native NaN`'s advantage over linear to **−1.75%**). Much of the headline gap between methods is driven by boundary outages.

### 6.3 Statistical Status of Primary Rankings

Although the primary endpoint aggregates 400 paired rows per strategy (5 datasets × 10 forecast dates × 8 configurations), **these are not 400 independent observations**: rolling 2,048-step contexts overlap heavily across origins within each dataset, and all 8 masks at a given origin share the same future targets. Consequently, the earlier row-level inference (Holm-adjusted Wilcoxon tests, a row-level cluster bootstrap, and a simplified mixed-effects model with a boundary warning) does **not** license claims of confirmed population superiority.

This report therefore **re-does the inference at the correct level of analysis.** The accompanying [**Statistical Methods & Results**](statistical_methods.md) document treats each **dataset** as the primary sampling unit (n = 5 clusters) and reports three defensible quantities:

1. **Dataset-cluster bootstrap** intervals and a **DerSimonian–Laird random-effects meta-analysis** of the primary sWQL ratio versus clean history — these show `TS-ICL v2` (+2.35% extra loss, 95% cluster CI +1.67% to +3.03%) has a paired interval versus `Native NaN` that excludes 0 (−0.0084 [−0.0135, −0.0028]), while `TabPFN-3.5`'s paired interval (−0.0006 [−0.0101, +0.0089]) includes 0 — i.e. only the `TS-ICL v2` advantage over native masking is established as a paired difference on these five datasets.
2. **Exact binomial sign tests at n = 5** — `TS-ICL v2` beats `Native NaN` on 4/5 datasets and linear interpolation on 5/5; `TabPFN-3.5` beats `Native NaN` on only 2/5, so its advantage over native masking is not established at the dataset level. `Native NaN` beats linear interpolation on 5/5. These are protected against row-level dependence by construction and are the strongest defensible inference the design supports.
3. **Bootstrap rank probabilities** (conditional on the fixed 5-dataset set) and supplementary analyses (MCAR dose-response, B6 grouped-vs-univariate contrasts, seed spread, stage-coupling).

The numerical effect sizes and their cross-dataset spread — reported in Figures 1 and 4 and in the [statistical appendix](statistical_methods.md) — are the substantive result; the sign tests bound which orderings survive an n = 5 cluster view, and claims of generalization beyond these five datasets are explicitly not made.

---

### 6.4 Generalization Across Datasets, 5-Minute Traffic, and Natural Missingness

![Dataset-by-imputer heatmaps for controlled Tier-1 datasets and naturally missing Tier-2 datasets.](../figures/fig04_dataset_heatmap.png)

**Figure 4 · Cross-dataset heterogeneity.** Left: Tier-1 controlled sets relative to clean history (8 primary configs; 5-minute `PeMS-BAY` shown in the rightmost column). Right: Tier-2 naturally missing sets relative to linear interpolation (0.0% = parity with linear; negative/teal favors the method). Read the two panels separately.

- **5-minute traffic (`PeMS-BAY`):** High-frequency spatial correlation favors cross-channel models. `TabPFN-3.5` leads both in the 8-mask primary slice (**+5.25%**, vs. +6.87% for `Native NaN` and +8.65% for `TS-ICL v2`) and across all 15 configurations (**+3.30%**, vs. +4.88% for `MICE`, +4.99% for `TS-ICL v2`, and +8.73% for `Native NaN`; [full 5-min table](../results/analysis/tier1_pems_bay_5min.csv)).
- **Natural missingness (Tier 2):** Relative to linear interpolation, differences are compact and dataset-dependent: `Native NaN` leads on `beijing_aq` (**−1.10%**), `Seasonal median` leads on `metr_la` (**−1.80%**, followed by `TabPFN-3.5` at −1.25%), `SAITS` (−0.20%) and `TSPulse` (−0.19%) essentially tie linear on `bdg2_dirty`, and linear interpolation beats `TS-ICL v2` (+3.47%) and `TSPulse` (+5.95%) on `noaa_buoys`. Two `metr_la` windows had zero channels meeting the $\ge 90\%$ observed-target threshold. In addition, the saved Tier-2 scoring retained eligible channels that had 0% missingness in their context window (contrary to the planned missing-only filter), which can attenuate between-method differences.

---

### 6.5 RQ4 — Forecaster Sensitivity & Cross-Channel Information *(Exploratory)*

**RQ4a (Forecaster sensitivity & context-length control):** Extending univariate `Chronos-2` from 512 to 2,048 steps across all 15 configurations modestly lowers the penalty of `Native NaN` (**+4.90% → +4.01%**), while leaving `TS-ICL v2` (**+1.57% → +1.63%**) and `TabPFN-3.5` (**+2.40% → +2.37%**) virtually unchanged. Because the 512-step arm receives the final 512 steps *after* full-context imputation, this control isolates forecaster lookback rather than imputer lookback.

![Forecaster-by-imputer sensitivity heatmap across six forecasting arms.](../figures/fig12_forecaster_sensitivity.png)

**Figure 12 · Sensitivity relative to each forecaster's own clean baseline (all 15 hourly configurations).** Smaller increases do not imply stronger absolute accuracy—a model with a weaker clean baseline (such as `iTransformer`) often shifts less under noisy inputs.

**Training-seed stability:** Re-running supervised models across three training seeds (`2026`, `2027`, `2028`) on anchor datasets `eia930` and `pems_bay` (varying Stage-1 and Stage-2 seeds separately) shows non-trivial seed spread for `GP-VAE` on `eia930` (Stage-1 `Imp-sMAE` `1.585–1.806`) and for `iTransformer` on both anchors. See [Figure 14 — Training-seed stability](../figures/fig14_seed_stability.png).

**RQ4b (Cross-channel rescue vs. spillover under `B6`):** Under partial-channel outages (half of channels degraded, half intact), switching from univariate to grouped `Chronos-2` produces mixed effects on degraded channels: it lowers mean absolute sWQL under `MICE` (**−1.9%**, 0.9615 → 0.9436) and `TimesNet` (**−0.7%**) while increasing loss under linear interpolation (**+3.1%**, 0.9740 → 1.0045) and `TSPulse` (**+2.1%**). On intact channels, grouped `Chronos-2` records slightly higher loss than univariate `Chronos-2` under every strategy (~+1.0% to +1.9%). Because univariate and grouped modes also differ in their clean-history behavior, this contrast does not separate missingness-induced spillover from baseline architectural differences.

![Grouped versus univariate Chronos-2 on degraded and intact channels under B6.](../figures/fig13_partial_channel_rescue.png)

**Figure 13 · Cross-channel grouping under partial outages (`B6`).** Values left of zero favor grouped `Chronos-2`; values right of zero favor univariate `Chronos-2`.

---

### 6.6 RQ5 — Reconstruction Coupling, Uncertainty Calibration & Regime Guidance *(Exploratory)*

**RQ5a (Reconstruction–forecast coupling & peak bias):** Across the 9 explicit imputers, within-dataset Spearman rank correlations between mean Stage-1 `Imp-sMAE` and mean Stage-2 sWQL ratio span **$\rho = 0.87$ to $0.95$** (`eia930` 0.87, `entsoe` 0.88, `era5_hydro` 0.92, `bdg2_clean` 0.95, `nyc_tlc` 0.95). This reflects strong method-level rank alignment, though not per-window predictive equivalence. (Note: the archived boundary Spearman column in `rq5a_spearman_coupling.csv` correlates boundary Stage-1 error against *overall* Stage-2 error and therefore does not isolate a boundary-to-boundary correlation.)

![Five-dataset scatter plots of Stage-1 imputation MAE against Stage-2 forecast loss.](../figures/fig06_stage1_stage2_coupling.png)

**Figure 6 · Stage-1 vs. Stage-2 coupling.** Each point is one explicit imputer averaged across all 15 configurations within each hourly dataset.

Under peak-weighted missingness (`B7`), every imputer systematically underestimates censored high values in Stage 1 (`TabPFN-3.5` −0.24, `TS-ICL v2` −0.28, `Linear` −1.20 seasonal units). Downstream forecast bias on high targets ($\ge$ training 80th percentile) is uniformly negative and more tightly compressed across imputers (**−1.74** for `TS-ICL v2` to **−1.93** for `Linear`).

- Supplementary figures: [Figure 10 — Peak-MNAR signed bias](../figures/fig10_peak_mnar_bias.png) · [Figure 11 — Stage-1 error breakdown](../figures/fig11_stage1_failure_profile.png)

**RQ5b (Interval calibration & multiple imputation):** On the primary hourly comparison, clean-history `Chronos-2` achieves **73.9%** empirical coverage for its nominal 80% interval—already below nominal. `Native NaN` preserves coverage (**73.6%**, −0.27 pp), whereas deterministic `TS-ICL v2` narrows intervals by **5.3%** and reduces coverage to **70.5%** (−3.41 pp).

![Interval width vs coverage change, and single-fill vs 10-path TS-ICL coverage.](../figures/fig05_calibration_and_rq5b.png)

**Figure 5 · Uncertainty calibration (different sample scopes in left vs. right panels).** Left: primary hourly change relative to clean history (zero = unchanged from clean, not 80% calibration). Right: subset comparison (`A2 s0`, `B2`, `B4`, `B7` on `eia930` and `era5_hydro`; natural gaps on `beijing_aq`) comparing single-fill `TS-ICL v2` against a 10-path mixture in `Chronos-2`.

Propagating 10 `TS-ICL v2` quantile paths through `Chronos-2` raises empirical coverage by **+5.15 pp** on `eia930` (68.0% → 73.1%), **+5.23 pp** on `era5_hydro` (73.3% → 78.5%), and **+0.36 pp** on `beijing_aq` (75.4% → 75.7%), while `GP-VAE` 10-sample mixtures shift coverage by **≤ 0.03 pp** on all three sets. **Crucial experimental caveats:** (i) `TS-ICL v2`'s 10 paths are fixed marginal quantile trajectories (`0.05, 0.15, …, 0.95`), not independent coherent posterior draws; (ii) the mixture run also switched from overlapping to non-overlapping window stitching; (iii) `Chronos-2` CDF inversion used a bounded 99-point quantile grid; and (iv) the `PatchTST` mixture arm simultaneously changed the forecasting head from multi-quantile loss to a Student-t distribution, preventing clean causal attribution to multiple imputation alone. Full numbers are in [`rq5b_multiple_imputation.csv`](../results/analysis/rq5b_multiple_imputation.csv).

**RQ5c (Descriptive regime map):** Summarizing the best observed explicit imputer against `Native NaN` across every evaluated controlled and natural regime reinforces a pragmatic decision hierarchy: start with `Native NaN` when supported by the forecaster; consider `TS-ICL v2` for heavy scattered hourly missingness, `TabPFN-3.5` for dense high-frequency traffic networks where latency permits, and `Seasonal median` (or `TSPulse` on GPU) for low-latency budgets. Because Figure 17 selects the winning explicit method *after* inspecting the benchmark scores, it serves as a descriptive summary rather than a validated selection policy.

![Best observed explicit imputer compared against Native NaN across 16 controlled and natural regimes.](../figures/fig17_decision_regime_map.png)

**Figure 17 · Retrospective regime comparison against `Native NaN`.** Right of zero favors the best observed explicit imputer; left of zero favors `Native NaN`. Note that `PeMS-BAY` reflects its all-15-config average, and the final four rows use naturally missing Tier-2 datasets.

---

## 7. Computational Efficiency

For operational forecasting pipelines, **warm per-context latency (ms/context)** paired with forecast accuracy is the most actionable primary efficiency metric: it directly bounds the wall-clock preprocessing overhead added to each forecasting call. We supplement latency with three complementary hardware diagnostics profiled on a canonical 30-channel `eia930` context ($L = 2{,}048$, 16% MCAR for imputers; clean lookback predicting $H = 192$ for forecasters) on a dedicated NVIDIA L40S GPU (or 8-vCPU host for CPU-only methods).

| Metric | What It Captures | Key Caveat / Interpretation Limit |
|---|---|---|
| **Latency (ms / context)** | Warm single-call wall-clock duration including method-specific preprocessing. | Sensitive to hardware, batch size, and channel count; CPU and L40S timings represent different deployment tiers. |
| **Peak GPU allocation (MiB)** | Peak PyTorch CUDA tensor memory (`max_memory_allocated`) during the profiled call. | Excludes CUDA context overhead, non-PyTorch allocations, and host CPU RAM; not a minimum VRAM floor. |
| **GFLOPs / context** | Floating-point operations counted via `torch.utils.flop_counter.FlopCounterMode`. | Counts supported GPU ops only; unavailable (not zero) for `TS-ICL v2` (`AssertionError`), `TabPFN-3.5` (`AttributeError`), and CPU methods. |
| **Training vs. inference time (s)** | One-time offline dataset training cost versus repeated online inference cost across the benchmark. | Recorded imputer sums reflect single-seed worker time (not parallelized wall clock); forecaster totals in the CSV are extrapolated projections. |

![Imputation latency versus hourly forecast loss Pareto frontier.](../figures/fig07_latency_pareto.png)

**Figure 7 · Imputation latency–accuracy trade-off.** Lower and further left is better. Among explicit imputers, the observed Pareto frontier consists of **Linear** (3 ms CPU), **TimesNet** (7.9 ms L40S), **TSPulse** (28 ms L40S), and **TS-ICL v2** (558 ms L40S, 5.66 GiB peak PyTorch allocation). `TabPFN-3.5` requires ~8.0 s per context on the reference workload—14× slower than `TS-ICL v2` for slightly worse hourly accuracy, though strongest on 5-minute traffic. If `Native NaN` is available (zero imputation overhead), only `TS-ICL v2` and `TabPFN-3.5` improve upon its hourly mean loss.

![Forecaster latency, counted GFLOPs, and peak PyTorch GPU memory profiles.](../figures/fig16_forecaster_flops_speed.png)

**Figure 16 · Neural forecaster hardware profiles (30 series, $H = 192$, NVIDIA L40S).** Operation counts alone are a poor proxy for wall-clock speed: `iTransformer` executes far fewer counted operations (0.45 GFLOPs) than `Chronos-2 2,048` (1,008.7 GFLOPs), yet both run in ~43–46 ms per context due to kernel launch and batching efficiency, whereas `TimesFM 2.5` requires 288 ms and 4,085 GFLOPs.

- Supplementary efficiency outputs: [Figure 15 — Offline training vs. online inference split](../figures/fig15_train_vs_inf_time.png) · [Complete 17-model efficiency table (CSV)](../results/analysis/efficiency_metrics.csv)

---

## 8. Reproducibility and Limitations

### Reproducibility Scope
- **Exact figure regeneration:** Running `python ts_bench/make_figures.py` with `requirements-figures.txt` reproduces all 17 PNG and 17 SVG figures directly from `results/analysis/` and `results/raw_parquets/` on any CPU machine without downloading datasets or checkpoints.
- **Full end-to-end reruns:** Re-executing Stage 1 and Stage 2 from scratch will not guarantee bit-identical masks or scores: (i) `ts_bench/masks.py` derives part of the per-dataset RNG seed from Python's process-salted `hash(spec.name)`; (ii) raw imputed tensors, mask `.npz` arrays, and trained checkpoints are not archived in this repository; and (iii) foundation-model packages require separate virtual environments due to conflicting PyTorch/scikit-learn pins.

### Key Methodological Limitations
1. **Window overlap and statistical dependence:** Rolling evaluation windows overlap substantially within each dataset, and masked variants share forecast targets. All rankings should be treated as descriptive rather than confirmed population inference.
2. **Incomplete statistical forecasting baselines:** `AutoETS` suffered numerical overflows and mixed context lengths across datasets, and no 5-minute `MSTL` scores were completed; both are excluded from cross-model comparisons.
3. **Dataset substitutions and preprocessing artifacts:** `era5_hydro` is an Open-Meteo weather/soil proxy rather than USGS streamflow; `nyc_tlc` zero-fills empty hourly bins; channel screening used evaluation-region eligibility, which limits strict generalization to unfiltered live streams.
4. **Tier-2 missingness dilution:** Naturally incomplete datasets lack reconstruction ground truth, use linear interpolation as the comparator, and retained eligible channels with 0% context missingness in the archived aggregation.
5. **Confounded uncertainty ablation (RQ5b):** `TS-ICL v2` quantile paths are not independent joint posterior draws, window stitching changed simultaneously, and `PatchTST` changed its output head from multi-quantile loss to Student-t.
6. **Single-profile efficiency timings:** Hardware profiles reflect one 30-channel canonical context on a single L40S GPU (or 8-vCPU host) and are not end-to-end production latency guarantees.

---

## 9. Summary of Answers to Research Questions

| RQ | Question | Honest Benchmark Conclusion |
|---|---|---|
| **RQ1** | Does gap location matter as much as missing rate? | **Yes.** At 16% missingness, a 48-hour boundary outage (`B4`) raises interpolation loss from +0.83% to +99.51%, dominating interior rate effects; `Native NaN` (+13.58%) and `TS-ICL v2` (+14.09%) remain close. |
| **RQ2** | Does Chronos-2 need a separate imputer? | **Not routinely.** `Native NaN` beats 7 of 9 explicit imputers (+3.22% vs. clean) and sits within 0.84% of the best explicit imputer (`TS-ICL v2`, +2.35%). |
| **RQ3** | Which methods outperform linear interpolation? | `TS-ICL v2`, `TabPFN-3.5`, `TSPulse`, and `Seasonal median` beat linear on all 5 hourly sets; locally trained `TimesNet`, `SAITS`, and `GP-VAE` trailed `Seasonal median` on average. |
| **RQ4a** | Does longer context reduce sensitivity to gaps? | Modestly for `Native NaN` (+4.90% at 512 → +4.01% at 2,048); essentially unchanged for `TS-ICL v2` (+1.57% vs. +1.63%) under post-imputation truncation. |
| **RQ4b** | Do intact peer channels help degraded ones? | **Mixed.** Grouped `Chronos-2` helped degraded channels under `MICE` (−1.9%) but hurt under linear (+3.1%), while slightly increasing loss on intact channels across all strategies. |
| **RQ5a** | Does Stage-1 reconstruction track Stage-2 forecasting? | **Strongly at the method-average level** ($\rho = 0.87\text{–}0.95$ across hourly sets), though both stages systematically underestimate peaks under `B7`. |
| **RQ5b** | Do multiple fills recover interval coverage? | 10-path `TS-ICL v2` mixtures raised coverage toward 80% on two hourly sets (+5.2 pp), but marginal quantile paths, stitching changes, and `PatchTST` head changes prevent clean causal attribution. |
| **RQ5c** | What should a practitioner start with? | Start with `Native NaN` when supported; evaluate `TS-ICL v2` for heavy scattered hourly gaps, `TabPFN-3.5` for dense 5-minute traffic, and `Seasonal median` (CPU) or `TSPulse` (GPU) for tight latency budgets. |
