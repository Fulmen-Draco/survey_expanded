# Figure Gallery & Visual Supplement

[Repository](../README.md) · [Technical Report](../docs/technical_report.md) · [Statistical Methods](../docs/statistical_methods.md) · [Rebuild Figures](../README.md#1-rebuilding-figures-and-statistics-cpu-only-no-downloads) · [Analysis Tables](../results/analysis/)

Complete index of the **17 benchmark figures** accompanying the technical report (`v3.1`). Every chart is provided in both high-resolution **PNG (220 DPI)** and vector **SVG** formats alongside direct links to its underlying CSV or Parquet source files.

- **Main Findings (Figures 01–07):** [01 Ranking](#figure-01) · [02 Placement vs. Rate](#figure-02) · [03 MCAR Dose](#figure-03) · [04 Cross-Dataset](#figure-04) · [05 Calibration & RQ5b](#figure-05) · [06 Stage-1/Stage-2 Coupling](#figure-06) · [07 Latency Pareto](#figure-07)
- **Diagnostic & Supplementary Analyses (Figures 08–17):** [08 Horizon Decay](#figure-08) · [09 Tail Risk](#figure-09) · [10 Peak Bias](#figure-10) · [11 Stage-1 Breakdown](#figure-11) · [12 Forecaster Sensitivity](#figure-12) · [13 Peer Rescue](#figure-13) · [14 Training Seeds](#figure-14) · [15 Train vs. Inference](#figure-15) · [16 Forecaster Profiles](#figure-16) · [17 Regime Map](#figure-17)

*Convention:* Unless otherwise noted, downstream forecasts use univariate **Chronos-2** ($L = 2{,}048, H = 192$), lower sWQL indicates better probabilistic accuracy, and percentage changes are computed relative to the baseline stated in each chart subtitle.

---

## Main Findings (Figures 01–07)

<a id="figure-01"></a>

### Figure 01 · Primary Hourly Ranking

Geometric-mean sWQL increase over clean history across the five hourly controlled datasets (`A2 s0` + `B1–B7`). Horizontal lines show the observed min–max range across datasets, not confidence intervals.

![Figure 01: Primary hourly ranking](fig01_primary_forest.png)

[PNG](fig01_primary_forest.png) · [SVG](fig01_primary_forest.svg) · Source: [`primary_endpoint_hourly.csv`](../results/analysis/primary_endpoint_hourly.csv), [`per_dataset_primary_swql_ratio.csv`](../results/analysis/per_dataset_primary_swql_ratio.csv)

---

<a id="figure-02"></a>

### Figure 02 · Boundary Outage vs. Scattered Missingness

Direct comparison at an identical 16% missingness budget (`A2_mcar16_s0` vs. `B4_bound48h`). Panels use different horizontal scales; compare the labeled percentages directly.

![Figure 02: Boundary outage vs scattered missingness](fig02_mechanisms_split.png)

[PNG](fig02_mechanisms_split.png) · [SVG](fig02_mechanisms_split.svg) · Source: [`rq1_mechanisms.csv`](../results/analysis/rq1_mechanisms.csv)

---

<a id="figure-03"></a>

### Figure 03 · MCAR Dose–Response (8%–48%)

Degradation across scattered missingness rates for four reference strategies. Whiskers indicate the observed span across three replicated mask seeds at 16% and 48% only (no seed replication at 8% or 32%).

![Figure 03: MCAR dose-response](fig03_mcar_dose_response.png)

[PNG](fig03_mcar_dose_response.png) · [SVG](fig03_mcar_dose_response.svg) · Source: [`rq1_mcar_dose_response.csv`](../results/analysis/rq1_mcar_dose_response.csv), [`stage2_metrics/`](../results/raw_parquets/stage2_metrics/)

---

<a id="figure-04"></a>

### Figure 04 · Cross-Dataset Heatmap (Tier 1 & Tier 2)

Left: Tier-1 controlled datasets relative to clean history (8 primary configs; `Bay` denotes 5-minute `PeMS-BAY`, which differs from its 15-config average in Figure 17). Right: Tier-2 naturally missing datasets relative to linear interpolation.

![Figure 04: Cross-dataset heatmap](fig04_dataset_heatmap.png)

[PNG](fig04_dataset_heatmap.png) · [SVG](fig04_dataset_heatmap.svg) · Source: [`per_dataset_primary_swql_ratio.csv`](../results/analysis/per_dataset_primary_swql_ratio.csv), [`tier2_natural_vs_linear.csv`](../results/analysis/tier2_natural_vs_linear.csv)

---

<a id="figure-05"></a>

### Figure 05 · Calibration–Sharpness Trade-off & Multi-Path Mixtures (RQ5b)

Left: primary hourly change in 80% interval width and coverage relative to clean history (zero means unchanged from clean, not 80% nominal calibration). Right: single-fill vs. 10-path `TS-ICL v2` coverage in `Chronos-2` on the RQ5b subset.

![Figure 05: Calibration and RQ5b](fig05_calibration_and_rq5b.png)

[PNG](fig05_calibration_and_rq5b.png) · [SVG](fig05_calibration_and_rq5b.svg) · Source: [`primary_endpoint_hourly.csv`](../results/analysis/primary_endpoint_hourly.csv), [`rq5b_multiple_imputation.csv`](../results/analysis/rq5b_multiple_imputation.csv)

---

<a id="figure-06"></a>

### Figure 06 · Stage-1 vs. Stage-2 Coupling (RQ5a)

Method-level association between mean Stage-1 `Imp-sMAE` and mean Stage-2 forecast loss across all 15 configurations within each hourly dataset, annotated with Spearman's $\rho$.

![Figure 06: Stage-1 vs Stage-2 coupling](fig06_stage1_stage2_coupling.png)

[PNG](fig06_stage1_stage2_coupling.png) · [SVG](fig06_stage1_stage2_coupling.svg) · Source: [`stage1_metrics/`](../results/raw_parquets/stage1_metrics/), [`stage2_metrics/`](../results/raw_parquets/stage2_metrics/)

---

<a id="figure-07"></a>

### Figure 07 · Imputation Latency–Accuracy Pareto Frontier

Warm inference latency per 30-channel context (log scale) versus primary hourly forecast loss. The step frontier reflects explicit imputers only; `Native NaN` is shown as a zero-imputation reference line.

![Figure 07: Imputation latency Pareto frontier](fig07_latency_pareto.png)

[PNG](fig07_latency_pareto.png) · [SVG](fig07_latency_pareto.svg) · Source: [`efficiency_metrics.csv`](../results/analysis/efficiency_metrics.csv), [`primary_endpoint_hourly.csv`](../results/analysis/primary_endpoint_hourly.csv)

---

## Diagnostic & Supplementary Analyses (Figures 08–17)

<a id="figure-08"></a>

### Figure 08 · Horizon-Slice Degradation

Forecast penalty relative to clean history across short (1–24 h), medium (25–96 h), and long (97–192 h) horizon segments, averaged across all 15 hourly configurations.

![Figure 08: Horizon decay](fig08_horizon_decay.png)

[PNG](fig08_horizon_decay.png) · [SVG](fig08_horizon_decay.svg) · Source: [`horizon_slice_breakdown.csv`](../results/analysis/horizon_slice_breakdown.csv)

---

<a id="figure-09"></a>

### Figure 09 · Per-Window Tail Risk Distribution

Median (dot) and 5th–95th percentile span (bar) of paired sWQL ratios across the 400 primary hourly cases per strategy (sharing 50 forecast origins across five datasets).

![Figure 09: Per-window tail risk](fig09_window_tail_risk.png)

[PNG](fig09_window_tail_risk.png) · [SVG](fig09_window_tail_risk.svg) · Source: [`stage2_metrics/`](../results/raw_parquets/stage2_metrics/)

---

<a id="figure-10"></a>

### Figure 10 · Peak-Weighted Missingness Signed Bias (`B7`)

Mean signed error in seasonal units (negative = underestimation) for masked historical peaks ($\ge$ context 80th percentile, left) and high forecast targets ($\ge$ training 80th percentile, right).

![Figure 10: Peak-MNAR signed bias](fig10_peak_mnar_bias.png)

[PNG](fig10_peak_mnar_bias.png) · [SVG](fig10_peak_mnar_bias.svg) · Source: [`stage1_imputation_summary.csv`](../results/analysis/stage1_imputation_summary.csv), [`b7_peak_mnar_bias.csv`](../results/analysis/b7_peak_mnar_bias.csv)

---

<a id="figure-11"></a>

### Figure 11 · Stage-1 Reconstruction Error Profile

Hourly Stage-1 scaled error across four diagnostic views: overall MAE, overall RMSE, peak-weighted MAE (`B7`), and terminal 48-hour boundary MAE (`B4`).

![Figure 11: Stage-1 failure profile](fig11_stage1_failure_profile.png)

[PNG](fig11_stage1_failure_profile.png) · [SVG](fig11_stage1_failure_profile.svg) · Source: [`stage1_imputation_summary.csv`](../results/analysis/stage1_imputation_summary.csv)

---

<a id="figure-12"></a>

### Figure 12 · Forecaster Sensitivity Matrix (RQ4a)

Percentage sWQL increase across six neural/foundation forecasting configurations (all 15 hourly masks), each normalized to its own clean-history baseline. Measures sensitivity, not absolute accuracy.

![Figure 12: Forecaster sensitivity](fig12_forecaster_sensitivity.png)

[PNG](fig12_forecaster_sensitivity.png) · [SVG](fig12_forecaster_sensitivity.svg) · Source: [`rq4a_forecaster_sensitivity.csv`](../results/analysis/rq4a_forecaster_sensitivity.csv)

---

<a id="figure-13"></a>

### Figure 13 · Cross-Channel Rescue vs. Spillover (`B6`, RQ4b)

Percentage change in mean sWQL when moving from univariate to grouped `Chronos-2` on degraded channels (left) and intact peer channels (right). Negative values favor grouping.

![Figure 13: Partial-channel rescue](fig13_partial_channel_rescue.png)

[PNG](fig13_partial_channel_rescue.png) · [SVG](fig13_partial_channel_rescue.svg) · Source: [`rq4b_partial_channel_rescue.csv`](../results/analysis/rq4b_partial_channel_rescue.csv)

---

<a id="figure-14"></a>

### Figure 14 · Supervised Training-Seed Stability

Dispersion across three independent training seeds (`2026`, `2027`, `2028`) on anchor datasets `EIA-930` and `PeMS-BAY`. Stage-1 imputer seeds and Stage-2 forecaster seeds were varied independently; each forecaster seed is paired with its own clean-history run.

![Figure 14: Training-seed stability](fig14_seed_stability.png)

[PNG](fig14_seed_stability.png) · [SVG](fig14_seed_stability.svg) · Source: [`stage1_metrics/`](../results/raw_parquets/stage1_metrics/), [`stage2_metrics/`](../results/raw_parquets/stage2_metrics/)

---

<a id="figure-15"></a>

### Figure 15 · Stage-1 Training vs. Inference Time Share

Recorded training versus inference seconds across all ten datasets (main seed only). Zero training denotes pretrained or non-parametric methods without dataset-specific weight fitting.

![Figure 15: Training vs inference time](fig15_train_vs_inf_time.png)

[PNG](fig15_train_vs_inf_time.png) · [SVG](fig15_train_vs_inf_time.svg) · Source: [`efficiency_metrics.csv`](../results/analysis/efficiency_metrics.csv)

---

<a id="figure-16"></a>

### Figure 16 · Neural Forecaster Hardware Profiles

Warm per-context latency (ms), counted GPU operations (GFLOPs), and peak PyTorch memory allocation (MiB) on an NVIDIA L40S for 30 series forecasting 192 steps ahead. Each column uses its own log scale.

![Figure 16: Neural forecaster profiles](fig16_forecaster_flops_speed.png)

[PNG](fig16_forecaster_flops_speed.png) · [SVG](fig16_forecaster_flops_speed.svg) · Source: [`efficiency_metrics.csv`](../results/analysis/efficiency_metrics.csv)

---

<a id="figure-17"></a>

### Figure 17 · Retrospective Decision Regime Map (RQ5c)

Relative sWQL gain of the best observed explicit imputer over `Native NaN` across 16 controlled and natural regimes. Because the winning method is selected post-hoc from the archived scores, this is a descriptive map rather than a validated selection policy.

![Figure 17: Decision regime map](fig17_decision_regime_map.png)

[PNG](fig17_decision_regime_map.png) · [SVG](fig17_decision_regime_map.svg) · Source: [`rq1_mcar_dose_response.csv`](../results/analysis/rq1_mcar_dose_response.csv), [`rq1_mechanisms.csv`](../results/analysis/rq1_mechanisms.csv), [`tier1_pems_bay_5min.csv`](../results/analysis/tier1_pems_bay_5min.csv), [`tier2_natural_vs_linear.csv`](../results/analysis/tier2_natural_vs_linear.csv)
