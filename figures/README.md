# Complete Figure Gallery (All 17 Figures)

All figures are generated reproducibly from `results/analysis/*.csv` and `results/raw_parquets/` via `python ts_bench/make_figures.py` and saved in both high-DPI PNG (`220 DPI`) and vector SVG formats.

## Core Publication Figures (1–7)

### Figure 1 — Primary Confirmatory Forest Plot (RQ2 & RQ3)
*Source: `results/analysis/primary_endpoint_hourly.csv`*
![Figure 1](fig01_primary_forest.png)

### Figure 2 — Missingness Mechanism Split-Scale Comparison (RQ1)
*Source: `results/analysis/rq1_mechanisms.csv`*
![Figure 2](fig02_mechanisms_split.png)

### Figure 3 — MCAR Dose–Response Curves with 3-Seed Uncertainty Bands (RQ1)
*Source: `results/analysis/rq1_mcar_dose_response.csv` + `results/raw_parquets/stage2_metrics/`*
![Figure 3](fig03_mcar_dose_response.png)

### Figure 4 — Tier-1 Controlled & Tier-2 Natural Missingness Heatmap (RQ3)
*Source: `results/analysis/per_dataset_primary_swql_ratio.csv`, `tier2_natural_vs_linear.csv`*
![Figure 4](fig04_dataset_heatmap.png)

### Figure 5 — Calibration vs. Sharpness Quadrant & RQ5b Exact-CDF Recovery
*Source: `results/analysis/primary_endpoint_hourly.csv`, `rq5b_multiple_imputation.csv`*
![Figure 5](fig05_calibration_and_rq5b.png)

### Figure 6 — Stage-1 to Stage-2 Coupling Small Multiples (RQ5a)
*Source: `results/raw_parquets/stage1_metrics/`, `stage2_metrics/`, `rq5a_spearman_coupling.csv`*
![Figure 6](fig06_stage1_stage2_coupling.png)

### Figure 7 — Imputation Latency–Accuracy Pareto Frontier (Bubble ∝ Peak VRAM)
*Source: `results/analysis/efficiency_metrics.csv`, `primary_endpoint_hourly.csv`*
![Figure 7](fig07_latency_pareto.png)

---

## Deep-Dive, Sensitivity & Efficiency Diagnostics (8–17)

### Figure 8 — Forecast Horizon Decay Curves (0–24h → 24–96h → 96–192h)
*Source: `results/analysis/horizon_slice_breakdown.csv`*
![Figure 8](fig08_horizon_decay.png)

### Figure 9 — Per-Window Tail-Risk Distribution (400 Hourly Tier-1 Evaluations)
*Source: `results/raw_parquets/stage2_metrics/`*
![Figure 9](fig09_window_tail_risk.png)

### Figure 10 — Peak-MNAR (B7) Diverging Signed Bias (Stage 1 & Stage 2)
*Source: `results/analysis/stage1_imputation_summary.csv`, `b7_peak_mnar_bias.csv`*
![Figure 10](fig10_peak_mnar_bias.png)

### Figure 11 — Stage-1 Multi-Lens Error Profile (Global, RMSE, Peak, 48h Boundary)
*Source: `results/analysis/stage1_imputation_summary.csv`*
![Figure 11](fig11_stage1_failure_profile.png)

### Figure 12 — Forecaster × Imputer Sensitivity Heatmap (RQ4a)
*Source: `results/analysis/rq4a_forecaster_sensitivity.csv`*
![Figure 12](fig12_forecaster_sensitivity.png)

### Figure 13 — Partial-Channel (B6) Rescue vs. Spillover Dumbbell Plot (RQ4b)
*Source: `results/analysis/rq4b_partial_channel_rescue.csv`*
![Figure 13](fig13_partial_channel_rescue.png)

### Figure 14 — 3-Seed Supervised DL Stability Check (`eia930` & `pems_bay`)
*Source: `results/analysis/seed_variance_stage1.csv`, `rq4a_forecaster_sensitivity.csv`*
![Figure 14](fig14_seed_stability.png)

### Figure 15 — Training vs. Inference Time Amortization
*Source: `results/analysis/efficiency_metrics.csv`*
![Figure 15](fig15_train_vs_inf_time.png)

### Figure 16 — Neural Forecaster Compute Complexity (GFLOPs) vs. Latency
*Source: `results/analysis/efficiency_metrics.csv`*
![Figure 16](fig16_forecaster_flops_speed.png)

### Figure 17 — Practitioner Decision Regime Map (RQ5c)
*Source: `rq1_mcar_dose_response.csv`, `rq1_mechanisms.csv`, `tier1_pems_bay_5min.csv`, `tier2_natural_vs_linear.csv`*
![Figure 17](fig17_decision_regime_map.png)
