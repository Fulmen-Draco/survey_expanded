# Forecasting with missing history · Figure gallery

[Overview](../README.md) · [Technical report](../docs/technical_report.md) · [Rebuild the figures](../README.md#explore-or-reproduce-the-figures)

**Start here:** [Which method?](#figure-01) · [Which gap?](#figure-02) · [How reliable?](#figure-05) · [How fast?](#figure-07) · [When to fill?](#figure-17)

Unless noted, the forecast is univariate Chronos-2 with 2,048 steps of history. Lower sWQL means less forecast error. Percent changes use the reference named in each chart.

<a name="figure-01"></a>

## 01 · Hourly ranking

Read the dot as the average penalty and the line as the observed dataset range, not a confidence interval.

![Hourly ranking](fig01_primary_forest.png)

[PNG](fig01_primary_forest.png) · [SVG](fig01_primary_forest.svg) · Data: [primary_endpoint_hourly](../results/analysis/primary_endpoint_hourly.csv) · [per_dataset_primary_swql_ratio](../results/analysis/per_dataset_primary_swql_ratio.csv)

<a name="figure-02"></a>

## 02 · Recent versus scattered gaps

The two panels use different scales. Compare the labeled percentages at the same 16% missing rate.

![Recent versus scattered gaps](fig02_mechanisms_split.png)

[PNG](fig02_mechanisms_split.png) · [SVG](fig02_mechanisms_split.svg) · Data: [rq1_mechanisms](../results/analysis/rq1_mechanisms.csv)

<a name="figure-03"></a>

## 03 · Random missingness

Four reference strategies. Whiskers span mask seeds, not forecast dates. No replication at 8% or 32%.

![Random missingness](fig03_mcar_dose_response.png)

[PNG](fig03_mcar_dose_response.png) · [SVG](fig03_mcar_dose_response.svg) · Data: [rq1_mcar_dose_response](../results/analysis/rq1_mcar_dose_response.csv) · [stage2_metrics](../results/raw_parquets/stage2_metrics/)

<a name="figure-04"></a>

## 04 · Dataset differences

The left panel uses clean history; the right uses linear interpolation. The eight-mask comparison for Bay differs from the 15-configuration average in Figure 17.

![Dataset differences](fig04_dataset_heatmap.png)

[PNG](fig04_dataset_heatmap.png) · [SVG](fig04_dataset_heatmap.svg) · Data: [per_dataset_primary_swql_ratio](../results/analysis/per_dataset_primary_swql_ratio.csv) · [tier2_natural_vs_linear](../results/analysis/tier2_natural_vs_linear.csv)

<a name="figure-05"></a>

## 05 · Coverage and interval width

Zero on the left means unchanged from clean, not perfect calibration. On the right the dashed line is the nominal target.

![Coverage and interval width](fig05_calibration_and_rq5b.png)

[PNG](fig05_calibration_and_rq5b.png) · [SVG](fig05_calibration_and_rq5b.svg) · Data: [primary_endpoint_hourly](../results/analysis/primary_endpoint_hourly.csv) · [rq5b_multiple_imputation](../results/analysis/rq5b_multiple_imputation.csv)

<a name="figure-06"></a>

## 06 · Reconstruction and forecasting

Look for an upward trend within each panel. The units and axis ranges vary by dataset.

![Reconstruction and forecasting](fig06_stage1_stage2_coupling.png)

[PNG](fig06_stage1_stage2_coupling.png) · [SVG](fig06_stage1_stage2_coupling.svg) · Data: [stage1_metrics](../results/raw_parquets/stage1_metrics/) · [stage2_metrics](../results/raw_parquets/stage2_metrics/)

<a name="figure-07"></a>

## 07 · Latency versus loss

Lower and further left is better. The step line considers explicit fills only. Marker size indicates memory, not cost.

![Latency versus loss](fig07_latency_pareto.png)

[PNG](fig07_latency_pareto.png) · [SVG](fig07_latency_pareto.svg) · Data: [efficiency_metrics](../results/analysis/efficiency_metrics.csv) · [primary_endpoint_hourly](../results/analysis/primary_endpoint_hourly.csv)

<a name="figure-08"></a>

## 08 · Forecast horizon

The same four methods as Figure 3, averaged over all 15 configurations. Each segment uses its own clean forecast loss.

![Forecast horizon](fig08_horizon_decay.png)

[PNG](fig08_horizon_decay.png) · [SVG](fig08_horizon_decay.svg) · Data: [horizon_slice_breakdown](../results/analysis/horizon_slice_breakdown.csv)

<a name="figure-09"></a>

## 09 · Distribution across paired cases

The right label marks the 95th percentile, not the maximum. Each method has 400 cases sharing 50 forecast dates across five sets.

![Distribution across paired cases](fig09_window_tail_risk.png)

[PNG](fig09_window_tail_risk.png) · [SVG](fig09_window_tail_risk.svg) · Data: [stage2_metrics](../results/raw_parquets/stage2_metrics/)

<a name="figure-10"></a>

## 10 · Peak bias

Negative means too low. Peaks use the context 80th percentile for reconstruction and the training 80th percentile for forecast targets.

![Peak bias](fig10_peak_mnar_bias.png)

[PNG](fig10_peak_mnar_bias.png) · [SVG](fig10_peak_mnar_bias.svg) · Data: [stage1_imputation_summary](../results/analysis/stage1_imputation_summary.csv) · [b7_peak_mnar_bias](../results/analysis/b7_peak_mnar_bias.csv)

<a name="figure-11"></a>

## 11 · Reconstruction errors

Read down a column to compare methods. RMSE gives large errors more weight than MAE.

![Reconstruction errors](fig11_stage1_failure_profile.png)

[PNG](fig11_stage1_failure_profile.png) · [SVG](fig11_stage1_failure_profile.svg) · Data: [stage1_imputation_summary](../results/analysis/stage1_imputation_summary.csv)

<a name="figure-12"></a>

## 12 · Forecaster sensitivity

Compare each forecaster to its own clean reference. A small increase is not proof of a good absolute forecast.

![Forecaster sensitivity](fig12_forecaster_sensitivity.png)

[PNG](fig12_forecaster_sensitivity.png) · [SVG](fig12_forecaster_sensitivity.svg) · Data: [rq4a_forecaster_sensitivity](../results/analysis/rq4a_forecaster_sensitivity.csv)

<a name="figure-13"></a>

## 13 · Peer information

Bars to the left favor using other channels. Both panels compare the same two Chronos-2 modes.

![Peer information](fig13_partial_channel_rescue.png)

[PNG](fig13_partial_channel_rescue.png) · [SVG](fig13_partial_channel_rescue.svg) · Data: [rq4b_partial_channel_rescue](../results/analysis/rq4b_partial_channel_rescue.csv)

<a name="figure-14"></a>

## 14 · Training seeds

Each column is one dataset. The bottom row pairs each forecaster seed with its own clean scores across nine imputers and 15 masks. The two stages were varied separately.

![Training seeds](fig14_seed_stability.png)

[PNG](fig14_seed_stability.png) · [SVG](fig14_seed_stability.svg) · Data: [stage1_metrics](../results/raw_parquets/stage1_metrics/) · [stage2_metrics](../results/raw_parquets/stage2_metrics/)

<a name="figure-15"></a>

## 15 · Training versus repeated use

Labels give training and inference seconds, in that order. Zero training means no local weight training, not free inference.

![Training versus repeated use](fig15_train_vs_inf_time.png)

[PNG](fig15_train_vs_inf_time.png) · [SVG](fig15_train_vs_inf_time.svg) · Data: [efficiency_metrics](../results/analysis/efficiency_metrics.csv)

<a name="figure-16"></a>

## 16 · Neural forecast profiles

Each column uses its own log scale. Compare values vertically rather than comparing distances between columns.

![Neural forecast profiles](fig16_forecaster_flops_speed.png)

[PNG](fig16_forecaster_flops_speed.png) · [SVG](fig16_forecaster_flops_speed.svg) · Data: [efficiency_metrics](../results/analysis/efficiency_metrics.csv)

<a name="figure-17"></a>

## 17 · Where explicit fills helped

Positive numbers favor the best observed explicit fill. Tiny differences can reverse: TS-ICL and TabPFN effectively tied on peak-weighted gaps.

![Where explicit fills helped](fig17_decision_regime_map.png)

[PNG](fig17_decision_regime_map.png) · [SVG](fig17_decision_regime_map.svg) · Data: [rq1_mcar_dose_response](../results/analysis/rq1_mcar_dose_response.csv) · [rq1_mechanisms](../results/analysis/rq1_mechanisms.csv) · [tier1_pems_bay_5min](../results/analysis/tier1_pems_bay_5min.csv) · [tier2_natural_vs_linear](../results/analysis/tier2_natural_vs_linear.csv)
