# When does filling missing history improve a forecast?

**Technical report · Causal imputation benchmark v3.1**

[Overview](../README.md) · [Method](#how-the-comparison-works) · [Model guide](#model-guide) · [Metrics](#how-to-read-the-scores) · [Results](#results-by-research-question) · [Efficiency](#efficiency) · [Gallery](../figures/README.md)

**The main result is a trade-off.** For hourly Chronos-2 forecasts, TS-ICL v2 had the lowest average loss. Leaving gaps unfilled came within 0.84% of that score, kept interval coverage closer to the clean reference and did slightly better when the last 48 hours were missing. A different method, TabPFN-3.5, led on the five-minute PeMS-BAY traffic data.

![Hourly forecast loss relative to clean history, with the observed range across datasets.](../figures/fig01_primary_forest.png)

**Figure 1 · The primary comparison.** Each point is a geometric mean. The line spans the five dataset means, not statistical uncertainty. For example, TS-ICL v2 added 2.35% loss on average, with dataset means ranging from 1.14% to 3.50%. Lower is better throughout unless noted.

## How the comparison works

Imagine a grid operator forecasting demand at midnight. Two readings from yesterday can help fill a gap between them. Tomorrow’s first reading cannot. This is **causal at the forecast origin**: an imputer may look both ways inside the available history, but never into the forecast period. It is not a real-time reconstruction test at each missing timestamp.

```mermaid
flowchart TD
    A[Earlier data: train and validate once] --> B[Choose a forecast date]
    B --> C[Take the preceding 2,048 steps]
    C --> D[Keep clean history as reference]
    C --> E[Hide known values or retain natural gaps]
    E --> F[Fill gaps with one of nine methods]
    E --> G[Leave gaps for Chronos-2]
    F --> H[Forecast the next 192 steps]
    D --> H
    G --> H
    H --> I[Compare forecasts on identical observed targets]
    F --> J[Score hidden values where truth is known]
```

1. **Split by time.** Training and validation end before the earliest evaluation context begins. The models trained on each dataset stay fixed across ten forecast dates spread over the final fifth of the series. Context-specific calculations such as interpolation and peer selection use the available history only.
2. **Make paired comparisons.** Each method sees the same mask for a given window. Six controlled sets contribute 15 configurations × 10 windows each. Four natural sets contribute 10 windows each. That gives **900 controlled + 40 natural = 940 contexts**.
3. **Score two different tasks.** Stage 1 asks whether the imputer recovered hidden values. Stage 2 asks whether the forecaster predicted what happened next. The two rankings need not agree.
4. **Keep time scales separate.** A 192-step forecast covers eight days on hourly data but only 16 hours on five-minute data. The five hourly controlled sets form the primary comparison. PeMS-BAY and the four natural sets are reported separately.

### Data used

| Domain | Controlled: values deliberately hidden | Natural: existing gaps retained |
|---|---|---|
| Electricity and buildings | EIA-930 (30 channels), European grid via Energy-Charts (10), BDG2 clean (40) | BDG2 dirty (40 different meters) |
| Environment | Open-Meteo weather and soil variables (20) | Beijing air quality (72), NOAA buoys (45) |
| Mobility | NYC taxi pickups (40), PeMS-BAY traffic (100) | METR-LA traffic (207) |

Only the two traffic networks use five-minute samples. Controlled series had no recorded gaps in the evaluation region after preprocessing. That does not rule out upstream fills. The weather series, labeled `era5_hydro` in the files, replaced the planned USGS gauges after access limits. It does **not** measure river discharge. The archive request did not pin a single weather model.

### Which values were hidden?

| Test | Mask inside the 2,048-step history | Purpose |
|---|---|---|
| A1–A4 | Uniformly scattered gaps at 8%, 16%, 32% and 48%. Three masks at 16% and 48%, one elsewhere. | Vary the amount missing. |
| B1–B3 | Separate blocks per channel, nominally 6, 24 or 168 hours on hourly data. | Vary outage length. |
| B4 | Final 48 steps missing on every channel, then random gaps earlier. | Remove the most recent information. |
| B5 | Shared blocks across all channels. | Remove simultaneous peer observations. |
| B6 | Roughly half the channels lose 32%; the others stay intact. | Test whether peers help. |
| B7 | Block placement favors high values: entries at or above the context’s 80th percentile receive triple weight. | Test bias when peaks are more likely to go missing. |

B1–B7 each target 16% overall. Blocks can overlap or be shortened to meet that budget. On five-minute data B4 is four hours. The nominal B3 duration there was 72 hours, but the generator capped it at 328 steps (27 h 20 min) per channel. B7 weights candidate blocks; it does not guarantee three times the final masking probability for every peak.

## Model guide

### Stage 1: recover the history

| Method | How it fills a gap | Other channels? |
|---|---|---|
| Linear | Connect neighboring readings; carry the nearest reading at either end. | No |
| Seasonal median | Estimate a typical daily or weekly profile, then interpolate deviations from it. | No |
| MICE (Ridge) | Repeatedly regress missing values on peers, calendar features and lagged cross-channel summaries. | Yes |
| SAITS | Learn relationships among observed values using masked self-attention. | Yes |
| TimesNet | Detect periods with a Fourier transform and apply convolutions within and across periods. | Yes |
| GP-VAE | Reconstruct a sequence through latent trajectories with a Gaussian-process prior. | Yes |
| TSPulse | Combine time and frequency representations to reconstruct masked patches. | No, in this configuration |
| TS-ICL v2 | Infer missing values from timestamped examples in the same channel; use the median. | No |
| TabPFN-3.5 | Fit an in-context regression table per channel using calendar features and up to 20 correlated peers (15 on PeMS-BAY). | Yes |

SAITS, TimesNet and GP-VAE trained on earlier windows with additional artificial gaps. Their windows were 256 steps hourly or 288 steps for traffic. TSPulse and TS-ICL used 512 and 1,024 steps respectively. The main run averaged overlapping reconstructions at half-window strides. TabPFN used the fast checkpoint with four estimators. The three pretrained methods used no dataset-specific weight training.

**Native NaN** is a tenth input strategy, not an imputer. It sends the incomplete history directly to Chronos-2. It has no Stage 1 reconstruction score.

### Stage 2: forecast the future

| Forecaster | What it does | History used |
|---|---|---|
| Chronos-2, univariate | Forecasts each channel independently and can mask missing inputs. | 2,048 steps for the primary result; 512 for the length check |
| Chronos-2, grouped | Shares information among channels from the same window. | 2,048 |
| TimesFM 2.5 | Pretrained decoder that processes patches of history. Its own preprocessing can interpolate gaps. | 2,048 |
| PatchTST | Learns a shared forecasting model over patches, one channel at a time. | 512 |
| iTransformer | Learns attention across channels represented by their histories. | 512 |
| AutoETS | Selects an exponential smoothing model and produces prediction intervals. | Partial hourly runs; 512 or 2,048 |
| Seasonal naïve | Repeats the last seasonal cycle. Clean reference only. | Last cycle for point forecasts |

PatchTST and iTransformer trained on earlier history with any gaps linearly filled. Both used quantile loss. A separate PatchTST model used a Student-t distribution for the uncertainty experiment. **The statistical forecasting results are incomplete.** AutoETS produced non-finite scores, used inconsistent lengths across runs and did not cover all combinations. No five-minute MSTL results were saved. We exclude these arms from cross-model rankings.

## How to read the scores

**sWQL** is the main forecast score. It penalizes misses at nine forecast quantiles, from 0.1 through 0.9. It is a scaled quantile score, not an exact continuous CRPS. **MASE** measures the absolute error of the median forecast. Lower is better for both.

For each channel, the scale is the mean absolute change from one day earlier (24 or 288 steps). Controlled runs use clean history. Natural runs use observed pairs, falling back to training history when fewer than 100 pairs remain. Scales below 0.00000001 are excluded. Average within a channel first, then weight eligible channels equally.

<details><summary>Formulas and diagnostics</summary>

For forecast error $u=y-\hat y_q$, pinball loss is $\rho_q(u)=\max(qu,(q-1)u)$. For a channel with scale $s$, average over observed targets and the nine quantiles:

$$\mathrm{sWQL}=2\,\mathrm{mean}_{h,q}\left[\rho_q(y_h-\hat y_{h,q})\right]/s,\qquad \mathrm{MASE}=\mathrm{mean}_h|y_h-\hat y_{h,0.5}|/s.$$

- **Imputation sMAE and sRMSE:** mean absolute error and root mean squared error divided by the same scale. Score only artificially hidden entries, excluding channels without hidden entries.
- **Peak bias:** average prediction minus truth, divided by scale. Negative means underestimation. Stage 1 uses masked context peaks; Stage 2 uses targets at or above the training 80th percentile.
- **Coverage (PICP-80):** fraction of observed targets between the 10th and 90th percentiles. A calibrated interval should cover about 80%. Changes are in percentage points, not percent.
- **Width:** average interval span divided by scale. Narrower is useful only if coverage remains adequate.
- **Rank correlation:** Spearman’s ρ compares the order of nine methods by reconstruction and forecast error. A value near 1 means similar rankings.

</details>

**Example:** a score of 1.12 on incomplete history and 1.00 on clean history gives a ratio of 1.12, or **12% extra loss**. We pair by dataset, window and forecaster, average the log ratios, then exponentiate. The clean reference is not a theoretical lower bound.

## Results by research question

RQ2 and RQ3 were the planned primary comparisons. Treat their rankings as descriptive given the dependence between cases. RQ1, RQ4 and RQ5 are exploratory.

### RQ1. Does gap location matter as much as the missing rate?

**Yes, particularly at the forecast boundary.** With scattered gaps at 16%, linear interpolation added 0.83% loss in the matched seed. With the same total missingness but the last 48 hours absent, it added 99.51%. Linear interpolation becomes a flat extension there. Native masking added 13.58% and TS-ICL 14.09%, a much smaller difference between the two leaders.

![Random and boundary gaps at equal total missingness. The panels use different horizontal scales.](../figures/fig02_mechanisms_split.png)

**Figure 2 · Matched rate, different placement.** Compare the printed percentages across panels. The two scales keep small differences visible.

![Four methods across random missingness rates.](../figures/fig03_mcar_dose_response.png)

**Figure 3 · Random gaps only.** At 48%, TS-ICL added 1.55% and TabPFN 2.33%, compared with 7.57% for native masking. This plot averages all available mask seeds; Figure 2 uses one 16% seed. The effect was largest early in the forecast: for linear interpolation, extra loss fell from 18.9% in the first day to 6.0% in hours 97–192. [Horizon breakdown](../figures/fig08_horizon_decay.png) · [All mechanisms](../results/analysis/rq1_mechanisms.csv) · [Tail risk](../figures/fig09_window_tail_risk.png)

### RQ2. Does Chronos-2 need a separate imputer?

**Not routinely.** Native masking beat seven explicit methods. TS-ICL lowered loss by 0.84% relative to native masking and won on four of five hourly datasets. TabPFN’s average advantage over native masking was only 0.06%. These results do not establish a reliable advantage on a new dataset.

### RQ3. Which methods beat linear interpolation?

**TS-ICL, TabPFN, TSPulse and seasonal median each beat linear on all five hourly datasets.** Seasonal median also beat all three locally trained imputers on the pooled comparison. The experiment compares implementations, not architectures in isolation: training data, channel access and window sizes differ.

| Input strategy | Extra sWQL vs clean | Extra MASE vs clean | sWQL change vs linear |
|---|---:|---:|---:|
| TS-ICL v2 | **2.35%** | **1.82%** | −8.99% |
| TabPFN-3.5 | 3.16% | 2.71% | −8.28% |
| Native NaN | 3.22% | 3.04% | −8.22% |
| TSPulse | 4.38% | 3.96% | −7.19% |
| Seasonal median | 5.36% | 5.26% | −6.32% |
| TimesNet | 8.52% | 8.69% | −3.51% |
| SAITS | 10.06% | 9.98% | −2.14% |
| MICE | 11.06% | 10.72% | −1.25% |
| GP-VAE | 12.14% | 12.25% | −0.29% |
| Linear | 12.47% | 12.55% | Reference |

**How much does one scenario matter?** Removing the boundary test from the eight-condition comparison reduces TS-ICL’s advantage over linear from 8.99% to **2.74%**. That sensitivity check is descriptive, not a new primary endpoint.

**Evidence limits.** The primary summary uses univariate Chronos-2 with 2,048 steps, one A2 mask (`s0`) and B1–B7. Five datasets × ten dates × eight conditions give 400 paired cases per method, **not 400 independent trials**. Adjacent histories overlap; different masks also share targets. The archived Holm-adjusted Wilcoxon tests treat cases as independent, and the best imputer was selected on the same data. The mixed model used a dataset-window intercept and raised a boundary warning. Neither these tests nor the archived bootstrap intervals establish general superiority. Figures 1 and 4 show the actual dataset variation instead.

### Natural gaps

![Controlled datasets versus clean history and naturally incomplete datasets versus linear interpolation.](../figures/fig04_dataset_heatmap.png)

**Figure 4 · Read the panels separately.** Left: the eight-condition comparison, including PeMS-BAY (Bay) separately. Right: there is no clean history, so zero means a tie with linear. A negative number favors the method. On PeMS-BAY, TabPFN added 5.25% in these eight conditions, versus 3.30% when averaging [all 15 configurations](../results/analysis/tier1_pems_bay_5min.csv).

Native masking beat linear by 1.10% on Beijing air quality. Seasonal median beat linear by 1.80% on METR-LA. On NOAA buoys, TS-ICL and TSPulse lost 3.47% and 5.95% relative to linear. **We cannot attribute those differences to storms** without outage labels.

A channel needed at least 90% of its future targets observed. Two METR-LA windows had no eligible channels. The saved scores include eligible channels with complete history, contrary to the planned missing-only filter. This can dilute differences. We cannot score reconstruction at a naturally missing reading.

### RQ4a. Does longer history make forecasts less sensitive?

**For native masking, slightly. For TS-ICL fills, hardly at all.** Across all 15 configurations, increasing Chronos-2 history from 512 to 2,048 steps reduced the native penalty from 4.90% to 4.01%. With TS-ICL the penalties were 1.57% and 1.63%. The short arms receive the last 512 steps *after* imputation; earlier values can still influence the fills.

![Loss changes for six forecasting configurations, each relative to its own clean forecast.](../figures/fig12_forecaster_sensitivity.png)

**Figure 12 · Sensitivity is not accuracy.** A model can change little because its clean forecast was already poor. The chart does not rank absolute forecast quality. [Training-seed comparison](../figures/fig14_seed_stability.png)

### RQ4b. Can intact channels help damaged ones?

**Sometimes.** Grouping reduced mean loss on damaged channels by about 1.9% with MICE, but increased it by 3.1% with linear interpolation. On intact channels the grouped model had slightly higher loss for every strategy. This comparison alone cannot separate a baseline difference between the two modes from spillover caused by missing data.

![Grouped versus independent Chronos-2 on damaged and intact channels.](../figures/fig13_partial_channel_rescue.png)

### RQ5a. Does reconstruction quality predict forecast quality?

**The rankings mostly agree.** Across the nine imputers, within-dataset Spearman correlations ranged from 0.87 to 0.95. These are correlations between method averages, not predictions for individual windows. The archived boundary correlation pairs boundary reconstruction error with overall forecast loss, so it does not answer the narrower boundary-only question.

![Rank agreement between imputation and forecast error on each hourly dataset.](../figures/fig06_stage1_stage2_coupling.png)

Under peak-weighted missingness, TabPFN underestimated masked peaks by 0.24 seasonal units versus 1.20 for linear. The corresponding forecast-target biases were closer: −1.75 and −1.93. [Peak bias](../figures/fig10_peak_mnar_bias.png) · [Reconstruction errors](../figures/fig11_stage1_failure_profile.png)

### RQ5b. Do multiple fills improve coverage?

**Coverage improved in two hourly examples, but this is not a clean test of uncertainty propagation.** The 80% intervals already covered only 73.9% with complete history. Native masking retained 73.6%. Single-point TS-ICL narrowed the intervals by 5.3% and coverage fell to 70.5%.

![Width and coverage relative to clean history, and coverage with one versus ten TS-ICL paths.](../figures/fig05_calibration_and_rq5b.png)

**Figure 5 · Different samples in the two panels.** The left uses the primary comparison. The right uses A2 (`s0`), B2, B4 and B7 on EIA and weather, and natural Beijing gaps. TS-ICL’s ten paths increased coverage by 5.15 percentage points on EIA, 5.23 on weather and 0.36 on Beijing. GP-VAE’s change was under 0.1 point on each.

The mixture averages forecast distributions before extracting quantiles. Chronos-2 used a bounded interpolation grid, not exact tails. TS-ICL paths follow fixed marginal quantiles, not independent joint draws. Window stitching also changed. PatchTST switched from quantile loss to a Student-t head, so its coverage change cannot be credited to multiple fills alone. [Full comparison](../results/analysis/rq5b_multiple_imputation.csv)

### RQ5c. What should a practitioner try first?

**Use native masking as the first comparison when available.** Try TS-ICL for scattered hourly gaps, TabPFN for the traffic setting, and seasonal median when a CPU-only fill is needed. Validate on your own gap patterns. The chart selects the best explicit method after seeing the results; it is not a tested selection algorithm.

![Best observed explicit method versus native masking in each setting.](../figures/fig17_decision_regime_map.png)

## What can be reproduced?

The [plotting script](../ts_bench/make_figures.py) rebuilds these charts from the published scores. An independent training run may differ: the mask generator used Python’s process-dependent hash, and the original mask arrays and checkpoints are not included. Series selection also used evaluation-period completeness, and empty NYC time bins were coded as zero. These choices limit generalization to unfiltered live feeds.

## Efficiency

**Use warm latency per context alongside forecast loss.** It answers how long a new forecast has to wait for a fill. The reference case used 30 EIA channels, 2,048 historical steps and 16% random gaps. Forecasters predicted 192 steps from clean inputs using their specified lookback. These are separate timings, not end-to-end service guarantees.

![Latency versus hourly forecast loss for the nine explicit imputers.](../figures/fig07_latency_pareto.png)

**Figure 7 · Read from the bottom left.** A faster explicit method with equal or lower loss dominates a slower one. Among explicit fills, the observed frontier was linear, TimesNet, TSPulse and TS-ICL. Native masking adds no imputation step. If it is available, only TS-ICL and TabPFN improved its mean score, and TS-ICL was faster than TabPFN.

| Metric | What it tells you | Limitation |
|---|---|---|
| Latency (ms/context) | Time for one warm call, including method-specific preprocessing. | Hardware, batching and input size matter. CPU and L40S are different deployments. |
| Peak GPU allocation (MiB) | Highest memory allocated by PyTorch during the profile. | Not total device memory or CPU RAM. |
| GFLOPs/context | Billions of floating-point operations counted by PyTorch. | Only supported operations count. Missing for TS-ICL, TabPFN and CPU routines, not zero. |
| Training vs inference seconds | How much work is paid once versus repeated for each input. | Summed worker times are not elapsed time. Forecaster totals in the CSV are projections. |

![Per-context latency, counted operations and GPU allocation for neural forecasters.](../figures/fig16_forecaster_flops_speed.png)

For example, Chronos-2 univariate at 2,048 steps took 46 ms versus 288 ms for TimesFM 2.5. Conversely, iTransformer used far fewer counted operations than Chronos-2 but took 43 ms. **FLOPs alone would miss that similarity.** [Training breakdown](../figures/fig15_train_vs_inf_time.png) · [All 17 profiles](../results/analysis/efficiency_metrics.csv)
