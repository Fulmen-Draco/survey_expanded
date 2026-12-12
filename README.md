# Should you fill gaps before forecasting?

**Start by letting Chronos-2 handle the gaps.** Across five hourly datasets, its native masking beat seven of nine imputers. TS-ICL v2 gave the lowest average forecast loss, but improved on native masking by only **0.84%**. The type of gap made a bigger difference to the decision.

[Technical report](docs/technical_report.md) · [All 17 figures](figures/README.md) · [Results tables](results/analysis/) · [Per-window metrics](results/raw_parquets/)

## Same amount missing, different decision

![At 16% missing, linear interpolation added 0.8% loss for random gaps and 99.5% when the last 48 hours were missing.](figures/fig02_mechanisms_split.png)

Both panels hide **16% of the history**. The right panel always hides the last two days. Linear interpolation has no observation on the far side of that gap, so it repeats the last value. **Read the numbers, not the bar lengths across panels:** the scales differ.

## What to try first

| If your history looks like… | Start with | What we observed |
|---|---|---|
| Scattered hourly gaps | TS-ICL v2 | At 48% random loss it added 1.55% forecast loss, versus 7.57% for native masking. |
| A two-day outage right before forecasting | Native masking | It narrowly beat TS-ICL v2 and required no separate imputer. |
| PeMS-BAY traffic, sampled every five minutes | TabPFN-3.5 | It led on this network, but took about 8 seconds per reference context. |
| A model that needs complete input, with little time to fill it | TSPulse | 28 ms on an L40S in the reference test. Seasonal median is a CPU alternative. |

These are starting points, not universal rules. [Natural gaps](docs/technical_report.md#natural-gaps) produced different winners on different datasets.

## How to read the ranking

![Hourly loss increase versus complete history, from 2.35% for TS-ICL v2 to 12.47% for linear interpolation.](figures/fig01_primary_forest.png)

**Zero means the same forecast loss as clean history.** Each dot summarizes five hourly datasets. Each line shows the best and worst dataset results, not a confidence interval. The benchmark uses the same forecaster, forecast dates and targets for each comparison.

The lowest loss did not mean the best uncertainty estimates. The nominal 80% intervals covered **73.9%** of outcomes with clean history, **73.6%** with native masking and **70.5%** with TS-ICL v2. [See coverage and interval width](docs/technical_report.md#rq5b-do-multiple-fills-improve-coverage).

## Explore or reproduce the figures

- [Technical report](docs/technical_report.md): research questions, workflow, model guide, metrics, results, limitations and efficiency.
- [Figure gallery](figures/README.md): every chart with its data source and vector download.
- [Original design](docs/experiment_design.md): planned protocol. The report documents what actually ran, including incomplete statistical baselines.
- [Pipeline](ts_bench/) and [saved results](results/): nine imputers, ten evaluation sets and 940 historical contexts. The Parquet files contain scores, not model weights or individual forecasts.

From the repository root, in a Python environment:

```bash
python -m pip install -r requirements-figures.txt
python ts_bench/make_figures.py
```

This rebuilds the PNG and SVG files from the saved results. No GPU, dataset download or retraining is needed.
