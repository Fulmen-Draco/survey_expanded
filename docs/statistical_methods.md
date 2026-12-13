# Statistical Methods & Results (Dataset-as-Cluster Re-analysis)

> Companion to [Section 6.3 of the Technical Report](technical_report.md#63-statistical-status-of-primary-rankings). Generated deterministically from `results/raw_parquets/` by `ts_bench/statistical_analysis.py`. No new model runs or data downloads are required.

> **Correction (v2, 2026-12-13).** An earlier version of this appendix ran the primary comparisons on the full 15-configuration hourly set instead of the 8-configuration primary set (`A2 s0` + `B1–B7`), which inflated `TS-ICL v2`'s sign-test wins over `Native NaN` to 5/5 and reported a spurious +1.63% cluster mean. This version applies the identical primary filter used by Report Table 1; the +2.35% mean and the 4/5 sign-test result below are the corrected values.

## Method

The 400 paired rows per strategy in the primary hourly comparison are **not** independent: rolling 2,048-step contexts overlap within each dataset, and every mask at a given origin shares identical future targets. We therefore treat **each dataset as the primary sampling unit** (cluster) and estimate effects and uncertainty at that level. The five hourly datasets are the unit of analysis; within-dataset dependence is accounted for by collapsing to per-dataset means before resampling.

Two consistent summaries are reported:

1. **Dataset-cluster bootstrap** — resamples the 5 per-dataset means with replacement (10,000 draws) and reports the 2.5th–97.5th percentile; the interval reflects uncertainty across datasets, not subject-level noise.
2. **DerSimonian–Laird random-effects meta-analysis** — pools the 5 per-dataset log-ratios allowing cross-dataset heterogeneity (τ²), with a normal-approximation 95% CI.

Because there are only **5 clusters**, intervals are wide and near-zero p-values are still possible for large, consistent effects; the reader should weight the *effect sizes* and their cross-dataset range over binary significance statements.

## Primary Endpoint: sWQL Ratio vs. Clean History (A2 s0 + B1–B7, 5 hourly sets)

| Strategy | Dataset-mean ratio (bootstrap) | 95% cluster CI | Random-effects ratio | 95% meta CI |
|---|---:|---:|---:|---:|
| TS-ICL v2 | +2.35% | +1.67%–+3.03% | +2.16% | +1.42%–+2.92% |
| TabPFN-3.5 | +3.16% | +1.88%–+4.54% | +2.80% | +1.43%–+4.20% |
| Native NaN | +3.22% | +2.78%–+3.69% | +3.13% | +2.58%–+3.68% |
| TSPulse | +4.38% | +2.53%–+6.94% | +3.79% | +2.20%–+5.41% |
| Seasonal median | +5.36% | +3.48%–+8.41% | +4.75% | +2.84%–+6.69% |
| TimesNet | +8.52% | +4.88%–+13.61% | +7.76% | +4.18%–+11.46% |
| SAITS | +10.06% | +4.48%–+16.38% | +8.69% | +4.26%–+13.31% |
| MICE | +11.06% | +6.11%–+16.80% | +9.33% | +5.46%–+13.35% |
| GP-VAE | +12.14% | +7.65%–+17.41% | +11.43% | +6.69%–+16.39% |
| Linear | +12.47% | +7.83%–+18.38% | +10.90% | +6.73%–+15.24% |

**Reading the table:** a *positive* value is extra loss relative to clean history (higher is worse). A 0% entry would equal clean-history performance. All ten strategies exceed clean history; no strategy recovers the clean baseline. `TS-ICL v2` is the only strategy whose marginal interval lies below `Native NaN`; because these are *marginal* intervals, follow the paired contrasts in the next section for direct method-vs-method inference on matched windows.

> **Relationship to Report Table 1.** Table 1 of the technical report and this appendix both use the identical primary 8-configuration set (`A2 s0` + `B1–B7`, 5 hourly sets, 400 paired cases per strategy). The number here is the equal-dataset cluster mean of the paired log-ratios; with a balanced design the row-pooled mean (Table 1) agrees to rounding. They are not two different populations.

## Paired Contrasts (vs. Native NaN and vs. Linear, equal-dataset means)

| Strategy | vs. Native NaN (log-ratio diff) | 95% cluster CI | vs. Linear (log-ratio diff) | 95% cluster CI |
|---|---:|---:|---:|---:|
| TS-ICL v2 | -0.0084 | [-0.0135, -0.0028] | -0.0942 | [-0.1470, -0.0511] |
| TabPFN-3.5 | -0.0006 | [-0.0101, +0.0089] | -0.0864 | [-0.1377, -0.0474] |
| Native NaN | — | — | -0.0858 | [-0.1362, -0.0470] |
| TSPulse | +0.0112 | [-0.0046, +0.0314] | -0.0746 | [-0.1291, -0.0335] |
| Seasonal median | +0.0205 | [+0.0049, +0.0438] | -0.0653 | [-0.1185, -0.0279] |
| TimesNet | +0.0501 | [+0.0199, +0.0921] | -0.0357 | [-0.0862, +0.0111] |
| SAITS | +0.0642 | [+0.0155, +0.1162] | -0.0216 | [-0.0524, +0.0212] |
| MICE | +0.0732 | [+0.0302, +0.1191] | -0.0126 | [-0.0448, +0.0229] |
| GP-VAE | +0.0829 | [+0.0446, +0.1247] | -0.0029 | [-0.0486, +0.0393] |
| Linear | +0.0858 | [+0.0470, +0.1362] | — | — |

Negative means the strategy's forecast loss is lower than the reference on the *same* matched windows; a cluster CI excluding 0 is the paired evidence of a difference, independent of any marginal interval. `TS-ICL v2` is the only method whose paired CI versus `Native NaN` excludes 0 (−0.0084 [−0.0135, −0.0028]); `TabPFN-3.5`'s paired interval (−0.0006 [−0.0101, +0.0089]) includes 0, so its advantage over native masking is not established by the paired contrast.

## Exact Binomial Sign Tests (5 datasets)

How many of the 5 hourly datasets does each strategy beat its reference on, with the exact one-sided binomial tail under a fair-coin null? (For 5/5 wins at n = 5, one-sided p = 0.03125 and two-sided p = 0.0625; report both when quoting.) This is the strongest defensible inference at `n = 5`: it never pretends the rows are independent. The comparison against clean history is omitted because it is structurally trivial — every strategy is worse than its own clean reference on all 5 datasets (0/5 wins).

| Strategy | Beats Native NaN | Beats Linear |
|---|---:|---:|
| TS-ICL v2 | 4/5 (1s p=0.188, 2s p=0.375) | 5/5 (1s p=0.031, 2s p=0.062) |
| TabPFN-3.5 | 2/5 (1s p=0.812, 2s p=1.000) | 5/5 (1s p=0.031, 2s p=0.062) |
| Native NaN | — | 5/5 (1s p=0.031, 2s p=0.062) |
| TSPulse | 1/5 (1s p=0.969, 2s p=0.375) | 5/5 (1s p=0.031, 2s p=0.062) |
| Seasonal median | 1/5 (1s p=0.969, 2s p=0.375) | 5/5 (1s p=0.031, 2s p=0.062) |
| TimesNet | 0/5 (1s p=1.000, 2s p=0.062) | 4/5 (1s p=0.188, 2s p=0.375) |
| SAITS | 0/5 (1s p=1.000, 2s p=0.062) | 4/5 (1s p=0.188, 2s p=0.375) |
| MICE | 0/5 (1s p=1.000, 2s p=0.062) | 4/5 (1s p=0.188, 2s p=0.375) |
| GP-VAE | 0/5 (1s p=1.000, 2s p=0.062) | 2/5 (1s p=0.812, 2s p=1.000) |
| Linear | 0/5 (1s p=1.000, 2s p=0.062) | — |

**Interpretation (primary 8-config set).** On the primary comparison, `TS-ICL v2` beats `Native NaN` on 4/5 datasets (one-sided p = 0.188) and beats linear interpolation on 5/5 (p = 0.03125); `TabPFN-3.5` beats `Native NaN` on only 2/5 datasets, so its advantage over native masking is not established at the dataset level. `Native NaN` beats linear interpolation on 5/5 datasets. These statements are protected against the row-level dependence by construction; what they *cannot* do is generalize beyond these five datasets — that requires a larger independent set of series.

## Bootstrap Rank Probabilities (fixed 5-dataset set)

Resampling the 5 per-dataset means of the primary set, `TS-ICL v2` ranks first in 98.5% of resamples and `TabPFN-3.5` in 1.3%; `Native NaN` finishes top-3 in 88.6% and `TSPulse` in 11.4%. This is **conditional on this fixed set of five datasets** and understates variance because nonparametric bootstrap over 5 clusters cannot add mass outside the observed cluster values. It is not a probability of ranking first on a new, unseen dataset.

## MCAR Dose–Response (dataset-cluster geometric mean, % vs. clean)

| Strategy | 8% | 16% | 32% | 48% |
|---|---:|---:|---:|---:|
| TS-ICL v2 | +0.03% | +0.35% | +0.40% | +1.55% |
| TabPFN-3.5 | +0.26% | +0.80% | +1.45% | +2.33% |
| Native NaN | +1.65% | +2.68% | +4.92% | +7.57% |
| Linear | +0.25% | +0.85% | +2.31% | +6.14% |

`TS-ICL v2` stays under `+2%` through 48% MCAR, while `Linear` and `Native NaN` exceed `+6%` by 48%. The divergence between `TS-ICL v2` and `Native NaN` widens monotonically with missingness rate.

## B6 Partial-Channel Rescue: Grouped − Univariate Chronos-2 (mean sWQL, 95% cluster CI)

| Channel group | Strategy | Mean Δ sWQL | 95% cluster CI |
|---|---|---:|---:|
| degraded | TS-ICL v2 | +0.0014 | -0.0056 to +0.0102 |
| degraded | TabPFN-3.5 | +0.0091 | +0.0021 to +0.0160 |
| degraded | Native NaN | +0.0054 | -0.0055 to +0.0201 |
| degraded | TSPulse | +0.0199 | -0.0009 to +0.0469 |
| degraded | Seasonal median | +0.0020 | -0.0107 to +0.0181 |
| degraded | TimesNet | -0.0068 | -0.0356 to +0.0193 |
| degraded | SAITS | +0.0017 | -0.0116 to +0.0143 |
| degraded | MICE | -0.0179 | -0.0501 to -0.0001 |
| degraded | GP-VAE | -0.0072 | -0.0389 to +0.0158 |
| degraded | Linear | +0.0305 | +0.0194 to +0.0416 |
| intact | TS-ICL v2 | +0.0112 | -0.0030 to +0.0251 |
| intact | TabPFN-3.5 | +0.0092 | -0.0043 to +0.0226 |
| intact | Native NaN | +0.0123 | -0.0016 to +0.0245 |
| intact | TSPulse | +0.0127 | +0.0004 to +0.0253 |
| intact | Seasonal median | +0.0112 | -0.0026 to +0.0244 |
| intact | TimesNet | +0.0107 | -0.0007 to +0.0232 |
| intact | SAITS | +0.0104 | -0.0012 to +0.0228 |
| intact | MICE | +0.0076 | -0.0035 to +0.0208 |
| intact | GP-VAE | +0.0108 | -0.0008 to +0.0222 |
| intact | Linear | +0.0149 | +0.0033 to +0.0246 |

Negative favors grouped (peers helped); positive favors univariate (peers hurt). On degraded channels, `MICE` shows the clearest rescue (`−0.018`, CI excludes 0, weak), while `Linear` shows a clear penalty (`+0.031`). On intact channels the grouped model is slightly worse for every strategy, but the CIs overlap 0 except `Linear` and `TSPulse` — i.e. no robust spillover benefit.

## Supervised Stage-1 Seed Spread (3 seeds, per-seed means on 2 anchor datasets)

| Dataset | Imputer | Min | Median | Max | Range |
|---|---|---:|---:|---:|---:|
| eia930 | GP-VAE | 1.585 | 1.601 | 1.806 | 0.221 |
| eia930 | SAITS | 0.924 | 0.961 | 0.966 | 0.042 |
| eia930 | TimesNet | 1.072 | 1.127 | 1.166 | 0.094 |
| pems_bay | GP-VAE | 0.856 | 0.862 | 0.864 | 0.008 |
| pems_bay | SAITS | 0.736 | 0.744 | 0.744 | 0.008 |
| pems_bay | TimesNet | 0.777 | 0.779 | 0.781 | 0.004 |

Across-seed dispersion of per-seed *means* is small: on `eia930` the `GP-VAE` range is 1.59–1.81 
scaled sMAE (the largest of the three trained models), while `SAITS` spans only 0.92–0.97. The wider 
per-window min/max figures reported earlier in the technical report reflect window-level variance, not 
seed-level instability; these per-seed means confirm the trained Stage-1 rankings in Table 1 are stable 
to retraining.

## Stage-1 ↔ Stage-2 Rank Coupling (descriptive)

| Dataset | Spearman ρ across 9 methods | Raw p (illustrative) |
|---|---:|---:|
| eia930 | 0.87 | 0.0025 |
| entsoe | 0.88 | 0.0016 |
| bdg2_clean | 0.95 | 0.0001 |
| era5_hydro | 0.92 | 0.0005 |
| nyc_tlc | 0.95 | 0.0001 |

Within-dataset rank coupling spans ρ = 0.87–0.95 across the 5 hourly sets. With only 9 method points per fit, treat these as coarse rank-agreement summaries, not predictive claims.
