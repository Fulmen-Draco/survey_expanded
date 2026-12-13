# Causal Imputation-for-Forecasting Benchmark

Official code, evaluation metrics, and figures for an empirical benchmark studying **missing-value imputation as a preprocessing step for downstream time-series forecasting**.

> **Status:** This repository hosts the benchmark code, archived evaluation scores, and technical report accompanying a manuscript in preparation (not yet a published paper). All results and figures in this repository correspond to benchmark protocol **v3.1**.

[Technical Report](docs/technical_report.md) · [Statistical Methods & Results](docs/statistical_methods.md) · [Figure Gallery (17 Figures)](figures/README.md) · [Planned Protocol](docs/experiment_design.md) · [Summary Tables (CSV)](results/analysis/) · [Per-Window Scores (Parquet)](results/raw_parquets/)

---

## Abstract & Key Findings

Forecasting models deployed on operational sensor, energy, and mobility feeds routinely face incomplete historical windows. Rather than scoring imputation only by how accurately it reconstructs hidden points, this benchmark evaluates imputation **end to end under a paired, causal-at-the-origin protocol**: imputers may use the full available history preceding a forecast origin ($L = 2{,}048$ steps), but never the forecast horizon ($H = 192$ steps), and every strategy is evaluated on identical held-out targets.

Across **10 real-world multivariate datasets** (6 controlled-masking benchmarks and 4 naturally incomplete datasets across energy, environment, and mobility), **9 explicit imputation methods** spanning statistical, locally trained deep learning, and pretrained zero-shot families—plus **native missing-value masking** inside the forecaster—we observe four main findings on univariate Chronos-2 ($L = 2{,}048$):

1. **Native masking is a strong default.** Passing gaps directly to Chronos-2 (`Native NaN`) outperforms 7 of 9 explicit imputers on the 5-dataset hourly primary comparison (+3.22% sWQL over clean history). `TS-ICL v2` achieves the lowest average loss (+2.35%), improving over native masking by only **0.84%**.
2. **Gap location dominates gap rate.** At an identical 16% missingness budget, moving gaps to a 48-hour outage immediately before the forecast origin (`B4`) raises linear interpolation's forecast penalty from **+0.83%** (scattered gaps) to **+99.51%**, whereas `Native NaN` (+13.58%) and `TS-ICL v2` (+14.09%) degrade far less severely.
3. **Reconstruction and forecasting rankings align, but single-point fills narrow intervals.** Within each hourly dataset, Stage-1 reconstruction error and Stage-2 forecast error correlate strongly across the 9 imputers ($\rho = 0.87\text{–}0.95$). However, deterministic filling reduces empirical 80% interval coverage from **73.9%** (clean) and **73.6%** (`Native NaN`) down to **70.5%** (`TS-ICL v2`).
4. **Domain and resolution shift the winner.** On 5-minute traffic (`PeMS-BAY`), cross-channel `TabPFN-3.5` leads (+5.25% in the 8-mask primary slice; +3.30% across all 15 masks), while on the 4 naturally missing datasets, no single method dominates across all series.

---

## Main Results

### Primary Hourly Comparison (Univariate Chronos-2, $L = 2{,}048$)

Averaged across 5 hourly controlled datasets × 10 rolling origins × 8 primary masking configurations (`A2 s0` + `B1–B7`, 400 paired cases per strategy). Lower sWQL and MASE increases are better; latency is measured warm per 30-channel context on an NVIDIA L40S (or CPU where noted).

| Strategy | Family | sWQL vs. Clean | MASE vs. Clean | sWQL vs. Linear | $\Delta$PICP-80 | Latency (ms/ctx) |
|---|---|---:|---:|---:|---:|---:|
| **TS-ICL v2** | Zero-shot | **+2.35%** | **+1.82%** | −8.99% | −3.41 pp | 558.0 *(L40S)* |
| **TabPFN-3.5** | Zero-shot | +3.16% | +2.71% | −8.28% | −2.62 pp | 7,991.0 *(L40S)* |
| **Native NaN** | In-forecaster | +3.22% | +3.04% | −8.22% | −0.27 pp | 0.0 *(no fill)* |
| **TSPulse** | Zero-shot | +4.38% | +3.96% | −7.19% | −3.10 pp | 28.0 *(L40S)* |
| **Seasonal median** | Statistical | +5.36% | +5.26% | −6.32% | −0.03 pp | 129.0 *(CPU)* |
| **TimesNet** | Supervised DL | +8.52% | +8.69% | −3.51% | −1.33 pp | 7.9 *(L40S)* |
| **SAITS** | Supervised DL | +10.06% | +9.98% | −2.14% | −1.75 pp | 11.8 *(L40S)* |
| **MICE (Ridge)** | Statistical | +11.06% | +10.72% | −1.25% | −1.87 pp | 270.0 *(CPU)* |
| **GP-VAE** | Supervised DL | +12.14% | +12.25% | −0.29% | −1.22 pp | 17.4 *(L40S)* |
| **Linear** | Statistical | +12.47% | +12.55% | Reference | +0.70 pp | 3.0 *(CPU)* |

![Primary hourly ranking across the five controlled datasets.](figures/fig01_primary_forest.png)

*Figure 1: Geometric-mean sWQL increase over clean history (dots) and the observed min–max range across the five hourly datasets (bars; not confidence intervals).*

![Comparison of scattered missingness versus a 48-hour boundary outage at equal 16% missingness.](figures/fig02_mechanisms_split.png)

*Figure 2: Effect of gap placement at a fixed 16% missingness budget. Note that the left and right panels use different horizontal scales.*

---

## Repository Structure

```text
survey_expanded/
├── README.md                     # Project overview, headline results, and usage guide
├── requirements-figures.txt      # Pinned CPU dependencies to regenerate all figures
├── docs/
│   ├── technical_report.md       # Full paper-style technical report (RQs, protocol, results, efficiency)
│   └── experiment_design.md      # Original v3.1 design specification (deviations noted in report)
├── figures/
│   ├── README.md                 # Annotated gallery of all 17 figures (PNG + SVG + data links)
│   └── fig01..fig17.{png,svg}    # Publication-ready figures (220 DPI PNG and vector SVG)
├── results/
│   ├── data_audit.json           # Dataset preprocessing metadata
│   ├── analysis/                 # 16 aggregated analysis tables (CSV) + dataset-cluster statistics
│   └── raw_parquets/             # Per-context Stage-1 (82 files) and Stage-2 (34 files) scores
└── ts_bench/
    ├── config.py                 # Dataset registry, horizons, splits, and masking specs
    ├── masks.py                  # Controlled missingness generators (A1–A4, B1–B7)
    ├── metrics.py                # sWQL, MASE, Imp-sMAE/sRMSE, peak bias, PICP-80, mixtures
    ├── data/fetch_all.py         # Public dataset loaders and mask pre-generation
    ├── imputers/                 # Statistical, PyPOTS supervised DL, and zero-shot imputers
    ├── forecasters/              # Statistical, NeuralForecast DL, and foundation forecasters
    ├── profile_efficiency.py     # Warm latency, peak PyTorch VRAM, and FLOP profiler
    ├── analyze_all.py            # Aggregation script for analysis CSV tables
    ├── statistical_analysis.py   # Dataset-as-cluster inference (meta-analysis, bootstrap, sign tests)
    └── make_figures.py           # Rebuilds all 17 PNG/SVG figures from archived results
```

---

## Reproduction

### 1. Rebuilding Figures and Statistics (CPU-only, no downloads)

Every figure in `figures/` and the [dataset-cluster statistics](docs/statistical_methods.md) can be regenerated directly from `results/analysis/` and `results/raw_parquets/` without a GPU, external data downloads, or model checkpoints:

```bash
python -m pip install -r requirements-figures.txt
python ts_bench/make_figures.py              # all 17 PNG/SVG figures
python ts_bench/statistical_analysis.py      # dataset-cluster bootstrap, meta-analysis, sign tests
```

### 2. Running the Benchmark Pipeline

The pipeline is modularized under `ts_bench/` by stage:

```bash
# 1. Fetch datasets and build context masks
python -m ts_bench.data.fetch_all

# 2. Run Stage-1 imputers (example on eia930)
python -m ts_bench.imputers.stat_imputers
python -m ts_bench.imputers.pypots_imputers --dataset eia930 --model saits --seed 2026 --epochs 60
python -m ts_bench.imputers.tsfm_imputers --dataset eia930 --model tsicl_v2

# 3. Run Stage-2 forecasters (example on eia930)
python -m ts_bench.forecasters.dl_forecasters --dataset eia930 --imputers linear tsicl_v2 --seed 2026
python -m ts_bench.forecasters.tsfm_forecasters --dataset eia930 --imputers linear tsicl_v2 native_nan

# 4. Profile warm latency, peak GPU memory, and FLOPs
python -m ts_bench.profile_efficiency --target chronos2_uni_2048
```

**Reproducibility notes:**
- Foundation-model imputers and forecasters (`Chronos-2`, `TimesFM 2.5`, `TSPulse`, `TS-ICL v2`, `TabPFN-3.5`, `PyPOTS`, `NeuralForecast`) have conflicting PyTorch/scikit-learn dependency constraints and were executed in isolated virtual environments.
- Archived Parquet files store per-window summary metrics rather than raw imputed arrays, forecast trajectories, or trained model weights.
- Exact bit-for-bit mask reproduction in a fresh run is not guaranteed because `ts_bench/masks.py` derives part of its per-dataset seed from Python's process-salted `hash()`; see [Section 8 of the Technical Report](docs/technical_report.md#8-reproducibility-and-limitations).

---

## Scope & Known Limitations

- **Descriptive inference with dataset-level rigor:** Adjacent rolling contexts overlap and multiple masks share test horizons, so the 400 paired cases per strategy are not independent trials. The [Statistical Methods & Results](docs/statistical_methods.md) appendix re-does inference treating each of the 5 hourly datasets as the sampling unit (cluster bootstrap, random-effects meta-analysis, and exact n = 5 binomial sign tests); rankings remain descriptive evidence on these five datasets rather than confirmed population superiority.
- **Incomplete statistical forecasters:** The `AutoETS` runs experienced numerical overflows, inconsistent context lengths across datasets, and incomplete coverage; no 5-minute `MSTL` outputs were completed. Both are excluded from cross-forecaster rankings.
- **Protocol deviations:** The originally planned USGS river-gauge set was replaced with Open-Meteo weather/soil variables (`era5_hydro`) due to API limits, and missing hourly bins in `nyc_tlc` were zero-filled. Full details are documented in the [Technical Report](docs/technical_report.md#8-reproducibility-and-limitations).
- **Efficiency scope:** Efficiency numbers reflect single-context warm profiling on one hardware setup (NVIDIA L40S or 8-vCPU host) and exclude environmental or billing estimates.

---

## Citation

This benchmark accompanies a manuscript currently in preparation. BibTeX citation details and a preprint link will be added once the paper is released. Until then, please reference this repository directly if you build on the benchmark code or archived evaluation tables.
