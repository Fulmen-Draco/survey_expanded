# Causal Imputation-for-Forecasting Benchmark (`survey_expanded`)

A strictly causal, multi-domain benchmark evaluating how missing-data handling (statistical, supervised deep learning, zero-shot Time-Series Foundation Models, and native `NaN` masking) impacts downstream point and probabilistic forecasting across **10 real-world datasets** (Energy, Environment, and Mobility; **940 causal contexts**; **87,600 evaluations**).

## Documentation & Gallery
- **[Technical Report (`docs/technical_report.md`)](docs/technical_report.md)** — Full research questions (RQ1–RQ5), model descriptions, experimental flow diagram, metric definitions, empirical results with embedded figures, honest RQ answers, and efficiency analysis.
- **[Complete 17-Figure Gallery (`figures/README.md`)](figures/README.md)** — All 17 publication-grade figures (PNG + vector SVG) with captions and data sources.
- **[Experiment Design & Caveats (`docs/experiment_design.md`)](docs/experiment_design.md)** — Complete v3.1 protocol specification, causal split rules, missingness scenario definitions, and threats to validity.

---

## Headline Visual Results

### 1. Primary Confirmatory Ranking (RQ2 & RQ3)
![Primary Confirmatory Forest Plot](figures/fig01_primary_forest.png)

| Method | Family | Hourly `sWQL` Ratio [95% CI] | % vs. Linear | `MASE` Ratio | `ΔPICP-80` | `PeMS-BAY` (5m) `sWQL` | Latency (`ms/ctx`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`tsicl_v2`** | Zero-shot TSFM (uni) | **1.0235** [1.015, 1.033] | **-8.99%** | **1.0182** | -3.41 pp | 1.0499 | 558.0 |
| **`tabpfn_ts`** | Zero-shot TSFM (multi) | 1.0316 [1.017, 1.050] | -8.28% | 1.0271 | -2.62 pp | **1.0330** | 7,991.0 |
| **`native_nan`** | No Imputation (Ref) | 1.0322 [1.025, 1.041] | -8.22% | 1.0304 | **-0.27 pp** | 1.0873 | 0.0 |
| **`tspulse`** | Zero-shot TSFM (uni) | 1.0438 [1.023, 1.071] | -7.19% | 1.0396 | -3.10 pp | 1.0613 | **28.0** |
| **`seasonal_median`** | Statistical (uni) | 1.0536 [1.031, 1.087] | -6.32% | 1.0526 | **-0.03 pp** | 1.0871 | 129.0 |
| **`timesnet`** | Supervised DL (multi) | 1.0852 [1.044, 1.141] | -3.51% | 1.0869 | -1.33 pp | 1.0596 | 7.9 |
| **`saits`** | Supervised DL (multi) | 1.1006 [1.042, 1.176] | -2.14% | 1.0998 | -1.75 pp | 1.0604 | 11.8 |
| **`mice_ridge`** | Statistical (multi) | 1.1106 [1.058, 1.183] | -1.25% | 1.1072 | -1.87 pp | 1.0488 | 270.0 |
| **`gpvae`** | Supervised DL (multi) | 1.1214 [1.070, 1.187] | -0.29% | 1.1225 | -1.22 pp | 1.0761 | 17.4 |
| **`linear`** | Statistical (uni) | 1.1247 [1.074, 1.196] | 0.00% | 1.1255 | +0.70 pp | 1.0804 | 3.0 |

### 2. Boundary Proximity Dominates Missingness Mechanisms (RQ1)
![Missingness Mechanisms Split](figures/fig02_mechanisms_split.png)

### 3. Cross-Dataset Generalization: Tier 1 Controlled vs. Tier 2 Natural Missingness
![Tier-1 and Tier-2 Dataset Heatmap](figures/fig04_dataset_heatmap.png)

### 4. Calibration Repair via Exact-CDF Multiple Imputation (RQ5b) & Efficiency Pareto Frontier
![Calibration and RQ5b](figures/fig05_calibration_and_rq5b.png)
![Imputation Latency Pareto Frontier](figures/fig07_latency_pareto.png)

---

## Repository Structure
- `ts_bench/` — Modular benchmark pipeline (`config.py`, `masks.py`, `metrics.py`, `data/fetch_all.py`, `imputers/`, `forecasters/`, `profile_efficiency.py`, `analyze_all.py`, `make_figures.py`).
- `docs/` — Full technical report (`technical_report.md`) and experiment design specification (`experiment_design.md`).
- `figures/` — All **17 publication figures** (PNG + SVG) and visual gallery (`figures/README.md`).
- `results/analysis/` — Aggregated CSV tables for RQ1–RQ5, Holm–Bonferroni tests, 3-seed checks, and efficiency metrics.
- `results/raw_parquets/` — Complete Stage-1 (`82` files) and Stage-2 (`34` files) per-window evaluation tables for full reproducibility.

### Regenerating All 17 Figures
```bash
python ts_bench/make_figures.py
```
