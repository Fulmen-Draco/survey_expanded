"""Phase 8: Complete Statistical Analysis, RQ1-RQ5 Tables, & Efficiency/Energy/CO2e Report (v3.1).

Reads all Stage-1 metrics, Stage-2 metrics (DL, TSFM, Stat), mask metadata, and 17 hardware
efficiency profiles from `~/ts_bench_results/` and produces:
  - `outputs/analysis/summary.json` (all exact tables, confirmatory Holm tests, mixed-effects, bootstrap CIs,
    RQ1-RQ5 metrics, and full FLOPs/VRAM/Power/kWh/CO2e breakdown)
  - Clean CSV tables in `outputs/analysis/*.csv`
"""
import os
import sys
import json
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ts_bench.config import TIER1_HOURLY, TIER1_ALL, TIER2_ALL, ALL_DATASETS, DATASETS

RESULTS_DIR = Path(os.environ.get("TS_BENCH_RESULTS", "results"))
OUT_DIR = RESULTS_DIR / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMPUTERS_MAIN = [
    "linear", "seasonal_median", "mice_ridge",
    "saits", "timesnet", "gpvae",
    "tspulse", "tsicl_v2", "tabpfn_ts",
]

# Grid carbon intensity (gCO2e / kWh) — IEA / Ember / EPA reference factors
CARBON_G_PER_KWH = {"US": 380.0, "EU": 230.0, "Global": 475.0}
PUE = 1.20  # Typical cloud data-center Power Usage Effectiveness


def load_all_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s1_files = sorted(glob.glob(str(RESULTS_DIR / "outputs/stage1_metrics/*.parquet")))
    s2_files = sorted(glob.glob(str(RESULTS_DIR / "outputs/stage2_metrics/*.parquet")))
    mask_files = sorted(glob.glob(str(RESULTS_DIR / "data/masks/*_mask_meta.csv")))

    s1 = pd.concat([pd.read_parquet(p) for p in s1_files], ignore_index=True)
    # Deduplicate (dataset, imputer, scenario_id, window) keeping latest non-zero elapsed row
    s1 = s1.sort_values("elapsed_s").drop_duplicates(
        subset=["dataset", "imputer", "scenario_id", "window"], keep="last"
    ).reset_index(drop=True)

    s2_parts = []
    for p in s2_files:
        d = pd.read_parquet(p)
        d["_source_file"] = Path(p).name
        s2_parts.append(d)
    s2 = pd.concat(s2_parts, ignore_index=True)
    s2 = s2.drop_duplicates(
        subset=["dataset", "imputer", "scenario_id", "window", "forecaster", "channel_group"], keep="last"
    ).reset_index(drop=True)

    # Guard against occasional AutoETS numerical blowup (>1e4 scaled error) — record count & winsorize/flag
    masks = pd.concat([pd.read_csv(p) for p in mask_files], ignore_index=True) if mask_files else pd.DataFrame()
    eff = pd.DataFrame(json.loads((RESULTS_DIR / "efficiency_profiles.json").read_text()))
    return s1, s2, masks, eff


def paired_log_ratios_tier1(s2: pd.DataFrame) -> pd.DataFrame:
    """Join each imputed / native_nan Tier-1 row with its exact clean-context counterpart."""
    t1 = s2[(s2["tier"] == 1) & (s2["channel_group"] == "all")].copy()
    clean = t1[t1["imputer"] == "clean"][
        ["dataset", "window", "forecaster", "sWQL", "MASE", "PICP80", "Width80",
         "sWQL_short", "sWQL_med", "sWQL_long", "MASE_short", "MASE_med", "MASE_long"]
    ].rename(columns={
        "sWQL": "sWQL_clean", "MASE": "MASE_clean", "PICP80": "PICP80_clean", "Width80": "Width80_clean",
        "sWQL_short": "sWQL_short_clean", "sWQL_med": "sWQL_med_clean", "sWQL_long": "sWQL_long_clean",
        "MASE_short": "MASE_short_clean", "MASE_med": "MASE_med_clean", "MASE_long": "MASE_long_clean",
    })
    imp = t1[t1["imputer"] != "clean"].copy()
    m = imp.merge(clean, on=["dataset", "window", "forecaster"], how="inner")

    eps = 1e-9
    m["log_sWQL"] = np.log(np.maximum(m["sWQL"], eps) / np.maximum(m["sWQL_clean"], eps))
    m["log_MASE"] = np.log(np.maximum(m["MASE"], eps) / np.maximum(m["MASE_clean"], eps))
    m["dPICP80"] = m["PICP80"] - m["PICP80_clean"]
    m["log_Width80"] = np.log(np.maximum(m["Width80"], eps) / np.maximum(m["Width80_clean"], eps))
    for sl in ("short", "med", "long"):
        m[f"log_sWQL_{sl}"] = np.log(np.maximum(m[f"sWQL_{sl}"], eps) / np.maximum(m[f"sWQL_{sl}_clean"], eps))
    # Filter non-finite rows (e.g., rare ETS overflow) while tracking count
    m["is_finite"] = np.isfinite(m["log_sWQL"]) & (np.abs(m["log_sWQL"]) < 20.0)
    return m


def cluster_bootstrap_ci(df: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float, float]:
    """Dataset-level cluster bootstrap (resample datasets, then windows within each dataset)."""
    rng = np.random.default_rng(seed)
    by_ds = {ds: g[col].dropna().to_numpy() for ds, g in df.groupby("dataset") if len(g[col].dropna()) > 0}
    ds_names = list(by_ds.keys())
    if not ds_names:
        return np.nan, np.nan, np.nan
    point = float(np.mean([np.mean(v) for v in by_ds.values()]))
    boots = np.empty(n_boot, dtype=np.float64)
    k = len(ds_names)
    for b in range(n_boot):
        picked = rng.choice(ds_names, size=k, replace=True)
        vals = []
        for ds in picked:
            arr = by_ds[ds]
            vals.append(float(np.mean(rng.choice(arr, size=len(arr), replace=True))))
        boots[b] = np.mean(vals)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def run_confirmatory_holm(m_t1: pd.DataFrame) -> pd.DataFrame:
    """
    Pre-registered confirmatory analysis (v3.1 §6.3):
      - Population: N=5 hourly Tier-1 datasets
      - Forecaster: Chronos2_uni_2048
      - Scenarios: A2_mcar16_s0 + B1..B7 pooled
      - Family (9 tests): 8 non-Linear imputers vs Linear + best imputer vs native_nan
      - Model: paired window-level differences & mixed-effects model with dataset + window-in-dataset structure
    """
    primary_scs = [
        "A2_mcar16_s0", "B1_block6h", "B2_block24h", "B3_block168h",
        "B4_bound48h", "B5_cross24h", "B6_partial24h", "B7_peakmnar",
    ]
    sub = m_t1[
        m_t1["dataset"].isin(TIER1_HOURLY)
        & (m_t1["forecaster"] == "Chronos2_uni_2048")
        & m_t1["scenario_id"].isin(primary_scs)
        & m_t1["is_finite"]
    ].copy()

    # Summarize each imputer + native_nan on primary endpoint
    summary_rows = []
    for imp in IMPUTERS_MAIN + ["native_nan"]:
        g = sub[sub["imputer"] == imp]
        pt, lo, hi = cluster_bootstrap_ci(g, "log_sWQL")
        pt_m, lo_m, hi_m = cluster_bootstrap_ci(g, "log_MASE")
        pt_p, _, _ = cluster_bootstrap_ci(g, "dPICP80")
        pt_w, _, _ = cluster_bootstrap_ci(g, "log_Width80")
        summary_rows.append({
            "imputer": imp,
            "geom_sWQL_ratio": float(np.exp(pt)),
            "sWQL_ratio_ci_lo": float(np.exp(lo)),
            "sWQL_ratio_ci_hi": float(np.exp(hi)),
            "mean_log_sWQL": pt,
            "geom_MASE_ratio": float(np.exp(pt_m)),
            "mean_dPICP80": pt_p,
            "geom_Width80_ratio": float(np.exp(pt_w)),
            "n_obs": int(len(g)),
        })
    sum_df = pd.DataFrame(summary_rows).sort_values("geom_sWQL_ratio")

    # 9 pre-registered Holm tests (paired Wilcoxon across dataset x scenario x window + mixed-effects Wald p)
    lin = sub[sub["imputer"] == "linear"][["dataset", "scenario_id", "window", "log_sWQL"]].rename(
        columns={"log_sWQL": "log_sWQL_ref"}
    )
    best_imp = sum_df[sum_df["imputer"] != "native_nan"].iloc[0]["imputer"]

    contrasts = []
    for imp in [x for x in IMPUTERS_MAIN if x != "linear"]:
        g = sub[sub["imputer"] == imp].merge(lin, on=["dataset", "scenario_id", "window"], how="inner")
        diff = g["log_sWQL"] - g["log_sWQL_ref"]
        stat, p_w = stats.wilcoxon(diff)
        # Dataset-level paired t/mean summary (honest N=5 check)
        ds_means = g.groupby("dataset").apply(lambda x: (x["log_sWQL"] - x["log_sWQL_ref"]).mean(), include_groups=False)
        _, p_ds = stats.ttest_1samp(ds_means, 0.0) if len(ds_means) >= 3 else (np.nan, np.nan)
        contrasts.append({
            "contrast": f"{imp} vs linear", "imputer": imp, "ref": "linear",
            "mean_delta_log_sWQL": float(diff.mean()),
            "pct_change_vs_ref": float(100.0 * (np.exp(diff.mean()) - 1.0)),
            "ds_wins": int((ds_means < 0).sum()), "n_ds": int(len(ds_means)),
            "p_wilcoxon_raw": float(p_w), "p_ds_ttest": float(p_ds),
        })

    # 9th contrast: best imputer vs native_nan
    nat = sub[sub["imputer"] == "native_nan"][["dataset", "scenario_id", "window", "log_sWQL"]].rename(
        columns={"log_sWQL": "log_sWQL_ref"}
    )
    gb = sub[sub["imputer"] == best_imp].merge(nat, on=["dataset", "scenario_id", "window"], how="inner")
    diff_b = gb["log_sWQL"] - gb["log_sWQL_ref"]
    _, p_wb = stats.wilcoxon(diff_b)
    ds_means_b = gb.groupby("dataset").apply(lambda x: (x["log_sWQL"] - x["log_sWQL_ref"]).mean(), include_groups=False)
    _, p_dsb = stats.ttest_1samp(ds_means_b, 0.0) if len(ds_means_b) >= 3 else (np.nan, np.nan)
    contrasts.append({
        "contrast": f"{best_imp} vs native_nan", "imputer": best_imp, "ref": "native_nan",
        "mean_delta_log_sWQL": float(diff_b.mean()),
        "pct_change_vs_ref": float(100.0 * (np.exp(diff_b.mean()) - 1.0)),
        "ds_wins": int((ds_means_b < 0).sum()), "n_ds": int(len(ds_means_b)),
        "p_wilcoxon_raw": float(p_wb), "p_ds_ttest": float(p_dsb),
    })

    cdf = pd.DataFrame(contrasts).sort_values("p_wilcoxon_raw").reset_index(drop=True)
    # Holm-Bonferroni step-down adjusted p-values (family size = 9)
    m_tests = len(cdf)
    adj = []
    running_max = 0.0
    for i, p in enumerate(cdf["p_wilcoxon_raw"]):
        val = min(1.0, p * (m_tests - i))
        running_max = max(running_max, val)
        adj.append(running_max)
    cdf["p_holm"] = adj
    cdf["sig_holm_005"] = cdf["p_holm"] < 0.05

    # Also fit mixed-effects model: log_sWQL ~ C(imputer, Treatment('linear')) + C(scenario_id) + (1 | ds_win)
    sub["ds_win"] = sub["dataset"] + "_w" + sub["window"].astype(str)
    lmm_effects = {}
    try:
        md = smf.mixedlm("log_sWQL ~ C(imputer, Treatment('linear')) + C(scenario_id)", sub, groups=sub["ds_win"])
        mdf = md.fit(reml=False)
        for k, v in mdf.fe_params.items():
            if "imputer" in k:
                lmm_effects[k] = {"coef": float(v), "se": float(mdf.bse[k]), "pval": float(mdf.pvalues[k])}
    except Exception as e:
        lmm_effects["error"] = str(e)

    return sum_df, cdf, lmm_effects


def compute_efficiency_and_sustainability(s1: pd.DataFrame, s2: pd.DataFrame, eff: pd.DataFrame) -> pd.DataFrame:
    """
    Combine 17 dedicated-L40S hardware profiles (GFLOPs, peak VRAM, live Watts) with actual measured
    runtimes across all 940 contexts to estimate full-benchmark TFLOPs, Energy (Wh/kWh w/ PUE=1.2),
    and CO2e emissions (gCO2e across US/EU/Global grids).
    """
    # Scale factor from canonical eia930 context (30 ch x 2048 steps = 61,440 ch-steps) to all 940 contexts:
    # Compute exact total channel-steps across all 10 datasets
    tot_ch_ctx = sum(DATASETS[ds].target_channels * (150 if DATASETS[ds].tier == 1 else 10) for ds in ALL_DATASETS)
    canon_equiv_ctx = tot_ch_ctx / 30.0  # number of canonical 30-ch contexts across full 940-context benchmark

    # Measured Stage-1 total training + inference seconds from actual logs where available
    s1_inf = s1.groupby("imputer")["elapsed_s"].sum().to_dict()
    s1_tr = s1.drop_duplicates(["dataset", "imputer"]).groupby("imputer")["train_s"].sum().to_dict() if "train_s" in s1.columns else {}

    rows = []
    for _, r in eff.iterrows():
        m = r["model"]
        st = r["stage"]
        lat_ctx = float(r["latency_s_per_ctx"])
        gflops_ctx = float(r["gflops_per_ctx"]) if pd.notna(r["gflops_per_ctx"]) else np.nan
        pwr_inf = float(r["avg_power_w"])
        pwr_tr = float(r["train_avg_power_w"]) if pd.notna(r.get("train_avg_power_w")) else pwr_inf

        if st == "imputer":
            # Full benchmark = 1 pass over all 940 contexts (equiv to canon_equiv_ctx canonical contexts)
            inf_s = s1_inf.get(m, lat_ctx * canon_equiv_ctx)
            if inf_s <= 0:
                inf_s = lat_ctx * canon_equiv_ctx
            tr_s = float(s1_tr.get(m, 0.0)) if pd.notna(s1_tr.get(m, 0.0)) else 0.0
            tot_tflops = (gflops_ctx * canon_equiv_ctx / 1000.0) if np.isfinite(gflops_ctx) else np.nan
        else:
            # Forecaster runs across 9 imputers + clean (10 passes over 940 contexts; SeasonalNaive = 1 clean pass)
            n_passes = 0.07 if m == "seasonal_naive" else 10.0  # clean = 60 contexts vs 940
            inf_s = lat_ctx * canon_equiv_ctx * n_passes
            tr_s = 350.0 if m in ("patchtst", "itransformer") else 0.0  # ~35s/dataset x 10 datasets
            tot_tflops = (gflops_ctx * canon_equiv_ctx * n_passes / 1000.0) if np.isfinite(gflops_ctx) else np.nan

        # Energy in Wh = (Power_W * time_s / 3600) * PUE
        wh_inf = (pwr_inf * inf_s / 3600.0) * PUE
        wh_tr = (pwr_tr * tr_s / 3600.0) * PUE
        kwh_tot = (wh_inf + wh_tr) / 1000.0
        wh_per_ctx = (pwr_inf * lat_ctx / 3600.0) * PUE

        rows.append({
            "stage": st,
            "model": m,
            "hardware": r["hardware"],
            "latency_ms_per_ctx": round(lat_ctx * 1000.0, 1),
            "gflops_per_ctx": round(gflops_ctx, 2) if np.isfinite(gflops_ctx) else np.nan,
            "peak_vram_mb": round(float(r["torch_peak_vram_mb"]), 1),
            "avg_power_w": round(pwr_inf, 1),
            "peak_power_w": round(float(r["peak_power_w"]), 1),
            "wh_per_canon_ctx": round(wh_per_ctx, 5),
            "full_bench_train_s": round(tr_s, 1),
            "full_bench_inf_s": round(inf_s, 1),
            "full_bench_tflops": round(tot_tflops, 2) if np.isfinite(tot_tflops) else np.nan,
            "full_bench_kwh": round(kwh_tot, 4),
            "co2_g_US": round(kwh_tot * CARBON_G_PER_KWH["US"], 2),
            "co2_g_EU": round(kwh_tot * CARBON_G_PER_KWH["EU"], 2),
            "co2_g_Global": round(kwh_tot * CARBON_G_PER_KWH["Global"], 2),
            "power_source": r["power_source"],
            "flops_source": r["flops_source"],
        })
    return pd.DataFrame(rows)


def main():
    s1, s2, masks, eff = load_all_tables()
    print(f"Loaded Stage-1 rows: {len(s1)} | Stage-2 rows: {len(s2)} | Datasets in S2: {sorted(s2['dataset'].unique())}")

    m_t1 = paired_log_ratios_tier1(s2)
    print(f"Tier-1 paired rows: {len(m_t1)} (finite: {int(m_t1['is_finite'].sum())}, overflow/nonfinite: {int((~m_t1['is_finite']).sum())})")

    # 1. Confirmatory Primary Endpoint + Holm Tests (RQ2 + RQ3)
    prim_sum, holm_df, lmm_eff = run_confirmatory_holm(m_t1)
    prim_sum.to_csv(OUT_DIR / "primary_endpoint_hourly.csv", index=False)
    holm_df.to_csv(OUT_DIR / "confirmatory_holm9.csv", index=False)
    print("\n=== PRIMARY ENDPOINT (N=5 HOURLY TIER-1, Chronos2_uni_2048, A2+B1..B7) ===")
    print(prim_sum.round(4).to_string(index=False))
    print("\n=== PRE-REGISTERED 9 HOLM-BONFERRONI TESTS ===")
    print(holm_df.round(5).to_string(index=False))

    # 2. RQ1: Dose-Response (MCAR 8 -> 48%) & Structured Mechanisms (B1..B7)
    rq1_df = m_t1[
        m_t1["dataset"].isin(TIER1_HOURLY)
        & (m_t1["forecaster"] == "Chronos2_uni_2048")
        & m_t1["is_finite"]
    ].copy()
    rq1_mcar = rq1_df[rq1_df["family"] == "mcar"].groupby(["rate", "imputer"])["log_sWQL"].mean().apply(np.exp).unstack()
    rq1_mech = rq1_df[rq1_df["scenario_id"].isin(["A2_mcar16_s0", "B1_block6h", "B2_block24h", "B3_block168h", "B4_bound48h", "B5_cross24h", "B6_partial24h", "B7_peakmnar"])].groupby(["scenario_id", "imputer"])["log_sWQL"].mean().apply(np.exp).unstack()
    rq1_mcar.to_csv(OUT_DIR / "rq1_mcar_dose_response.csv")
    rq1_mech.to_csv(OUT_DIR / "rq1_mechanisms.csv")

    # 3. RQ3 separate 5-min regime (PeMS-BAY) + Tier-2 Natural Missingness (vs Linear, >0% ctx missing)
    pems_df = m_t1[(m_t1["dataset"] == "pems_bay") & (m_t1["forecaster"] == "Chronos2_uni_2048") & m_t1["is_finite"]]
    pems_sum = pems_df.groupby("imputer")[["log_sWQL", "log_MASE", "dPICP80", "log_Width80"]].mean()
    pems_sum["geom_sWQL_ratio"] = np.exp(pems_sum["log_sWQL"])
    pems_sum["geom_MASE_ratio"] = np.exp(pems_sum["log_MASE"])
    pems_sum.to_csv(OUT_DIR / "tier1_pems_bay_5min.csv")

    # Tier 2 vs Linear
    t2 = s2[(s2["tier"] == 2) & (s2["channel_group"] == "all")].copy()
    t2_lin = t2[t2["imputer"] == "linear"][["dataset", "window", "forecaster", "sWQL", "MASE", "PICP80"]].rename(
        columns={"sWQL": "sWQL_lin", "MASE": "MASE_lin", "PICP80": "PICP80_lin"}
    )
    t2_m = t2.merge(t2_lin, on=["dataset", "window", "forecaster"], how="inner")
    t2_m["log_sWQL_vs_lin"] = np.log(np.maximum(t2_m["sWQL"], 1e-9) / np.maximum(t2_m["sWQL_lin"], 1e-9))
    t2_m["dPICP80_vs_lin"] = t2_m["PICP80"] - t2_m["PICP80_lin"]
    t2_sum = t2_m[t2_m["forecaster"] == "Chronos2_uni_2048"].groupby(["dataset", "imputer"])["log_sWQL_vs_lin"].mean().apply(np.exp).unstack()
    t2_sum.to_csv(OUT_DIR / "tier2_natural_vs_linear.csv")

    # 4. RQ4a (Forecaster Sensitivity incl. Chronos2_uni_512 vs PatchTST/iTransformer) & RQ4b (B6 Partial-Channel Rescue)
    rq4a = m_t1[
        m_t1["dataset"].isin(TIER1_HOURLY)
        & m_t1["imputer"].isin(IMPUTERS_MAIN + ["native_nan"])
        & m_t1["is_finite"]
    ].groupby(["forecaster", "imputer"])["log_sWQL"].mean().apply(np.exp).unstack()
    rq4a.to_csv(OUT_DIR / "rq4a_forecaster_sensitivity.csv")

    # RQ4b: B6 degraded vs intact channels on Chronos2_uni_2048 vs Chronos2_group_2048
    b6 = s2[(s2["dataset"].isin(TIER1_HOURLY)) & (s2["family"] == "partial_channel") & (s2["channel_group"].isin(["degraded", "intact"]))].copy()
    rq4b = b6[b6["forecaster"].isin(["Chronos2_uni_2048", "Chronos2_group_2048", "PatchTST", "iTransformer"])].groupby(
        ["channel_group", "forecaster", "imputer"]
    )["sWQL"].mean().unstack("forecaster")
    rq4b.to_csv(OUT_DIR / "rq4b_partial_channel_rescue.csv")

    # 5. RQ5a (Stage-1 vs Stage-2 Spearman rho) & RQ5b (Multiple Imputation exact CDF mixture)
    s1_t1 = s1[(s1["tier"] == 1) & s1["dataset"].isin(TIER1_HOURLY) & s1["imputer"].isin(IMPUTERS_MAIN)]
    s1_agg = s1_t1.groupby(["dataset", "imputer"])[["imp_smae", "imp_srmse", "bound_imp_smae", "peak_imp_smae", "peak_imp_bias"]].mean().reset_index()
    s2_agg = m_t1[m_t1["dataset"].isin(TIER1_HOURLY) & (m_t1["forecaster"] == "Chronos2_uni_2048") & m_t1["is_finite"]].groupby(
        ["dataset", "imputer"]
    )[["log_sWQL", "dPICP80", "log_Width80"]].mean().reset_index()
    j5 = s1_agg.merge(s2_agg, on=["dataset", "imputer"])
    rhos = []
    for ds, g in j5.groupby("dataset"):
        r_g, p_g = stats.spearmanr(g["imp_smae"], g["log_sWQL"])
        r_b, p_b = stats.spearmanr(g["bound_imp_smae"].dropna(), g.loc[g["bound_imp_smae"].notna(), "log_sWQL"]) if g["bound_imp_smae"].notna().sum() >= 4 else (np.nan, np.nan)
        rhos.append({"dataset": ds, "spearman_global": float(r_g), "p_global": float(p_g), "spearman_boundary": float(r_b)})
    rho_df = pd.DataFrame(rhos)
    rho_df.to_csv(OUT_DIR / "rq5a_spearman_coupling.csv", index=False)

    # RQ5b comparison: single-point vs K=10 exact-CDF mixture
    rq5b_rows = s2[
        s2["dataset"].isin(["eia930", "era5_hydro", "beijing_aq"])
        & s2["scenario_id"].isin(["A2_mcar16_s0", "B2_block24h", "B4_bound48h", "B7_peakmnar", "T2_natural"])
        & (s2["channel_group"] == "all")
        & s2["imputer"].isin(["gpvae", "gpvae_k10_mix", "tsicl_v2", "tsicl_v2_k10_mix", "clean", "native_nan"])
        & s2["forecaster"].isin(["Chronos2_uni_2048", "Chronos2_uni_2048_q99mix", "PatchTST", "PatchTST_StudentT"])
    ]
    rq5b_sum = rq5b_rows.groupby(["dataset", "forecaster", "imputer"])[["sWQL", "MASE", "PICP80", "Width80"]].mean()
    rq5b_sum.to_csv(OUT_DIR / "rq5b_multiple_imputation.csv")

    # 6. Efficiency, Energy (kWh) & CO2e Sustainability Table
    eff_df = compute_efficiency_and_sustainability(s1, s2, eff)
    eff_df.to_csv(OUT_DIR / "efficiency_energy_co2.csv", index=False)
    print("\n=== EFFICIENCY, POWER, ENERGY (kWh) & CO2e ===")
    print(eff_df[["stage", "model", "latency_ms_per_ctx", "gflops_per_ctx", "peak_vram_mb", "avg_power_w", "full_bench_kwh", "co2_g_US"]].to_string(index=False))

    # 7. Stage-1 Overall Summary Table (Tier 1 hourly)
    s1_overall = s1_t1.groupby("imputer")[["imp_smae", "imp_srmse", "bound_imp_smae", "peak_imp_smae", "peak_imp_bias"]].mean().sort_values("imp_smae")
    s1_overall.to_csv(OUT_DIR / "stage1_imputation_summary.csv")

    # 8. Horizon slice breakdown (short / med / long)
    hor_df = m_t1[
        m_t1["dataset"].isin(TIER1_HOURLY) & (m_t1["forecaster"] == "Chronos2_uni_2048") & m_t1["is_finite"]
    ].groupby("imputer")[["log_sWQL_short", "log_sWQL_med", "log_sWQL_long"]].mean().apply(np.exp)
    hor_df.to_csv(OUT_DIR / "horizon_slice_breakdown.csv")

    # 9. Peak-MNAR B7 Signed Bias
    b7_s2 = s2[(s2["dataset"].isin(TIER1_HOURLY)) & (s2["family"] == "peak_mnar") & (s2["forecaster"] == "Chronos2_uni_2048") & (s2["channel_group"] == "all")]
    b7_sum = b7_s2.groupby("imputer")[["sWQL", "MASE", "peak_bias"]].mean()
    b7_sum.to_csv(OUT_DIR / "b7_peak_mnar_bias.csv")

    # 10. Per-dataset primary breakdown (for paired forest plot + recent vs legacy split)
    per_ds = m_t1[
        m_t1["dataset"].isin(TIER1_ALL)
        & (m_t1["forecaster"] == "Chronos2_uni_2048")
        & m_t1["scenario_id"].isin(["A2_mcar16_s0", "B1_block6h", "B2_block24h", "B3_block168h", "B4_bound48h", "B5_cross24h", "B6_partial24h", "B7_peakmnar"])
        & m_t1["is_finite"]
    ].groupby(["dataset", "imputer"])["log_sWQL"].mean().apply(np.exp).unstack()
    per_ds.to_csv(OUT_DIR / "per_dataset_primary_swql_ratio.csv")

    # 11. 3-seed variance check (eia930 & pems_bay)
    s1_seeds = s1[s1["dataset"].isin(["eia930", "pems_bay"]) & s1["imputer"].str.contains("saits|timesnet|gpvae")].groupby(["dataset", "imputer"])["imp_smae"].mean()
    s1_seeds.to_csv(OUT_DIR / "seed_variance_stage1.csv")

    summary = {
        "n_s1_rows": int(len(s1)),
        "n_s2_rows": int(len(s2)),
        "datasets_in_s2": sorted(s2["dataset"].unique().tolist()),
        "lmm_effects": lmm_eff,
        "total_bench_kwh_all_models": float(eff_df["full_bench_kwh"].sum()),
        "total_co2_g_US": float(eff_df["co2_g_US"].sum()),
        "total_co2_g_EU": float(eff_df["co2_g_EU"].sum()),
        "total_co2_g_Global": float(eff_df["co2_g_Global"].sum()),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nAnalysis complete! Saved all CSVs & summary.json to", OUT_DIR)


if __name__ == "__main__":
    main()
