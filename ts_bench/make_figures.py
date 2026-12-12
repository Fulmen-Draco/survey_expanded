"""Generate all 17 publication-grade figures for the Causal Imputation-for-Forecasting v3.1 Benchmark.

Reads strictly from `results/analysis/*.csv` and `results/raw_parquets/` (zero extra compute).
Outputs 220-DPI PNG + vector SVG files into `figures/`.
"""
import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"
RAW_S1 = ROOT / "results" / "raw_parquets" / "stage1_metrics"
RAW_S2 = ROOT / "results" / "raw_parquets" / "stage2_metrics"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#e2e8f0",
    "text.color": "#1e293b",
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})

LABELS = {
    "tsicl_v2": "TS-ICL v2",
    "tabpfn_ts": "TabPFN-3.5",
    "native_nan": "Native NaN",
    "tspulse": "TSPulse",
    "seasonal_median": "Seasonal-Med",
    "timesnet": "TimesNet",
    "saits": "SAITS",
    "mice_ridge": "MICE (Ridge)",
    "gpvae": "GP-VAE",
    "linear": "Linear",
}

FAMILY = {
    "tsicl_v2": "Zero-Shot TSFM",
    "tabpfn_ts": "Zero-Shot TSFM",
    "tspulse": "Zero-Shot TSFM",
    "native_nan": "No Imputation",
    "seasonal_median": "Statistical",
    "mice_ridge": "Statistical",
    "linear": "Statistical",
    "timesnet": "Supervised DL",
    "saits": "Supervised DL",
    "gpvae": "Supervised DL",
}

FAM_COLORS = {
    "Zero-Shot TSFM": "#2563eb",
    "No Imputation":  "#0d9488",
    "Statistical":    "#d97706",
    "Supervised DL":  "#7c3aed",
}

METHOD_COLORS = {
    "tsicl_v2": "#2563eb",
    "tabpfn_ts": "#0284c7",
    "tspulse": "#4f46e5",
    "native_nan": "#0d9488",
    "seasonal_median": "#d97706",
    "mice_ridge": "#b45309",
    "linear": "#dc2626",
    "timesnet": "#7c3aed",
    "saits": "#9333ea",
    "gpvae": "#be185d",
}

TIER1_HOURLY = ["eia930", "entsoe", "bdg2_clean", "era5_hydro", "nyc_tlc"]
IMPUTERS_MAIN = ["tsicl_v2", "tabpfn_ts", "tspulse", "seasonal_median", "timesnet", "saits", "mice_ridge", "gpvae", "linear"]
PRIMARY_SCS = [
    "A2_mcar16_s0", "B1_block6h", "B2_block24h", "B3_block168h",
    "B4_bound48h", "B5_cross24h", "B6_partial24h", "B7_peakmnar",
]


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  [OK] {stem}.png + .svg", flush=True)


def load_raw_tables():
    s1 = pd.concat([pd.read_parquet(p) for p in sorted(RAW_S1.glob("*.parquet"))], ignore_index=True)
    s1 = s1.sort_values("elapsed_s").drop_duplicates(["dataset", "imputer", "scenario_id", "window"], keep="last")
    s2 = pd.concat([pd.read_parquet(p) for p in sorted(RAW_S2.glob("*.parquet"))], ignore_index=True)
    s2 = s2.drop_duplicates(["dataset", "imputer", "scenario_id", "window", "forecaster", "channel_group"], keep="last")
    return s1, s2


# ==================== FIG 01: Primary Confirmatory Forest Plot ====================
def fig01_primary_forest():
    df = pd.read_csv(ANALYSIS / "primary_endpoint_hourly.csv").sort_values("geom_sWQL_ratio", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    y = np.arange(len(df))

    ax.axvline(1.0, color="#64748b", ls="--", lw=1.1, zorder=1)
    nat_val = df.loc[df["imputer"] == "native_nan", "geom_sWQL_ratio"].iloc[0]
    ax.axvline(nat_val, color="#0d9488", ls=":", lw=1.3, alpha=0.85, zorder=1)

    for i, r in df.iterrows():
        imp = r["imputer"]
        c = FAM_COLORS[FAMILY[imp]]
        lo = r["geom_sWQL_ratio"] - r["sWQL_ratio_ci_lo"]
        hi = r["sWQL_ratio_ci_hi"] - r["geom_sWQL_ratio"]
        ax.errorbar(
            r["geom_sWQL_ratio"], i, xerr=[[lo], [hi]],
            fmt="o", color=c, ecolor=c, elinewidth=2.0, capsize=4, markersize=7.5, zorder=3
        )
        ax.text(
            r["sWQL_ratio_ci_hi"] + 0.004, i,
            f"{r['geom_sWQL_ratio']:.3f}× [{r['sWQL_ratio_ci_lo']:.3f}, {r['sWQL_ratio_ci_hi']:.3f}]",
            va="center", fontsize=8.8, color="#1e293b", fontweight="bold" if imp in ("tsicl_v2", "tabpfn_ts", "native_nan") else "normal"
        )

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[k] for k in df["imputer"]])
    ax.set_xlim(0.992, 1.255)
    ax.set_xlabel("Geometric-Mean sWQL Ratio vs. Clean Context (Lower Is Better; 1.00 = Clean Ceiling)")
    ax.set_title("Primary Confirmatory Ranking (N=5 Hourly Tier-1, Chronos-2 uni 2048, 95% Cluster Bootstrap CI)")

    handles = [Line2D([0], [0], marker="o", color=v, lw=2, markersize=7, label=k) for k, v in FAM_COLORS.items()]
    ax.legend(handles=handles, loc="upper right", title="Model Family", title_fontsize=9.5)
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig01_primary_forest")


# ==================== FIG 02: Two-Panel Missingness Mechanisms (Split Scale) ====================
def fig02_mechanisms_split():
    df = pd.read_csv(ANALYSIS / "rq1_mechanisms.csv").set_index("scenario_id")
    models = ["tsicl_v2", "tabpfn_ts", "native_nan", "tspulse", "seasonal_median", "saits", "linear"]
    interior = ["A2_mcar16_s0", "B1_block6h", "B2_block24h", "B3_block168h", "B5_cross24h", "B6_partial24h", "B7_peakmnar"]
    int_labels = ["MCAR\n16%", "Block\n6h", "Block\n24h", "Block\n168h", "Cross-Ch\n24h", "Partial-Ch\n24h", "Peak\nMNAR"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [3.3, 1.4]})
    x = np.arange(len(interior))
    w = 0.115
    for idx, m in enumerate(models):
        vals = [df.loc[s, m] for s in interior]
        ax1.bar(x + (idx - len(models)/2 + 0.5)*w, vals, width=w, label=LABELS[m], color=METHOD_COLORS[m], alpha=0.92)
    ax1.axhline(1.0, color="#64748b", ls="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(int_labels)
    ax1.set_ylim(0.99, 1.11)
    ax1.set_ylabel("Geometric-Mean sWQL Ratio vs. Clean")
    ax1.set_title("A. Interior & Structured Mechanisms at 16% (Zoomed 0.99–1.11×)")
    ax1.grid(axis="x", visible=False)

    # Panel B: B4 48h Boundary Outage (sorted horizontal bars)
    b4_all = df.loc["B4_bound48h"].sort_values(ascending=False)
    yb = np.arange(len(b4_all))
    bars = ax2.barh(yb, b4_all.values, color=[METHOD_COLORS[k] for k in b4_all.index], height=0.68, alpha=0.92)
    ax2.axvline(1.0, color="#64748b", ls="--", lw=1.0)
    for yi, v in enumerate(b4_all.values):
        ax2.text(v + 0.025, yi, f"{v:.3f}×", va="center", fontsize=8.6, fontweight="bold" if yi == len(b4_all)-1 else "normal")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([LABELS[k] for k in b4_all.index], fontsize=9)
    ax2.set_xlim(0.95, 2.22)
    ax2.set_xlabel("sWQL Ratio vs. Clean")
    ax2.set_title("B. 48h Boundary Gap (B4)")
    ax2.grid(axis="y", visible=False)

    ax1.legend(loc="upper left", ncol=4, fontsize=8.5)
    fig.suptitle("Boundary Proximity Dominates Error: 48h Origin Outages Cause 10–50× Larger Loss Than Interior Gaps (RQ1)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig02_mechanisms_split")


# ==================== FIG 03: MCAR Dose-Response with 3-Seed Bands ====================
def fig03_mcar_dose_response(s2: pd.DataFrame):
    df = pd.read_csv(ANALYSIS / "rq1_mcar_dose_response.csv")
    # Compute 3-seed SD at 0.16 and 0.48 from raw Stage 2
    t1 = s2[(s2["dataset"].isin(TIER1_HOURLY)) & (s2["forecaster"] == "Chronos2_uni_2048") & (s2["channel_group"] == "all")]
    cl = t1[t1["imputer"] == "clean"][["dataset", "window", "sWQL"]].rename(columns={"sWQL": "sWQL_c"})
    mc = t1[t1["family"] == "mcar"].merge(cl, on=["dataset", "window"])
    mc["log_r"] = np.log(mc["sWQL"] / mc["sWQL_c"])
    seed_sd = mc.groupby(["rate", "imputer", "scenario_id"])["log_r"].mean().groupby(["rate", "imputer"]).std().fillna(0.0)

    rates_pct = (df["rate"] * 100).to_numpy()
    models = ["tsicl_v2", "tabpfn_ts", "tspulse", "seasonal_median", "native_nan", "saits", "timesnet", "linear", "gpvae"]

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for m in models:
        ys = df[m].to_numpy()
        ls = "--" if m == "native_nan" else ("-." if m == "linear" else "-")
        lw = 2.6 if m in ("tsicl_v2", "tabpfn_ts", "native_nan", "gpvae") else 1.7
        ax.plot(rates_pct, ys, marker="o", ms=5.5, lw=lw, ls=ls, color=METHOD_COLORS[m], label=LABELS[m])
        # Error bars for 3-seed std at 16% & 48%
        sds = [ys[i] * seed_sd.get((r, m), 0.0) for i, r in enumerate(df["rate"])]
        if max(sds) > 0:
            ax.fill_between(rates_pct, ys - np.array(sds), ys + np.array(sds), color=METHOD_COLORS[m], alpha=0.10)

    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax.set_xticks([8, 16, 32, 48])
    ax.set_xticklabels(["8%", "16%\n(3 seeds)", "32%", "48%\n(3 seeds)"])
    ax.set_ylabel("Geometric-Mean sWQL Ratio vs. Clean")
    ax.set_xlabel("Context Missingness Rate (MCAR)")
    ax.set_title("MCAR Dose–Response (8% → 48%): TS-ICL v2 & TabPFN-3.5 Stay Under 2.4% Loss Even at 48%")
    ax.set_ylim(0.995, 1.205)
    ax.legend(loc="upper left", ncol=3, fontsize=8.8)
    save_fig(fig, "fig03_mcar_dose_response")


# ==================== FIG 04: Tier-1 + Tier-2 Dataset x Imputer Heatmap ====================
def fig04_dataset_heatmap():
    t1 = pd.read_csv(ANALYSIS / "per_dataset_primary_swql_ratio.csv").set_index("dataset")
    t2 = pd.read_csv(ANALYSIS / "tier2_natural_vs_linear.csv").set_index("dataset")
    cols = ["tsicl_v2", "tabpfn_ts", "native_nan", "tspulse", "seasonal_median", "timesnet", "saits", "mice_ridge", "gpvae", "linear"]
    t1_order = ["eia930", "entsoe", "era5_hydro", "nyc_tlc", "bdg2_clean", "pems_bay"]
    t1_labels = ["EIA-930 (24–26)", "ENTSO-E (24–26)", "ERA5-Hydro (24–26)", "NYC-TLC (24–26)", "BDG2-Clean (legacy)", "PeMS-BAY (5m, 100ch)"]
    t2_order = ["beijing_aq", "bdg2_dirty", "metr_la", "noaa_buoys"]
    t2_labels = ["Beijing-AQ (2.3%)", "BDG2-Dirty (1.8%)", "METR-LA (5m, 11.7%)", "NOAA-Buoys (MNAR, 12.8%)"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), gridspec_kw={"height_ratios": [6, 4]})

    M1 = t1.loc[t1_order, cols].to_numpy()
    im1 = ax1.imshow(M1, cmap="RdYlGn_r", vmin=1.00, vmax=1.22, aspect="auto")
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels([LABELS[c] for c in cols], rotation=20, ha="right")
    ax1.set_yticks(np.arange(len(t1_order)))
    ax1.set_yticklabels(t1_labels)
    ax1.set_title("A. Tier 1 Controlled Benchmarks — sWQL Ratio vs. Clean Context (Lower = Better)")
    for i in range(M1.shape[0]):
        best_j = int(np.argmin(M1[i]))
        for j in range(M1.shape[1]):
            v = M1[i, j]
            ax1.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.7,
                     fontweight="bold" if j == best_j else "normal",
                     color="#ffffff" if v > 1.18 else "#111827")
    ax1.grid(False)
    fig.colorbar(im1, ax=ax1, fraction=0.022, pad=0.015, label="sWQL / Clean")

    M2 = t2.loc[t2_order, cols].to_numpy()
    im2 = ax2.imshow(M2, cmap="RdYlGn_r", vmin=0.98, vmax=1.04, aspect="auto")
    ax2.set_xticks(np.arange(len(cols)))
    ax2.set_xticklabels([LABELS[c] for c in cols], rotation=20, ha="right")
    ax2.set_yticks(np.arange(len(t2_order)))
    ax2.set_yticklabels(t2_labels)
    ax2.set_title("B. Tier 2 Real Natural Missingness — sWQL Ratio vs. Linear (<1.00 Beats Linear)")
    for i in range(M2.shape[0]):
        best_j = int(np.argmin(M2[i]))
        for j in range(M2.shape[1]):
            v = M2[i, j]
            ax2.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.7,
                     fontweight="bold" if j == best_j else "normal",
                     color="#ffffff" if v > 1.032 else "#111827")
    ax2.grid(False)
    fig.colorbar(im2, ax=ax2, fraction=0.022, pad=0.015, label="sWQL / Linear")

    fig.tight_layout()
    save_fig(fig, "fig04_dataset_heatmap")


# ==================== FIG 05: Calibration Quadrant + RQ5b Recovery Slopegraph ====================
def fig05_calibration_and_rq5b():
    prim = pd.read_csv(ANALYSIS / "primary_endpoint_hourly.csv")
    rq5b = pd.read_csv(ANALYSIS / "rq5b_multiple_imputation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: Width-80 Ratio vs dPICP-80 (pp)
    ax1.axvline(1.0, color="#64748b", ls="--", lw=1.0)
    ax1.axhline(0.0, color="#64748b", ls="--", lw=1.0)
    ax1.fill_between([0.93, 1.0], -4.2, 0.0, color="#fef2f2", alpha=0.7, zorder=0)
    ax1.text(0.934, -0.35, "Overconfident Zone\n(Narrower & Lower Coverage)", fontsize=8.5, color="#991b1b", va="top")

    offsets = {
        "tsicl_v2": (0.006, -0.18), "tabpfn_ts": (0.006, 0.14), "tspulse": (0.006, -0.18),
        "native_nan": (-0.012, 0.28), "seasonal_median": (0.006, 0.18), "mice_ridge": (0.006, -0.25),
        "saits": (0.006, -0.25), "timesnet": (0.006, 0.15), "gpvae": (-0.015, -0.38), "linear": (-0.018, 0.18),
    }
    for _, r in prim.iterrows():
        m = r["imputer"]
        x, y = r["geom_Width80_ratio"], r["mean_dPICP80"] * 100.0
        ax1.scatter(x, y, s=90, color=METHOD_COLORS[m], edgecolors="#ffffff", lw=1.0, zorder=4)
        dx, dy = offsets.get(m, (0.005, 0.1))
        ax1.text(x + dx, y + dy, LABELS[m], fontsize=8.8, fontweight="bold" if m in ("native_nan", "tsicl_v2", "tabpfn_ts") else "normal")

    ax1.set_xlim(0.93, 1.175)
    ax1.set_ylim(-4.2, 1.4)
    ax1.set_xlabel("80% Interval Width Ratio vs. Clean (Width-80)")
    ax1.set_ylabel("Coverage Change vs. Clean (ΔPICP-80, pp)")
    ax1.set_title("A. Deterministic Imputers Shrink Intervals & Drop Coverage")

    # Panel B: RQ5b Multiple Imputation Coverage Recovery (Single-Point -> K=10 Exact-CDF Mixture)
    pairs = [
        ("EIA-930\nChronos-2", "eia930", "Chronos2_uni_2048", "tsicl_v2", "Chronos2_uni_2048_q99mix", "tsicl_v2_k10_mix", "#2563eb"),
        ("ERA5\nChronos-2", "era5_hydro", "Chronos2_uni_2048", "tsicl_v2", "Chronos2_uni_2048_q99mix", "tsicl_v2_k10_mix", "#0284c7"),
        ("Beijing\nChronos-2", "beijing_aq", "Chronos2_uni_2048", "tsicl_v2", "Chronos2_uni_2048_q99mix", "tsicl_v2_k10_mix", "#0d9488"),
        ("EIA-930\nPatchTST", "eia930", "PatchTST", "tsicl_v2", "PatchTST_StudentT", "tsicl_v2_k10_mix", "#7c3aed"),
        ("ERA5\nPatchTST", "era5_hydro", "PatchTST", "tsicl_v2", "PatchTST_StudentT", "tsicl_v2_k10_mix", "#9333ea"),
    ]
    ax2.axhline(80.0, color="#0d9488", ls="--", lw=1.2, label="Nominal 80% Target")
    x_pos = np.arange(len(pairs))
    w = 0.34
    bef, aft, cols_b = [], [], []
    for lbl, ds, f1, i1, f2, i2, c in pairs:
        v1 = rq5b[(rq5b.dataset == ds) & (rq5b.forecaster == f1) & (rq5b.imputer == i1)]["PICP80"].iloc[0] * 100
        v2 = rq5b[(rq5b.dataset == ds) & (rq5b.forecaster == f2) & (rq5b.imputer == i2)]["PICP80"].iloc[0] * 100
        bef.append(v1); aft.append(v2); cols_b.append(c)

    ax2.bar(x_pos - w/2, bef, width=w, color="#94a3b8", label="Single-Point TS-ICL v2")
    ax2.bar(x_pos + w/2, aft, width=w, color="#2563eb", label="K=10 Exact-CDF Mixture")
    for i, (b, a) in enumerate(zip(bef, aft)):
        ax2.text(i + w/2, a + 1.0, f"+{a - b:.1f}pp", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1d4ed8")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=8.8)
    ax2.set_ylim(45, 96)
    ax2.set_ylabel("Empirical 80% Interval Coverage (PICP-80 %)")
    ax2.set_title("B. RQ5b: K=10 Exact-CDF Mixture Repairs Calibration")
    ax2.legend(loc="upper left", fontsize=8.3, ncol=1)
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    save_fig(fig, "fig05_calibration_and_rq5b")


# ==================== FIG 06: Stage-1 vs Stage-2 Coupling Small Multiples ====================
def fig06_stage1_stage2_coupling(s1: pd.DataFrame, s2: pd.DataFrame):
    s1_t = s1[(s1["dataset"].isin(TIER1_HOURLY)) & (s1["imputer"].isin(IMPUTERS_MAIN))].groupby(["dataset", "imputer"])["imp_smae"].mean().reset_index()
    t2 = s2[(s2["dataset"].isin(TIER1_HOURLY)) & (s2["forecaster"] == "Chronos2_uni_2048") & (s2["channel_group"] == "all")]
    cl = t2[t2["imputer"] == "clean"][["dataset", "window", "sWQL"]].rename(columns={"sWQL": "sWQL_c"})
    m2 = t2[t2["imputer"].isin(IMPUTERS_MAIN)].merge(cl, on=["dataset", "window"])
    m2["log_r"] = np.log(m2["sWQL"] / m2["sWQL_c"])
    s2_t = m2.groupby(["dataset", "imputer"])["log_r"].mean().apply(np.exp).reset_index()
    j = s1_t.merge(s2_t, on=["dataset", "imputer"])

    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.3), sharey=False)
    ds_titles = {"eia930": "EIA-930", "entsoe": "ENTSO-E", "era5_hydro": "ERA5-Hydro", "nyc_tlc": "NYC-TLC", "bdg2_clean": "BDG2-Clean"}
    for ax, ds in zip(axes, TIER1_HOURLY):
        g = j[j["dataset"] == ds]
        rho, pval = stats.spearmanr(g["imp_smae"], g["log_r"])
        for _, r in g.iterrows():
            ax.scatter(r["imp_smae"], r["log_r"], s=65, color=METHOD_COLORS[r["imputer"]], edgecolors="#fff", lw=0.8, zorder=4)
        # Fit trendline
        slope, intercept = np.polyfit(g["imp_smae"], g["log_r"], 1)
        xs = np.linspace(g["imp_smae"].min(), g["imp_smae"].max(), 50)
        ax.plot(xs, slope * xs + intercept, color="#475569", ls="--", lw=1.2, alpha=0.8)
        ax.set_title(f"{ds_titles[ds]}\nρ = {rho:.3f} (p={pval:.4f})", fontsize=10)
        ax.set_xlabel("Stage-1 Imp-sMAE", fontsize=9.5)
        if ax is axes[0]:
            ax.set_ylabel("Stage-2 sWQL Ratio vs. Clean", fontsize=9.5)

    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLORS[m], markersize=7, label=LABELS[m]) for m in IMPUTERS_MAIN]
    fig.legend(handles=handles, loc="lower center", ncol=9, bbox_to_anchor=(0.5, -0.10), fontsize=8.5)
    fig.suptitle("Stage-1 Imputation Accuracy Tightly Predicts Downstream Forecast Quality Across All 5 Hourly Datasets (RQ5a)",
                 fontsize=12.5, fontweight="bold", y=1.06)
    fig.tight_layout()
    save_fig(fig, "fig06_stage1_stage2_coupling")


# ==================== FIG 07: Imputation Latency-Accuracy Pareto Frontier ====================
def fig07_latency_pareto():
    eff = pd.read_csv(ANALYSIS / "efficiency_metrics.csv")
    prim = pd.read_csv(ANALYSIS / "primary_endpoint_hourly.csv")
    m = eff[eff["stage"] == "imputer"].merge(prim, left_on="model", right_on="imputer")

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    # Highlight exact Pareto frontier: linear -> timesnet -> tspulse -> tsicl_v2
    pareto = m[m["model"].isin(["linear", "timesnet", "tspulse", "tsicl_v2"])].sort_values("latency_ms_per_ctx")
    ax.step(pareto["latency_ms_per_ctx"], pareto["geom_sWQL_ratio"], where="post", color="#2563eb", ls="--", lw=1.8, alpha=0.8, label="Latency–Accuracy Pareto Frontier")

    # Bubble size scaled cleanly by VRAM (min 65 so CPU 0 MB is clearly visible)
    lbl_pos = {
        "linear": (1.28, 0.000), "timesnet": (0.55, -0.009), "saits": (1.25, 0.002),
        "gpvae": (1.25, 0.003), "tspulse": (1.28, -0.004), "seasonal_median": (1.28, -0.003),
        "mice_ridge": (1.28, 0.002), "tsicl_v2": (1.65, -0.003), "tabpfn_ts": (0.55, 0.014),
    }
    for _, r in m.iterrows():
        mod = r["model"]
        x, y, vram = r["latency_ms_per_ctx"], r["geom_sWQL_ratio"], r["peak_vram_mb"]
        sz = 75 + np.sqrt(vram) * 8.5
        ax.scatter(x, y, s=sz, color=METHOD_COLORS[mod], alpha=0.85, edgecolors="#1e293b", lw=1.0, zorder=4)
        mx, dy = lbl_pos.get(mod, (1.2, 0.0))
        vram_txt = "CPU" if vram == 0 else (f"{vram/1024:.1f} GB" if vram >= 1024 else f"{vram:.0f} MB")
        ax.text(x * mx, y + dy, f"{LABELS[mod]}\n({x:.0f} ms, {vram_txt})", fontsize=8.3,
                fontweight="bold" if mod in ("tspulse", "tsicl_v2", "seasonal_median", "tabpfn_ts") else "normal", va="center")

    nat_y = prim.loc[prim["imputer"] == "native_nan", "geom_sWQL_ratio"].iloc[0]
    ax.axhline(nat_y, color="#0d9488", ls=":", lw=1.4, label=f"Native NaN Reference ({nat_y:.3f}×, 0 ms imputer)")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 22000)
    ax.set_ylim(1.012, 1.138)
    ax.set_xlabel("Inference Latency per Canonical Context (ms, 30 ch × 2,048 steps, Log Scale)")
    ax.set_ylabel("Hourly sWQL Ratio vs. Clean (Lower Is Better)")
    ax.set_title("Imputation Efficiency–Accuracy Pareto Frontier (Bubble Area ∝ Peak GPU VRAM)")
    ax.legend(loc="upper right", fontsize=9)
    save_fig(fig, "fig07_latency_pareto")


# ==================== FIG 08: Forecast Horizon Decay ====================
def fig08_horizon_decay():
    df = pd.read_csv(ANALYSIS / "horizon_slice_breakdown.csv").set_index("imputer")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    xs = [0, 1, 2]
    order = ["tsicl_v2", "tabpfn_ts", "tspulse", "native_nan", "seasonal_median", "saits", "timesnet", "mice_ridge", "linear", "gpvae"]
    for m in order:
        ys = [df.loc[m, "log_sWQL_short"], df.loc[m, "log_sWQL_med"], df.loc[m, "log_sWQL_long"]]
        ls = "--" if m == "native_nan" else "-"
        lw = 2.5 if m in ("tsicl_v2", "tabpfn_ts", "native_nan", "linear", "gpvae") else 1.6
        ax.plot(xs, ys, marker="o", ms=6, lw=lw, ls=ls, color=METHOD_COLORS[m], label=LABELS[m])
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Short Horizon\n(0–24h)", "Medium Horizon\n(24–96h)", "Long Horizon\n(96–192h)"])
    ax.set_ylabel("Geometric-Mean sWQL Ratio vs. Clean")
    ax.set_title("Imputation Artifacts Concentrate in the First 24 Hours and Decay Over Longer Horizons")
    ax.legend(loc="upper right", ncol=2, fontsize=8.8)
    save_fig(fig, "fig08_horizon_decay")


# ==================== FIG 09: Per-Window Tail-Risk Distribution ====================
def fig09_window_tail_risk(s2: pd.DataFrame):
    t1 = s2[(s2["dataset"].isin(TIER1_HOURLY)) & (s2["forecaster"] == "Chronos2_uni_2048") & (s2["channel_group"] == "all")]
    cl = t1[t1["imputer"] == "clean"][["dataset", "window", "sWQL"]].rename(columns={"sWQL": "sWQL_c"})
    m = t1[t1["scenario_id"].isin(PRIMARY_SCS) & (t1["imputer"] != "clean")].merge(cl, on=["dataset", "window"])
    m["ratio"] = m["sWQL"] / m["sWQL_c"]

    order = ["tsicl_v2", "tabpfn_ts", "native_nan", "tspulse", "seasonal_median", "timesnet", "saits", "mice_ridge", "gpvae", "linear"]
    data = [np.clip(m[m["imputer"] == imp]["ratio"].to_numpy(), 0.85, 2.6) for imp in order]

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    bp = ax.boxplot(data, patch_artist=True, showfliers=True, widths=0.55,
                    flierprops=dict(marker=".", markersize=3.5, alpha=0.35, markerfacecolor="#475569", markeredgecolor="none"),
                    medianprops=dict(color="#111827", lw=1.8))
    for patch, imp in zip(bp["boxes"], order):
        patch.set_facecolor(METHOD_COLORS[imp])
        patch.set_alpha(0.65)
    ax.axhline(1.0, color="#64748b", ls="--", lw=1.0)
    ax.set_xticks(np.arange(1, len(order) + 1))
    ax.set_xticklabels([LABELS[imp] for imp in order], rotation=18, ha="right")
    ax.set_ylabel("Per-Window sWQL Ratio vs. Clean (clipped at 2.6×)")
    ax.set_title("Per-Window Tail-Risk Distribution Across All 400 Hourly Tier-1 Evaluations (A2 + B1–B7)")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "fig09_window_tail_risk")


# ==================== FIG 10: Peak-MNAR (B7) Diverging Signed Bias ====================
def fig10_peak_mnar_bias():
    s1 = pd.read_csv(ANALYSIS / "stage1_imputation_summary.csv").set_index("imputer")
    b7 = pd.read_csv(ANALYSIS / "b7_peak_mnar_bias.csv").set_index("imputer")
    order = s1["peak_imp_bias"].sort_values(ascending=True).index.tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True)
    y = np.arange(len(order))

    v1 = [s1.loc[m, "peak_imp_bias"] for m in order]
    ax1.barh(y, v1, color=[METHOD_COLORS[m] for m in order], height=0.65, alpha=0.9)
    ax1.axvline(0.0, color="#1e293b", lw=1.0)
    for yi, v in enumerate(v1):
        ax1.text(v - 0.03, yi, f"{v:.2f}", va="center", ha="right", fontsize=8.8, color="#1e293b")
    ax1.set_xlim(-1.45, 0.05)
    ax1.set_yticks(y)
    ax1.set_yticklabels([LABELS[m] for m in order])
    ax1.set_xlabel("Stage-1 Masked-Peak Signed Bias (Scaled by Season)")
    ax1.set_title("A. Stage-1 Peak Bias (B7 Masked Peaks)")
    ax1.grid(axis="y", visible=False)

    v2 = [b7.loc[m, "peak_bias"] for m in order]
    ax2.barh(y, v2, color=[METHOD_COLORS[m] for m in order], height=0.65, alpha=0.9)
    ax2.axvline(b7.loc["native_nan", "peak_bias"], color="#0d9488", ls="--", lw=1.3, label=f"Native NaN ({b7.loc['native_nan','peak_bias']:.2f})")
    for yi, v in enumerate(v2):
        ax2.text(v - 0.02, yi, f"{v:.2f}", va="center", ha="right", fontsize=8.8, color="#1e293b")
    ax2.set_xlim(-2.15, -1.50)
    ax2.set_xlabel("Stage-2 Top-Decile Target Signed Bias (Chronos-2)")
    ax2.set_title("B. Stage-2 Peak Target Bias (Chronos-2)")
    ax2.legend(loc="upper left", fontsize=8.8)
    ax2.grid(axis="y", visible=False)

    fig.tight_layout()
    save_fig(fig, "fig10_peak_mnar_bias")


# ==================== FIG 11: Stage-1 Multi-Lens Failure Profile ====================
def fig11_stage1_failure_profile():
    df = pd.read_csv(ANALYSIS / "stage1_imputation_summary.csv").sort_values("imp_smae")
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(df))
    w = 0.20
    metrics = [
        ("imp_smae", "Global Imp-sMAE", "#2563eb"),
        ("imp_srmse", "Global Imp-sRMSE", "#0284c7"),
        ("peak_imp_smae", "Peak-MNAR sMAE (B7)", "#d97706"),
        ("bound_imp_smae", "48h Boundary sMAE (B4)", "#dc2626"),
    ]
    for i, (col, lbl, c) in enumerate(metrics):
        ax.bar(x + (i - 1.5)*w, df[col].to_numpy(), width=w, label=lbl, color=c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in df["imputer"]], rotation=18, ha="right")
    ax.set_ylabel("Scaled Imputation Error (Lower Is Better)")
    ax.set_title("Stage-1 Multi-Lens Error Profile: Every Imputer Suffers Steepest Error at the 48h Boundary")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.grid(axis="x", visible=False)
    save_fig(fig, "fig11_stage1_failure_profile")


# ==================== FIG 12: Forecaster x Imputer Sensitivity Heatmap ====================
def fig12_forecaster_sensitivity():
    df = pd.read_csv(ANALYSIS / "rq4a_forecaster_sensitivity.csv").set_index("forecaster")
    fc_order = ["Chronos2_uni_2048", "Chronos2_uni_512", "Chronos2_group_2048", "TimesFM_2048", "PatchTST", "iTransformer"]
    fc_lbls = ["Chronos-2 (uni, 2048)", "Chronos-2 (uni, 512)", "Chronos-2 (group, 2048)", "TimesFM 2.5 (2048)", "PatchTST (512)", "iTransformer (512)"]
    cols = ["tsicl_v2", "tabpfn_ts", "native_nan", "tspulse", "seasonal_median", "timesnet", "saits", "mice_ridge", "gpvae", "linear"]

    M = df.loc[fc_order, cols].to_numpy()
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    im = ax.imshow(M, cmap="YlOrRd", vmin=1.00, vmax=1.12, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([LABELS[c] for c in cols], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(fc_order)))
    ax.set_yticklabels(fc_lbls)
    ax.set_title("Forecaster × Imputer Relative sWQL Sensitivity (RQ4a — Context-Length Parity & Architecture Contrast)")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = "—" if np.isnan(v) else f"{v:.3f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.8,
                    color="#ffffff" if (not np.isnan(v) and v > 1.09) else "#111827")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015, label="Geom-Mean sWQL / Clean")
    fig.tight_layout()
    save_fig(fig, "fig12_forecaster_sensitivity")


# ==================== FIG 13: Partial-Channel (B6) Rescue vs Spillover Dumbbell ====================
def fig13_partial_channel_rescue():
    df = pd.read_csv(ANALYSIS / "rq4b_partial_channel_rescue.csv")
    order = ["tabpfn_ts", "native_nan", "tsicl_v2", "seasonal_median", "tspulse", "saits", "timesnet", "mice_ridge", "gpvae", "linear"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    y = np.arange(len(order))

    for ax, grp, title in [(ax1, "degraded", "A. Degraded Half (32% Block Outages)"),
                           (ax2, "intact",   "B. Intact Peer Half (0% Missingness)")]:
        sub = df[df["channel_group"] == grp].set_index("imputer")
        uni = [sub.loc[m, "Chronos2_uni_2048"] for m in order]
        grp_v = [sub.loc[m, "Chronos2_group_2048"] for m in order]
        for i in range(len(order)):
            col = "#0d9488" if grp_v[i] < uni[i] else "#dc2626"
            ax.plot([uni[i], grp_v[i]], [i, i], color=col, lw=2.2, zorder=2)
        ax.scatter(uni, y, s=65, color="#475569", label="Chronos-2 Univariate", zorder=3)
        ax.scatter(grp_v, y, s=65, color="#2563eb", marker="D", label="Chronos-2 Group (Multivariate)", zorder=4)
        ax.set_xlabel("Mean Absolute sWQL (Lower Is Better)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower right", fontsize=8.8)

    ax1.set_yticks(y)
    ax1.set_yticklabels([LABELS[m] for m in order])
    fig.suptitle("Partial-Channel Outages (B6): Group Mode Slightly Rescues Weak Imputers With ~1.3% Spillover on Intact Peers (RQ4b)",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig13_partial_channel_rescue")


# ==================== FIG 14: 3-Seed Stability Plot ====================
def fig14_seed_stability():
    s1 = pd.read_csv(ANALYSIS / "seed_variance_stage1.csv")
    rq4 = pd.read_csv(ANALYSIS / "rq4a_forecaster_sensitivity.csv").set_index("forecaster")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Panel A: Stage-1 3 seeds (eia930 & pems_bay)
    groups = [("eia930", "saits"), ("eia930", "timesnet"), ("eia930", "gpvae"),
              ("pems_bay", "saits"), ("pems_bay", "timesnet"), ("pems_bay", "gpvae")]
    xs = np.arange(len(groups))
    for i, (ds, base) in enumerate(groups):
        vals = s1[(s1.dataset == ds) & (s1.imputer.str.startswith(base))]["imp_smae"].to_numpy()
        mu, sd = np.mean(vals), np.std(vals)
        ax1.bar(i, mu, yerr=sd, capsize=5, width=0.55, color=METHOD_COLORS[base], alpha=0.82)
        ax1.scatter([i]*len(vals), vals, color="#111827", s=28, zorder=5)
        ax1.text(i, max(vals) + 0.05, f"±{sd:.3f}", ha="center", fontsize=8.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{d}\n{LABELS[b]}" for d, b in groups], fontsize=8.8)
    ax1.set_ylabel("Stage-1 Imp-sMAE (3 Training Seeds)")
    ax1.set_title("A. Stage-1 Supervised DL Seed Stability")
    ax1.grid(axis="x", visible=False)

    # Panel B: Stage-2 DL Forecaster 3 seeds on eia930 (mean across 9 imputers)
    imps = ["linear", "seasonal_median", "mice_ridge", "saits", "timesnet", "gpvae", "tspulse", "tsicl_v2", "tabpfn_ts"]
    for idx, (base, seeds, col) in enumerate([
        ("PatchTST", ["PatchTST", "PatchTST_s2027", "PatchTST_s2028"], "#2563eb"),
        ("iTransformer", ["iTransformer", "iTransformer_s2027", "iTransformer_s2028"], "#7c3aed"),
    ]):
        for j, imp in enumerate(imps):
            vs = [rq4.loc[s, imp] for s in seeds if s in rq4.index]
            pos = j + (idx - 0.5) * 0.28
            ax2.errorbar(pos, np.mean(vs), yerr=np.std(vs), fmt="o", color=col, capsize=3.5, ms=5.5,
                         label=base if j == 0 else None)
    ax2.axhline(1.0, color="#64748b", ls="--", lw=1.0)
    ax2.set_xticks(np.arange(len(imps)))
    ax2.set_xticklabels([LABELS[m] for m in imps], rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Stage-2 sWQL Ratio (Mean ± SD Across 3 Seeds)")
    ax2.set_title("B. Stage-2 Supervised DL Forecaster Seed Stability")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    save_fig(fig, "fig14_seed_stability")


# ==================== FIG 15: Training vs Inference Time Amortization ====================
def fig15_train_vs_inf_time():
    eff = pd.read_csv(ANALYSIS / "efficiency_metrics.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    for ax, stage, title in [(ax1, "imputer", "A. Stage-1 Imputers (All 940 Contexts)"),
                             (ax2, "forecaster", "B. Stage-2 Forecasters (All 940 × 10 Passes)")]:
        sub = eff[eff["stage"] == stage].copy()
        sub["tot_s"] = sub["full_bench_train_s"] + sub["full_bench_inf_s"]
        sub = sub.sort_values("tot_s", ascending=True)
        y = np.arange(len(sub))
        ax.barh(y, sub["full_bench_train_s"], color="#7c3aed", height=0.62, label="Offline Training Time (s)")
        ax.barh(y, sub["full_bench_inf_s"], left=sub["full_bench_train_s"], color="#2563eb", height=0.62, label="Online Inference Time (s)")
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS.get(m, m) for m in sub["model"]], fontsize=9)
        ax.set_xlabel("Total Full-Benchmark Wall-Clock Time (seconds, Log Scale)")
        ax.set_title(title)
        for yi, (_, r) in enumerate(sub.iterrows()):
            ax.text(r["tot_s"] * 1.15, yi, f"{r['tot_s']:.0f}s", va="center", fontsize=8.4)
        ax.set_xlim(1, sub["tot_s"].max() * 4.5)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig15_train_vs_inf_time")


# ==================== FIG 16: Forecaster FLOPs vs Latency Bubble Chart ====================
def fig16_forecaster_flops_speed():
    eff = pd.read_csv(ANALYSIS / "efficiency_metrics.csv")
    sub = eff[(eff["stage"] == "forecaster") & (eff["gflops_per_ctx"].notna())].copy()

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    f_colors = {
        "itransformer": "#7c3aed", "patchtst": "#9333ea",
        "chronos2_uni_512": "#0284c7", "chronos2_uni_2048": "#2563eb",
        "chronos2_group_2048": "#0d9488", "timesfm_2048": "#d97706",
    }
    offsets = {
        "itransformer": (1.30, -4), "patchtst": (1.30, 0),
        "chronos2_uni_512": (0.045, 42), "chronos2_uni_2048": (0.20, 34),
        "chronos2_group_2048": (1.42, -14), "timesfm_2048": (0.16, -46),
    }
    for _, r in sub.iterrows():
        m = r["model"]
        x, y, vram = r["gflops_per_ctx"], r["latency_ms_per_ctx"], r["peak_vram_mb"]
        ax.scatter(x, y, s=90 + np.sqrt(vram) * 9.5, color=f_colors[m], alpha=0.88, edgecolors="#1e293b", lw=1.0, zorder=4)
        mx, dy = offsets.get(m, (1.2, 0))
        ax.text(x * mx, y + dy, f"{m}\n({x:.1f} GFLOPs, {y:.0f} ms, {vram:.0f} MB)", fontsize=8.4, fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlim(0.25, 18000)
    ax.set_ylim(0, 330)
    ax.set_xlabel("Forward Compute Complexity per Canonical Context (GFLOPs, Log Scale)")
    ax.set_ylabel("Inference Latency per Context (ms, NVIDIA L40S)")
    ax.set_title("Neural Forecaster Efficiency: Chronos-2 Runs 6.3× Faster With 4× Fewer FLOPs & VRAM Than TimesFM")
    save_fig(fig, "fig16_forecaster_flops_speed")


# ==================== FIG 17: Practitioner Decision Regime Matrix (RQ5c) ====================
def fig17_decision_regime_map():
    mcar = pd.read_csv(ANALYSIS / "rq1_mcar_dose_response.csv").set_index("rate")
    mech = pd.read_csv(ANALYSIS / "rq1_mechanisms.csv").set_index("scenario_id")
    pems = pd.read_csv(ANALYSIS / "tier1_pems_bay_5min.csv").set_index("imputer")
    t2 = pd.read_csv(ANALYSIS / "tier2_natural_vs_linear.csv").set_index("dataset")

    rows = [
        ("MCAR 8% (Hourly)",        mcar.loc[0.08]),
        ("MCAR 16% (Hourly)",       mcar.loc[0.16]),
        ("MCAR 32% (Hourly)",       mcar.loc[0.32]),
        ("MCAR 48% (Hourly)",       mcar.loc[0.48]),
        ("Block 6h (16%)",          mech.loc["B1_block6h"]),
        ("Block 24h (16%)",         mech.loc["B2_block24h"]),
        ("Block 168h (16%)",        mech.loc["B3_block168h"]),
        ("Boundary 48h (16%)",      mech.loc["B4_bound48h"]),
        ("Cross-Ch 24h (16%)",      mech.loc["B5_cross24h"]),
        ("Partial-Ch 24h (16%)",    mech.loc["B6_partial24h"]),
        ("Peak-MNAR (16%)",         mech.loc["B7_peakmnar"]),
        ("5m Traffic (PeMS-BAY)",   pems["geom_sWQL_ratio"]),
        ("Tier-2 Beijing-AQ",       t2.loc["beijing_aq"]),
        ("Tier-2 METR-LA (5m)",     t2.loc["metr_la"]),
        ("Tier-2 NOAA-Buoys MNAR",  t2.loc["noaa_buoys"]),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    y = np.arange(len(rows))[::-1]
    gains, winners, cols, txts = [], [], [], []
    for name, ser in rows:
        best_m = ser.idxmin()
        best_v = float(ser[best_m])
        nat_v = float(ser["native_nan"])
        pct_gain = 100.0 * (nat_v - best_v) / nat_v  # positive = winner beats Native NaN
        gains.append(pct_gain)
        winners.append(best_m)
        cols.append(METHOD_COLORS[best_m])
        txts.append(f"{LABELS[best_m]} ({best_v:.3f}× | {pct_gain:+.2f}% vs Native NaN)")

    ax.barh(y, gains, color=cols, height=0.68, alpha=0.9)
    ax.axvline(0.0, color="#0d9488", lw=1.4, ls="--")
    for yi, g, txt in zip(y, gains, txts):
        ax.text(max(g, 0.0) + 0.12, yi, txt, va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.2)
    ax.set_xlim(-0.3, 9.8)
    ax.set_xlabel("Relative sWQL Improvement of Winning Method Over Chronos-2 Native NaN (%)")
    ax.set_title("Practitioner Decision Map (RQ5c): Best Method & Gain Over Native NaN by Missingness Regime")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig17_decision_regime_map")


def main():
    print("Loading raw parquets and analysis CSVs...", flush=True)
    s1, s2 = load_raw_tables()
    fig01_primary_forest()
    fig02_mechanisms_split()
    fig03_mcar_dose_response(s2)
    fig04_dataset_heatmap()
    fig05_calibration_and_rq5b()
    fig06_stage1_stage2_coupling(s1, s2)
    fig07_latency_pareto()
    fig08_horizon_decay()
    fig09_window_tail_risk(s2)
    fig10_peak_mnar_bias()
    fig11_stage1_failure_profile()
    fig12_forecaster_sensitivity()
    fig13_partial_channel_rescue()
    fig14_seed_stability()
    fig15_train_vs_inf_time()
    fig16_forecaster_flops_speed()
    fig17_decision_regime_map()
    print(f"\nGenerated all 17 figures (PNG + SVG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
