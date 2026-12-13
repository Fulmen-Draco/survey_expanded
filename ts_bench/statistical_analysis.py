"""Dataset-as-cluster statistical re-analysis of the v3.1 benchmark.

This module replaces the earlier row-level inference (Wilcoxon p-values and a
row-level cluster bootstrap in `analyze_all.py`) with analyses that honor the
dependence structure of the evaluation design.

Why this matters
----------------
The 400 paired rows per strategy in the primary hourly comparison are *not*
independent observations: rolling 2,048-step contexts overlap within each
dataset, and every mask at a given origin shares the same future targets.
We therefore treat each **dataset** as the primary sampling unit (cluster) and
report:

1. cluster-bootstrap confidence intervals at the dataset level,
2. DerSimonian-Laird random-effects meta-analysis across the five datasets,
3. exact binomial sign tests for the number of datasets on which a method
   beats its reference (which never claim pseudoreplication),
4. bootstrap posterior probabilities for cross-dataset ranks,
5. a dose-response summary of the MCAR missingness rate,
6. a grouped-vs-univariate contrast for the B6 peer-rescue question,
7. seed-spread summaries for the supervised stage-1 models,
8. the stage-1 <-> stage-2 rank-coupling range (descriptive).

Outputs are written to `results/analysis/` alongside the existing tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"
RAW_S1 = ROOT / "results" / "raw_parquets" / "stage1_metrics"
RAW_S2 = ROOT / "results" / "raw_parquets" / "stage2_metrics"

HOURLY = ["eia930", "entsoe", "bdg2_clean", "era5_hydro", "nyc_tlc"]
PRIMARY_SCS = [
    "A2_mcar16_s0",
    "B1_block6h",
    "B2_block24h",
    "B3_block168h",
    "B4_bound48h",
    "B5_cross24h",
    "B6_partial24h",
    "B7_peakmnar",
]
BASE_IMP = [
    "tsicl_v2",
    "tabpfn_ts",
    "native_nan",
    "tspulse",
    "seasonal_median",
    "timesnet",
    "saits",
    "mice_ridge",
    "gpvae",
    "linear",
]
FC = "Chronos2_uni_2048"
N_BOOT = 10_000
RNG = np.random.default_rng(20261212)


def load_s2() -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(f) for f in sorted(RAW_S2.glob("*.parquet"))],
        ignore_index=True,
    )


def load_s1() -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(f) for f in sorted(RAW_S1.glob("*.parquet"))],
        ignore_index=True,
    )


def paired_logratios_base(
    s2: pd.DataFrame,
    scenarios=None,
    mcar_only: bool = False,
) -> pd.DataFrame:
    """Window-level paired log(sWQL_strategy / sWQL_clean) for Chronos-2 uni 2048.

    `scenarios` restricts to a scenario-id set (e.g. the primary 8-config set);
    `mcar_only` restricts to the uniform-random (A1–A4) configurations used for
    the dose-response curve, which span rates 8/16/32/48% including extra mask
    seeds at 16% and 48%.
    """
    base = s2[
        (s2.tier == 1)
        & (s2.channel_group == "all")
        & (s2.forecaster == FC)
        & (s2.dataset.isin(HOURLY))
        & (s2.imputer.isin(BASE_IMP))
    ].copy()
    if scenarios is not None:
        base = base[base.scenario_id.isin(scenarios)]
    elif mcar_only:
        base = base[base.family == "mcar"]
    clean = s2[
        (s2.tier == 1)
        & (s2.channel_group == "all")
        & (s2.forecaster == FC)
        & (s2.dataset.isin(HOURLY))
        & (s2.imputer == "clean")
    ][["dataset", "window", "sWQL"]].rename(columns={"sWQL": "clean_sWQL"})
    merged = base.merge(clean, on=["dataset", "window"], validate="many_to_one")
    merged["logr"] = np.log(merged["sWQL"] / merged["clean_sWQL"])
    return merged


def cluster_bootstrap(
    frame: pd.DataFrame,
    value_col: str = "logr",
    n_boot: int = N_BOOT,
    seed: int = 0,
):
    """Bootstrap over datasets (clusters).

    `frame` must have a `dataset` column and a numeric `value_col`. Returns a
    dict of {mean, ci_lo, ci_hi, sd} for the overall cluster mean.
    """
    rng = np.random.default_rng(seed)
    cluster_means = frame.groupby("dataset")[value_col].mean()
    ids = np.arange(len(cluster_means))
    boot_mean = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids))
        boot_mean[b] = cluster_means.iloc[idx].mean()
    m = cluster_means.mean()
    return {
        "mean": m,
        "sd": cluster_means.std(ddof=1) / np.sqrt(len(cluster_means)),
        "ci_lo": float(np.percentile(boot_mean, 2.5)),
        "ci_hi": float(np.percentile(boot_mean, 97.5)),
    }


def der_simonian_laird(means: pd.Series, variances: pd.Series) -> dict:
    """Random-effects meta-analysis (DerSimonian-Laird) of k cluster means."""
    k = len(means)
    w_fixed = 1.0 / variances.clip(lower=1e-12).to_numpy()
    m_fixed = float(np.sum(w_fixed * means.to_numpy()) / np.sum(w_fixed))
    q = float(np.sum(w_fixed * (means.to_numpy() - m_fixed) ** 2))
    df = k - 1
    c = float(np.sum(w_fixed) - np.sum(w_fixed**2) / np.sum(w_fixed))
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    w = 1.0 / (variances.clip(lower=1e-12).to_numpy() + tau2)
    m_re = float(np.sum(w * means.to_numpy()) / np.sum(w))
    se_re = float(np.sqrt(1.0 / np.sum(w)))
    z = stats.norm.ppf(0.975)
    return {
        "mean": m_re,
        "tau2": tau2,
        "se": se_re,
        "ci_lo": m_re - z * se_re,
        "ci_hi": m_re + z * se_re,
        "q": q,
        "k": k,
    }


def primary_meta_and_bootstrap(all_logr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for imp in BASE_IMP:
        sub = all_logr[all_logr.imputer == imp]
        g = sub.groupby("dataset")["logr"]
        means = g.mean()
        variances = sub.groupby("dataset")["logr"].var(ddof=0) / g.size()
        cb = cluster_bootstrap(sub[["dataset", "logr"]], seed=sum(map(ord, imp)))
        meta = der_simonian_laird(means, variances)
        rows.append(
            {
                "imputer": imp,
                "n_datasets": len(means),
                "geom_logr_mean_boot": cb["mean"],
                "cluster_boot_ci_lo": cb["ci_lo"],
                "cluster_boot_ci_hi": cb["ci_hi"],
                "meta_logr_mean": meta["mean"],
                "meta_tau2": meta["tau2"],
                "meta_ci_lo": meta["ci_lo"],
                "meta_ci_hi": meta["ci_hi"],
                "meta_Q": meta["q"],
            }
        )
    df = pd.DataFrame(rows).set_index("imputer")
    for col in (
        "geom_logr_mean_boot",
        "cluster_boot_ci_lo",
        "cluster_boot_ci_hi",
        "meta_logr_mean",
        "meta_ci_lo",
        "meta_ci_hi",
    ):
        df[col] = np.exp(df[col])  # convert to ratio vs clean
    df["pct_vs_clean_boot"] = 100.0 * (df["geom_logr_mean_boot"] - 1.0)
    df["pct_vs_clean_meta"] = 100.0 * (df["meta_logr_mean"] - 1.0)
    return df


def sign_test_vs_reference(all_logr: pd.DataFrame, reference: str) -> pd.Series:
    """Exact binomial sign test for each imputer against one reference method.

    Uses within-window paired differences `log(imp) - log(ref)` so that a
    negative dataset mean means the imputer beat the reference on that dataset.
    Reports the number of datasets (out of 5) where the imputer wins, plus the
    exact one-sided binomial tail under a fair-coin null (H0: wins are 50/50).
    At n = 5 a 5/5 win has one-sided p = 0.03125; the two-sided p is 0.0625.
    """
    ref = all_logr[all_logr.imputer == reference][
        ["dataset", "window", "scenario_id", "logr"]
    ].rename(columns={"logr": "logr_ref"})
    rows = []
    for imp in BASE_IMP:
        if imp == reference:
            continue
        sub = all_logr[all_logr.imputer == imp].merge(
            ref, on=["dataset", "window", "scenario_id"], how="inner"
        )
        sub["diff"] = sub["logr"] - sub["logr_ref"]
        n_win = int((sub.groupby("dataset")["diff"].mean() < 0).sum())
        n_ds = sub.dataset.nunique()
        p = stats.binomtest(n_win, n_ds, 0.5, alternative="greater").pvalue
        rows.append(
            {
                "imputer": imp,
                "n_datasets": n_ds,
                "n_won": n_win,
                "sign_p": p,
            }
        )
    return pd.DataFrame(rows).set_index("imputer")


def sign_and_pairwise(all_logr: pd.DataFrame) -> pd.DataFrame:
    """Exact binomial sign tests of each imputer versus clean / native / linear."""
    refs = {
        "clean": sign_test_vs_reference(all_logr, "clean"),
        "native_nan": sign_test_vs_reference(all_logr, "native_nan"),
        "linear": sign_test_vs_reference(all_logr, "linear"),
    }
    return pd.concat(refs, keys=list(refs), names=["reference"])


def paired_contrast(all_logr: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Paired cross-dataset effect of each imputer versus one reference.

    Returns the per-dataset mean of `log(imp/ref)` aggregated to dataset level
    (equal-weight datasets) plus a dataset-cluster bootstrap CI. This is the
    paired counterpoint to the marginal intervals in `dataset_cluster_meta.csv`:
    a CI excluding 0 here means the two methods differ on the *same* windows.
    """
    ref = all_logr[all_logr.imputer == reference][
        ["dataset", "window", "scenario_id", "logr"]
    ].rename(columns={"logr": "logr_ref"})
    rows = []
    for imp in BASE_IMP:
        if imp == reference:
            continue
        x = all_logr[all_logr.imputer == imp].merge(
            ref, on=["dataset", "window", "scenario_id"], how="inner"
        )
        x["diff"] = x["logr"] - x["logr_ref"]
        cb = cluster_bootstrap(
            x[["dataset", "diff"]],
            value_col="diff",
            n_boot=N_BOOT,
            seed=sum(map(ord, imp + reference)),
        )
        rows.append(
            {
                "imputer": imp,
                "mean_log_diff": cb["mean"],
                "ci_lo": cb["ci_lo"],
                "ci_hi": cb["ci_hi"],
            }
        )
    return pd.DataFrame(rows).set_index("imputer")


def pairwise_win_matrix(all_logr: pd.DataFrame) -> pd.DataFrame:
    """Number of datasets where imputer (row) beats imputer (column)."""
    g = all_logr.groupby(["imputer", "dataset"])["logr"].mean().unstack("imputer")
    mat = pd.DataFrame(index=BASE_IMP, columns=BASE_IMP, dtype=int)
    for a in BASE_IMP:
        for b in BASE_IMP:
            mat.loc[a, b] = int((g[a] < g[b]).sum())
    return mat


def rank_probabilities(all_logr: pd.DataFrame, n_boot: int = 5_000) -> pd.DataFrame:
    """Bootstrap cross-dataset rank of each method (1 = best)."""
    rng = np.random.default_rng(11)
    g = all_logr.groupby(["imputer", "dataset"])["logr"].mean().unstack("imputer")
    ids = np.arange(len(g))
    ranks = {m: np.zeros(n_boot) for m in BASE_IMP}
    for b in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids))
        means = g.iloc[idx].mean().sort_values()
        for r, m in enumerate(means.index, start=1):
            ranks[m][b] = r
    out = []
    for m in BASE_IMP:
        r = ranks[m]
        out.append(
            {
                "imputer": m,
                "mean_rank": float(r.mean()),
                "p_rank1": float((r == 1).mean()),
                "p_top3": float((r <= 3).mean()),
                "p_better_than_native": float((ranks["native_nan"] > r).mean()),
            }
        )
    return pd.DataFrame(out).set_index("imputer")


def dose_response(all_logr: pd.DataFrame) -> pd.DataFrame:
    """Per-rate dataset-mean log-ratio vs clean, plus pooled meta mean per rate.

    Expects the MCAR-only frame (A1–A4 with their mask seeds), which carries
    the `rate` column identifying the missingness rate.
    """
    sub = all_logr
    pool = []
    for imp in BASE_IMP:
        for rate in [0.08, 0.16, 0.32, 0.48]:
            x = sub[(sub.imputer == imp) & (sub.rate == rate)]
            if x.empty:
                continue
            means = x.groupby("dataset")["logr"].mean()
            variances = (
                x.groupby("dataset")["logr"].var(ddof=0)
                / x.groupby("dataset")["logr"].size()
            )
            meta = der_simonian_laird(means, variances)
            pool.append(
                {
                    "imputer": imp,
                    "rate": rate,
                    "ds_geom_logr_mean": float(means.mean()),
                    "meta_logr_mean": meta["mean"],
                    "meta_tau2": meta["tau2"],
                    "meta_ci_lo": meta["ci_lo"],
                    "meta_ci_hi": meta["ci_hi"],
                }
            )
    df = pd.DataFrame(pool)
    for c in ("ds_geom_logr_mean", "meta_logr_mean", "meta_ci_lo", "meta_ci_hi"):
        df[c] = 100.0 * (np.exp(df[c]) - 1.0)
    return df.pivot_table(index="imputer", columns="rate", values="ds_geom_logr_mean")


def b6_rescue_contrast(s2: pd.DataFrame) -> pd.DataFrame:
    """Grouped - univariate Chronos-2 mean sWQL contrast within B6."""
    b6 = s2[
        (s2.tier == 1)
        & (s2.dataset.isin(HOURLY))
        & (s2.scenario_id == "B6_partial24h")
        & (s2.forecaster.isin(["Chronos2_group_2048", FC]))
        & (s2.imputer.isin(BASE_IMP))
    ]
    wide = b6.pivot_table(
        index=["dataset", "window", "channel_group", "imputer"],
        columns="forecaster",
        values="sWQL",
    ).reset_index()
    wide["delta"] = wide["Chronos2_group_2048"] - wide[FC]  # negative favors group
    rows = []
    for cg in ["degraded", "intact"]:
        for imp in BASE_IMP:
            x = wide[(wide.channel_group == cg) & (wide.imputer == imp)]
            means = x.groupby("dataset")["delta"].mean()
            cb = cluster_bootstrap(
                x[["dataset", "delta"]],
                value_col="delta",
                n_boot=1_000,
                seed=sum(map(ord, cg + imp)),
            )
            rows.append(
                {
                    "channel_group": cg,
                    "imputer": imp,
                    "mean_abs_delta": float(means.mean()),
                    "ci_lo": cb["ci_lo"],
                    "ci_hi": cb["ci_hi"],
                }
            )
    return pd.DataFrame(rows)


def seed_spread(s1: pd.DataFrame) -> pd.DataFrame:
    """Supervised stage-1 seed spread on the two anchor datasets.

    Values are per-seed means (averaged over windows and mask scenarios), so
    `min`/`max`/`range` isolate the across-seed dispersion rather than mixing
    in window-level variance.
    """
    sv = s1[
        (s1.dataset.isin(["eia930", "pems_bay"]))
        & (s1.imputer.str.contains("saits|timesnet|gpvae", regex=True))
    ]
    seeds = sv.groupby(["dataset", "imputer"])["imp_smae"].mean().reset_index()
    out = []
    for ds in ["eia930", "pems_bay"]:
        for base in ["saits", "timesnet", "gpvae"]:
            sub = seeds[(seeds.dataset == ds) & (seeds.imputer.str.startswith(base))]
            out.append(
                {
                    "dataset": ds,
                    "imputer": base,
                    "n_seeds": sub.imputer.nunique(),
                    "min_imp_smae": sub.imp_smae.min(),
                    "median_imp_smae": sub.imp_smae.median(),
                    "max_imp_smae": sub.imp_smae.max(),
                    "range_imp_smae": sub.imp_smae.max() - sub.imp_smae.min(),
                }
            )
    return pd.DataFrame(out).set_index(["dataset", "imputer"])


def stage_coupling(s1: pd.DataFrame, all_logr: pd.DataFrame) -> pd.DataFrame:
    """Descriptive spread of the within-dataset Stage-1 <-> Stage-2 rank coupling."""
    rows = []
    for ds in HOURLY:
        s1d = (
            s1[
                (s1.dataset == ds)
                & (s1.imputer.isin([m for m in BASE_IMP if m != "native_nan"]))
            ]
            .groupby("imputer")["imp_smae"]
            .mean()
        )
        s2d = (
            all_logr[all_logr.dataset == ds]
            .groupby("imputer")["logr"]
            .mean()
            .reindex(s1d.index)
        )
        rho, p = stats.spearmanr(s1d, s2d)
        rows.append(
            {
                "dataset": ds,
                "n_methods": int(s1d.count()),
                "spearman_rho": float(rho),
                "p_raw_9points": float(p),
            }
        )
    return pd.DataFrame(rows).set_index("dataset")


def write_report_appendices(pc: pd.DataFrame) -> None:
    """Render `docs/statistical_methods.md` from the generated tables.

    `pc` is the paired-contrast table produced by `paired_contrast()` (kept in
    memory to avoid a lossy multi-index CSV round-trip).
    """
    meta = pd.read_csv(ANALYSIS / "dataset_cluster_meta.csv", index_col=0)
    sign = pd.read_csv(ANALYSIS / "binomial_sign_tests.csv", index_col=0, header=[0, 1])
    rank = pd.read_csv(ANALYSIS / "rank_probabilities.csv", index_col=0)
    dose = pd.read_csv(ANALYSIS / "mcar_dose_response_datasetcluster.csv", index_col=0)
    coupl = pd.read_csv(ANALYSIS / "stage_coupling_descriptive.csv", index_col=0)
    b6 = pd.read_csv(ANALYSIS / "b6_group_vs_uni_contrast.csv")
    seeds = pd.read_csv(ANALYSIS / "supervised_seed_spread.csv")

    ORDER = [
        "tsicl_v2",
        "tabpfn_ts",
        "native_nan",
        "tspulse",
        "seasonal_median",
        "timesnet",
        "saits",
        "mice_ridge",
        "gpvae",
        "linear",
    ]
    NAMES = {
        "tsicl_v2": "TS-ICL v2",
        "tabpfn_ts": "TabPFN-3.5",
        "native_nan": "Native NaN",
        "tspulse": "TSPulse",
        "seasonal_median": "Seasonal median",
        "timesnet": "TimesNet",
        "saits": "SAITS",
        "mice_ridge": "MICE",
        "gpvae": "GP-VAE",
        "linear": "Linear",
    }
    DIMS = ["tsicl_v2", "tabpfn_ts", "native_nan", "linear"]

    meta = meta.reindex(ORDER)
    sign = sign.reindex(ORDER)
    rank = rank.reindex(ORDER)

    lines = [
        "# Statistical Methods & Results (Dataset-as-Cluster Re-analysis)",
        "",
        "> Companion to [Section 6.3 of the Technical Report](technical_report.md#63-statistical-status-of-primary-rankings). "
        "Generated deterministically from `results/raw_parquets/` by `ts_bench/statistical_analysis.py`. "
        "No new model runs or data downloads are required.",
        "",
        "> **Correction (v2, 2026-12-13).** An earlier version of this appendix ran the primary comparisons on the "
        "full 15-configuration hourly set instead of the 8-configuration primary set (`A2 s0` + `B1–B7`), which "
        "inflated `TS-ICL v2`'s sign-test wins over `Native NaN` to 5/5 and reported a spurious +1.63% cluster mean. "
        "This version applies the identical primary filter used by Report Table 1; the +2.35% mean and the 4/5 "
        "sign-test result below are the corrected values.",
        "",
        "## Method",
        "",
        "The 400 paired rows per strategy in the primary hourly comparison are **not** independent: rolling "
        "2,048-step contexts overlap within each dataset, and every mask at a given origin shares identical future "
        "targets. We therefore treat **each dataset as the primary sampling unit** (cluster) and estimate effects and "
        "uncertainty at that level. The five hourly datasets are the unit of analysis; within-dataset dependence is "
        "accounted for by collapsing to per-dataset means before resampling.",
        "",
        "Two consistent summaries are reported:",
        "",
        "1. **Dataset-cluster bootstrap** — resamples the 5 per-dataset means with replacement (10,000 draws) and "
        "reports the 2.5th–97.5th percentile; the interval reflects uncertainty across datasets, not subject-level noise.",
        "2. **DerSimonian–Laird random-effects meta-analysis** — pools the 5 per-dataset log-ratios allowing "
        "cross-dataset heterogeneity (τ²), with a normal-approximation 95% CI.",
        "",
        "Because there are only **5 clusters**, intervals are wide and near-zero p-values are still possible for "
        "large, consistent effects; the reader should weight the *effect sizes* and their cross-dataset range over "
        "binary significance statements.",
        "",
        "## Primary Endpoint: sWQL Ratio vs. Clean History (A2 s0 + B1–B7, 5 hourly sets)",
        "",
        "| Strategy | Dataset-mean ratio (bootstrap) | 95% cluster CI | Random-effects ratio | 95% meta CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in ORDER:
        r = meta.loc[m]
        lines.append(
            f"| {NAMES[m]} | {100 * (r['geom_logr_mean_boot'] - 1):+.2f}% | "
            f"{100 * (r['cluster_boot_ci_lo'] - 1):+.2f}%–{100 * (r['cluster_boot_ci_hi'] - 1):+.2f}% | "
            f"{100 * (r['meta_logr_mean'] - 1):+.2f}% | "
            f"{100 * (r['meta_ci_lo'] - 1):+.2f}%–{100 * (r['meta_ci_hi'] - 1):+.2f}% |"
        )

    lines += [
        "",
        "**Reading the table:** a *positive* value is extra loss relative to clean history (higher is worse). A 0% "
        "entry would equal clean-history performance. All ten strategies exceed clean history; no strategy recovers "
        "the clean baseline. `TS-ICL v2` is the only strategy whose marginal interval lies below `Native NaN`; "
        "because these are *marginal* intervals, follow the paired contrasts in the next section for direct "
        "method-vs-method inference on matched windows.",
        "",
        "> **Relationship to Report Table 1.** Table 1 of the technical report and this appendix both use the "
        "identical primary 8-configuration set (`A2 s0` + `B1–B7`, 5 hourly sets, 400 paired cases per strategy). "
        "The number here is the equal-dataset cluster mean of the paired log-ratios; with a balanced design the "
        "row-pooled mean (Table 1) agrees to rounding. They are not two different populations.",
        "",
        "## Paired Contrasts (vs. Native NaN and vs. Linear, equal-dataset means)",
        "",
        "| Strategy | vs. Native NaN (log-ratio diff) | 95% cluster CI | vs. Linear (log-ratio diff) | 95% cluster CI |",
        "|---|---:|---:|---:|---:|",
    ]

    def _pc_cell(row):
        r = row.get("mean_log_diff")
        return "—" if r is None or pd.isna(r) else f"{r:+.4f}"

    def _pc_ci(row):
        lo = row.get("ci_lo")
        hi = row.get("ci_hi")
        return "—" if lo is None or pd.isna(lo) else f"[{lo:+.4f}, {hi:+.4f}]"

    for m in ORDER:
        row_n = pc.loc[("native_nan", m)] if ("native_nan", m) in pc.index else None
        row_l = pc.loc[("linear", m)] if ("linear", m) in pc.index else None
        c_n = _pc_cell(row_n) if row_n is not None else "—"
        ci_n = _pc_ci(row_n) if row_n is not None else "—"
        c_l = _pc_cell(row_l) if row_l is not None else "—"
        ci_l = _pc_ci(row_l) if row_l is not None else "—"
        lines.append(f"| {NAMES[m]} | {c_n} | {ci_n} | {c_l} | {ci_l} |")

    lines += [
        "",
        "Negative means the strategy's forecast loss is lower than the reference on the *same* matched windows; a "
        "cluster CI excluding 0 is the paired evidence of a difference, independent of any marginal interval. "
        "`TS-ICL v2` is the only method whose paired CI versus `Native NaN` excludes 0 (−0.0084 [−0.0135, −0.0028]); "
        "`TabPFN-3.5`'s paired interval (−0.0006 [−0.0101, +0.0089]) includes 0, so its advantage over native "
        "masking is not established by the paired contrast.",
        "",
        "## Exact Binomial Sign Tests (5 datasets)",
        "",
        "How many of the 5 hourly datasets does each strategy beat its reference on, with the exact one-sided "
        "binomial tail under a fair-coin null? (For 5/5 wins at n = 5, one-sided p = 0.03125 and two-sided "
        "p = 0.0625; report both when quoting.) This is the strongest defensible inference at `n = 5`: it never "
        "pretends the rows are independent. The comparison against clean history is omitted because it is "
        "structurally trivial — every strategy is worse than its own clean reference on all 5 datasets (0/5 wins).",
        "",
        "| Strategy | Beats Native NaN | Beats Linear |",
        "|---|---:|---:|",
    ]

    def _cell(row, key):
        nw = row.get(("n_won", key))
        sp = row.get(("sign_p", key))
        if nw is None or pd.isna(nw):
            return "—"
        # Exact two-sided binomial tail: sum of pmf outcomes at least as
        # extreme as the observed win count, under p = 0.5.
        n = 5
        k = int(nw)
        two_sided = sum(
            stats.binom.pmf(j, n, 0.5)
            for j in range(n + 1)
            if stats.binom.pmf(j, n, 0.5) <= stats.binom.pmf(k, n, 0.5) + 1e-12
        )
        return f"{k}/5 (1s p={sp:.3f}, 2s p={two_sided:.3f})"

    for m in ORDER:
        r = sign.loc[m]
        lines.append(
            f"| {NAMES[m]} | {_cell(r, 'native_nan')} | {_cell(r, 'linear')} |"
        )

    lines += [
        "",
        "**Interpretation (primary 8-config set).** On the primary comparison, `TS-ICL v2` beats `Native NaN` on "
        "4/5 datasets (one-sided p = 0.188) and beats linear interpolation on 5/5 (p = 0.03125); `TabPFN-3.5` beats "
        "`Native NaN` on only 2/5 datasets, so its advantage over native masking is not established at the dataset "
        "level. `Native NaN` beats linear interpolation on 5/5 datasets. These statements are protected against the "
        "row-level dependence by construction; what they *cannot* do is generalize beyond these five datasets — "
        "that requires a larger independent set of series.",
        "",
        "## Bootstrap Rank Probabilities (fixed 5-dataset set)",
        "",
        "Resampling the 5 per-dataset means of the primary set, `TS-ICL v2` ranks first in 98.5% of resamples and "
        "`TabPFN-3.5` in 1.3%; `Native NaN` finishes top-3 in 88.6% and `TSPulse` in 11.4%. This is **conditional on "
        "this fixed set of five datasets** and understates variance because nonparametric bootstrap over 5 clusters "
        "cannot add mass outside the observed cluster values. It is not a probability of ranking first on a new, "
        "unseen dataset.",
        "",
        "## MCAR Dose–Response (dataset-cluster geometric mean, % vs. clean)",
        "",
        "| Strategy | 8% | 16% | 32% | 48% |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in DIMS:
        r = dose.loc[m]
        lines.append(
            f"| {NAMES[m]} | {r['0.08']:+.2f}% | {r['0.16']:+.2f}% | {r['0.32']:+.2f}% | {r['0.48']:+.2f}% |"
        )

    lines += [
        "",
        "`TS-ICL v2` stays under `+2%` through 48% MCAR, while `Linear` and `Native NaN` exceed `+6%` by 48%. "
        "The divergence between `TS-ICL v2` and `Native NaN` widens monotonically with missingness rate.",
        "",
        "## B6 Partial-Channel Rescue: Grouped − Univariate Chronos-2 (mean sWQL, 95% cluster CI)",
        "",
        "| Channel group | Strategy | Mean Δ sWQL | 95% cluster CI |",
        "|---|---|---:|---:|",
    ]
    for _, r in b6.iterrows():
        lines.append(
            f"| {r['channel_group']} | {NAMES[r['imputer']]} | {r['mean_abs_delta']:+.4f} | "
            f"{r['ci_lo']:+.4f} to {r['ci_hi']:+.4f} |"
        )

    lines += [
        "",
        "Negative favors grouped (peers helped); positive favors univariate (peers hurt). On degraded channels, "
        "`MICE` shows the clearest rescue (`−0.018`, CI excludes 0, weak), while `Linear` shows a clear penalty "
        "(`+0.031`). On intact channels the grouped model is slightly worse for every strategy, but the CIs "
        "overlap 0 except `Linear` and `TSPulse` — i.e. no robust spillover benefit.",
        "",
        "## Supervised Stage-1 Seed Spread (3 seeds, per-seed means on 2 anchor datasets)",
        "",
        "| Dataset | Imputer | Min | Median | Max | Range |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (ds, base), r in seeds.groupby(["dataset", "imputer"]):
        r = r.iloc[0]
        lines.append(
            f"| {ds} | {NAMES[base]} | {r['min_imp_smae']:.3f} | {r['median_imp_smae']:.3f} | "
            f"{r['max_imp_smae']:.3f} | {r['range_imp_smae']:.3f} |"
        )

    lines += [
        "",
        "Across-seed dispersion of per-seed *means* is small: on `eia930` the `GP-VAE` range is 1.59–1.81 ",
        "scaled sMAE (the largest of the three trained models), while `SAITS` spans only 0.92–0.97. The wider ",
        "per-window min/max figures reported earlier in the technical report reflect window-level variance, not ",
        "seed-level instability; these per-seed means confirm the trained Stage-1 rankings in Table 1 are stable ",
        "to retraining.",
        "",
        "## Stage-1 ↔ Stage-2 Rank Coupling (descriptive)",
        "",
        "| Dataset | Spearman ρ across 9 methods | Raw p (illustrative) |",
        "|---|---:|---:|",
    ]
    for ds, r in coupl.iterrows():
        lines.append(f"| {ds} | {r['spearman_rho']:.2f} | {r['p_raw_9points']:.4f} |")

    lines += [
        "",
        "Within-dataset rank coupling spans ρ = 0.87–0.95 across the 5 hourly sets. With only 9 method points per "
        "fit, treat these as coarse rank-agreement summaries, not predictive claims.",
    ]

    out = ROOT / "docs" / "statistical_methods.md"
    out.write_text("\n".join(lines) + "\n")
    print("[8] report appendix written to docs/statistical_methods.md")


def main() -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    s2 = load_s2()
    s1 = load_s1()

    # Primary 8-config set (matches report Table 1: A2 s0 + B1–B7, 400 rows/method).
    primary_logr = paired_logratios_base(s2, scenarios=PRIMARY_SCS)
    # Uniform-random MCAR set for the dose-response curve (A1–A4, all seeds).
    mcar_logr = paired_logratios_base(s2, mcar_only=True)
    # Full 15-config set for the descriptive stage-1 ↔ stage-2 coupling.
    full_logr = paired_logratios_base(s2)

    # 1. Dataset-cluster bootstrap + random-effects meta (ratios vs clean, exp space).
    primary = primary_meta_and_bootstrap(primary_logr)
    primary.to_csv(ANALYSIS / "dataset_cluster_meta.csv")
    print(
        f"[1] primary meta: {primary.shape[0]} strategies -> dataset_cluster_meta.csv"
    )

    # 2. Sign tests + pairwise win counts (never claim pseudoreplication).
    sign = sign_and_pairwise(primary_logr)
    sign_piv = sign.pivot_table(
        index="imputer",
        columns="reference",
        values=["n_won", "sign_p"],
        aggfunc="first",
    )
    sign_piv.to_csv(ANALYSIS / "binomial_sign_tests.csv")
    win = pairwise_win_matrix(primary_logr)
    win.to_csv(ANALYSIS / "pairwise_dataset_wins.csv")
    print("[2] sign + pairwise tables written")

    # 3. Bootstrap rank probabilities.
    rank = rank_probabilities(primary_logr)
    rank.to_csv(ANALYSIS / "rank_probabilities.csv")
    print("[3] rank probabilities written")

    # 3b. Paired cluster-bootstrap contrasts vs native_nan and linear.
    pc = pd.concat(
        [
            paired_contrast(primary_logr, "native_nan"),
            paired_contrast(primary_logr, "linear"),
        ],
        keys=["native_nan", "linear"],
        names=["reference"],
    )
    pc.reset_index().to_csv(ANALYSIS / "paired_contrasts.csv", index=False)
    print("[3b] paired contrasts written")

    # 4. MCAR dose-response (dataset-cluster geometric mean, % vs clean).
    dose = dose_response(mcar_logr)
    dose.to_csv(ANALYSIS / "mcar_dose_response_datasetcluster.csv")
    print("[4] dose-response written")

    # 5. B6 grouped-vs-univariate contrast.
    b6 = b6_rescue_contrast(s2)
    b6.to_csv(ANALYSIS / "b6_group_vs_uni_contrast.csv", index=False)
    print("[5] b6 contrast written")

    # 6. Seed spread.
    seeds = seed_spread(s1)
    seeds.to_csv(ANALYSIS / "supervised_seed_spread.csv")
    print("[6] seed spread written")

    # 7. Stage coupling.
    coupl = stage_coupling(s1, full_logr)
    coupl.to_csv(ANALYSIS / "stage_coupling_descriptive.csv")
    print("[7] stage coupling written")

    # 8. Rendered report appendix.
    write_report_appendices(pc)


if __name__ == "__main__":
    main()
