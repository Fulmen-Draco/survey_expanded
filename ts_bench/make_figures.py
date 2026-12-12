"""Render the v3.1 visual report from the archived metrics. No model downloads."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
FILES = """primary_forest mechanisms_split mcar_dose_response dataset_heatmap calibration_and_rq5b
stage1_stage2_coupling latency_pareto horizon_decay window_tail_risk peak_mnar_bias
stage1_failure_profile forecaster_sensitivity partial_channel_rescue seed_stability
train_vs_inf_time forecaster_flops_speed decision_regime_map""".split()
INK, GREY, BLUE, TEAL, RUST, GRID = (
    "#132c42",
    "#496278",
    "#2855b5",
    "#00766c",
    "#ac441b",
    "#dce4ea",
)
mpl.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": INK,
        "axes.labelcolor": GREY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "v31",
        "savefig.dpi": 220,
    }
)
NAMES = dict(
    tsicl_v2="TS-ICL v2",
    tabpfn_ts="TabPFN-3.5",
    native_nan="Native NaN",
    tspulse="TSPulse",
    seasonal_median="Seasonal median",
    timesnet="TimesNet",
    saits="SAITS",
    mice_ridge="MICE",
    gpvae="GP-VAE",
    linear="Linear",
)
ALL = list(NAMES)
IMPS = [m for m in ALL if m != "native_nan"]
SETS = ["eia930", "entsoe", "bdg2_clean", "era5_hydro", "nyc_tlc"]
DS = ["EIA-930", "ENTSO-E", "BDG2 clean", "Weather", "NYC taxis"]
COL = dict(tsicl_v2=BLUE, native_nan=TEAL, linear=RUST, tabpfn_ts="#7342a2")
FC = "Chronos2_uni_2048"


def csv(name):
    return pd.read_csv(ROOT / "results/analysis" / f"{name}.csv", index_col=0)


def raw(stage):
    files = sorted((ROOT / "results/raw_parquets" / stage).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def page(n, title, note, rows=1, cols=1, h=5.8, **kwargs):
    fig, ax = plt.subplots(rows, cols, figsize=(10, h), **kwargs)
    fig.subplots_adjust(
        left=0.2, right=0.965, bottom=0.68 / h, top=1 - 1.3 / h, wspace=0.18, hspace=0.5
    )
    fig.text(
        0.035,
        1 - 0.28 / h,
        f"CAUSAL FORECASTING     /     {n:02d}     +     V3.1",
        color=TEAL,
        fontsize=9,
        weight="bold",
    )
    fig.text(0.035, 1 - 0.66 / h, title, fontsize=18, weight="bold")
    fig.text(0.035, 1 - 0.96 / h, note, color=GREY, fontsize=10.6)
    return fig, ax


def save(n, fig):
    for ext in ["png", "svg"]:
        fig.savefig(
            OUT / f"fig{n:02d}_{FILES[n - 1]}.{ext}",
            metadata={"Date": None} if ext == "svg" else {},
        )
    svg = OUT / f"fig{n:02d}_{FILES[n - 1]}.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def labels(ax, keys):
    ax.set_yticks(range(len(keys)), [NAMES.get(x, x) for x in keys])
    ax.set_ylim(len(keys) - 0.45, -0.55)
    ax.grid(axis="x", color=GRID)


def heat(ax, df, limit, fmt=".1f", div=False):
    colors = (
        ["#01665e", "#f5f8fa", "#b3441b"] if div else ["#f4f8fb", "#a5c8e7", "#17478a"]
    )
    cmap = LinearSegmentedColormap.from_list("scores", colors)
    cmap.set_bad("#e7ebee")
    ax.imshow(df, cmap=cmap, aspect="auto", vmin=-limit if div else 0, vmax=limit)
    ax.set_yticks(range(len(df)), [NAMES.get(x, x) for x in df.index])
    ax.set_xticks(range(len(df.columns)), df.columns)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=10)
    for i, row in enumerate(df.to_numpy()):
        for j, v in enumerate(row):
            ax.text(
                j,
                i,
                "–"
                if np.isnan(v)
                else format(v, fmt).replace("-0.0", "0.0")
                if fmt == ".1f"
                else format(v, fmt),
                va="center",
                ha="center",
                fontsize=10.5,
                color="white" if abs(v) > limit * 0.70 else INK,
            )


def lines(ax, x, df):
    for m, mk in zip(
        ["tsicl_v2", "tabpfn_ts", "native_nan", "linear"], ["o", "s", "D", "^"]
    ):
        ax.plot(x, df[m], marker=mk, color=COL[m], lw=2, ms=6, label=NAMES[m])
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)


def main():
    s1 = raw("stage1_metrics")
    s2 = raw("stage2_metrics")
    base = s2[
        ~s2.forecaster.isin(["AutoETS", "SeasonalNaive"])
        & (s2.channel_group == "all")
        & (s2.tier == 1)
    ]
    clean = base[base.imputer == "clean"][
        ["dataset", "window", "forecaster", "sWQL"]
    ].rename(columns={"sWQL": "ref"})
    pairs = base[base.imputer.isin(ALL)].merge(
        clean, on=["dataset", "window", "forecaster"], validate="many_to_one"
    )
    hourly = pairs[(pairs.forecaster == FC) & pairs.dataset.isin(SETS)].copy()
    hourly["ratio"] = hourly.sWQL / hourly.ref
    mech = csv("rq1_mechanisms")
    primary = hourly[hourly.scenario_id.isin(mech.index)]
    p = csv("primary_endpoint_hourly").loc[ALL]
    eff = csv("efficiency_metrics").set_index("model")
    per = csv("per_dataset_primary_swql_ratio").loc[SETS, ALL]
    assert len(primary) == 4000 and np.allclose(
        np.exp(np.log(per).mean()), p.geom_sWQL_ratio
    )
    fig, a = page(
        1,
        "How much forecast error does each method add?",
        "Chronos-2   /   16% missing   /   Dots: five-dataset average. Lines: range across the five hourly datasets.",
    )
    labels(a, ALL)
    a.axvline(0, color=INK, lw=1)
    for i, m in enumerate(ALL):
        x = 100 * (per[m] - 1)
        v = 100 * (p.loc[m, "geom_sWQL_ratio"] - 1)
        a.plot([x.min(), x.max()], [i, i], lw=3, color="#b8cbd9")
        a.scatter(v, i, s=75, color=COL.get(m, GREY), zorder=3)
        a.text(27, i, f"{v:.2f}%", ha="right", va="center", weight="bold")
    a.set(
        xlim=(-0.3, 27.5),
        xticks=range(0, 26, 5),
        xlabel="Increase in sWQL over clean history (%)   ·   lower is better",
    )
    save(1, fig)

    fig, ax = page(
        2,
        "The last 48 hours matter more than scattered gaps",
        "Same 16% missing budget. Left: random gaps. Right: final 48 hours missing plus random gaps. Note different scales.",
        cols=2,
        sharey=True,
    )
    labels(ax[0], ALL)
    for a, k, t in zip(
        ax, ["A2_mcar16_s0", "B4_bound48h"], ["Random gaps", "Gap at forecast origin"]
    ):
        v = (mech.loc[k, ALL] - 1) * 100
        a.barh(range(10), v, color=[COL.get(m, "#9fb6c7") for m in ALL], height=0.56)
        for i, z in enumerate(v):
            a.text(z + v.max() * 0.025, i, f"{z:.1f}%", va="center", fontsize=10)
        a.set_xlim(0, v.max() * 1.31)
        a.set_title(t, loc="left", fontsize=11, weight="bold")
        a.set_xlabel("Extra sWQL vs clean (%)")
        a.grid(axis="x", color=GRID)
    save(2, fig)

    fig, a = page(
        3,
        "Random gaps: the largest separation is at 48%",
        "Hourly Chronos-2   /   Points show geometric means. Whiskers span three masks at 16% and 48% only.",
    )
    fig.subplots_adjust(left=0.12, bottom=0.21)
    mcar = csv("rq1_mcar_dose_response")
    x = mcar.index * 100
    lines(a, x, (mcar - 1) * 100)
    a.set(
        xticks=x, xticklabels=[f"{z:.0f}%" for z in x], ylabel="Extra sWQL vs clean (%)"
    )
    seed = (
        hourly[hourly.family == "mcar"]
        .groupby(["rate", "scenario_id", "imputer"])
        .ratio.agg(lambda v: 100 * (np.exp(np.log(v).mean()) - 1))
        .unstack()
    )
    for r in [0.16, 0.48]:
        for m, c in COL.items():
            v = seed.loc[r, m]
            a.vlines(r * 100, v.min(), v.max(), color=c, lw=1.6)
            a.plot([r * 100] * 2, [v.min(), v.max()], "_", color=c)
    save(3, fig)

    natural = csv("tier2_natural_vs_linear").loc[
        ["bdg2_dirty", "beijing_aq", "metr_la", "noaa_buoys"]
    ]
    fig, ax = page(
        4,
        "The ranking changes across datasets",
        "Chronos-2   /   Percent change in sWQL. Negative is better. Each panel has a different reference.",
        cols=2,
        sharey=True,
        h=6.6,
        width_ratios=[6, 4],
        gridspec_kw={"wspace": 0.06},
    )
    t = csv("per_dataset_primary_swql_ratio").loc[SETS + ["pems_bay"], ALL].T
    t.columns = ["EIA", "EU", "BDG2", "Weather", "NYC", "Bay"]
    u = natural.loc[:, ALL].T
    u.columns = ["BDG2", "Beijing", "LA", "NOAA"]
    fig.subplots_adjust(top=0.71)
    heat(ax[0], 100 * (t - 1), 25)
    heat(ax[1], 100 * (u - 1), 6, div=True)
    for a, title in zip(ax, ["Controlled vs clean (%)", "Natural vs linear (%)"]):
        a.set_title(title, fontsize=12, weight="bold", pad=12)
    ax[1].tick_params(labelleft=False)
    fig.text(
        0.2,
        0.045,
        "Bay and LA: 5-minute traffic. Other datasets: hourly. Darker blue or orange = more loss; teal = gain.",
        fontsize=10,
        color=GREY,
    )
    save(4, fig)

    fig, ax = page(
        5,
        "Narrower intervals often covered fewer outcomes",
        "Left: hourly change vs clean. Right: TS-ICL v2 with Chronos-2, single fill vs ten quantile paths.",
        cols=2,
        h=5.4,
    )
    fig.subplots_adjust(left=0.10, wspace=0.36, bottom=0.22)
    a, b = ax
    a.axhline(0, color=GRID)
    a.axvline(0, color=GRID)
    for m, r in p.iterrows():
        xy = (100 * (r.geom_Width80_ratio - 1), 100 * r.mean_dPICP80)
        a.scatter(*xy, color=COL.get(m, GREY), s=60)
        if m in COL:
            a.annotate(
                NAMES[m],
                xy,
                xytext=(
                    -8 if m == "linear" else 7,
                    -13 if m in ("native_nan", "tsicl_v2") else 5,
                ),
                textcoords="offset points",
                ha="right" if m == "linear" else "left",
                fontsize=10,
            )
    a.set(
        xlim=(-7, 17),
        ylim=(-4, 1.3),
        xlabel="Width change (%)",
        ylabel="Coverage change (percentage points)",
    )
    r = csv("rq5b_multiple_imputation")
    b.axhline(80, color=GREY, ls="--")
    b.text(0.05, 81, "80% target", color=GREY)
    for ds, name, c in zip(
        ["eia930", "era5_hydro", "beijing_aq"],
        ["EIA", "Weather", "Beijing"],
        [BLUE, TEAL, RUST],
    ):
        g = r.loc[ds]
        v = (
            g[(g.forecaster.str.startswith(FC)) & g.imputer.str.startswith("tsicl")]
            .sort_values("forecaster")
            .PICP80.values
            * 100
        )
        b.plot([0, 1], v, "o-", lw=2, color=c)
        b.text(-0.06, v[0], name, ha="right", va="center", fontsize=10)
        b.text(1.06, v[1], f"{v[1]:.1f}%", va="center")
    b.set(
        xlim=(-0.55, 1.55),
        ylim=(65, 84),
        xticks=[0, 1],
        xticklabels=["Single", "10 paths"],
        ylabel="Observed coverage (%)",
    )
    save(5, fig)

    fig, axes = page(
        6,
        "Better reconstruction usually came with better forecasts",
        "Each point is one imputer. Spearman ρ compares their ranks within a dataset across all 15 configurations.",
        2,
        3,
        h=7.5,
    )
    fig.subplots_adjust(left=0.1, wspace=0.33, bottom=0.12, hspace=0.48)
    for a, ds, name in zip(axes.flat, SETS, DS):
        x = s1[s1.dataset == ds].groupby("imputer").imp_smae.mean().loc[IMPS]
        y = (
            hourly[hourly.dataset == ds]
            .groupby("imputer")
            .ratio.agg(lambda v: 100 * (np.exp(np.log(v).mean()) - 1))
            .loc[IMPS]
        )
        a.scatter(x, y, s=50, c=[COL.get(m, GREY) for m in IMPS])
        a.set_title(
            f"{name}   ρ {spearmanr(x, y).statistic:.2f}",
            fontsize=11,
            loc="left",
            weight="bold",
        )
        a.grid(color=GRID)
    a = axes.flat[-1]
    a.axis("off")
    for i, m in enumerate(["tsicl_v2", "tabpfn_ts", "linear", "other"]):
        a.text(
            0.1,
            0.85 - i * 0.21,
            "●  " + NAMES.get(m, "Other imputers"),
            color=COL.get(m, GREY),
            transform=a.transAxes,
        )
    fig.supxlabel("Scaled imputation MAE", fontsize=11, y=0.03)
    fig.supylabel("Extra sWQL vs clean (%)", fontsize=11, x=0.015)
    save(6, fig)

    fig, a = page(
        7,
        "What does extra imputation time buy?",
        "Warm inference on 30 channels. The step line shows the lowest hourly loss available at each latency budget.",
        h=6,
    )
    fig.subplots_adjust(left=0.11, bottom=0.16)
    best = np.inf
    front = []
    offsets = [
        (-4, 12),
        (-10, -20),
        (7, 6),
        (8, 7),
        (7, -16),
        (8, 5),
        (7, 6),
        (12, -6),
        (-12, 15),
    ]
    for (m, row), offset in zip(
        eff.loc[IMPS].sort_values("latency_ms_per_ctx").iterrows(), offsets
    ):
        x = row.latency_ms_per_ctx
        y = 100 * (p.loc[m, "geom_sWQL_ratio"] - 1)
        if y < best:
            front.append((x, y))
            best = y
        a.scatter(
            x,
            y,
            s=60 + row.peak_vram_mb * 0.055,
            marker="s" if row.hardware == "CPU" else "o",
            color=COL.get(m, GREY),
            zorder=3,
        )
        a.annotate(
            NAMES[m],
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha="right" if m == "tabpfn_ts" else "left",
            fontsize=10,
        )
    a.step(*zip(*front), where="post", color="#92aabb", lw=1.6)
    a.axhline(100 * (p.loc["native_nan", "geom_sWQL_ratio"] - 1), ls=":", color=TEAL)
    a.text(2.7, 3.5, "Native NaN · no fill", color=TEAL)
    a.set(
        xscale="log",
        xlim=(2, 15000),
        ylim=(1, 14),
        xlabel="Milliseconds per context (log scale)   ·   squares: CPU   /   circles: L40S, larger for more memory",
        ylabel="Extra sWQL vs clean (%)",
    )
    a.grid(axis="y", color=GRID)
    save(7, fig)

    fig, a = page(
        8,
        "The first day is the most sensitive to gaps",
        "Hourly Chronos-2   /   Forecast loss relative to clean history, across all 15 configurations.",
    )
    fig.subplots_adjust(left=0.12, bottom=0.21)
    lines(a, range(3), 100 * (csv("horizon_slice_breakdown").T - 1))
    a.set(
        xticks=range(3),
        xticklabels=["Hours 1–24", "Hours 25–96", "Hours 97–192"],
        ylabel="Extra sWQL vs clean (%)",
    )
    save(8, fig)

    fig, a = page(
        9,
        "The median hides some large forecast errors",
        "Hourly primary comparison   /   Each line spans the 5th to 95th percentiles. Dots mark medians.",
    )
    labels(a, ALL)
    a.axvline(1, color=INK, ls=":")
    for i, m in enumerate(ALL):
        lo, mid, hi = primary[primary.imputer == m].ratio.quantile([0.05, 0.5, 0.95])
        a.plot([lo, hi], [i, i], lw=3, color="#a8bdcd")
        a.scatter(mid, i, color=COL.get(m, GREY), s=64, zorder=3)
        a.annotate(f"{hi:.2f}×", (hi, i), xytext=(7, -4), textcoords="offset points")
    a.margins(x=0.13)
    a.set_xlabel("sWQL divided by clean sWQL   ·   400 paired cases per method")
    save(9, fig)

    s = csv("stage1_imputation_summary")
    fig, ax = page(
        10,
        "Both stages tend to underestimate high values",
        "Peak-weighted gaps   /   Signed error in seasonal units. Zero means no average bias.",
        cols=2,
        sharey=True,
    )
    labels(ax[0], IMPS)
    for a, v, title in zip(
        ax,
        [s.peak_imp_bias, csv("b7_peak_mnar_bias").peak_bias],
        ["Masked peaks in history", "High forecast targets"],
    ):
        v = v.loc[IMPS]
        a.barh(range(9), v, height=0.48, color=[COL.get(m, "#9fb6c7") for m in IMPS])
        a.set_xlim(-2.45, 0)
        a.grid(axis="x", color=GRID)
        a.set_title(title, fontsize=11, weight="bold")
        for i, z in enumerate(v):
            a.text(z - 0.06, i, f"{z:.2f}", ha="right", va="center", fontsize=10)
    save(10, fig)
    fig, a = page(
        11,
        "Where do the imputers make their largest errors?",
        "Hourly reconstruction only   /   Scaled error, lower is better. The last two columns use specific masks.",
    )
    fig.subplots_adjust(top=0.72)
    v = s[["imp_smae", "imp_srmse", "peak_imp_smae", "bound_imp_smae"]].copy()
    v.columns = ["Overall MAE", "Overall RMSE", "Peak MAE", "Last 48 h MAE"]
    heat(a, v, 2.7, ".2f")
    save(11, fig)
    fig, a = page(
        12,
        "Sensitivity depends on the forecasting model",
        "Hourly sWQL change (%) vs each model’s own clean score. This measures sensitivity, not absolute accuracy.",
        h=6.5,
    )
    fig.subplots_adjust(top=0.72)
    v = (
        csv("rq4a_forecaster_sensitivity")
        .loc[
            [
                "Chronos2_uni_512",
                FC,
                "Chronos2_group_2048",
                "TimesFM_2048",
                "PatchTST",
                "iTransformer",
            ],
            ALL,
        ]
        .T
    )
    v.columns = [
        "Chronos\n512",
        "Chronos\n2,048",
        "Group\n2,048",
        "TimesFM\n2,048",
        "PatchTST\n512",
        "iTransformer\n512",
    ]
    heat(a, 100 * (v - 1), 11, div=True)
    fig.text(
        0.2,
        0.04,
        "Dash: raw gaps were tested only with Chronos-2. Each column uses all 15 configurations.",
        fontsize=10,
    )
    save(12, fig)
    fig, ax = page(
        13,
        "Using peer channels can help or hurt",
        "Partial outages   /   Mean sWQL change from univariate to grouped Chronos-2. Left of zero favors grouping.",
        cols=2,
        sharey=True,
    )
    labels(ax[0], ALL)
    for a, k in zip(ax, ["degraded", "intact"]):
        g = csv("rq4b_partial_channel_rescue").loc[k].set_index("imputer").loc[ALL]
        v = 100 * (g.Chronos2_group_2048 / g[FC] - 1)
        a.axvline(0, color=INK, lw=1)
        a.barh(range(10), v, color=np.where(v < 0, TEAL, RUST), height=0.45)
        a.set(xlim=(-2.5, 3.6), xlabel="Change in mean loss (%)")
        a.set_title(k.title() + " channels", fontsize=12)
        a.grid(axis="x", color=GRID)
    save(13, fig)
    fig, ax = page(
        14,
        "How much changes with the training seed?",
        "Each dot is a separate training run. Forecast ratios use the same dataset and seed for both histories.",
        2,
        2,
        h=7.2,
        sharey="row",
    )
    fig.subplots_adjust(top=0.77, hspace=0.76, wspace=0.28, bottom=0.16)
    for j, ds in enumerate(["eia930", "pems_bay"]):
        a, b = ax[:, j]
        labels(a, ["saits", "timesnet", "gpvae"])
        labels(b, ["PatchTST", "iTransformer"])
        a.set_title(["EIA-930", "PeMS-BAY"][j], weight="bold", loc="left")
        a.set_xlabel("Mean imputation sMAE")
        b.set_xlabel("Extra sWQL vs clean (%)")
        for i, seed in enumerate([2026, 2027, 2028]):
            suffix = f"_s{seed}" if i else ""
            color = [BLUE, TEAL, RUST][i]
            x = s1[s1.dataset == ds].groupby("imputer").imp_smae.mean()
            y = pairs[(pairs.dataset == ds) & pairs.imputer.isin(IMPS)]
            z = np.log(y.sWQL / y.ref).groupby(y.forecaster).mean()
            a.scatter(
                [x[k + suffix] for k in ["saits", "timesnet", "gpvae"]],
                np.arange(3) + 0.18 * (i - 1),
                color=color,
                s=48,
                label=seed,
            )
            b.scatter(
                [100 * np.expm1(z[k + suffix]) for k in ["PatchTST", "iTransformer"]],
                np.arange(2) + 0.18 * (i - 1),
                color=color,
                s=48,
            )
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    save(14, fig)

    fig, a = page(
        15,
        "Training dominates the time for three learned imputers",
        "Stage 1   /   Sum of recorded seconds across ten datasets, main seed only. Parallel jobs can overlap.",
    )
    v = eff.loc[IMPS, ["full_bench_train_s", "full_bench_inf_s"]]
    v = v.loc[v.sum(axis=1).sort_values().index]
    labels(a, v.index)
    frac = 100 * v.iloc[:, 0] / v.sum(axis=1)
    a.barh(range(9), 100, color="#dce7f2", height=0.61)
    a.barh(range(9), frac, color=BLUE, height=0.61)
    for i, (tr, inf) in enumerate(v.values):
        a.text(103, i, f"{tr:,.0f}  /  {inf:,.1f} s", va="center", fontsize=10)
    a.set(
        xlim=(0, 134),
        xticks=range(0, 101, 25),
        xlabel="Share of time (%)   ·   blue: training   /   light: inference",
    )
    save(15, fig)
    fig, ax = page(
        16,
        "Fewer operations do not always mean lower latency",
        "L40S forecast profile   /   30 series, 192 steps ahead. Dots use log scales; labels show measured values.",
        cols=3,
        sharey=True,
        h=5,
    )
    v = eff[
        eff.gflops_per_ctx.notna()
        & eff.index.str.startswith(("chronos", "itrans", "patch", "timesfm"))
    ].sort_values("latency_ms_per_ctx")
    labels(
        ax[0],
        [
            "Chronos 512",
            "iTransformer",
            "Group 2,048",
            "Chronos 2,048",
            "PatchTST",
            "TimesFM",
        ],
    )
    for a, k, t in zip(
        ax,
        ["latency_ms_per_ctx", "gflops_per_ctx", "peak_vram_mb"],
        ["Latency · ms", "GFLOPs", "GPU memory · MiB"],
    ):
        a.set_xscale("log")
        a.grid(axis="x", color=GRID)
        a.set_title(t, fontsize=11, weight="bold")
        a.set_xticks([])
        a.tick_params(which="minor", length=0)
        x = v[k]
        a.set_xlim(x.min() * 0.8, x.max() * (x.max() / x.min()) ** 0.55)
        for i, z in enumerate(x):
            a.plot([x.min() * 0.8, z], [i, i], color=GRID, lw=2)
            a.scatter(z, i, color=BLUE, s=55, zorder=3)
            a.annotate(
                f"{z:,.2f}".rstrip("0").rstrip("."),
                (z, i),
                xytext=(6, -4),
                textcoords="offset points",
                fontsize=10,
            )
    save(16, fig)
    fig, a = page(
        17,
        "When did an explicit fill beat native masking?",
        "Chronos-2   /   Best explicit method in each observed setting, compared with passing gaps directly.",
        h=8,
    )
    fig.subplots_adjust(left=0.235, right=0.72, bottom=0.13, top=0.8)
    v = pd.concat(
        [
            mcar,
            mech.drop("A2_mcar16_s0").sort_index(),
            csv("tier1_pems_bay_5min").geom_sWQL_ratio.to_frame().T,
            natural,
        ]
    )[ALL]
    keys = ["Random " + str(x) + "%" for x in [8, 16, 32, 48]] + [
        "6 h blocks",
        "24 h blocks",
        "168 h blocks",
        "Last 48 h",
        "Shared outage",
        "Half the channels",
        "Peak-weighted",
        "PeMS-BAY",
        "BDG2 dirty",
        "Beijing",
        "METR-LA",
        "NOAA buoys",
    ]
    labels(a, keys)
    a.axvline(0, color=INK, lw=1)
    for i, (_, row) in enumerate(v.iterrows()):
        k = row[IMPS].idxmin()
        z = 100 * (1 - row[k] / row.native_nan)
        a.barh(i, z, height=0.51, color=TEAL if z > 0 else RUST)
        a.text(
            1.04,
            i,
            f"{z:+.2f}%",
            transform=a.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=10,
            weight="bold",
        )
        a.text(
            1.22,
            i,
            NAMES[k],
            transform=a.get_yaxis_transform(),
            va="center",
            fontsize=10,
        )
    for y in [3.5, 10.5, 11.5]:
        a.axhline(y, color=GRID)
    a.set(xlim=(-1.5, 6), xlabel="Gain vs Native NaN (%)   ·   right favors filling")
    fig.text(
        0.04,
        0.025,
        "Selected on these results, not a validated rule. The last four rows use natural gaps.",
        color=GREY,
        fontsize=10,
    )
    save(17, fig)


if __name__ == "__main__":
    main()
