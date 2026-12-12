"""Stage 2 Statistical Forecasters (v3.1):
  - SeasonalNaive: clean-context reference floor ONLY (computed once per dataset x window)
  - AutoETS (hourly, m=24) / MSTL(288) + AutoETS (5-min) across clean + all 9 imputers
Outputs exact 9 quantiles [0.1..0.9] via statsforecast level=[20, 40, 60, 80].
"""
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, AutoETS, MSTL

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ts_bench.config import (
    DATASETS, H, QUANTILES, compute_splits, TIER1_SCENARIOS, TIER2_SCENARIOS,
)
from ts_bench.metrics import compute_seasonal_scales, eval_stage2_forecast

LEVELS = [20, 40, 60, 80]


def _extract_quantiles(fcst: pd.DataFrame, model_col: str, uids: List[str], h: int) -> np.ndarray:
    """Convert statsforecast wide prediction interval columns to (H, C, 9) array for QUANTILES."""
    C = len(uids)
    out = np.zeros((h, C, 9), dtype=np.float32)
    q_cols = [
        f"{model_col}-lo-80", f"{model_col}-lo-60", f"{model_col}-lo-40", f"{model_col}-lo-20",
        model_col,
        f"{model_col}-hi-20", f"{model_col}-hi-40", f"{model_col}-hi-60", f"{model_col}-hi-80",
    ]
    grouped = {uid: g.sort_values("ds") for uid, g in fcst.groupby("unique_id")}
    for c, uid in enumerate(uids):
        g = grouped[uid]
        vals = g[q_cols].to_numpy(dtype=np.float32)
        # Ensure quantile monotonicity
        out[:, c, :] = np.sort(vals, axis=1)
    return out


def forecast_stat_batch(
    contexts: Dict[str, Tuple[pd.DatetimeIndex, np.ndarray]],  # tag -> (ds, (L, C))
    col_names: List[str],
    freq: str,
    season: int,
    regime: str,
    models: List,
    model_names: List[str],
    n_jobs: int = 16,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Batch all contexts into one StatsForecast call so Numba/multiprocessing runs at full speed.
    Returns dict[model_name][tag] -> (H, C, 9).
    """
    frames = []
    tags_uids = {}
    for tag, (ds, arr) in contexts.items():
        # AutoETS weights decay exponentially to <1e-20 beyond 512 steps; 5-min MSTL(288) needs 4 full cycles (1152 steps)
        ctx_cap = 1152 if regime == "5min" else 512
        if arr.shape[0] > ctx_cap:
            arr = arr[-ctx_cap:, :]
            ds = ds[-ctx_cap:]
        L, C = arr.shape
        uids = [f"{tag}__{c}" for c in range(C)]
        tags_uids[tag] = uids
        # Fast long DataFrame construction
        df_long = pd.DataFrame({
            "unique_id": np.repeat(uids, L),
            "ds": np.tile(ds.to_numpy(), C),
            "y": arr.T.ravel().astype(np.float64),
        })
        frames.append(df_long)

    big_df = pd.concat(frames, ignore_index=True)
    sf = StatsForecast(models=models, freq=freq, n_jobs=n_jobs)
    fcst = sf.forecast(df=big_df, h=H, level=LEVELS)

    results = {m: {} for m in model_names}
    for m in model_names:
        for tag, uids in tags_uids.items():
            results[m][tag] = _extract_quantiles(fcst, m, uids, H)
    return results


def run_dataset_stat_forecasters(
    dataset_name: str,
    imputers: List[str],
    n_jobs: int = 16,
    data_dir: Path = Path("data/processed"),
    imp_root: Path = Path("outputs/imputed"),
    out_dir: Path = Path("outputs/stage2_metrics"),
) -> pd.DataFrame:
    spec = DATASETS[dataset_name]
    df = pd.read_parquet(data_dir / f"{dataset_name}.parquet")
    df["ds"] = pd.to_datetime(df["ds"])
    cols = [c for c in df.columns if c != "ds"]
    t_train_end, windows = compute_splits(len(df))
    scenarios = TIER1_SCENARIOS if spec.tier == 1 else TIER2_SCENARIOS
    train_vals = df.iloc[:t_train_end][cols].to_numpy(dtype=np.float64)
    train_q80 = np.nanpercentile(train_vals, 80, axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1. Clean contexts (Tier 1 only): SeasonalNaive floor + AutoETS/MSTL cached ONCE!
    if spec.tier == 1:
        clean_ctxs = {}
        clean_meta = {}
        for w_idx, cs, ts in windows:
            tag = f"clean__w{w_idx}"
            ctx_arr = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            ds_ctx = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])
            y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
            scales = compute_seasonal_scales(ctx_arr.astype(np.float64), spec.season)
            clean_ctxs[tag] = (ds_ctx, ctx_arr)
            clean_meta[tag] = (w_idx, y_test, scales)

        ets_model = AutoETS(season_length=spec.season, alias="AutoETS") if spec.regime == "hourly" else \
            MSTL(season_length=[spec.season], trend_forecaster=AutoETS(model="ZZN"), alias="MSTL_AutoETS")
        ets_name = "AutoETS" if spec.regime == "hourly" else "MSTL_AutoETS"
        snaive_model = SeasonalNaive(season_length=spec.season, alias="SeasonalNaive")

        t0 = time.time()
        clean_preds = forecast_stat_batch(
            clean_ctxs, cols, spec.freq, spec.season, spec.regime,
            models=[snaive_model, ets_model],
            model_names=["SeasonalNaive", ets_name],
            n_jobs=n_jobs,
        )
        print(f"[{dataset_name:10s}] clean stat forecasts ({len(windows)}w) in {time.time() - t0:.1f}s", flush=True)
        for mname in ["SeasonalNaive", ets_name]:
            for tag, q_preds in clean_preds[mname].items():
                w_idx, y_test, scales = clean_meta[tag]
                met = eval_stage2_forecast(y_test, q_preds, scales, spec.regime, train_q80=train_q80)
                rows.append({
                    "dataset": dataset_name, "tier": spec.tier, "imputer": "clean",
                    "scenario_id": "clean", "family": "clean", "rate": 0.0,
                    "window": w_idx, "forecaster": mname, "channel_group": "all", **met,
                })

    # 2. Imputed contexts: AutoETS / MSTL only (SeasonalNaive is clean-only floor per v3.1!)
    ets_model = AutoETS(season_length=spec.season, alias="AutoETS") if spec.regime == "hourly" else \
        MSTL(season_length=[spec.season], trend_forecaster=AutoETS(model="ZZN"), alias="MSTL_AutoETS")
    ets_name = "AutoETS" if spec.regime == "hourly" else "MSTL_AutoETS"

    mask_meta_df = pd.read_csv(Path("data/masks") / f"{dataset_name}_mask_meta.csv")
    deg_lookup = {}
    for _, mr in mask_meta_df.iterrows():
        if pd.notna(mr.get("degraded_channels")):
            import ast
            deg_lookup[(mr["scenario_id"], int(mr["window"]))] = ast.literal_eval(str(mr["degraded_channels"]))

    for imp_name in imputers:
        imp_ctxs = {}
        imp_meta = {}
        for sc in scenarios:
            for w_idx, cs, ts in windows:
                p = imp_root / imp_name / dataset_name / f"{sc.scenario_id}__w{w_idx}.npy"
                if not p.exists():
                    continue
                tag = f"{sc.scenario_id}__w{w_idx}"
                arr = np.load(p)
                ds_ctx = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])
                y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
                clean_ctx = df.iloc[cs:ts][cols].to_numpy(dtype=np.float64)
                scales = compute_seasonal_scales(
                    clean_ctx, spec.season,
                    fallback_values=train_vals if spec.tier == 2 else None,
                )
                imp_ctxs[tag] = (ds_ctx, arr)
                imp_meta[tag] = (sc, w_idx, y_test, scales)

        if not imp_ctxs:
            continue
        t0 = time.time()
        preds = forecast_stat_batch(
            imp_ctxs, cols, spec.freq, spec.season, spec.regime,
            models=[ets_model], model_names=[ets_name], n_jobs=n_jobs,
        )
        for tag, q_preds in preds[ets_name].items():
            sc, w_idx, y_test, scales = imp_meta[tag]
            met = eval_stage2_forecast(
                y_test, q_preds, scales, spec.regime,
                train_q80=train_q80 if sc.family == "peak_mnar" else None,
            )
            rows.append({
                "dataset": dataset_name, "tier": spec.tier, "imputer": imp_name,
                "scenario_id": sc.scenario_id, "family": sc.family, "rate": sc.rate,
                "window": w_idx, "forecaster": ets_name, "channel_group": "all", **met,
            })
            # For B6 partial_channel, also score degraded and intact channel halves separately
            if sc.family == "partial_channel" and (sc.scenario_id, w_idx) in deg_lookup:
                deg = deg_lookup[(sc.scenario_id, w_idx)]
                intact = [c for c in range(len(cols)) if c not in set(deg)]
                for grp_name, ch_sub in [("degraded", deg), ("intact", intact)]:
                    m_sub = eval_stage2_forecast(y_test, q_preds, scales, spec.regime, channel_subset=ch_sub)
                    rows.append({
                        "dataset": dataset_name, "tier": spec.tier, "imputer": imp_name,
                        "scenario_id": sc.scenario_id, "family": sc.family, "rate": sc.rate,
                        "window": w_idx, "forecaster": ets_name, "channel_group": grp_name, **m_sub,
                    })
        print(f"[{dataset_name:10s}] {ets_name:12s} x {imp_name:16s} | {len(imp_ctxs):3d} ctx | {time.time() - t0:.1f}s", flush=True)

    res_df = pd.DataFrame(rows)
    res_df.to_parquet(out_dir / f"stat_fcst_{dataset_name}.parquet", index=False)
    return res_df
