"""Stage 1 Statistical Imputers (v3.1):
  1. linear: univariate linear interpolation (limit_direction='both')
  2. seasonal_median: observed-only hour-of-week/day median + linear interpolation on residuals
  3. mice_ridge: IterativeImputer(Ridge, n_nearest_features=20, max_iter=5) with peer channels + cyclical time + own lag-1/lag-m
"""
import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ts_bench.config import DATASETS, compute_splits, TIER1_SCENARIOS, TIER2_SCENARIOS
from ts_bench.metrics import compute_seasonal_scales, eval_stage1_imputation


def _safety_fill(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    """Ensure zero remaining NaNs/infs after imputation; return (clean_arr, n_fallback)."""
    bad = ~np.isfinite(arr)
    n_bad = int(bad.sum())
    if n_bad > 0:
        df = pd.DataFrame(np.where(bad, np.nan, arr))
        arr = df.ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
    return arr.astype(np.float32), n_bad


def impute_linear(ctx_masked: np.ndarray, ds: pd.DatetimeIndex, season: int) -> Tuple[np.ndarray, int]:
    df = pd.DataFrame(ctx_masked)
    filled = df.interpolate(method="linear", limit_direction="both").to_numpy(dtype=np.float32)
    return _safety_fill(filled)


def impute_seasonal_median(ctx_masked: np.ndarray, ds: pd.DatetimeIndex, season: int) -> Tuple[np.ndarray, int]:
    """
    Non-circular seasonal-median + residual linear interpolation:
      - Compute observed-only seasonal profile per slot (hour-of-week if >= 2 weeks, else step-in-day mod season)
      - Subtract seasonal profile, linearly interpolate observed residuals, add seasonal profile back
    """
    L, C = ctx_masked.shape
    obs = ~np.isnan(ctx_masked)
    # Use weekly period (7 * season) if at least 2 full weeks exist in context, else daily period `season`
    period = 7 * season if L >= 14 * season else season
    slots = np.arange(L) % period

    seasonal = np.zeros((L, C), dtype=np.float64)
    for c in range(C):
        col = ctx_masked[:, c]
        global_med = float(np.nanmedian(col)) if np.any(obs[:, c]) else 0.0
        # Daily fallback profile
        daily_slots = np.arange(L) % season
        daily_med = np.full(season, global_med, dtype=np.float64)
        for s in range(season):
            vals = col[daily_slots == s]
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                daily_med[s] = float(np.median(vals))
        if period == season:
            seasonal[:, c] = daily_med[daily_slots]
        else:
            slot_med = np.empty(period, dtype=np.float64)
            for s in range(period):
                vals = col[slots == s]
                vals = vals[~np.isnan(vals)]
                slot_med[s] = float(np.median(vals)) if len(vals) >= 2 else daily_med[s % season]
            seasonal[:, c] = slot_med[slots]

    resid = ctx_masked - seasonal
    resid_filled = pd.DataFrame(resid).interpolate(method="linear", limit_direction="both").to_numpy(dtype=np.float64)
    out = np.where(obs, ctx_masked, seasonal + resid_filled)
    return _safety_fill(out)


def impute_mice_ridge(ctx_masked: np.ndarray, ds: pd.DatetimeIndex, season: int) -> Tuple[np.ndarray, int]:
    """
    Multivariate MICE (IterativeImputer with Ridge, n_nearest_features=20, max_iter=5).
    Augmented with cyclical time features (hour-of-day, day-of-week) and standardized per channel
    so Ridge regularization behaves identically across heterogeneous channel scales.
    For B5 (simultaneous cross-channel blackouts), cyclical time + lag-1/lag-m linear-prefilled
    temporal covariates prevent collapsing to flat channel means.
    """
    L, C = ctx_masked.shape
    obs = ~np.isnan(ctx_masked)

    # Standardize observed values per channel
    means = np.nanmean(ctx_masked, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    stds = np.nanstd(ctx_masked, axis=0)
    stds = np.where(np.isfinite(stds) & (stds > 1e-8), stds, 1.0)
    Z = (ctx_masked - means) / stds

    # Cyclical time features (4 features)
    hour_frac = (ds.hour + ds.minute / 60.0).to_numpy(dtype=np.float64)
    dow = ds.dayofweek.to_numpy(dtype=np.float64)
    time_feats = np.column_stack([
        np.sin(2 * np.pi * hour_frac / 24.0),
        np.cos(2 * np.pi * hour_frac / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
    ])

    # Add compact temporal context: lagged cross-channel principal summary (global mean lag-1 & lag-m)
    row_mean = np.nanmean(Z, axis=1)
    row_mean = pd.Series(row_mean).interpolate(limit_direction="both").fillna(0.0).to_numpy()
    lag1_summary = np.concatenate([[row_mean[0]], row_mean[:-1]])
    lagm_summary = np.concatenate([row_mean[:season], row_mean[:-season]]) if L > season else row_mean
    aug = np.column_stack([Z, time_feats, lag1_summary, lagm_summary])

    n_near = min(20, aug.shape[1] - 1)
    imp = IterativeImputer(
        estimator=Ridge(alpha=1.0),
        max_iter=5,
        n_nearest_features=n_near,
        initial_strategy="mean",
        imputation_order="ascending",
        random_state=2026,
        keep_empty_features=True,
    )
    filled_aug = imp.fit_transform(aug)
    Z_filled = filled_aug[:, :C]
    recon = Z_filled * stds + means
    out = np.where(obs, ctx_masked, recon)
    return _safety_fill(out)


STAT_IMPUTERS = {
    "linear": impute_linear,
    "seasonal_median": impute_seasonal_median,
    "mice_ridge": impute_mice_ridge,
}


def run_dataset_stat_imputers(
    dataset_name: str,
    imputers: List[str] = None,
    n_jobs: int = 12,
    data_dir: Path = Path("data/processed"),
    mask_dir: Path = Path("data/masks"),
    out_root: Path = Path("outputs/imputed"),
    overwrite: bool = False,
) -> pd.DataFrame:
    imputers = imputers or list(STAT_IMPUTERS.keys())
    spec = DATASETS[dataset_name]
    df = pd.read_parquet(data_dir / f"{dataset_name}.parquet")
    df["ds"] = pd.to_datetime(df["ds"])
    cols = [c for c in df.columns if c != "ds"]
    t_train_end, windows = compute_splits(len(df))
    scenarios = TIER1_SCENARIOS if spec.tier == 1 else TIER2_SCENARIOS
    masks_npz = np.load(mask_dir / f"{dataset_name}_masks.npz")
    train_vals = df.iloc[:t_train_end][cols].to_numpy(dtype=np.float64)

    # Pre-build tasks
    tasks = []
    for sc in scenarios:
        for w_idx, cs, ts in windows:
            key = f"{sc.scenario_id}__w{w_idx}"
            packed = masks_npz[key]
            ctx_clean = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            L, C = ctx_clean.shape
            mask = np.unpackbits(packed)[: L * C].reshape(L, C).astype(bool)
            ds_ctx = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])
            scales = compute_seasonal_scales(
                ctx_clean.astype(np.float64), spec.season,
                fallback_values=train_vals if spec.tier == 2 else None,
            )
            tasks.append((sc, w_idx, ctx_clean, mask, ds_ctx, scales))

    def _run_one(imp_name: str, task):
        sc, w_idx, ctx_clean, mask, ds_ctx, scales = task
        out_dir = out_root / imp_name / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sc.scenario_id}__w{w_idx}.npy"
        if out_path.exists() and not overwrite:
            filled = np.load(out_path)
            elapsed, n_fb = 0.0, 0
        else:
            ctx_masked = np.where(mask, np.nan, ctx_clean).astype(np.float32)
            t0 = time.perf_counter()
            filled, n_fb = STAT_IMPUTERS[imp_name](ctx_masked, ds_ctx, spec.season)
            elapsed = time.perf_counter() - t0
            np.save(out_path, filled.astype(np.float32))

        row = {
            "dataset": dataset_name, "tier": spec.tier, "imputer": imp_name,
            "scenario_id": sc.scenario_id, "family": sc.family, "rate": sc.rate,
            "window": w_idx, "elapsed_s": elapsed,
            "sec_per_1k_ch_steps": elapsed / (filled.size / 1000.0) if elapsed > 0 else 0.0,
            "n_fallback_nan": n_fb,
        }
        if spec.tier == 1:
            row.update(eval_stage1_imputation(
                ctx_clean, filled, mask, scales, sc.family, spec.steps_per_hour, sc.boundary_hours
            ))
        return row

    all_rows = []
    for imp_name in imputers:
        t0 = time.time()
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_run_one)(imp_name, t) for t in tasks
        )
        all_rows.extend(rows)
        smae = np.nanmean([r.get("imp_smae", np.nan) for r in rows])
        print(f"[{dataset_name:10s}] {imp_name:16s} | {len(rows):3d} ctx | "
              f"mean Imp-sMAE={smae:.4f} | {time.time() - t0:.1f}s", flush=True)

    res_df = pd.DataFrame(all_rows)
    met_dir = Path("outputs/stage1_metrics")
    met_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_parquet(met_dir / f"stat_{dataset_name}.parquet", index=False)
    return res_df


if __name__ == "__main__":
    ds_list = sys.argv[1:] if len(sys.argv) > 1 else list(DATASETS.keys())
    for ds_name in ds_list:
        run_dataset_stat_imputers(ds_name)
