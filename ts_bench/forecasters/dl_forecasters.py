"""Stage 2 Supervised DL Forecasters via neuralforecast (v3.1):
  - PatchTST (ICLR 2023, channel-independent, input_size=512, MQLoss([0.1..0.9]))
  - iTransformer (ICLR 2024, multivariate, input_size=512, MQLoss([0.1..0.9]))
  - PatchTST_StudentT (RQ5b ablation: DistributionLoss('StudentT') for exact unbounded CDF mixture!)

Strict causality:
  - Trained ONLY on df.iloc[:T_train_end].
  - Tier 1: clean training history.
  - Tier 2: Linear-imputed training history (avoids neuralforecast available_mask zero-filling).
"""
import os
import sys
import ast
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ts_bench.config import (
    DATASETS, H, DL_INPUT_SIZE, QUANTILES, compute_splits,
    TIER1_SCENARIOS, TIER2_SCENARIOS, RQ5B_DATASETS,
)
from ts_bench.metrics import (
    compute_seasonal_scales, eval_stage2_forecast, invert_cdf_mixture_student_t,
)


def _to_long_df(ds: pd.DatetimeIndex, arr: np.ndarray, uid_prefix: str = "") -> pd.DataFrame:
    """Wide (L, C) -> neuralforecast long DataFrame (unique_id, ds, y)."""
    L, C = arr.shape
    uids = [f"{uid_prefix}{c}" for c in range(C)]
    return pd.DataFrame({
        "unique_id": np.repeat(uids, L),
        "ds": np.tile(ds.to_numpy(), C),
        "y": arr.T.ravel().astype(np.float32),
    })


def _extract_mq_quantiles(fcst: pd.DataFrame, model_alias: str, uids: List[str], h: int) -> np.ndarray:
    """Extract (H, C, 9) sorted quantiles from neuralforecast MQLoss output."""
    C = len(uids)
    out = np.zeros((h, C, 9), dtype=np.float32)
    # neuralforecast names columns: {alias}-lo-80, ..., {alias}-median, ..., {alias}-hi-80
    # OR {alias}-ql0.1, ... depending on version; detect automatically!
    cols_all = list(fcst.columns)
    q_cols = []
    for q in QUANTILES:
        candidates = [
            f"{model_alias}-ql{q}",
            f"{model_alias}-q-{int(round(q*100))}",
        ]
        if abs(q - 0.5) < 1e-6:
            candidates += [f"{model_alias}-median", model_alias]
        elif q < 0.5:
            lvl = int(round((1.0 - 2 * q) * 100))
            candidates += [f"{model_alias}-lo-{lvl}", f"{model_alias}-lo-{float(lvl)}"]
        else:
            lvl = int(round((2 * q - 1.0) * 100))
            candidates += [f"{model_alias}-hi-{lvl}", f"{model_alias}-hi-{float(lvl)}"]
        found = next((c for c in candidates if c in cols_all), None)
        if found is None:
            raise KeyError(f"Could not find quantile {q} for {model_alias} in columns {cols_all}")
        q_cols.append(found)

    grouped = {uid: g.sort_values("ds") for uid, g in fcst.groupby("unique_id")}
    for c, uid in enumerate(uids):
        vals = grouped[uid][q_cols].to_numpy(dtype=np.float32)
        out[:, c, :] = np.sort(vals, axis=1)
    return out


def run_dl_forecasters(
    dataset_name: str,
    imputers: List[str],
    seed: int = 2026,
    max_steps: int = 500,
    smoke: bool = False,
    run_rq5b: bool = False,
    data_dir: Path = Path("data/processed"),
    imp_root: Path = Path("outputs/imputed"),
    out_dir: Path = Path("outputs/stage2_metrics"),
):
    from neuralforecast import NeuralForecast
    from neuralforecast.models import PatchTST, iTransformer
    from neuralforecast.losses.pytorch import MQLoss, DistributionLoss

    spec = DATASETS[dataset_name]
    df = pd.read_parquet(data_dir / f"{dataset_name}.parquet")
    df["ds"] = pd.to_datetime(df["ds"])
    cols = [c for c in df.columns if c != "ds"]
    C = len(cols)
    t_train_end, windows = compute_splits(len(df))
    scenarios = TIER1_SCENARIOS if spec.tier == 1 else TIER2_SCENARIOS
    if smoke:
        windows = windows[:2]
        scenarios = scenarios[:2]
        max_steps = 40

    # Strict causal training region [:T_train_end]
    train_df_wide = df.iloc[:t_train_end].copy()
    train_vals_raw = train_df_wide[cols].to_numpy(dtype=np.float64)
    train_q80 = np.nanpercentile(train_vals_raw, 80, axis=0)
    # Tier 2: linear-imputed training history; Tier 1: fill any rare native training NaN cleanly
    train_vals = pd.DataFrame(train_vals_raw).interpolate(limit_direction="both").ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
    train_long = _to_long_df(pd.DatetimeIndex(train_df_wide["ds"]), train_vals, uid_prefix="ch_")
    val_size = max(H * 2, int(0.10 * len(train_df_wide)))
    # Ensure train_len - val_size > DL_INPUT_SIZE + H
    val_size = min(val_size, max(H, len(train_df_wide) - DL_INPUT_SIZE - H - 64))

    loss_mq = MQLoss(quantiles=QUANTILES)
    common_trainer = dict(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        enable_progress_bar=False,
        logger=False,
        enable_checkpointing=False,
    )

    patch_model = PatchTST(
        h=H, input_size=DL_INPUT_SIZE, loss=loss_mq, valid_loss=loss_mq,
        max_steps=max_steps, val_check_steps=max(20, max_steps // 10), early_stop_patience_steps=5,
        batch_size=32, scaler_type="robust", random_seed=seed, alias="PatchTST",
        **common_trainer,
    )
    itrans_model = iTransformer(
        h=H, input_size=DL_INPUT_SIZE, n_series=C, loss=loss_mq, valid_loss=loss_mq,
        max_steps=max_steps, val_check_steps=max(20, max_steps // 10), early_stop_patience_steps=5,
        batch_size=16, scaler_type="robust", random_seed=seed, alias="iTransformer",
        **common_trainer,
    )

    t0 = time.perf_counter()
    nf_patch = NeuralForecast(models=[patch_model], freq=spec.freq)
    nf_patch.fit(df=train_long, val_size=val_size)
    t_patch = time.perf_counter() - t0
    print(f"[{dataset_name:10s}] PatchTST (seed={seed}) trained in {t_patch:.1f}s", flush=True)

    t0 = time.perf_counter()
    nf_itrans = NeuralForecast(models=[itrans_model], freq=spec.freq)
    nf_itrans.fit(df=train_long, val_size=val_size)
    t_itrans = time.perf_counter() - t0
    print(f"[{dataset_name:10s}] iTransformer (seed={seed}) trained in {t_itrans:.1f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    mask_meta_df = pd.read_csv(Path("data/masks") / f"{dataset_name}_mask_meta.csv")
    deg_lookup = {}
    for _, mr in mask_meta_df.iterrows():
        if pd.notna(mr.get("degraded_channels")):
            deg_lookup[(mr["scenario_id"], int(mr["window"]))] = ast.literal_eval(str(mr["degraded_channels"]))

    tag_suffix = "" if seed == 2026 else f"_s{seed}"
    out_file = out_dir / f"dl_fcst_{dataset_name}{tag_suffix}.parquet"
    if out_file.exists() and not smoke:
        print(f"[{dataset_name:10s}] SKIP existing {out_file.name}", flush=True)
        return
    rows = []

    def _predict_and_score_ctx(ctx_arr: np.ndarray, ds_ctx: pd.DatetimeIndex, y_test: np.ndarray,
                               scales: np.ndarray, imp_name: str, sc_id: str, fam: str, rate: float, w_idx: int):
        # Slice tail DL_INPUT_SIZE (512) steps (exact context used by PatchTST & iTransformer)
        arr_512 = ctx_arr[-DL_INPUT_SIZE:, :]
        ds_512 = ds_ctx[-DL_INPUT_SIZE:]
        uids = [f"ch_{c}" for c in range(C)]
        df_in = _to_long_df(ds_512, arr_512, uid_prefix="ch_")

        for nf_obj, alias in [(nf_patch, "PatchTST"), (nf_itrans, "iTransformer")]:
            fcst = nf_obj.predict(df=df_in).reset_index()
            q_preds = _extract_mq_quantiles(fcst, alias, uids, H)
            met = eval_stage2_forecast(
                y_test, q_preds, scales, spec.regime,
                train_q80=train_q80 if fam == "peak_mnar" else None,
            )
            rows.append({
                "dataset": dataset_name, "tier": spec.tier, "imputer": imp_name,
                "scenario_id": sc_id, "family": fam, "rate": rate,
                "window": w_idx, "forecaster": f"{alias}{tag_suffix}", "channel_group": "all", **met,
            })
            if fam == "partial_channel" and (sc_id, w_idx) in deg_lookup:
                deg = deg_lookup[(sc_id, w_idx)]
                intact = [c for c in range(C) if c not in set(deg)]
                for grp_name, ch_sub in [("degraded", deg), ("intact", intact)]:
                    m_sub = eval_stage2_forecast(y_test, q_preds, scales, spec.regime, channel_subset=ch_sub)
                    rows.append({
                        "dataset": dataset_name, "tier": spec.tier, "imputer": imp_name,
                        "scenario_id": sc_id, "family": fam, "rate": rate,
                        "window": w_idx, "forecaster": f"{alias}{tag_suffix}", "channel_group": grp_name, **m_sub,
                    })

    # 1. Clean contexts ONCE (Tier 1)
    if spec.tier == 1:
        for w_idx, cs, ts in windows:
            ctx_arr = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            ds_ctx = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])
            y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
            scales = compute_seasonal_scales(ctx_arr.astype(np.float64), spec.season)
            _predict_and_score_ctx(ctx_arr, ds_ctx, y_test, scales, "clean", "clean", "clean", 0.0, w_idx)

    # 2. Imputed contexts
    for imp_name in imputers:
        t_imp = time.perf_counter()
        n_done = 0
        for sc in scenarios:
            for w_idx, cs, ts in windows:
                p = imp_root / imp_name / dataset_name / f"{sc.scenario_id}__w{w_idx}.npy"
                if not p.exists():
                    continue
                arr = np.load(p)
                ds_ctx = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])
                y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
                clean_ctx = df.iloc[cs:ts][cols].to_numpy(dtype=np.float64)
                scales = compute_seasonal_scales(
                    clean_ctx, spec.season,
                    fallback_values=train_vals_raw if spec.tier == 2 else None,
                )
                _predict_and_score_ctx(arr, ds_ctx, y_test, scales, imp_name, sc.scenario_id, sc.family, sc.rate, w_idx)
                n_done += 1
        print(f"[{dataset_name:10s}] DL fcst x {imp_name:16s} | {n_done:3d} ctx | {time.perf_counter() - t_imp:.1f}s", flush=True)

    # 3. RQ5b Exact Student-t CDF Mixture Ablation (zero tail clipping!)
    if run_rq5b and dataset_name in RQ5B_DATASETS and seed == 2026:
        loss_st = DistributionLoss(distribution="StudentT", level=[20, 40, 60, 80], return_params=True)
        patch_st = PatchTST(
            h=H, input_size=DL_INPUT_SIZE, loss=loss_st, valid_loss=loss_st,
            max_steps=max_steps, val_check_steps=max(20, max_steps // 10), early_stop_patience_steps=5,
            batch_size=32, scaler_type="robust", random_seed=seed, alias="PatchTST_StudentT",
            **common_trainer,
        )
        nf_st = NeuralForecast(models=[patch_st], freq=spec.freq)
        nf_st.fit(df=train_long, val_size=val_size)
        print(f"[{dataset_name:10s}] PatchTST_StudentT trained for RQ5b exact-CDF mixture", flush=True)

        for k10_imp in ["gpvae_k10", "tsicl_v2_k10"]:
            k10_dir = imp_root / k10_imp / dataset_name
            if not k10_dir.exists():
                continue
            for sc in scenarios:
                for w_idx, cs, ts in windows:
                    p = k10_dir / f"{sc.scenario_id}__w{w_idx}.npy"
                    if not p.exists():
                        continue
                    draws = np.load(p)  # (K, L, C)
                    K = draws.shape[0]
                    ds_512 = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])[-DL_INPUT_SIZE:]
                    y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
                    clean_ctx = df.iloc[cs:ts][cols].to_numpy(dtype=np.float64)
                    scales = compute_seasonal_scales(
                        clean_ctx, spec.season,
                        fallback_values=train_vals_raw if spec.tier == 2 else None,
                    )
                    dfs_k, locs_k, scales_k = [], [], []
                    uids = [f"ch_{c}" for c in range(C)]
                    for k in range(K):
                        df_in = _to_long_df(ds_512, draws[k, -DL_INPUT_SIZE:, :], uid_prefix="ch_")
                        fcst = nf_st.predict(df=df_in).reset_index()
                        grouped = {uid: g.sort_values("ds") for uid, g in fcst.groupby("unique_id")}
                        df_a = np.zeros((H, C), dtype=np.float64)
                        loc_a = np.zeros((H, C), dtype=np.float64)
                        sc_a = np.zeros((H, C), dtype=np.float64)
                        for c, uid in enumerate(uids):
                            g = grouped[uid]
                            df_a[:, c] = g["PatchTST_StudentT-df"].to_numpy()
                            loc_a[:, c] = g["PatchTST_StudentT-loc"].to_numpy()
                            sc_a[:, c] = g["PatchTST_StudentT-scale"].to_numpy()
                        dfs_k.append(df_a)
                        locs_k.append(loc_a)
                        scales_k.append(sc_a)

                    mixed_q = invert_cdf_mixture_student_t(
                        np.stack(dfs_k), np.stack(locs_k), np.stack(scales_k), QUANTILES
                    )
                    met = eval_stage2_forecast(y_test, mixed_q, scales, spec.regime)
                    rows.append({
                        "dataset": dataset_name, "tier": spec.tier, "imputer": f"{k10_imp}_mix",
                        "scenario_id": sc.scenario_id, "family": sc.family, "rate": sc.rate,
                        "window": w_idx, "forecaster": "PatchTST_StudentT", "channel_group": "all", **met,
                    })

    res_df = pd.DataFrame(rows)
    res_df.to_parquet(out_dir / f"dl_fcst_{dataset_name}{tag_suffix}.parquet", index=False)
    print(f"[{dataset_name:10s}] Saved {len(rows)} DL forecast metric rows", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--imputers", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rq5b", action="store_true")
    args = ap.parse_args()
    run_dl_forecasters(
        args.dataset, args.imputers, seed=args.seed, max_steps=args.max_steps,
        smoke=args.smoke, run_rq5b=args.rq5b,
    )
