"""Stage 1 Zero-Shot Foundation Model Imputers (v3.1):
  1. tabpfn_ts: TabPFN-3.5 (Prior-Labs/tabpfn_3_5) multivariate in-context imputation (top-20 peers + calendar/Fourier)
  2. tspulse:   IBM Granite TSPulse-r1 (verified common_channel univariate), explicit 50%-overlap 512-step windows
  3. tsicl_v2:  EDF-Lab TS-ICL v2 (tsicl-v2.ckpt, taharnbl/TS-ICL), 50%-overlap 1024-step windows (+ K=10 draws for RQ5b)
"""
import os
import sys
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ts_bench.config import (
    DATASETS, compute_splits, TIER1_SCENARIOS, TIER2_SCENARIOS, RQ5B_DATASETS,
)
from ts_bench.metrics import compute_seasonal_scales, eval_stage1_imputation


def _safety_fill(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    bad = ~np.isfinite(arr)
    n_bad = int(bad.sum())
    if n_bad > 0:
        arr = pd.DataFrame(np.where(bad, np.nan, arr)).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
    return arr.astype(np.float32), n_bad


# ==================== 1. TabPFN-TS (TabPFN-3.5, Multivariate Zero-Shot) ====================
def _build_time_features(ds: pd.DatetimeIndex) -> np.ndarray:
    L = len(ds)
    t_lin = np.linspace(-1.0, 1.0, L, dtype=np.float32)
    hr = (ds.hour + ds.minute / 60.0).to_numpy(dtype=np.float32)
    dow = ds.dayofweek.to_numpy(dtype=np.float32)
    doy = ds.dayofyear.to_numpy(dtype=np.float32)
    feats = [t_lin]
    for k in (1, 2, 3):
        feats.append(np.sin(2 * np.pi * k * hr / 24.0))
        feats.append(np.cos(2 * np.pi * k * hr / 24.0))
    for k in (1, 2):
        feats.append(np.sin(2 * np.pi * k * dow / 7.0))
        feats.append(np.cos(2 * np.pi * k * dow / 7.0))
    feats.append(np.sin(2 * np.pi * doy / 365.25))
    feats.append(np.cos(2 * np.pi * doy / 365.25))
    return np.column_stack(feats).astype(np.float32)


def build_tabpfn_imputer(device: str = "cuda", top_k_peers: int = 20, n_estimators: int = 4):
    from huggingface_hub import hf_hub_download
    from tabpfn import TabPFNRegressor
    import shutil
    raw_ckpt = hf_hub_download(repo_id="Prior-Labs/tabpfn_3_5", filename="tabpfn-v3.5-fast-20260909.safetensors")
    # Ensure a real non-symlink .safetensors path so tabpfn Checkpoint.is_safetensors == True!
    real_dir = Path(os.environ.get("HF_HOME", "/tmp")) / "tabpfn_real"
    real_dir.mkdir(parents=True, exist_ok=True)
    ckpt = real_dir / "tabpfn-v3.5-fast-20260909.safetensors"
    if not ckpt.exists():
        shutil.copy2(os.path.realpath(raw_ckpt), ckpt)
    reg = TabPFNRegressor(model_path=str(ckpt), device=device, n_estimators=n_estimators)

    def impute(ctx_masked: np.ndarray, ds: pd.DatetimeIndex) -> Tuple[np.ndarray, int]:
        L, C = ctx_masked.shape
        obs = ~np.isnan(ctx_masked)
        time_feats = _build_time_features(ds)

        # Pairwise absolute correlation on observed entries to pick top-k peer channels
        if C > 1:
            df_tmp = pd.DataFrame(ctx_masked)
            corr = df_tmp.corr().abs().fillna(0.0).to_numpy(copy=True)
            np.fill_diagonal(corr, -1.0)
        else:
            corr = None

        out = ctx_masked.copy()
        for c in range(C):
            miss_idx = np.flatnonzero(~obs[:, c])
            obs_idx = np.flatnonzero(obs[:, c])
            if len(miss_idx) == 0 or len(obs_idx) < 5:
                continue
            if corr is not None and top_k_peers > 0:
                k = min(top_k_peers, C - 1)
                peers = np.argsort(corr[c])[::-1][:k]
                X = np.hstack([time_feats, ctx_masked[:, peers]])
            else:
                X = time_feats

            X_tr, y_tr = X[obs_idx], ctx_masked[obs_idx, c]
            X_te = X[miss_idx]
            reg.fit(X_tr, y_tr)
            # Median (q=0.5) prediction if supported, else point mean
            try:
                preds = reg.predict(X_te, output_type="median")
            except TypeError:
                preds = reg.predict(X_te)
            out[miss_idx, c] = np.asarray(preds, dtype=np.float32)

        return _safety_fill(out)

    return impute


# ==================== 2. IBM Granite TSPulse-r1 (512-step, 50% Overlap, Batched GPU) ====================
def build_tspulse_imputer(device: str = "cuda", batch_size: int = 128):
    from tsfm_public.models.tspulse import TSPulseForReconstruction
    MODEL_ID = "ibm-granite/granite-timeseries-tspulse-r1"
    REVISION = "tspulse-hybrid-dualhead-512-p8-r1"
    model = TSPulseForReconstruction.from_pretrained(
        MODEL_ID, revision=REVISION, num_input_channels=1, mask_type="user"
    ).to(device).eval()
    SEQ_LEN = 512
    STRIDE = 256  # 50% overlap -> 7 windows per 2048 context

    def impute(ctx_masked: np.ndarray, ds: pd.DatetimeIndex) -> Tuple[np.ndarray, int]:
        L, C = ctx_masked.shape
        obs = ~np.isnan(ctx_masked)
        starts = list(range(0, L - SEQ_LEN + 1, STRIDE))
        if starts[-1] != L - SEQ_LEN:
            starts.append(L - SEQ_LEN)

        # Build (n_win * C, SEQ_LEN, 1) tensors with per-window observed RevIN normalization
        win_list, mask_list, means, stds = [], [], [], []
        for s in starts:
            seg = ctx_masked[s:s + SEQ_LEN]  # (512, C)
            seg_obs = obs[s:s + SEQ_LEN]
            for c in range(C):
                col = seg[:, c]
                m_c = seg_obs[:, c]
                if m_c.any():
                    mu = float(np.mean(col[m_c]))
                    sd = float(np.std(col[m_c]))
                    if sd < 1e-6:
                        sd = 1.0
                else:
                    mu, sd = 0.0, 1.0
                normed = np.where(m_c, (col - mu) / sd, 0.0).astype(np.float32)
                win_list.append(normed[:, None])
                # In TSPulse user masking: past_observed_mask: True=observed, False=missing
                mask_list.append(m_c[:, None])
                means.append(mu)
                stds.append(sd)

        X_all = torch.from_numpy(np.stack(win_list))       # (B, 512, 1)
        M_all = torch.from_numpy(np.stack(mask_list))      # (B, 512, 1) bool
        preds = []
        with torch.no_grad():
            for i in range(0, len(X_all), batch_size):
                xb = X_all[i:i + batch_size].to(device)
                mb = M_all[i:i + batch_size].to(device)
                out = model(past_values=xb, past_observed_mask=mb)
                rec = out.reconstruction_outputs[:, :, 0].detach().cpu().numpy()
                preds.append(rec)
        rec_all = np.concatenate(preds, axis=0)  # (n_win*C, 512)

        acc = np.zeros((L, C), dtype=np.float64)
        cnt = np.zeros((L, 1), dtype=np.float64)
        idx = 0
        for s in starts:
            for c in range(C):
                acc[s:s + SEQ_LEN, c] += rec_all[idx] * stds[idx] + means[idx]
                idx += 1
            cnt[s:s + SEQ_LEN, 0] += 1.0
        recon = (acc / np.maximum(cnt, 1.0)).astype(np.float32)
        return _safety_fill(np.where(obs, ctx_masked, recon))

    return impute


# ==================== 3. EDF-Lab TS-ICL v2 (1024-step, 50% Overlap, Batched GPU) ====================
def build_tsicl_v2_imputer(device: str = "cuda", batch_size: int = 16):
    from huggingface_hub import hf_hub_download
    from tsicl import TSICL

    ckpt_path = hf_hub_download(repo_id="taharnbl/TS-ICL", filename="tsicl-v2.ckpt")
    model = TSICL(model_path=ckpt_path)
    WINDOW = 1024
    STRIDE = 512  # 50% overlap -> 3 windows per 2048 context

    def impute(ctx_masked: np.ndarray, ds: pd.DatetimeIndex, return_k10: bool = False):
        L, C = ctx_masked.shape
        obs = ~np.isnan(ctx_masked)
        W = min(WINDOW, L)
        starts = list(range(0, L - W + 1, STRIDE))
        if starts[-1] != L - W:
            starts.append(L - W)

        windows = np.stack([ctx_masked[s:s + W] for s in starts]).astype(np.float32)  # (n_win, W, C)
        series = windows.transpose(0, 2, 1).reshape(-1, W)  # (n_win*C, W)
        valid = ~np.isnan(series).all(axis=1)

        q_levels = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95] if return_k10 else [0.5]
        recon_med = np.full(series.shape, np.nan, dtype=np.float32)
        recon_qs = np.full((len(series), len(q_levels), W), np.nan, dtype=np.float32) if return_k10 else None

        if valid.any():
            point, quants = model.impute(
                inputs=series[valid],
                batch_size=batch_size,
                device=torch.device(device),
                quantile_levels=q_levels,
                point_estimator="median",
                denormalize=True,
            )
            recon_med[valid] = torch.as_tensor(point).cpu().numpy().reshape(-1, W)
            if return_k10 and quants is not None:
                q_arr = torch.as_tensor(quants).cpu().numpy()
                # Normalize shape to (n_valid, K, W)
                if q_arr.shape[-1] == len(q_levels) and q_arr.shape[1] == W:
                    q_arr = q_arr.transpose(0, 2, 1)
                recon_qs[valid] = q_arr.reshape(-1, len(q_levels), W)

        # Average overlapping windows
        med_w = recon_med.reshape(len(starts), C, W).transpose(0, 2, 1)
        acc = np.zeros((L, C), dtype=np.float64)
        cnt = np.zeros((L, 1), dtype=np.float64)
        for wi, s in enumerate(starts):
            acc[s:s + W] += np.nan_to_num(med_w[wi], nan=0.0)
            cnt[s:s + W] += (~np.isnan(med_w[wi])).any(axis=1, keepdims=True).astype(np.float64)
        filled, n_fb = _safety_fill(np.where(obs, ctx_masked, (acc / np.maximum(cnt, 1.0)).astype(np.float32)))

        if not return_k10:
            return filled, n_fb

        # K=10 quantile trajectory draws (using non-overlapping windows [0:1024], [1024:2048])
        qs_w = recon_qs.reshape(len(starts), C, len(q_levels), W).transpose(2, 0, 3, 1)  # (K, n_win, W, C)
        K = len(q_levels)
        draws = np.zeros((K, L, C), dtype=np.float32)
        for k in range(K):
            ak = np.zeros((L, C), dtype=np.float64)
            ck = np.zeros((L, 1), dtype=np.float64)
            for wi, s in enumerate(starts):
                if s % W == 0 or wi == len(starts) - 1:
                    ak[s:s + W] += np.nan_to_num(qs_w[k, wi], nan=0.0)
                    ck[s:s + W] += 1.0
            dk, _ = _safety_fill(np.where(obs, ctx_masked, (ak / np.maximum(ck, 1.0)).astype(np.float32)))
            draws[k] = dk
        return filled, n_fb, draws

    return impute


def run_tsfm_imputer(
    dataset_name: str,
    model_name: str,
    smoke: bool = False,
    save_rq5b: bool = False,
    top_k_peers: int = 20,
    n_estimators: int = 4,
    data_dir: Path = Path("data/processed"),
    mask_dir: Path = Path("data/masks"),
    out_root: Path = Path("outputs/imputed"),
    overwrite: bool = False,
):
    spec = DATASETS[dataset_name]
    df = pd.read_parquet(data_dir / f"{dataset_name}.parquet")
    df["ds"] = pd.to_datetime(df["ds"])
    cols = [c for c in df.columns if c != "ds"]
    t_train_end, windows = compute_splits(len(df))
    scenarios = TIER1_SCENARIOS if spec.tier == 1 else TIER2_SCENARIOS
    if smoke:
        windows = windows[:2]
        scenarios = scenarios[:2]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if model_name == "tabpfn_ts":
        imp_fn = build_tabpfn_imputer(device=device, top_k_peers=top_k_peers, n_estimators=n_estimators)
    elif model_name == "tspulse":
        imp_fn = build_tspulse_imputer(device=device)
    elif model_name == "tsicl_v2":
        imp_fn = build_tsicl_v2_imputer(device=device)
    else:
        raise ValueError(f"Unknown TSFM imputer: {model_name}")

    masks_npz = np.load(mask_dir / f"{dataset_name}_masks.npz")
    train_vals = df.iloc[:t_train_end][cols].to_numpy(dtype=np.float64)
    out_dir = out_root / model_name / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for sc in scenarios:
        for w_idx, cs, ts in windows:
            key = f"{sc.scenario_id}__w{w_idx}"
            out_p = out_dir / f"{key}.npy"
            ctx_clean = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            L, C = ctx_clean.shape
            mask = np.unpackbits(masks_npz[key])[: L * C].reshape(L, C).astype(bool)
            ctx_masked = np.where(mask, np.nan, ctx_clean).astype(np.float32)
            ds_ctx = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])

            want_k10 = (
                save_rq5b and model_name == "tsicl_v2" and dataset_name in RQ5B_DATASETS
                and sc.scenario_id in ("A2_mcar16_s0", "B2_block24h", "B4_bound48h", "B7_peakmnar", "T2_natural")
            )

            if out_p.exists() and not overwrite and not want_k10:
                filled = np.load(out_p)
                elapsed, n_fb = 0.0, 0
            else:
                t0 = time.perf_counter()
                if want_k10:
                    filled, n_fb, draws = imp_fn(ctx_masked, ds_ctx, return_k10=True)
                    k10_dir = out_root / "tsicl_v2_k10" / dataset_name
                    k10_dir.mkdir(parents=True, exist_ok=True)
                    np.save(k10_dir / f"{key}.npy", draws.astype(np.float32))
                else:
                    filled, n_fb = imp_fn(ctx_masked, ds_ctx)
                elapsed = time.perf_counter() - t0
                np.save(out_p, filled.astype(np.float32))

            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            scales = compute_seasonal_scales(
                ctx_clean.astype(np.float64), spec.season,
                fallback_values=train_vals if spec.tier == 2 else None,
            )
            row = {
                "dataset": dataset_name, "tier": spec.tier, "imputer": model_name,
                "scenario_id": sc.scenario_id, "family": sc.family, "rate": sc.rate,
                "window": w_idx, "elapsed_s": elapsed, "peak_vram_gb": peak_vram,
                "sec_per_1k_ch_steps": elapsed / (filled.size / 1000.0) if elapsed > 0 else 0.0,
                "n_fallback_nan": n_fb,
            }
            if spec.tier == 1:
                row.update(eval_stage1_imputation(
                    ctx_clean, filled, mask, scales, sc.family, spec.steps_per_hour, sc.boundary_hours
                ))
            rows.append(row)

    res_df = pd.DataFrame(rows)
    met_dir = Path("outputs/stage1_metrics")
    met_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_parquet(met_dir / f"{model_name}_{dataset_name}.parquet", index=False)
    smae = res_df["imp_smae"].mean() if "imp_smae" in res_df else np.nan
    tot_t = res_df["elapsed_s"].sum()
    print(f"[{dataset_name:10s}] {model_name:10s} DONE | {len(rows)} ctx | mean Imp-sMAE={smae:.4f} | {tot_t:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=["tabpfn_ts", "tspulse", "tsicl_v2"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-rq5b", action="store_true")
    ap.add_argument("--top-k-peers", type=int, default=20)
    ap.add_argument("--n-estimators", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_tsfm_imputer(
        args.dataset, args.model, smoke=args.smoke, save_rq5b=args.save_rq5b,
        top_k_peers=args.top_k_peers, n_estimators=args.n_estimators, overwrite=args.overwrite,
    )
