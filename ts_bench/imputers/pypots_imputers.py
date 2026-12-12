"""Stage 1 Supervised DL Imputers via PyPOTS (v3.1):
  - SAITS (ESWA 2023)
  - TimesNet (ICLR 2023)
  - GP-VAE (AISTATS 2020) — main sweep posterior median + K=10 non-overlapping draws for RQ5b

Strict causality:
  - Trained ONLY on df.iloc[:T_train_end] using mixed artificial masks (MCAR + block).
  - Tier 2 natural NaNs are excluded natively by PyPOTS.
  - Inference uses unified 50%-overlap windows (256 steps hourly / 288 steps 5-min) averaged over overlaps.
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
    DATASETS, CONTEXT_LEN, compute_splits, TIER1_SCENARIOS, TIER2_SCENARIOS, RQ5B_DATASETS,
)
from ts_bench.metrics import compute_seasonal_scales, eval_stage1_imputation


def _safety_fill(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    bad = ~np.isfinite(arr)
    n_bad = int(bad.sum())
    if n_bad > 0:
        arr = pd.DataFrame(np.where(bad, np.nan, arr)).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
    return arr.astype(np.float32), n_bad


def _make_mixed_training_windows(
    train_norm: np.ndarray,
    win_len: int,
    stride: int,
    seed: int = 2026,
    max_windows: int = 2500,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (X_masked, X_ori) training tensors of shape (N, win_len, C).
    Masks 20% of observed cells per window with a 50/50 mix of MCAR and contiguous blocks.
    Natural NaNs remain NaN in both X_masked and X_ori (PyPOTS excludes them from loss!).
    """
    L, C = train_norm.shape
    starts = list(range(0, L - win_len + 1, stride))
    rng = np.random.default_rng(seed)
    if len(starts) > max_windows:
        starts = sorted(rng.choice(starts, size=max_windows, replace=False).tolist())

    X_ori = np.stack([train_norm[s:s + win_len] for s in starts]).astype(np.float32)
    X_masked = X_ori.copy()
    N = len(starts)

    for i in range(N):
        obs = ~np.isnan(X_ori[i])
        if i % 2 == 0:
            # MCAR 15-30%
            p = float(rng.uniform(0.15, 0.30))
            drop = (rng.random((win_len, C)) < p) & obs
        else:
            # Contiguous blocks of length 6..48
            drop = np.zeros((win_len, C), dtype=bool)
            bl = int(rng.choice([6, 12, 24, 48]))
            n_blocks = max(1, int(round(0.20 * win_len / bl)))
            for c in range(C):
                for _ in range(n_blocks):
                    s = int(rng.integers(0, max(1, win_len - bl + 1)))
                    drop[s:s + bl, c] = True
            drop &= obs
        X_masked[i][drop] = np.nan
    return X_masked, X_ori


def _build_pypots_model(model_name: str, win_len: int, n_features: int, epochs: int, batch_size: int,
                        device: str, seed: int):
    from pypots.imputation import SAITS, TimesNet, GPVAE
    from pypots.utils.random import set_random_seed
    set_random_seed(seed)

    common = dict(
        n_steps=win_len,
        n_features=n_features,
        epochs=epochs,
        batch_size=batch_size,
        patience=max(3, epochs // 4),
        device=device,
        saving_path=None,
    )
    if model_name == "saits":
        return SAITS(
            n_layers=2, d_model=128, d_ffn=128, n_heads=4, d_k=32, d_v=32, dropout=0.1,
            **common,
        )
    elif model_name == "timesnet":
        return TimesNet(
            n_layers=2, top_k=3, d_model=64, d_ffn=128, n_kernels=4, dropout=0.1,
            **common,
        )
    elif model_name == "gpvae":
        latent = min(32, max(8, n_features // 2))
        return GPVAE(
            latent_size=latent,
            encoder_sizes=(128, 128),
            decoder_sizes=(128, 128),
            beta=0.2,
            M=1,
            K=1,
            kernel="cauchy",
            sigma=1.0,
            length_scale=7.0,
            kernel_scales=1,
            window_size=min(24, win_len // 4),
            **common,
        )
    else:
        raise ValueError(f"Unknown PyPOTS model: {model_name}")


def _stitch_overlapping(
    model,
    model_name: str,
    ctx_norm: np.ndarray,
    win_len: int,
    stride: int,
    n_sampling_times: int = 1,
) -> np.ndarray:
    """
    Run PyPOTS model over a (L, C) normalized context in overlapping windows and average overlaps.
    If n_sampling_times > 1 (GP-VAE RQ5b), uses non-overlapping chunks (stride = win_len) so
    independent latent draws are NOT variance-halved in overlap regions, returning (K, L, C).
    """
    L, C = ctx_norm.shape
    obs = ~np.isnan(ctx_norm)
    eff_stride = win_len if n_sampling_times > 1 else stride
    starts = list(range(0, L - win_len + 1, eff_stride))
    if starts[-1] != L - win_len:
        starts.append(L - win_len)

    X_win = np.stack([ctx_norm[s:s + win_len] for s in starts]).astype(np.float32)
    # Guard against any all-NaN window (rare, e.g., extreme block) by injecting 0.0 at index 0 temporarily
    all_nan = np.isnan(X_win).all(axis=(1, 2))
    if all_nan.any():
        X_win[all_nan, 0, :] = 0.0

    if model_name == "gpvae":
        res = model.predict({"X": X_win}, n_sampling_times=n_sampling_times)
        imp = res["imputation"]  # (n_win, K, win_len, C)
        if n_sampling_times > 1:
            K = imp.shape[1]
            out = np.zeros((K, L, C), dtype=np.float32)
            cnt = np.zeros((L, 1), dtype=np.float32)
            for wi, s in enumerate(starts):
                out[:, s:s + win_len, :] += imp[wi]
                cnt[s:s + win_len, :] += 1.0
            out /= np.maximum(cnt[None, :, :], 1.0)
            for k in range(K):
                out[k] = np.where(obs, ctx_norm, out[k])
            return out
        else:
            imp_win = imp[:, 0, :, :] if imp.ndim == 4 else imp
    else:
        res = model.predict({"X": X_win})
        imp_win = res["imputation"]  # (n_win, win_len, C)

    acc = np.zeros((L, C), dtype=np.float64)
    cnt = np.zeros((L, 1), dtype=np.float64)
    for wi, s in enumerate(starts):
        acc[s:s + win_len] += imp_win[wi]
        cnt[s:s + win_len] += 1.0
    recon = (acc / np.maximum(cnt, 1.0)).astype(np.float32)
    return np.where(obs, ctx_norm, recon)


def run_pypots_imputer(
    dataset_name: str,
    model_name: str,
    seed: int = 2026,
    epochs: int = 30,
    batch_size: int = 64,
    smoke: bool = False,
    save_rq5b_samples: bool = False,
    data_dir: Path = Path("data/processed"),
    mask_dir: Path = Path("data/masks"),
    out_root: Path = Path("outputs/imputed"),
):
    spec = DATASETS[dataset_name]
    df = pd.read_parquet(data_dir / f"{dataset_name}.parquet")
    cols = [c for c in df.columns if c != "ds"]
    t_train_end, windows = compute_splits(len(df))
    scenarios = TIER1_SCENARIOS if spec.tier == 1 else TIER2_SCENARIOS
    if smoke:
        windows = windows[:2]
        scenarios = scenarios[:2]
        epochs = 5

    C = len(cols)
    win_len = 288 if spec.regime == "5min" else 256
    stride = win_len // 2
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Strict causal normalization: mean & std from training region ONLY!
    train_raw = df.iloc[:t_train_end][cols].to_numpy(dtype=np.float32)
    mean = np.nanmean(train_raw, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    std = np.nanstd(train_raw, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)
    train_norm = (train_raw - mean) / std

    # 90/10 temporal train/val split strictly inside [:T_train_end]
    val_split = int(len(train_norm) * 0.90)
    train_stride = max(16, win_len // 8)
    X_tr, X_tr_ori = _make_mixed_training_windows(train_norm[:val_split], win_len, train_stride, seed=seed)
    X_va, X_va_ori = _make_mixed_training_windows(train_norm[val_split:], win_len, max(32, win_len // 4), seed=seed + 1, max_windows=300)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_train0 = time.perf_counter()
    model = _build_pypots_model(model_name, win_len, C, epochs=epochs, batch_size=batch_size, device=device, seed=seed)
    model.fit(
        train_set={"X": X_tr, "X_ori": X_tr_ori},
        val_set={"X": X_va, "X_ori": X_va_ori} if len(X_va) >= 4 else None,
    )
    train_time = time.perf_counter() - t_train0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print(f"[{dataset_name:10s}] {model_name:8s} (seed={seed}) trained in {train_time:.1f}s | VRAM={peak_vram:.2f} GB", flush=True)

    masks_npz = np.load(mask_dir / f"{dataset_name}_masks.npz")
    imp_tag = model_name if seed == 2026 else f"{model_name}_s{seed}"
    out_dir = out_root / imp_tag / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for sc in scenarios:
        for w_idx, cs, ts in windows:
            key = f"{sc.scenario_id}__w{w_idx}"
            ctx_clean = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            L = ctx_clean.shape[0]
            mask = np.unpackbits(masks_npz[key])[: L * C].reshape(L, C).astype(bool)
            ctx_masked = np.where(mask, np.nan, ctx_clean).astype(np.float32)
            ctx_norm = (ctx_masked - mean) / std

            t0 = time.perf_counter()
            recon_norm = _stitch_overlapping(model, model_name, ctx_norm, win_len, stride, n_sampling_times=1)
            filled, n_fb = _safety_fill(recon_norm * std + mean)
            filled = np.where(~mask, ctx_clean, filled)
            elapsed = time.perf_counter() - t0
            np.save(out_dir / f"{key}.npy", filled.astype(np.float32))

            # Save K=10 GP-VAE samples for RQ5b ablation
            if save_rq5b_samples and model_name == "gpvae" and dataset_name in RQ5B_DATASETS and seed == 2026:
                if sc.scenario_id in ("A2_mcar16_s0", "B2_block24h", "B4_bound48h", "B7_peakmnar", "T2_natural"):
                    samp_dir = out_root / "gpvae_k10" / dataset_name
                    samp_dir.mkdir(parents=True, exist_ok=True)
                    draws_norm = _stitch_overlapping(model, model_name, ctx_norm, win_len, stride, n_sampling_times=10)
                    draws = draws_norm * std[None, None, :] + mean[None, None, :]
                    for k in range(draws.shape[0]):
                        draws[k], _ = _safety_fill(draws[k])
                        draws[k] = np.where(~mask, ctx_clean, draws[k])
                    np.save(samp_dir / f"{key}.npy", draws.astype(np.float32))

            scales = compute_seasonal_scales(
                ctx_clean.astype(np.float64), spec.season,
                fallback_values=train_raw.astype(np.float64) if spec.tier == 2 else None,
            )
            row = {
                "dataset": dataset_name, "tier": spec.tier, "imputer": imp_tag,
                "scenario_id": sc.scenario_id, "family": sc.family, "rate": sc.rate,
                "window": w_idx, "elapsed_s": elapsed, "train_s": train_time,
                "peak_vram_gb": peak_vram,
                "sec_per_1k_ch_steps": elapsed / (filled.size / 1000.0),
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
    res_df.to_parquet(met_dir / f"{imp_tag}_{dataset_name}.parquet", index=False)
    smae = res_df["imp_smae"].mean() if "imp_smae" in res_df else np.nan
    print(f"[{dataset_name:10s}] {imp_tag:12s} DONE | {len(rows)} ctx | mean Imp-sMAE={smae:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=["saits", "timesnet", "gpvae"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-rq5b", action="store_true")
    args = ap.parse_args()
    run_pypots_imputer(
        args.dataset, args.model, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, smoke=args.smoke, save_rq5b_samples=args.save_rq5b,
    )
