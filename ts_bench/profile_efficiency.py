"""Efficiency, FLOPs, Memory, Power Draw, Energy (kWh), and CO2e Profiler (v3.1).

Runs a standardized single-context profiling harness on eia930 (30 channels x 2048 steps, A2_mcar16_s0)
for each model in its own venv, measuring:
  - Wall-clock latency (ms / context and sec / 1k channel-steps)
  - FLOPs per context via torch.utils.flop_counter.FlopCounterMode (where supported)
  - Peak GPU VRAM (MB) via torch.cuda.max_memory_allocated() + nvidia-smi
  - Peak CPU RSS (MB) via resource.getrusage
  - Live hardware GPU power draw (avg & peak Watts) sampled at 4 Hz via nvidia-smi
"""
import os
import sys
import json
import time
import threading
import subprocess
import resource
import argparse
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ts_bench.config import DATASETS, H, DL_INPUT_SIZE, QUANTILES, compute_splits


class PowerSampler:
    """Samples real GPU power draw (W), memory (MiB), and utilization (%) via nvidia-smi at 4 Hz."""
    def __init__(self, gpu_index: int = 0, interval_s: float = 0.25):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={self.gpu_index}",
                        "--query-gpu=power.draw,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2,
                ).strip()
                parts = [p.strip() for p in out.split(",")]
                if len(parts) == 3:
                    self.samples.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def summary(self) -> Dict[str, float]:
        if not self.samples:
            return {"avg_power_w": np.nan, "peak_power_w": np.nan, "smi_peak_vram_mb": np.nan, "avg_gpu_util_pct": np.nan}
        arr = np.asarray(self.samples)
        return {
            "avg_power_w": float(np.mean(arr[:, 0])),
            "peak_power_w": float(np.max(arr[:, 0])),
            "smi_peak_vram_mb": float(np.max(arr[:, 1])),
            "avg_gpu_util_pct": float(np.mean(arr[:, 2])),
        }


def measure_gpu_flops(fn: Callable) -> Tuple[float, str]:
    """Run fn() once under PyTorch FlopCounterMode to get exact GFLOPs."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_flops = fc.get_total_flops()
        return float(total_flops) / 1e9, "measured_flop_counter"
    except Exception as e:
        return np.nan, f"unavailable:{type(e).__name__}"


def load_canonical_context(data_dir: Path = Path("data/processed"), mask_dir: Path = Path("data/masks")):
    """Load eia930 (30 ch x 2048 steps), A2_mcar16_s0 window 1."""
    df = pd.read_parquet(data_dir / "eia930.parquet")
    df["ds"] = pd.to_datetime(df["ds"])
    cols = [c for c in df.columns if c != "ds"]
    t_train_end, windows = compute_splits(len(df))
    w_idx, cs, ts = windows[0]
    ctx_clean = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
    ds_ctx = pd.DatetimeIndex(df.iloc[cs:ts]["ds"])
    L, C = ctx_clean.shape
    masks_npz = np.load(mask_dir / "eia930_masks.npz")
    mask = np.unpackbits(masks_npz["A2_mcar16_s0__w1"])[: L * C].reshape(L, C).astype(bool)
    ctx_masked = np.where(mask, np.nan, ctx_clean).astype(np.float32)
    train_df = df.iloc[:t_train_end]
    return ctx_clean, ctx_masked, mask, ds_ctx, cols, train_df


def profile_target(target: str, gpu_index: int = 0) -> Dict:
    ctx_clean, ctx_masked, mask, ds_ctx, cols, train_df = load_canonical_context()
    L, C = ctx_clean.shape
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    flops_g = np.nan
    flops_note = "cpu_statistical"
    n_repeats = 3

    if target in ("linear", "seasonal_median", "mice_ridge"):
        from ts_bench.imputers.stat_imputers import STAT_IMPUTERS
        fn = lambda: STAT_IMPUTERS[target](ctx_masked, ds_ctx, 24)
        fn()  # warmup
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            fn()
        dt = (time.perf_counter() - t0) / n_repeats
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        # Analytical CPU power estimate: 16-vCPU container slice (~8W/core active -> ~12W single-core or ~65W multi-core)
        return {
            "stage": "imputer", "model": target, "hardware": "CPU",
            "latency_s_per_ctx": dt, "gflops_per_ctx": np.nan, "flops_source": "non_neural_cpu",
            "torch_peak_vram_mb": 0.0, "cpu_rss_mb": rss_mb,
            "avg_power_w": 15.0, "peak_power_w": 25.0, "smi_peak_vram_mb": 0.0, "avg_gpu_util_pct": 0.0,
            "power_source": "estimated_cpu_slice",
        }

    elif target in ("tspulse", "tsicl_v2", "tabpfn_ts"):
        from ts_bench.imputers.tsfm_imputers import (
            build_tspulse_imputer, build_tsicl_v2_imputer, build_tabpfn_imputer,
        )
        if target == "tspulse":
            imp_fn = build_tspulse_imputer(device=device)
        elif target == "tsicl_v2":
            imp_fn = build_tsicl_v2_imputer(device=device)
        else:
            imp_fn = build_tabpfn_imputer(device=device, top_k_peers=20, n_estimators=4)
            n_repeats = 1
        fn = lambda: imp_fn(ctx_masked, ds_ctx)
        fn()  # warmup
        flops_g, flops_note = measure_gpu_flops(fn)
        torch.cuda.reset_peak_memory_stats()
        with PowerSampler(gpu_index=gpu_index) as ps:
            t0 = time.perf_counter()
            for _ in range(n_repeats):
                fn()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n_repeats
        p_sum = ps.summary()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return {
            "stage": "imputer", "model": target, "hardware": "NVIDIA L40S",
            "latency_s_per_ctx": dt, "gflops_per_ctx": flops_g, "flops_source": flops_note,
            "torch_peak_vram_mb": vram_mb, "cpu_rss_mb": rss_mb, **p_sum,
            "power_source": "measured_nvidia_smi",
        }

    elif target in ("saits", "timesnet", "gpvae"):
        from ts_bench.imputers.pypots_imputers import _build_pypots_model, _make_mixed_training_windows, _stitch_overlapping
        train_raw = train_df[cols].to_numpy(dtype=np.float32)
        mu, sd = np.nanmean(train_raw, axis=0), np.maximum(np.nanstd(train_raw, axis=0), 1e-6)
        X_tr, X_tr_ori = _make_mixed_training_windows((train_raw - mu) / sd, 256, 32, seed=2026, max_windows=256)
        model = _build_pypots_model(target, 256, C, epochs=4, batch_size=64, device=device, seed=2026)
        with PowerSampler(gpu_index=gpu_index) as ps_tr:
            t_tr = time.perf_counter()
            model.fit(train_set={"X": X_tr, "X_ori": X_tr_ori})
            torch.cuda.synchronize()
            dt_tr = time.perf_counter() - t_tr
        tr_pow = ps_tr.summary()
        ctx_norm = (ctx_masked - mu) / sd
        fn = lambda: _stitch_overlapping(model, target, ctx_norm, 256, 128, n_sampling_times=1)
        fn()  # warmup
        flops_g, flops_note = measure_gpu_flops(fn)
        torch.cuda.reset_peak_memory_stats()
        with PowerSampler(gpu_index=gpu_index) as ps:
            t0 = time.perf_counter()
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 5
        p_sum = ps.summary()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return {
            "stage": "imputer", "model": target, "hardware": "NVIDIA L40S",
            "latency_s_per_ctx": dt, "gflops_per_ctx": flops_g, "flops_source": flops_note,
            "torch_peak_vram_mb": vram_mb, "cpu_rss_mb": rss_mb, **p_sum,
            "train_avg_power_w": tr_pow["avg_power_w"], "train_peak_power_w": tr_pow["peak_power_w"],
            "power_source": "measured_nvidia_smi",
        }

    elif target in ("chronos2_uni_512", "chronos2_uni_2048", "chronos2_group_2048", "timesfm_2048"):
        from ts_bench.forecasters.tsfm_forecasters import Chronos2Runner, TimesFMRunner
        if target.startswith("chronos2"):
            runner = Chronos2Runner("amazon/chronos-2", device="cuda")
            if target == "chronos2_uni_512":
                s = [ctx_clean[-DL_INPUT_SIZE:, c] for c in range(C)]
                fn = lambda: runner.predict_univariate(s, QUANTILES)
            elif target == "chronos2_uni_2048":
                s = [ctx_clean[:, c] for c in range(C)]
                fn = lambda: runner.predict_univariate(s, QUANTILES)
            else:
                fn = lambda: runner.predict_group(ctx_clean, QUANTILES)
        else:
            runner = TimesFMRunner("google/timesfm-2.5-200m-pytorch", context_len=2048)
            s = [ctx_clean[:, c] for c in range(C)]
            fn = lambda: runner.predict_univariate(s)

        fn()  # warmup
        flops_g, flops_note = measure_gpu_flops(fn)
        torch.cuda.reset_peak_memory_stats()
        with PowerSampler(gpu_index=gpu_index) as ps:
            t0 = time.perf_counter()
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 5
        p_sum = ps.summary()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return {
            "stage": "forecaster", "model": target, "hardware": "NVIDIA L40S",
            "latency_s_per_ctx": dt, "gflops_per_ctx": flops_g, "flops_source": flops_note,
            "torch_peak_vram_mb": vram_mb, "cpu_rss_mb": rss_mb, **p_sum,
            "power_source": "measured_nvidia_smi",
        }

    elif target in ("patchtst", "itransformer"):
        from neuralforecast import NeuralForecast
        from neuralforecast.models import PatchTST, iTransformer
        from neuralforecast.losses.pytorch import MQLoss
        from ts_bench.forecasters.dl_forecasters import _to_long_df
        tr_vals = train_df[cols].interpolate(limit_direction="both").ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
        tr_long = _to_long_df(pd.DatetimeIndex(train_df["ds"]), tr_vals, uid_prefix="ch_")
        loss = MQLoss(quantiles=QUANTILES)
        if target == "patchtst":
            m = PatchTST(h=H, input_size=DL_INPUT_SIZE, loss=loss, max_steps=20, batch_size=32,
                         accelerator="gpu", devices=1, enable_progress_bar=False, logger=False, enable_checkpointing=False)
        else:
            m = iTransformer(h=H, input_size=DL_INPUT_SIZE, n_series=C, loss=loss, max_steps=20, batch_size=16,
                             accelerator="gpu", devices=1, enable_progress_bar=False, logger=False, enable_checkpointing=False)
        nf = NeuralForecast(models=[m], freq="h")
        with PowerSampler(gpu_index=gpu_index) as ps_tr:
            nf.fit(df=tr_long)
        tr_pow = ps_tr.summary()
        df_in = _to_long_df(ds_ctx[-DL_INPUT_SIZE:], ctx_clean[-DL_INPUT_SIZE:, :], uid_prefix="ch_")
        fn = lambda: nf.predict(df=df_in)
        fn()
        flops_g, flops_note = measure_gpu_flops(fn)
        torch.cuda.reset_peak_memory_stats()
        with PowerSampler(gpu_index=gpu_index) as ps:
            t0 = time.perf_counter()
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 3
        p_sum = ps.summary()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return {
            "stage": "forecaster", "model": target, "hardware": "NVIDIA L40S",
            "latency_s_per_ctx": dt, "gflops_per_ctx": flops_g, "flops_source": flops_note,
            "torch_peak_vram_mb": vram_mb, "cpu_rss_mb": rss_mb, **p_sum,
            "train_avg_power_w": tr_pow["avg_power_w"], "train_peak_power_w": tr_pow["peak_power_w"],
            "power_source": "measured_nvidia_smi",
        }

    elif target in ("seasonal_naive", "auto_ets"):
        from statsforecast import StatsForecast
        from statsforecast.models import SeasonalNaive, AutoETS
        arr_512 = ctx_clean[-512:, :]
        ds_512 = ds_ctx[-512:]
        uids = [f"c_{c}" for c in range(C)]
        df_in = pd.DataFrame({
            "unique_id": np.repeat(uids, 512),
            "ds": np.tile(ds_512.to_numpy(), C),
            "y": arr_512.T.ravel().astype(np.float64),
        })
        m = SeasonalNaive(season_length=24) if target == "seasonal_naive" else AutoETS(season_length=24)
        sf = StatsForecast(models=[m], freq="h", n_jobs=8)
        sf.forecast(df=df_in, h=H, level=[20, 40, 60, 80])  # warmup
        t0 = time.perf_counter()
        sf.forecast(df=df_in, h=H, level=[20, 40, 60, 80])
        dt = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return {
            "stage": "forecaster", "model": target, "hardware": "CPU (8 vCPU)",
            "latency_s_per_ctx": dt, "gflops_per_ctx": np.nan, "flops_source": "non_neural_cpu",
            "torch_peak_vram_mb": 0.0, "cpu_rss_mb": rss_mb,
            "avg_power_w": 55.0, "peak_power_w": 75.0, "smi_peak_vram_mb": 0.0, "avg_gpu_util_pct": 0.0,
            "power_source": "estimated_cpu_slice",
        }
    else:
        raise ValueError(f"Unknown target: {target}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/efficiency")
    args = ap.parse_args()
    res = profile_target(args.target, gpu_index=args.gpu_index)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{args.target}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)
