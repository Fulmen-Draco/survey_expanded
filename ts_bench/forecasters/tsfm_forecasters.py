"""Stage 2 Zero-Shot Foundation Forecasters (v3.1):
  - Chronos-2 (univariate, ctx=512)   -> matched-context control for RQ4a vs PatchTST/iTransformer
  - Chronos-2 (univariate, ctx=2048)  -> primary confirmatory endpoint (RQ2, RQ3)
  - Chronos-2 (group/multivariate, ctx=2048) -> explicit per-(scenario, window) group_ids for RQ4b
  - TimesFM (univariate, ctx=2048)    -> zero-shot decoder-only patched TSFM
  - Native NaN x Chronos-2 (all 3 arms)
  - RQ5b 99-quantile [0.01..0.99] CDF-mixture inversion on Chronos-2 (ctx=2048)

Engineering rules:
  - Load Chronos-2 and TimesFM ONCE per process (ZERO repeated disk weight reloads!).
  - Cache clean-context forecasts ONCE per dataset x window.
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
    DATASETS, H, DL_INPUT_SIZE, QUANTILES, DENSE_QUANTILES, compute_splits,
    TIER1_SCENARIOS, TIER2_SCENARIOS, RQ5B_DATASETS,
)
from ts_bench.metrics import (
    compute_seasonal_scales, eval_stage2_forecast, invert_cdf_mixture_from_quantiles,
)


class Chronos2Runner:
    def __init__(self, repo_id: str = "amazon/chronos-2", device: str = "cuda"):
        from chronos import Chronos2Pipeline
        self.pipe = Chronos2Pipeline.from_pretrained(repo_id, device_map=device)
        self.device = device

    def predict_univariate(
        self,
        series_list: List[np.ndarray],  # list of 1D arrays (may contain NaN!)
        quantiles: List[float] = QUANTILES,
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        Predict quantiles for a batch of 1D series independently (each series is its own group).
        Returns array of shape (N, H, Q).
        """
        inputs = [{"target": s.astype(np.float32)} for s in series_list]
        q_list, _ = self.pipe.predict_quantiles(
            inputs=inputs,
            prediction_length=H,
            quantile_levels=quantiles,
            batch_size=batch_size,
        )
        # q_list is list of tensors, each (1, H, Q) or (H, Q)
        arrs = []
        for qt in q_list:
            a = qt.detach().cpu().numpy() if hasattr(qt, "detach") else np.asarray(qt)
            if a.ndim == 3:
                a = a[0]
            arrs.append(np.sort(a, axis=-1))
        return np.stack(arrs, axis=0).astype(np.float32)  # (N, H, Q)

    def predict_group(
        self,
        ctx_2d: np.ndarray,             # shape (L, C) — all C channels of ONE window form ONE multivariate group!
        quantiles: List[float] = QUANTILES,
    ) -> np.ndarray:
        """
        Multivariate group mode: passes shape (C, L) as ONE multivariate task so Chronos-2's
        group attention shares information strictly across the C channels of this single window.
        Returns array of shape (H, C, Q).
        """
        # Chronos-2 expects 2D target of shape (n_variates, history_length) for multivariate forecasting!
        target_2d = ctx_2d.T.astype(np.float32)  # (C, L)
        q_list, _ = self.pipe.predict_quantiles(
            inputs=[{"target": target_2d}],
            prediction_length=H,
            quantile_levels=quantiles,
            batch_size=1,
        )
        a = q_list[0]
        a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)  # (C, H, Q)
        a = np.sort(a, axis=-1).transpose(1, 0, 2)  # (H, C, Q)
        return a.astype(np.float32)


class TimesFMRunner:
    def __init__(self, repo_id: str = "google/timesfm-2.5-200m-pytorch", context_len: int = 2048):
        import timesfm
        self.repo_id = repo_id
        # Support both TimesFM 2.5 and 3.0 APIs cleanly
        if hasattr(timesfm, "TimesFM_2p5_200M_torch"):
            self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(repo_id)
            self.model.compile(
                timesfm.ForecastConfig(
                    max_context=context_len,
                    max_horizon=H,
                    per_core_batch_size=64,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=False,
                    fix_quantile_crossing=True,
                )
            )
            self.api = "2p5"
        else:
            raise RuntimeError(f"Unsupported timesfm package API: {dir(timesfm)}")

    def predict_univariate(self, series_list: List[np.ndarray], batch_size: int = 64) -> np.ndarray:
        """
        Returns (N, H, 9) matching QUANTILES [0.1..0.9].
        TimesFM 2.5 returns full_q of shape (N, H, 10) where index 0 is mean and indices 1..9 are q0.1..q0.9.
        """
        out_parts = []
        for i in range(0, len(series_list), batch_size):
            batch = [s.astype(np.float32) for s in series_list[i:i + batch_size]]
            point_fcst, quant_fcst = self.model.forecast(horizon=H, inputs=batch)
            qf = np.asarray(quant_fcst, dtype=np.float32)
            # qf shape is (B, H, 10) [mean, q10..q90] or (B, H, 9)
            if qf.shape[-1] == 10:
                qf = qf[:, :, 1:10]
            out_parts.append(np.sort(qf, axis=-1))
        return np.concatenate(out_parts, axis=0)


def run_tsfm_forecasters(
    dataset_name: str,
    imputers: List[str],
    smoke: bool = False,
    run_rq5b: bool = False,
    timesfm_repo: str = "google/timesfm-2.5-200m-pytorch",
    data_dir: Path = Path("data/processed"),
    mask_dir: Path = Path("data/masks"),
    imp_root: Path = Path("outputs/imputed"),
    out_dir: Path = Path("outputs/stage2_metrics"),
):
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

    train_vals = df.iloc[:t_train_end][cols].to_numpy(dtype=np.float64)
    train_q80 = np.nanpercentile(train_vals, 80, axis=0)
    masks_npz = np.load(mask_dir / f"{dataset_name}_masks.npz")
    mask_meta_df = pd.read_csv(mask_dir / f"{dataset_name}_mask_meta.csv")
    deg_lookup = {}
    for _, mr in mask_meta_df.iterrows():
        if pd.notna(mr.get("degraded_channels")):
            deg_lookup[(mr["scenario_id"], int(mr["window"]))] = ast.literal_eval(str(mr["degraded_channels"]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{dataset_name}] Loading Chronos-2 & TimesFM ONCE into GPU memory...", flush=True)
    chronos = Chronos2Runner("amazon/chronos-2", device=device)
    tfm = TimesFMRunner(timesfm_repo, context_len=2048)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"tsfm_fcst_{dataset_name}.parquet"
    if out_file.exists() and not smoke:
        print(f"[{dataset_name:10s}] SKIP existing {out_file.name}", flush=True)
        return
    rows = []

    def _score_and_append(q_preds: np.ndarray, y_test: np.ndarray, scales: np.ndarray,
                          imp_name: str, sc_id: str, fam: str, rate: float, w_idx: int, fcst_name: str):
        met = eval_stage2_forecast(
            y_test, q_preds, scales, spec.regime,
            train_q80=train_q80 if fam == "peak_mnar" else None,
        )
        rows.append({
            "dataset": dataset_name, "tier": spec.tier, "imputer": imp_name,
            "scenario_id": sc_id, "family": fam, "rate": rate,
            "window": w_idx, "forecaster": fcst_name, "channel_group": "all", **met,
        })
        if fam == "partial_channel" and (sc_id, w_idx) in deg_lookup:
            deg = deg_lookup[(sc_id, w_idx)]
            intact = [c for c in range(C) if c not in set(deg)]
            for grp_name, ch_sub in [("degraded", deg), ("intact", intact)]:
                m_sub = eval_stage2_forecast(y_test, q_preds, scales, spec.regime, channel_subset=ch_sub)
                rows.append({
                    "dataset": dataset_name, "tier": spec.tier, "imputer": imp_name,
                    "scenario_id": sc_id, "family": fam, "rate": rate,
                    "window": w_idx, "forecaster": fcst_name, "channel_group": grp_name, **m_sub,
                })

    def _run_context_bundle(bundle: List[Tuple[str, str, str, float, int, np.ndarray, np.ndarray, np.ndarray]],
                            include_timesfm: bool = True):
        """
        bundle items: (imp_name, sc_id, fam, rate, w_idx, ctx_2d (L,C), y_test (H,C), scales (C,))
        Batches ALL univariate series across the bundle into ONE GPU call per model!
        """
        if not bundle:
            return
        # 1. Chronos-2 uni (ctx=2048)
        s2048 = [ctx[:, c] for (_, _, _, _, _, ctx, _, _) in bundle for c in range(C)]
        q2048 = chronos.predict_univariate(s2048, QUANTILES)  # (len(bundle)*C, H, 9)
        for bi, (imp_n, sc_id, fam, rate, w_idx, ctx, y_test, scales) in enumerate(bundle):
            qp = q2048[bi * C:(bi + 1) * C].transpose(1, 0, 2)  # (H, C, 9)
            _score_and_append(qp, y_test, scales, imp_n, sc_id, fam, rate, w_idx, "Chronos2_uni_2048")

        # 2. Chronos-2 uni (ctx=512) — RQ4a matched-length control!
        s512 = [ctx[-DL_INPUT_SIZE:, c] for (_, _, _, _, _, ctx, _, _) in bundle for c in range(C)]
        q512 = chronos.predict_univariate(s512, QUANTILES)
        for bi, (imp_n, sc_id, fam, rate, w_idx, ctx, y_test, scales) in enumerate(bundle):
            qp = q512[bi * C:(bi + 1) * C].transpose(1, 0, 2)
            _score_and_append(qp, y_test, scales, imp_n, sc_id, fam, rate, w_idx, "Chronos2_uni_512")

        # 3. Chronos-2 group/multivariate (ctx=2048) — strictly 1 group per window!
        for (imp_n, sc_id, fam, rate, w_idx, ctx, y_test, scales) in bundle:
            qp_g = chronos.predict_group(ctx, QUANTILES)
            _score_and_append(qp_g, y_test, scales, imp_n, sc_id, fam, rate, w_idx, "Chronos2_group_2048")

        # 4. TimesFM uni (ctx=2048)
        if include_timesfm:
            qt = tfm.predict_univariate(s2048)
            for bi, (imp_n, sc_id, fam, rate, w_idx, ctx, y_test, scales) in enumerate(bundle):
                qp = qt[bi * C:(bi + 1) * C].transpose(1, 0, 2)
                _score_and_append(qp, y_test, scales, imp_n, sc_id, fam, rate, w_idx, "TimesFM_2048")

    # 1. Clean contexts ONCE (Tier 1)
    if spec.tier == 1:
        t0 = time.perf_counter()
        clean_bundle = []
        for w_idx, cs, ts in windows:
            ctx = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
            scales = compute_seasonal_scales(ctx.astype(np.float64), spec.season)
            clean_bundle.append(("clean", "clean", "clean", 0.0, w_idx, ctx, y_test, scales))
        _run_context_bundle(clean_bundle, include_timesfm=True)
        print(f"[{dataset_name:10s}] clean TSFM forecasts ({len(clean_bundle)}w) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Native NaN reference arm (Chronos-2 only! TimesFM linearly interpolates internally)
    t0 = time.perf_counter()
    nan_bundle = []
    for sc in scenarios:
        for w_idx, cs, ts in windows:
            key = f"{sc.scenario_id}__w{w_idx}"
            ctx_clean = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            L = ctx_clean.shape[0]
            mask = np.unpackbits(masks_npz[key])[: L * C].reshape(L, C).astype(bool)
            ctx_nan = np.where(mask, np.nan, ctx_clean).astype(np.float32)
            y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
            scales = compute_seasonal_scales(
                ctx_clean.astype(np.float64), spec.season,
                fallback_values=train_vals if spec.tier == 2 else None,
            )
            nan_bundle.append(("native_nan", sc.scenario_id, sc.family, sc.rate, w_idx, ctx_nan, y_test, scales))
    _run_context_bundle(nan_bundle, include_timesfm=smoke)  # in smoke test, also run TimesFM on raw NaN to verify equality w/ linear!
    print(f"[{dataset_name:10s}] native_nan x Chronos-2 ({len(nan_bundle)} ctx) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 3. All imputed contexts
    for imp_name in imputers:
        t0 = time.perf_counter()
        imp_bundle = []
        for sc in scenarios:
            for w_idx, cs, ts in windows:
                p = imp_root / imp_name / dataset_name / f"{sc.scenario_id}__w{w_idx}.npy"
                if not p.exists():
                    continue
                ctx = np.load(p)
                y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
                clean_ctx = df.iloc[cs:ts][cols].to_numpy(dtype=np.float64)
                scales = compute_seasonal_scales(
                    clean_ctx, spec.season,
                    fallback_values=train_vals if spec.tier == 2 else None,
                )
                imp_bundle.append((imp_name, sc.scenario_id, sc.family, sc.rate, w_idx, ctx, y_test, scales))
        _run_context_bundle(imp_bundle, include_timesfm=True)
        print(f"[{dataset_name:10s}] TSFM fcst x {imp_name:16s} | {len(imp_bundle):3d} ctx | {time.perf_counter() - t0:.1f}s", flush=True)

    # 4. RQ5b 99-quantile [0.01..0.99] CDF-mixture ablation on Chronos-2 uni
    if run_rq5b and dataset_name in RQ5B_DATASETS:
        q_grid = np.asarray(DENSE_QUANTILES, dtype=np.float64)
        for k10_imp in ["gpvae_k10", "tsicl_v2_k10"]:
            k10_dir = imp_root / k10_imp / dataset_name
            if not k10_dir.exists():
                continue
            tot_hits = 0
            for sc in scenarios:
                for w_idx, cs, ts in windows:
                    p = k10_dir / f"{sc.scenario_id}__w{w_idx}.npy"
                    if not p.exists():
                        continue
                    draws = np.load(p)  # (K, L, C)
                    K = draws.shape[0]
                    y_test = df.iloc[ts:ts + H][cols].to_numpy(dtype=np.float64)
                    clean_ctx = df.iloc[cs:ts][cols].to_numpy(dtype=np.float64)
                    scales = compute_seasonal_scales(
                        clean_ctx, spec.season,
                        fallback_values=train_vals if spec.tier == 2 else None,
                    )
                    flat_s = [draws[k, :, c] for k in range(K) for c in range(C)]
                    q_dense = chronos.predict_univariate(flat_s, DENSE_QUANTILES)  # (K*C, H, 99)
                    q_dense = q_dense.reshape(K, C, H, len(DENSE_QUANTILES)).transpose(0, 2, 1, 3)  # (K, H, C, 99)
                    mixed_q, hits = invert_cdf_mixture_from_quantiles(q_dense, q_grid, QUANTILES)
                    tot_hits += hits
                    met = eval_stage2_forecast(y_test, mixed_q, scales, spec.regime)
                    met["rq5b_boundary_hits"] = int(hits)
                    rows.append({
                        "dataset": dataset_name, "tier": spec.tier, "imputer": f"{k10_imp}_mix",
                        "scenario_id": sc.scenario_id, "family": sc.family, "rate": sc.rate,
                        "window": w_idx, "forecaster": "Chronos2_uni_2048_q99mix", "channel_group": "all", **met,
                    })
            print(f"[{dataset_name:10s}] RQ5b 99-q mix x {k10_imp} DONE | total boundary_hits={tot_hits}", flush=True)

    res_df = pd.DataFrame(rows)
    res_df.to_parquet(out_dir / f"tsfm_fcst_{dataset_name}.parquet", index=False)
    print(f"[{dataset_name:10s}] Saved {len(rows)} TSFM forecast metric rows", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--imputers", nargs="+", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rq5b", action="store_true")
    ap.add_argument("--timesfm-repo", default="google/timesfm-2.5-200m-pytorch")
    args = ap.parse_args()
    run_tsfm_forecasters(
        args.dataset, args.imputers, smoke=args.smoke, run_rq5b=args.rq5b, timesfm_repo=args.timesfm_repo
    )
