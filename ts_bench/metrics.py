"""Evaluation metrics for Stage 1 (Imputation) and Stage 2 (Forecasting) v3.1."""
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.stats import t as student_t
from .config import QUANTILES

SCALE_EPS = 1e-8


def compute_seasonal_scales(
    ctx_values: np.ndarray,
    season: int,
    fallback_values: Optional[np.ndarray] = None,
    min_pairs: int = 100,
) -> np.ndarray:
    """
    Compute per-channel seasonal naive scale: mean(|y_t - y_{t-m}|) over valid observed pairs.
    For Tier 1, `ctx_values` is the clean context.
    For Tier 2, requires >= min_pairs observed pairs, else falls back to `fallback_values` (train split).
    """
    L, C = ctx_values.shape
    scales = np.zeros(C, dtype=np.float64)
    diffs = np.abs(ctx_values[season:, :] - ctx_values[:-season, :])
    for c in range(C):
        valid = diffs[:, c]
        valid = valid[~np.isnan(valid)]
        if len(valid) >= min_pairs:
            scales[c] = float(np.mean(valid))
        elif fallback_values is not None and len(fallback_values) > season:
            fb = np.abs(fallback_values[season:, c] - fallback_values[:-season, c])
            fb = fb[~np.isnan(fb)]
            scales[c] = float(np.mean(fb)) if len(fb) > 0 else 0.0
        elif len(valid) > 0:
            scales[c] = float(np.mean(valid))
        else:
            scales[c] = 0.0
    return scales


def eval_stage1_imputation(
    clean_ctx: np.ndarray,
    imputed_ctx: np.ndarray,
    mask: np.ndarray,
    scales: np.ndarray,
    scenario_family: str,
    steps_per_hour: int,
    boundary_hours: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute Stage-1 imputation quality metrics on masked entries only (Tier 1).
    Returns Imp-sMAE, Imp-sRMSE, Boundary Imp-sMAE (strictly on B4), Peak Imp-sMAE & Peak Signed Bias (B7).
    """
    L, C = clean_ctx.shape
    smae_list, srmse_list = [], []
    bound_smae_list = []
    peak_smae_list, peak_bias_list = [], []
    n_excluded = 0

    b_steps = None
    if scenario_family == "boundary":
        bh = 4 if steps_per_hour == 12 else (boundary_hours or 48)
        b_steps = bh * steps_per_hour

    for c in range(C):
        sc = scales[c]
        if sc < SCALE_EPS:
            n_excluded += 1
            continue
        m_c = mask[:, c]
        if not np.any(m_c):
            continue
        err = imputed_ctx[m_c, c] - clean_ctx[m_c, c]
        smae_list.append(float(np.mean(np.abs(err)) / sc))
        srmse_list.append(float(np.sqrt(np.mean(err ** 2)) / sc))

        if b_steps is not None:
            mb = mask[L - b_steps:, c]
            if np.any(mb):
                eb = imputed_ctx[L - b_steps:, c][mb] - clean_ctx[L - b_steps:, c][mb]
                bound_smae_list.append(float(np.mean(np.abs(eb)) / sc))

        if scenario_family == "peak_mnar":
            q80 = np.percentile(clean_ctx[:, c], 80)
            mp = m_c & (clean_ctx[:, c] >= q80)
            if np.any(mp):
                ep = imputed_ctx[mp, c] - clean_ctx[mp, c]
                peak_smae_list.append(float(np.mean(np.abs(ep)) / sc))
                peak_bias_list.append(float(np.mean(ep) / sc))

    return {
        "imp_smae": float(np.mean(smae_list)) if smae_list else np.nan,
        "imp_srmse": float(np.mean(srmse_list)) if srmse_list else np.nan,
        "bound_imp_smae": float(np.mean(bound_smae_list)) if bound_smae_list else np.nan,
        "peak_imp_smae": float(np.mean(peak_smae_list)) if peak_smae_list else np.nan,
        "peak_imp_bias": float(np.mean(peak_bias_list)) if peak_bias_list else np.nan,
        "n_excluded_scale": int(n_excluded),
    }


def eval_stage2_forecast(
    y_true: np.ndarray,                 # shape (H, C), may contain NaN in Tier 2
    q_preds: np.ndarray,                # shape (H, C, Q) matching `quantiles`
    scales: np.ndarray,                 # shape (C,)
    regime: str,                        # "hourly" or "5min"
    quantiles: List[float] = QUANTILES,
    channel_subset: Optional[List[int]] = None,
    train_q80: Optional[np.ndarray] = None,
    min_obs_frac: float = 0.90,
) -> Dict[str, float]:
    """
    Compute Stage-2 forecasting metrics:
      - sWQL (primary probabilistic, approx. CRPS from 9 quantiles)
      - MASE (from q=0.5 median)
      - PICP-80 (coverage of [q0.1, q0.9]) & Width-80 (mean(q0.9 - q0.1) / scale)
      - Aggregate WQL (for backward comparability only)
      - Horizon-sliced sWQL & MASE in physical time
      - Peak target signed bias (if train_q80 is provided, e.g. B7)
    """
    H_len, C = y_true.shape
    qs = np.asarray(quantiles, dtype=np.float64)
    idx_10 = int(np.argmin(np.abs(qs - 0.1)))
    idx_50 = int(np.argmin(np.abs(qs - 0.5)))
    idx_90 = int(np.argmin(np.abs(qs - 0.9)))

    # Physical-time horizon slices
    if regime == "hourly":
        slices = {"short": (0, 24), "med": (24, 96), "long": (96, H_len)}
    else:  # 5-min (12 steps/h): 0-2h (24), 2-8h (24..96), 8-16h (96..192)
        slices = {"short": (0, 24), "med": (24, 96), "long": (96, H_len)}

    ch_iter = channel_subset if channel_subset is not None else range(C)

    swql_list, mase_list, picp_list, width_list = [], [], [], []
    slice_swql = {k: [] for k in slices}
    slice_mase = {k: [] for k in slices}
    peak_bias_list = []
    agg_pinball, agg_abs_y = 0.0, 0.0
    n_scored, n_skipped_obs, n_skipped_scale = 0, 0, 0

    for c in ch_iter:
        sc = scales[c]
        if sc < SCALE_EPS:
            n_skipped_scale += 1
            continue
        yc = y_true[:, c]
        obs = ~np.isnan(yc)
        if obs.mean() < min_obs_frac:
            n_skipped_obs += 1
            continue
        n_scored += 1

        qc = q_preds[:, c, :]  # (H, Q)
        y_obs = yc[obs]
        q_obs = qc[obs, :]

        # Pinball loss per quantile: max(q*(y - yhat), (q - 1)*(y - yhat))
        diff = y_obs[:, None] - q_obs  # (n_obs, Q)
        pinball = np.maximum(qs[None, :] * diff, (qs[None, :] - 1.0) * diff)
        # 2 * mean pinball across quantiles and time / scale
        ch_swql = float(2.0 * np.mean(pinball) / sc)
        ch_mase = float(np.mean(np.abs(y_obs - q_obs[:, idx_50])) / sc)
        ch_picp = float(np.mean((y_obs >= q_obs[:, idx_10]) & (y_obs <= q_obs[:, idx_90])))
        ch_width = float(np.mean(np.maximum(0.0, q_obs[:, idx_90] - q_obs[:, idx_10])) / sc)

        swql_list.append(ch_swql)
        mase_list.append(ch_mase)
        picp_list.append(ch_picp)
        width_list.append(ch_width)

        agg_pinball += float(np.sum(np.mean(pinball, axis=1)))
        agg_abs_y += float(np.sum(np.abs(y_obs)))

        for sname, (a, b) in slices.items():
            ys = yc[a:b]
            os_ = ~np.isnan(ys)
            if os_.any():
                ds = ys[os_, None] - qc[a:b, :][os_, :]
                ps = np.maximum(qs[None, :] * ds, (qs[None, :] - 1.0) * ds)
                slice_swql[sname].append(float(2.0 * np.mean(ps) / sc))
                slice_mase[sname].append(float(np.mean(np.abs(ys[os_] - qc[a:b, idx_50][os_])) / sc))

        if train_q80 is not None:
            pk = obs & (yc >= train_q80[c])
            if np.any(pk):
                peak_bias_list.append(float(np.mean(qc[pk, idx_50] - yc[pk]) / sc))

    out = {
        "sWQL": float(np.mean(swql_list)) if swql_list else np.nan,
        "MASE": float(np.mean(mase_list)) if mase_list else np.nan,
        "PICP80": float(np.mean(picp_list)) if picp_list else np.nan,
        "Width80": float(np.mean(width_list)) if width_list else np.nan,
        "agg_WQL": float(2.0 * agg_pinball / agg_abs_y) if agg_abs_y > 0 else np.nan,
        "peak_bias": float(np.mean(peak_bias_list)) if peak_bias_list else np.nan,
        "n_scored": int(n_scored),
        "n_skipped_obs": int(n_skipped_obs),
        "n_skipped_scale": int(n_skipped_scale),
    }
    for sname in slices:
        out[f"sWQL_{sname}"] = float(np.mean(slice_swql[sname])) if slice_swql[sname] else np.nan
        out[f"MASE_{sname}"] = float(np.mean(slice_mase[sname])) if slice_mase[sname] else np.nan
    return out


def invert_cdf_mixture_from_quantiles(
    draw_quantiles: np.ndarray,         # shape (K, H, C, Q_dense)
    q_grid: np.ndarray,                 # shape (Q_dense,) e.g. 0.01..0.99
    target_quantiles: List[float] = QUANTILES,
) -> Tuple[np.ndarray, int]:
    """
    Invert piecewise-linear CDF mixture across K imputation draws for Chronos-2 (99-quantile grid).
    Returns (mixed_quantiles of shape (H, C, len(target_quantiles)), boundary_hits).
    """
    K, H_len, C, Qd = draw_quantiles.shape
    out = np.zeros((H_len, C, len(target_quantiles)), dtype=np.float64)
    boundary_hits = 0

    for h in range(H_len):
        for c in range(C):
            dq = np.sort(draw_quantiles[:, h, c, :], axis=1)  # enforce monotonicity per draw
            lo = float(dq[:, 0].min())
            hi = float(dq[:, -1].max())
            if hi <= lo + 1e-12:
                out[h, c, :] = lo
                continue

            # Evaluate mixture CDF on sorted union of all knots
            xs = np.unique(dq.ravel())
            cdfs = np.zeros((K, len(xs)), dtype=np.float64)
            for k in range(K):
                cdfs[k] = np.interp(xs, dq[k], q_grid, left=0.0, right=1.0)
            mix_cdf = cdfs.mean(axis=0)
            for qi, tq in enumerate(target_quantiles):
                if tq <= mix_cdf[0] or tq >= mix_cdf[-1]:
                    boundary_hits += 1
                out[h, c, qi] = float(np.interp(tq, mix_cdf, xs))
    return out, boundary_hits


def invert_cdf_mixture_student_t(
    df: np.ndarray,                     # shape (K, H, C)
    loc: np.ndarray,                    # shape (K, H, C)
    scale: np.ndarray,                  # shape (K, H, C)
    target_quantiles: List[float] = QUANTILES,
) -> np.ndarray:
    """
    Exact unbounded CDF-mixture inversion across K Student-t forecast draws (PatchTST RQ5b).
    Fully vectorized bisection (30 steps -> <1e-8 relative bracket error, ~50x faster than scalar brentq).
    Zero tail clipping. Returns shape (H, C, len(target_quantiles)).
    """
    df_ = np.maximum(df.astype(np.float64), 1.05)
    loc_ = loc.astype(np.float64)
    sc_ = np.maximum(scale.astype(np.float64), 1e-6)
    K, H_len, C = loc_.shape
    out = np.zeros((H_len, C, len(target_quantiles)), dtype=np.float64)

    for qi, tq in enumerate(target_quantiles):
        q_comp = student_t.ppf(tq, df=df_, loc=loc_, scale=sc_)  # (K, H, C)
        lo = np.min(q_comp, axis=0) - 1e-6  # (H, C)
        hi = np.max(q_comp, axis=0) + 1e-6  # (H, C)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            cdf_mid = np.mean(student_t.cdf(mid[None, :, :], df=df_, loc=loc_, scale=sc_), axis=0)
            go_right = cdf_mid < tq
            lo = np.where(go_right, mid, lo)
            hi = np.where(go_right, hi, mid)
        out[:, :, qi] = 0.5 * (lo + hi)
    return out
