"""Strictly controlled missingness mask generators for Tier-1 scenarios (v3.1).

Every Tier-1 mask is enforced directly inside each (CONTEXT_LEN, C) window to within
+-0.5 percentage points of the target rate and drawn independently per window.
Convention: mask == True means MISSING (will be set to NaN); mask == False means OBSERVED.
"""
from typing import Dict, List, Tuple
import numpy as np
from .config import DatasetSpec, ScenarioSpec, H


def _exact_count(total: int, rate: float) -> int:
    return int(round(total * rate))


def _place_blocks_1d(length: int, block_len: int, target_missing: int, rng: np.random.Generator,
                     weights: np.ndarray = None) -> np.ndarray:
    """Place contiguous blocks of length `block_len` in a 1D boolean mask to match `target_missing` closely."""
    mask = np.zeros(length, dtype=bool)
    if target_missing <= 0:
        return mask
    block_len = max(1, min(block_len, length))
    max_start = length - block_len
    starts = np.arange(max_start + 1)

    if weights is not None:
        # Weight each candidate start by mean weight over its block
        cs = np.concatenate([[0.0], np.cumsum(weights)])
        bw = (cs[starts + block_len] - cs[starts]) / block_len
        bw = np.maximum(bw, 1e-12)
        probs = bw / bw.sum()
    else:
        probs = None

    attempts = 0
    while mask.sum() < target_missing and attempts < 2000:
        attempts += 1
        rem = target_missing - int(mask.sum())
        bl = min(block_len, rem) if rem < block_len else block_len
        if bl < block_len:
            s = int(rng.integers(0, length - bl + 1))
        else:
            s = int(rng.choice(starts, p=probs)) if probs is not None else int(rng.integers(0, max_start + 1))
        mask[s:s + bl] = True

    # Fine-tune if slightly under or over
    diff = int(mask.sum()) - target_missing
    if diff < 0:
        obs_idx = np.flatnonzero(~mask)
        if len(obs_idx) > 0:
            pick = rng.choice(obs_idx, size=min(-diff, len(obs_idx)), replace=False)
            mask[pick] = True
    elif diff > 0:
        miss_idx = np.flatnonzero(mask)
        pick = rng.choice(miss_idx, size=min(diff, len(miss_idx)), replace=False)
        mask[pick] = False
    return mask


def generate_context_mask(
    ctx_values: np.ndarray,
    spec: DatasetSpec,
    scenario: ScenarioSpec,
    window_idx: int,
) -> Tuple[np.ndarray, Dict]:
    """
    Generate boolean mask (True = missing) of shape (L, C) for one context window.
    Returns (mask, metadata_dict).
    """
    L, C = ctx_values.shape
    seed = (scenario.seed * 1009 + window_idx * 97 + abs(hash(spec.name)) % 10000) % (2**32 - 1)
    rng = np.random.default_rng(seed)

    if scenario.family == "natural":
        mask = np.isnan(ctx_values)
        degraded_channels = list(range(C))
    else:
        total = L * C
        target_total = _exact_count(total, scenario.rate)
        mask = np.zeros((L, C), dtype=bool)
        degraded_channels = list(range(C))

        if scenario.family == "mcar":
            flat_idx = rng.choice(total, size=target_total, replace=False)
            mask.ravel()[flat_idx] = True

        elif scenario.family == "block":
            bh = scenario.block_hours
            if spec.regime == "5min" and bh == 168:
                bh = 72  # 72h = 864 steps on 5-min (168h = 2016 would be nearly entire 2048 context)
            bl = bh * spec.steps_per_hour
            per_ch = _exact_count(L, scenario.rate)
            for c in range(C):
                mask[:, c] = _place_blocks_1d(L, bl, per_ch, rng)

        elif scenario.family == "boundary":
            bh = 4 if spec.regime == "5min" else scenario.boundary_hours  # 48h hourly / 4h (48 steps) 5-min
            bl = bh * spec.steps_per_hour
            mask[L - bl:, :] = True
            already = int(mask.sum())
            rem = max(0, target_total - already)
            if rem > 0:
                prefix_total = (L - bl) * C
                pick = rng.choice(prefix_total, size=min(rem, prefix_total), replace=False)
                prefix_view = mask[:L - bl, :].ravel()
                prefix_view[pick] = True
                mask[:L - bl, :] = prefix_view.reshape(L - bl, C)

        elif scenario.family == "cross_channel":
            bl = scenario.block_hours * spec.steps_per_hour
            per_time = _exact_count(L, scenario.rate)
            time_mask = _place_blocks_1d(L, bl, per_time, rng)
            mask[time_mask, :] = True

        elif scenario.family == "partial_channel":
            bl = scenario.block_hours * spec.steps_per_hour
            n_deg = C // 2
            degraded_channels = sorted(rng.choice(C, size=n_deg, replace=False).tolist())
            # Degraded half gets ~32% so overall context rate == 16%
            deg_rate = min(0.95, scenario.rate * (C / max(1, n_deg)))
            per_ch = _exact_count(L, deg_rate)
            for c in degraded_channels:
                mask[:, c] = _place_blocks_1d(L, bl, per_ch, rng)

        elif scenario.family == "peak_mnar":
            bl = scenario.block_hours * spec.steps_per_hour
            per_ch = _exact_count(L, scenario.rate)
            for c in range(C):
                col = ctx_values[:, c]
                q80 = np.nanpercentile(col, 80)
                w = np.where(col >= q80, 3.0, 1.0)
                mask[:, c] = _place_blocks_1d(L, bl, per_ch, rng, weights=w)
        else:
            raise ValueError(f"Unknown scenario family: {scenario.family}")

        # Verify +-0.5 percentage point tolerance on synthetic scenarios
        actual_rate = float(mask.mean())
        assert abs(actual_rate - scenario.rate) <= 0.005 + 1e-9, (
            f"{spec.name} {scenario.scenario_id} w{window_idx}: "
            f"mask rate {actual_rate:.4f} outside target {scenario.rate:.4f} +-0.005"
        )

    steps_24h = 24 * spec.steps_per_hour
    meta = {
        "dataset": spec.name,
        "scenario_id": scenario.scenario_id,
        "window": window_idx,
        "overall_miss_pct": round(100.0 * float(mask.mean()), 3),
        "last_24h_miss_pct": round(100.0 * float(mask[-steps_24h:, :].mean()), 3),
        "last_H_miss_pct": round(100.0 * float(mask[-H:, :].mean()), 3),
        "n_missing": int(mask.sum()),
        "n_total": int(mask.size),
        "degraded_channels": degraded_channels if scenario.family == "partial_channel" else None,
    }
    return mask, meta
