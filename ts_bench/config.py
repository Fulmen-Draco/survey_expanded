"""Central configuration for Causal Imputation-for-Forecasting Benchmark v3.1."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

CONTEXT_LEN = 2048
H = 192
N_WINDOWS = 10
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DENSE_QUANTILES = [round(i / 100.0, 2) for i in range(1, 100)]  # 0.01..0.99 for RQ5b Chronos-2
EVAL_FRAC = 0.20  # final 20% of series hosts the 10 rolling test windows
DL_INPUT_SIZE = 512  # PatchTST & iTransformer input_size
MASTER_SEED = 2026

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    domain: str
    tier: int               # 1 = clean controlled, 2 = natural missingness
    freq: str               # pandas freq string: "h" or "5min"
    season: int             # seasonal period m: 24 (hourly) or 288 (5-min)
    steps_per_hour: int     # 1 (hourly) or 12 (5-min)
    regime: str             # "hourly" or "5min"
    is_recent: bool         # True if eval windows are in 2024-2026
    target_channels: int


DATASETS: Dict[str, DatasetSpec] = {
    # Tier 1 — Clean Controlled (5 hourly primary + 1 5-min separate regime)
    "eia930":       DatasetSpec("eia930",       "energy",      1, "h",    24,  1,  "hourly", True,  30),
    "entsoe":       DatasetSpec("entsoe",       "energy",      1, "h",    24,  1,  "hourly", True,  30),
    "bdg2_clean":   DatasetSpec("bdg2_clean",   "energy",      1, "h",    24,  1,  "hourly", False, 40),
    "era5_hydro":   DatasetSpec("era5_hydro",   "environment", 1, "h",    24,  1,  "hourly", True,  20),
    "nyc_tlc":      DatasetSpec("nyc_tlc",      "mobility",    1, "h",    24,  1,  "hourly", True,  40),
    "pems_bay":     DatasetSpec("pems_bay",     "mobility",    1, "5min", 288, 12, "5min",   False, 100),
    # Tier 2 — Natural Missingness Validation
    "bdg2_dirty":   DatasetSpec("bdg2_dirty",   "energy",      2, "h",    24,  1,  "hourly", False, 40),
    "beijing_aq":   DatasetSpec("beijing_aq",   "environment", 2, "h",    24,  1,  "hourly", False, 72),
    "noaa_buoys":   DatasetSpec("noaa_buoys",   "environment", 2, "h",    24,  1,  "hourly", True,  45),
    "metr_la":      DatasetSpec("metr_la",      "mobility",    2, "5min", 288, 12, "5min",   False, 207),
}

TIER1_HOURLY = ["eia930", "entsoe", "bdg2_clean", "era5_hydro", "nyc_tlc"]
TIER1_ALL = TIER1_HOURLY + ["pems_bay"]
TIER2_ALL = ["bdg2_dirty", "beijing_aq", "noaa_buoys", "metr_la"]
ALL_DATASETS = TIER1_ALL + TIER2_ALL

# Anchor datasets for 3-seed supervised DL variance check and RQ5b multiple-imputation ablation
MULTI_SEED_DATASETS = ["eia930", "pems_bay"]
RQ5B_DATASETS = ["eia930", "era5_hydro", "beijing_aq"]

@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    family: str             # "mcar", "block", "boundary", "cross_channel", "partial_channel", "peak_mnar"
    rate: float             # target context missingness rate (0.08..0.48)
    seed: int
    block_hours: Optional[int] = None   # physical hours (converted using steps_per_hour)
    boundary_hours: Optional[int] = None


def build_tier1_scenarios() -> List[ScenarioSpec]:
    """15 Tier-1 scenarios per dataset (8 Sweep A MCAR + 7 Sweep B structured)."""
    return [
        # Sweep A: Dose-response MCAR (8 configs)
        ScenarioSpec("A1_mcar08_s0", "mcar", 0.08, seed=101),
        ScenarioSpec("A2_mcar16_s0", "mcar", 0.16, seed=201),
        ScenarioSpec("A2_mcar16_s1", "mcar", 0.16, seed=202),
        ScenarioSpec("A2_mcar16_s2", "mcar", 0.16, seed=203),
        ScenarioSpec("A3_mcar32_s0", "mcar", 0.32, seed=301),
        ScenarioSpec("A4_mcar48_s0", "mcar", 0.48, seed=401),
        ScenarioSpec("A4_mcar48_s1", "mcar", 0.48, seed=402),
        ScenarioSpec("A4_mcar48_s2", "mcar", 0.48, seed=403),
        # Sweep B: Structured real-world mechanisms at fixed 16% (7 configs)
        ScenarioSpec("B1_block6h",   "block",           0.16, seed=501, block_hours=6),
        ScenarioSpec("B2_block24h",  "block",           0.16, seed=502, block_hours=24),
        ScenarioSpec("B3_block168h", "block",           0.16, seed=503, block_hours=168),  # capped to 72h on 5-min
        ScenarioSpec("B4_bound48h",  "boundary",        0.16, seed=504, boundary_hours=48),  # 4h on 5-min
        ScenarioSpec("B5_cross24h",  "cross_channel",   0.16, seed=505, block_hours=24),
        ScenarioSpec("B6_partial24h","partial_channel", 0.16, seed=506, block_hours=24),
        ScenarioSpec("B7_peakmnar",  "peak_mnar",       0.16, seed=507, block_hours=6),
    ]


TIER1_SCENARIOS = build_tier1_scenarios()
TIER2_SCENARIOS = [ScenarioSpec("T2_natural", "natural", -1.0, seed=0)]


def compute_splits(n_rows: int) -> Tuple[int, List[Tuple[int, int, int]]]:
    """
    Compute strictly leakage-safe (T_train_end, windows).
    windows: list of (w_idx 1..10, ctx_start, test_start) where:
      - test windows span the final EVAL_FRAC (20%) of the series
      - T_train_end = t_1 - CONTEXT_LEN (ZERO overlap between training and earliest context!)
    """
    eval_span = max(int(round(n_rows * EVAL_FRAC)), N_WINDOWS * H)
    first_test_start = n_rows - eval_span
    last_test_start = n_rows - H
    assert first_test_start >= CONTEXT_LEN + 1024, (
        f"Series too short ({n_rows}) for clean train split + CONTEXT_LEN={CONTEXT_LEN} + eval_span={eval_span}"
    )
    stride = max(H, (last_test_start - first_test_start) // (N_WINDOWS - 1))
    # Anchor the last window at n_rows - H and step backwards so all 10 windows fit strictly inside [first_test_start, n_rows - H]
    test_starts = [last_test_start - (N_WINDOWS - 1 - w) * stride for w in range(N_WINDOWS)]
    assert test_starts[0] >= CONTEXT_LEN + 512, f"Insufficient pre-context history: t1={test_starts[0]}"
    t_train_end = test_starts[0] - CONTEXT_LEN
    windows = [(w + 1, ts - CONTEXT_LEN, ts) for w, ts in enumerate(test_starts)]
    return t_train_end, windows
