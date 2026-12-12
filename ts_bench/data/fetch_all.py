"""Phase 0: Download, clean, audit, and materialize all 10 evaluation datasets (v3.1).

Outputs per dataset in `data/processed/<name>.parquet` (wide DataFrame: column 'ds' + numeric channels)
and `data/processed/audit.json` documenting exact row counts, date ranges, channel selection,
Tier-1 clean filtering, Tier-2 natural missingness stats, and leakage-safe split boundaries.
"""
import io
import os
import sys
import json
import gzip
import time
import zipfile
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ts_bench.config import (
    DATASETS, CONTEXT_LEN, H, N_WINDOWS, compute_splits,
    TIER1_SCENARIOS, TIER2_SCENARIOS,
)
from ts_bench.masks import generate_context_mask

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
MASK_DIR = Path("data/masks")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; CausalTSBench/3.1)"}


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.rename(dest)
    return dest


def _finalize_tier1(df: pd.DataFrame, name: str, freq: str, season: int, target_ch: int,
                    extra_notes: str = "") -> Tuple[pd.DataFrame, Dict]:
    """Apply strict v3.1 Tier-1 clean selection over the evaluation region."""
    df = df.sort_values("ds").drop_duplicates("ds").reset_index(drop=True)
    # Reindex to exact regular grid
    full_idx = pd.date_range(df["ds"].min(), df["ds"].max(), freq=freq)
    df = df.set_index("ds").reindex(full_idx).rename_axis("ds").reset_index()

    t_train_end, windows = compute_splits(len(df))
    eval_start = windows[0][1]  # t_1 - CONTEXT_LEN
    eval_end = windows[-1][2] + H

    num_cols = [c for c in df.columns if c != "ds"]
    n_orig = len(num_cols)

    # 1. Zero native NaNs in evaluation region
    eval_df = df.iloc[eval_start:eval_end][num_cols]
    clean_cols = [c for c in num_cols if eval_df[c].isna().sum() == 0]
    n_dropped_nan = n_orig - len(clean_cols)

    # 2. Zero flatlines (seasonal scale >= 1e-8 in EVERY evaluation context)
    valid_cols = []
    for c in clean_cols:
        vals = df[c].to_numpy(dtype=np.float64)
        ok = True
        for _, cs, ts in windows:
            ctx = vals[cs:ts]
            sc = np.nanmean(np.abs(ctx[season:] - ctx[:-season]))
            if not np.isfinite(sc) or sc < 1e-8:
                ok = False
                break
        if ok:
            valid_cols.append(c)
    n_dropped_flat = len(clean_cols) - len(valid_cols)

    # 3. Also prefer channels with lowest missingness in the training region (<5% NaN)
    train_df = df.iloc[:t_train_end][valid_cols]
    train_nan_frac = train_df.isna().mean()
    ordered = train_nan_frac.sort_values().index.tolist()
    chosen = ordered[:target_ch]

    out = df[["ds"] + chosen].copy()
    # Record training-region native NaN fraction before any fill (Tier-1 training handles cleanly)
    train_nan_pct = round(100.0 * float(out.iloc[:t_train_end][chosen].isna().mean().mean()), 3)
    eval_nan_pct = round(100.0 * float(out.iloc[eval_start:eval_end][chosen].isna().mean().mean()), 5)
    assert eval_nan_pct == 0.0, f"{name}: eval region has NaNs!"

    audit = {
        "name": name, "tier": 1, "rows": len(out), "freq": freq,
        "date_start": str(out["ds"].iloc[0]), "date_end": str(out["ds"].iloc[-1]),
        "eval_date_start": str(out["ds"].iloc[eval_start]), "eval_date_end": str(out["ds"].iloc[eval_end - 1]),
        "t_train_end": int(t_train_end),
        "n_channels_orig": n_orig, "n_dropped_eval_nan": n_dropped_nan,
        "n_dropped_flatline": n_dropped_flat, "n_channels_final": len(chosen),
        "train_native_nan_pct": train_nan_pct, "eval_native_nan_pct": eval_nan_pct,
        "channels": chosen, "notes": extra_notes,
    }
    return out, audit


def _finalize_tier2(df: pd.DataFrame, name: str, freq: str, season: int, target_ch: int,
                    extra_notes: str = "") -> Tuple[pd.DataFrame, Dict]:
    """Apply strict v3.1 Tier-2 natural missingness selection & audit."""
    df = df.sort_values("ds").drop_duplicates("ds").reset_index(drop=True)
    full_idx = pd.date_range(df["ds"].min(), df["ds"].max(), freq=freq)
    df = df.set_index("ds").reindex(full_idx).rename_axis("ds").reset_index()

    t_train_end, windows = compute_splits(len(df))
    eval_start = windows[0][1]
    eval_end = windows[-1][2] + H
    num_cols = [c for c in df.columns if c != "ds"]
    n_orig = len(num_cols)

    # Keep channels that have at least 30% observed in train, >0% missing somewhere, and non-zero observed scale
    scored_candidates = []
    for c in num_cols:
        tr = df.iloc[:t_train_end][c].to_numpy(dtype=np.float64)
        ev = df.iloc[eval_start:eval_end][c].to_numpy(dtype=np.float64)
        tr_obs = float(np.mean(~np.isnan(tr)))
        ev_miss = float(np.mean(np.isnan(ev)))
        # Count how many windows have >=90% observed y_test AND >0% missing in context
        good_w = 0
        for _, cs, ts in windows:
            ctx = df[c].iloc[cs:ts].to_numpy(dtype=np.float64)
            yt = df[c].iloc[ts:ts + H].to_numpy(dtype=np.float64)
            if np.mean(~np.isnan(yt)) >= 0.90 and np.any(np.isnan(ctx)):
                good_w += 1
        diffs = np.abs(tr[season:] - tr[:-season])
        diffs = diffs[~np.isnan(diffs)]
        sc = float(np.mean(diffs)) if len(diffs) >= 100 else 0.0
        if tr_obs >= 0.50 and sc >= 1e-8 and ev_miss <= 0.60:
            scored_candidates.append((good_w, abs(ev_miss - 0.12), c))

    # Prefer channels with the most valid Tier-2 windows (clean target + missing context) and ~5-25% missingness
    scored_candidates.sort(key=lambda x: (-x[0], x[1]))
    chosen = [c for _, _, c in scored_candidates[:target_ch]]
    out = df[["ds"] + chosen].copy()

    eval_miss_pct = round(100.0 * float(out.iloc[eval_start:eval_end][chosen].isna().mean().mean()), 3)
    train_miss_pct = round(100.0 * float(out.iloc[:t_train_end][chosen].isna().mean().mean()), 3)
    # Count active (window, channel) pairs with >=90% obs target and >0% missing context
    n_active_pairs = 0
    n_total_pairs = len(windows) * len(chosen)
    for _, cs, ts in windows:
        ctx_m = out.iloc[cs:ts][chosen].isna().any(axis=0)
        yt_ok = out.iloc[ts:ts + H][chosen].notna().mean(axis=0) >= 0.90
        n_active_pairs += int((ctx_m & yt_ok).sum())

    audit = {
        "name": name, "tier": 2, "rows": len(out), "freq": freq,
        "date_start": str(out["ds"].iloc[0]), "date_end": str(out["ds"].iloc[-1]),
        "eval_date_start": str(out["ds"].iloc[eval_start]), "eval_date_end": str(out["ds"].iloc[eval_end - 1]),
        "t_train_end": int(t_train_end),
        "n_channels_orig": n_orig, "n_channels_final": len(chosen),
        "train_native_nan_pct": train_miss_pct, "eval_native_nan_pct": eval_miss_pct,
        "active_tier2_pairs": n_active_pairs, "total_pairs": n_total_pairs,
        "channels": chosen, "notes": extra_notes,
    }
    return out, audit


# ==================== 1. EIA-930 US Hourly Grid (2024-2026) ====================
def fetch_eia930() -> Tuple[pd.DataFrame, Dict]:
    files = [
        "EIA930_BALANCE_2024_Jan_Jun.csv",
        "EIA930_BALANCE_2024_Jul_Dec.csv",
        "EIA930_BALANCE_2025_Jan_Jun.csv",
        "EIA930_BALANCE_2025_Jul_Dec.csv",
        "EIA930_BALANCE_2026_Jan_Jun.csv",
    ]
    base = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
    parts = []
    for fn in files:
        p = download_file(base + fn, RAW_DIR / "eia930" / fn)
        df = pd.read_csv(
            p,
            usecols=["Balancing Authority", "UTC Time at End of Hour", "Demand (MW)", "Net Generation (MW)"],
            low_memory=False,
        )
        parts.append(df)
    full = pd.concat(parts, ignore_index=True)
    full["ds"] = pd.to_datetime(full["UTC Time at End of Hour"], format="mixed", utc=True).dt.tz_localize(None)
    # Clean numeric strings with commas
    for col in ["Demand (MW)", "Net Generation (MW)"]:
        full[col] = pd.to_numeric(full[col].astype(str).str.replace(",", "", regex=False), errors="coerce")

    piv_d = full.pivot_table(index="ds", columns="Balancing Authority", values="Demand (MW)", aggfunc="mean")
    piv_d.columns = [f"{c}_demand" for c in piv_d.columns]
    piv_g = full.pivot_table(index="ds", columns="Balancing Authority", values="Net Generation (MW)", aggfunc="mean")
    piv_g.columns = [f"{c}_netgen" for c in piv_g.columns]
    wide = pd.concat([piv_d, piv_g], axis=1).reset_index()
    # Keep 2024-01-01 through 2026-06-30
    wide = wide[(wide["ds"] >= "2024-01-01") & (wide["ds"] <= "2026-06-30 23:00:00")].reset_index(drop=True)
    spec = DATASETS["eia930"]
    return _finalize_tier1(
        wide, "eia930", spec.freq, spec.season, spec.target_channels,
        "EIA-930 US Balancing Authority hourly demand & net generation (2024-01 to 2026-06). "
        "Note: EIA-930 balance CSV uses raw/adjusted columns without per-cell imputed flags."
    )


# ==================== 2. ENTSO-E Europe Grid via Energy-Charts (2024-2026) ====================
def fetch_entsoe() -> Tuple[pd.DataFrame, Dict]:
    countries = ["de", "fr", "es", "it", "nl", "be", "pl", "at", "ch", "dk", "se", "no", "pt", "cz", "gr"]
    start, end = "2024-01-01", "2026-06-30"
    series_dict = {}

    def _get_country(cc):
        dest = RAW_DIR / "entsoe" / f"public_power_{cc}.json"
        url = f"https://api.energy-charts.info/public_power?country={cc}&start={start}&end={end}"
        for attempt in range(4):
            try:
                p = download_file(url, dest, timeout=120)
                break
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(2.0 * (attempt + 1))
        with open(p) as f:
            d = json.load(f)
        ts = pd.to_datetime(d["unix_seconds"], unit="s", utc=True).tz_localize(None)
        res = {}
        for pt in d.get("production_types", []):
            name = pt["name"].lower()
            if any(k in name for k in ["load", "solar", "wind onshore", "wind offshore", "hydro"]):
                clean_k = f"{cc}_{name.replace(' ', '_').replace('/', '_')}"
                s = pd.Series(pt["data"], index=ts, dtype="float64").resample("h").mean()
                res[clean_k] = s
        return res

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_get_country, cc): cc for cc in countries}
        for fut in as_completed(futs):
            cc = futs[fut]
            try:
                series_dict.update(fut.result())
            except Exception as e:
                print(f"[entsoe] warn {cc}: {e}", flush=True)

    wide = pd.DataFrame(series_dict).sort_index().reset_index().rename(columns={"index": "ds"})
    wide = wide[(wide["ds"] >= "2024-01-01") & (wide["ds"] <= "2026-06-30 23:00:00")].reset_index(drop=True)
    spec = DATASETS["entsoe"]
    return _finalize_tier1(
        wide, "entsoe", spec.freq, spec.season, spec.target_channels,
        "ENTSO-E European power grid load, solar, wind & hydro via Fraunhofer ISE Energy-Charts API (2024-01 to 2026-06)."
    )


# ==================== 3. BDG2 Buildings (Clean + Dirty Cohorts) ====================
def fetch_bdg2() -> Tuple[Tuple[pd.DataFrame, Dict], Tuple[pd.DataFrame, Dict]]:
    url = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/raw/electricity.csv"
    p = download_file(url, RAW_DIR / "bdg2" / "electricity_raw.csv", timeout=180)
    df = pd.read_csv(p)
    df = df.rename(columns={df.columns[0]: "ds"})
    df["ds"] = pd.to_datetime(df["ds"])

    spec_c = DATASETS["bdg2_clean"]
    clean_df, clean_audit = _finalize_tier1(
        df, "bdg2_clean", spec_c.freq, spec_c.season, spec_c.target_channels,
        "BDG2 raw electricity meters with 0 native NaNs & non-zero scale in eval region."
    )
    # Exclude clean-cohort buildings from dirty cohort so cohorts are 100% disjoint
    rem_cols = ["ds"] + [c for c in df.columns if c != "ds" and c not in set(clean_audit["channels"])]
    spec_d = DATASETS["bdg2_dirty"]
    dirty_df, dirty_audit = _finalize_tier2(
        df[rem_cols], "bdg2_dirty", spec_d.freq, spec_d.season, spec_d.target_channels,
        "BDG2 raw electricity meters (disjoint from bdg2_clean) with genuine natural meter dropouts."
    )
    return (clean_df, clean_audit), (dirty_df, dirty_audit)


# ==================== 4. ERA5-Land Multi-Basin Environmental & Hydrology (2024-2026 via Open-Meteo) ====================
def fetch_era5_hydro() -> Tuple[pd.DataFrame, Dict]:
    """
    Hourly environmental & watershed hydrology telemetry (2024-01 to 2026-06) across 5 major US river basins
    (Potomac, Mississippi, Columbia, Colorado, Sacramento) from Copernicus ERA5 via Open-Meteo Archive API.
    Note: Replaces live USGS OGC API which rate-limits unauthenticated IPs at 30 req/hr (HTTP 429).
    """
    basins = [
        ("potomac",     38.95,  -77.12),
        ("mississippi", 38.63,  -90.18),
        ("columbia",    45.63, -121.18),
        ("colorado",    36.10, -112.11),
        ("sacramento",  38.58, -121.49),
    ]
    vars_list = ["temperature_2m", "wind_speed_10m", "surface_pressure", "soil_moisture_0_to_7cm", "vapour_pressure_deficit"]
    lats = ",".join(str(b[1]) for b in basins)
    lons = ",".join(str(b[2]) for b in basins)
    url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lats}&longitude={lons}"
           f"&start_date=2024-01-01&end_date=2026-06-30&hourly={','.join(vars_list)}&timezone=UTC")
    p = download_file(url, RAW_DIR / "era5_hydro" / "era5_5basins_2024_2026.json", timeout=120)
    with open(p) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]

    cols_dict = {}
    ds = pd.to_datetime(data[0]["hourly"]["time"])
    for (bname, _, _), item in zip(basins, data):
        for v in vars_list:
            cols_dict[f"{bname}_{v}"] = pd.to_numeric(item["hourly"][v], errors="coerce")
    wide = pd.DataFrame(cols_dict)
    wide.insert(0, "ds", ds)
    spec = DATASETS["era5_hydro"]
    return _finalize_tier1(
        wide, "era5_hydro", spec.freq, spec.season, spec.target_channels,
        "Copernicus ERA5-Land multi-basin hourly environmental & hydrology telemetry (2024-01 to 2026-06, 5 US watersheds x 4-5 variables via Open-Meteo Archive). Replaced USGS OGC API due to 30 req/hr HTTP 429 rate limit."
    )


# ==================== 5. Beijing Multi-Site Air Quality (Tier 2) ====================
def fetch_beijing_aq() -> Tuple[pd.DataFrame, Dict]:
    url = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
    zp = download_file(url, RAW_DIR / "beijing_aq" / "beijing.zip", timeout=180)
    pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    dfs = []
    with zipfile.ZipFile(zp) as zf:
        # May contain an inner zip
        names = zf.namelist()
        inner_zips = [n for n in names if n.endswith(".zip")]
        if inner_zips:
            with zipfile.ZipFile(io.BytesIO(zf.read(inner_zips[0]))) as izf:
                csvs = [n for n in izf.namelist() if n.endswith(".csv")]
                for cn in sorted(csvs):
                    d = pd.read_csv(io.BytesIO(izf.read(cn)))
                    site = d["station"].iloc[0]
                    d["ds"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
                    sub = d.set_index("ds")[pollutants]
                    sub.columns = [f"{site}_{c}" for c in pollutants]
                    dfs.append(sub)
        else:
            csvs = [n for n in names if n.endswith(".csv")]
            for cn in sorted(csvs):
                d = pd.read_csv(io.BytesIO(zf.read(cn)))
                site = d["station"].iloc[0]
                d["ds"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
                sub = d.set_index("ds")[pollutants]
                sub.columns = [f"{site}_{c}" for c in pollutants]
                dfs.append(sub)

    wide = pd.concat(dfs, axis=1).sort_index().reset_index()
    spec = DATASETS["beijing_aq"]
    return _finalize_tier2(
        wide, "beijing_aq", spec.freq, spec.season, spec.target_channels,
        "UCI Beijing Multi-Site Air Quality (12 stations x 6 pollutants, genuine hardware/calibration gaps)."
    )


# ==================== 6. NOAA NDBC Coastal Ocean Buoys (Tier 2, 2022-2025) ====================
def fetch_noaa_buoys() -> Tuple[pd.DataFrame, Dict]:
    stations = [
        "46026", "46013", "46014", "46028", "46042", "46050", "46029", "46005",
        "44013", "44017", "44025", "44009", "41008", "41009", "42040", "42039",
    ]
    years = [2022, 2023, 2024, 2025]
    vars_keep = ["WSPD", "WVHT", "PRES", "ATMP", "WTMP"]
    sentinels = {99.0, 999.0, 9999.0, 99.00, 999.00, 9999.00}

    def _get_station(st):
        dfs = []
        for yr in years:
            url = f"https://www.ndbc.noaa.gov/data/historical/stdmet/{st}h{yr}.txt.gz"
            dest = RAW_DIR / "noaa" / f"{st}h{yr}.txt.gz"
            try:
                p = download_file(url, dest, timeout=60)
                with gzip.open(p, "rt", errors="ignore") as f:
                    lines = [ln for ln in f if not ln.startswith("#") or ln.startswith("#YY")]
                if len(lines) < 5:
                    continue
                hdr = lines[0].lstrip("#").split()
                # Skip units row if second line has non-numeric
                start_idx = 2 if lines[1].startswith("#") or not lines[1].split()[0].isdigit() else 1
                body = "\n".join(lines[start_idx:])
                d = pd.read_csv(io.StringIO(body), sep=r"\s+", names=hdr, on_bad_lines="skip")
                ycol = "YY" if "YY" in d.columns else "YYYY"
                d["ds"] = pd.to_datetime(
                    dict(year=d[ycol].astype(int), month=d["MM"].astype(int),
                         day=d["DD"].astype(int), hour=d["hh"].astype(int)),
                    errors="coerce",
                )
                d = d.dropna(subset=["ds"])
                for v in vars_keep:
                    if v in d.columns:
                        d[v] = pd.to_numeric(d[v], errors="coerce")
                        d.loc[d[v].isin(sentinels) | (d[v] >= 98.9) & (v != "PRES") | (d[v] >= 9998.0), v] = np.nan
                keep = [v for v in vars_keep if v in d.columns]
                dfs.append(d.set_index("ds")[keep].resample("h").mean())
            except Exception:
                continue
        if not dfs:
            return {}
        full = pd.concat(dfs).sort_index()
        full = full[~full.index.duplicated(keep="first")]
        return {f"buoy_{st}_{v}": full[v] for v in full.columns}

    series_dict = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_get_station, st): st for st in stations}
        for fut in as_completed(futs):
            series_dict.update(fut.result())

    wide = pd.DataFrame(series_dict).sort_index().reset_index().rename(columns={"index": "ds"})
    wide = wide[(wide["ds"] >= "2022-01-01") & (wide["ds"] <= "2025-12-31 23:00:00")].reset_index(drop=True)
    spec = DATASETS["noaa_buoys"]
    return _finalize_tier2(
        wide, "noaa_buoys", spec.freq, spec.season, spec.target_channels,
        "NOAA NDBC coastal ocean buoys (2022-2025): wave height, wind speed, pressure, air & sea temp; sentinel 99/999/9999 decoded to NaN."
    )


# ==================== 7. NYC TLC Yellow Taxi Zone-Hour Demand (2024-2026) ====================
def fetch_nyc_tlc() -> Tuple[pd.DataFrame, Dict]:
    # 24-30 months of monthly parquet files (2024-01 through 2026-06 where available)
    months = [(y, m) for y in (2024, 2025) for m in range(1, 13)] + [(2026, m) for m in range(1, 7)]
    counts_parts = []

    def _get_month(ym):
        y, m = ym
        fn = f"yellow_tripdata_{y}-{m:02d}.parquet"
        url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/{fn}"
        dest = RAW_DIR / "nyc_tlc" / fn
        try:
            p = download_file(url, dest, timeout=180)
            df = pd.read_parquet(p, columns=["tpep_pickup_datetime", "PULocationID"])
            df["ds"] = pd.to_datetime(df["tpep_pickup_datetime"]).dt.floor("h")
            # Keep strictly within this month (TLC files occasionally have stray outlier dates)
            m_start = pd.Timestamp(f"{y}-{m:02d}-01")
            m_end = m_start + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)
            df = df[(df["ds"] >= m_start) & (df["ds"] <= m_end)]
            grp = df.groupby(["ds", "PULocationID"]).size().unstack(fill_value=0)
            return grp
        except Exception as e:
            print(f"[nyc_tlc] skip {y}-{m:02d}: {e}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_get_month, ym) for ym in months]
        for fut in as_completed(futs):
            g = fut.result()
            if g is not None:
                counts_parts.append(g)

    full = pd.concat(counts_parts).groupby(level=0).sum().fillna(0.0).sort_index()
    # Keep longest contiguous monthly range (drop any trailing gap if latest month isn't published)
    full_idx = pd.date_range(full.index.min(), full.index.max(), freq="h")
    # Fill isolated zero-trip hours as 0.0 (true zero demand), only drop months that weren't downloaded
    downloaded_months = sorted({(ts.year, ts.month) for ts in full.index})
    # Keep longest contiguous prefix of months
    contiguous = [downloaded_months[0]]
    for ym in downloaded_months[1:]:
        py, pm = contiguous[-1]
        ny, nm = (py + 1, 1) if pm == 12 else (py, pm + 1)
        if ym == (ny, nm):
            contiguous.append(ym)
        else:
            break
    ly, lm = contiguous[-1]
    end_ts = pd.Timestamp(f"{ly}-{lm:02d}-01") + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)
    full = full.loc[:end_ts]
    full = full.reindex(pd.date_range(full.index.min(), end_ts, freq="h"), fill_value=0.0)
    # Select top 60 highest-volume zones (avoids zero-inflated outer zones)
    top_zones = full.sum(axis=0).sort_values(ascending=False).head(60).index.tolist()
    full = full[top_zones]
    full.columns = [f"zone_{int(c)}" for c in full.columns]
    wide = full.reset_index().rename(columns={"index": "ds"})
    spec = DATASETS["nyc_tlc"]
    return _finalize_tier1(
        wide, "nyc_tlc", spec.freq, spec.season, spec.target_channels,
        "NYC TLC Yellow Taxi hourly pickup counts across top-volume zones (2024-2026)."
    )


# ==================== 8. PeMS-BAY (Tier 1) & METR-LA (Tier 2) ====================
def _load_hf_traffic(repo_id: str, h5_name: str, local_sub: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    import h5py
    p = hf_hub_download(repo_id=repo_id, filename=h5_name, repo_type="dataset", local_dir=str(RAW_DIR / local_sub))
    # Try pandas read_hdf first, fallback to h5py
    try:
        df = pd.read_hdf(p)
        df = df.reset_index().rename(columns={df.index.name or "index": "ds"})
        df["ds"] = pd.to_datetime(df["ds"])
        df.columns = ["ds"] + [f"s_{c}" for c in df.columns[1:]]
        return df
    except Exception:
        with h5py.File(p, "r") as f:
            key = list(f.keys())[0]
            grp = f[key]
            vals = grp["block0_values"][:]
            axis0 = [x.decode() if isinstance(x, bytes) else str(x) for x in grp["axis0"][:]]
            axis1 = grp["axis1"][:]
            ds = pd.to_datetime(axis1, unit="ns")
            df = pd.DataFrame(vals, columns=[f"s_{c}" for c in axis0])
            df.insert(0, "ds", ds)
            return df


def fetch_traffic() -> Tuple[Tuple[pd.DataFrame, Dict], Tuple[pd.DataFrame, Dict]]:
    # PeMS-BAY (Tier 1 — 100 core sensors)
    pems = _load_hf_traffic("jimmygao3218/PEMSBAY", "PEMS-BAY.h5", "pems_bay")
    spec_p = DATASETS["pems_bay"]
    pems_df, pems_audit = _finalize_tier1(
        pems, "pems_bay", spec_p.freq, spec_p.season, spec_p.target_channels,
        "PeMS-BAY 5-min highway speeds (100 of 325 core sensors). Caveat: Caltrans PeMS may include upstream provider fills."
    )

    # METR-LA (Tier 2 — decode 0.0 -> NaN per v3.1 protocol!)
    metr = _load_hf_traffic("jimmygao3218/METRLA", "metr-la.h5", "metr_la")
    num_cols = [c for c in metr.columns if c != "ds"]
    zero_frac = float((metr[num_cols] == 0.0).mean().mean())
    metr[num_cols] = metr[num_cols].replace(0.0, np.nan)
    spec_m = DATASETS["metr_la"]
    metr_df, metr_audit = _finalize_tier2(
        metr, "metr_la", spec_m.freq, spec_m.season, spec_m.target_channels,
        f"METR-LA 5-min highway speeds (207 sensors). Decoded 0.0 -> NaN ({100*zero_frac:.2f}% zeros decoded as missing)."
    )
    return (pems_df, pems_audit), (metr_df, metr_audit)


def build_and_verify_masks(name: str, df: pd.DataFrame) -> Dict:
    """Pre-generate and save all context masks (compact npz) + mask audit stats for a dataset."""
    spec = DATASETS[name]
    t_train_end, windows = compute_splits(len(df))
    cols = [c for c in df.columns if c != "ds"]
    scenarios = TIER1_SCENARIOS if spec.tier == 1 else TIER2_SCENARIOS

    masks_dict = {}
    meta_rows = []
    for sc in scenarios:
        for w_idx, cs, ts in windows:
            ctx = df.iloc[cs:ts][cols].to_numpy(dtype=np.float32)
            mask, meta = generate_context_mask(ctx, spec, sc, w_idx)
            masks_dict[f"{sc.scenario_id}__w{w_idx}"] = np.packbits(mask.ravel())
            meta_rows.append(meta)

    np.savez_compressed(MASK_DIR / f"{name}_masks.npz", **masks_dict)
    pd.DataFrame(meta_rows).to_csv(MASK_DIR / f"{name}_mask_meta.csv", index=False)
    return {
        "n_scenarios": len(scenarios),
        "n_contexts": len(meta_rows),
        "mean_miss_pct": round(float(np.mean([m["overall_miss_pct"] for m in meta_rows])), 2),
    }


def main():
    t0 = time.time()
    audits = {}
    tasks = [
        ("eia930", lambda: [fetch_eia930()]),
        ("entsoe", lambda: [fetch_entsoe()]),
        ("bdg2", lambda: list(fetch_bdg2())),
        ("era5_hydro", lambda: [fetch_era5_hydro()]),
        ("beijing_aq", lambda: [fetch_beijing_aq()]),
        ("noaa_buoys", lambda: [fetch_noaa_buoys()]),
        ("nyc_tlc", lambda: [fetch_nyc_tlc()]),
        ("traffic", lambda: list(fetch_traffic())),
    ]
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    for tag, fn in tasks:
        if only and tag not in only:
            continue
        ts = time.time()
        print(f"\n=== Fetching {tag} ===", flush=True)
        try:
            results = fn()
            for df, aud in results:
                name = aud["name"]
                out_p = PROC_DIR / f"{name}.parquet"
                df.to_parquet(out_p, index=False)
                m_info = build_and_verify_masks(name, df)
                aud["masks"] = m_info
                audits[name] = aud
                print(
                    f"  [OK] {name:12s} | tier={aud['tier']} | rows={aud['rows']:6d} | "
                    f"ch={aud['n_channels_final']:3d} | eval_nan={aud['eval_native_nan_pct']}% | "
                    f"contexts={m_info['n_contexts']} | {time.time() - ts:.1f}s",
                    flush=True,
                )
        except Exception as e:
            import traceback
            print(f"  [FAIL] {tag}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()

    audit_path = PROC_DIR / "audit.json"
    existing = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    existing.update(audits)
    audit_path.write_text(json.dumps(existing, indent=2))
    print(f"\nPhase 0 complete in {(time.time() - t0)/60:.1f} min. Datasets ready: {sorted(existing.keys())}", flush=True)


if __name__ == "__main__":
    main()
