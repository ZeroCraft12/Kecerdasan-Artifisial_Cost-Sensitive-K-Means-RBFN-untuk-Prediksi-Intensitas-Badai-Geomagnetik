"""Data loading, NASA OMNI2 cleaning, leak-free split engineering, scaling, and EDA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    AUTOREGRESSIVE_DST_FEATURES,
    DATA_INTERIM_PATH,
    EXTREME_DST_THRESHOLD,
    HORIZONS,
    INTERPOLATION_LIMIT_HOURS,
    LAG_BASE_COLS,
    LAGS,
    MISSING_FLAG_COLS,
    OMNI2_FILL_VALUES,
    PHYSICS_FEATURES,
    REQUIRED_SOLAR_WIND_FEATURES,
    SPLIT_YEARS,
    SUPPORTING_OMNI2_FEATURES,
    TABLES_DIR,
)


@dataclass
class PreparedData:
    """Container for leak-free split datasets, scaled matrices, and metadata."""

    feature_cols: List[str]
    no_dst_feature_cols: List[str]
    target_cols: List[str]
    splits_raw_nan: Dict[str, pd.DataFrame]
    splits_df: Dict[str, pd.DataFrame]
    X_raw: Dict[str, pd.DataFrame]
    X_scaled: Dict[str, pd.DataFrame]
    y: Dict[str, pd.DataFrame]
    scaler: StandardScaler
    eda_summary: pd.DataFrame
    eda_kp_vs_dst: pd.DataFrame
    eda_cross_correlation: pd.DataFrame
    cleaning_audit: pd.DataFrame


def get_feature_columns() -> List[str]:
    """Return the exact ordered list of 53 model input features."""
    lag_cols = [f"{col}_lag_{lag}h" for col in LAG_BASE_COLS for lag in LAGS]
    return (
        list(REQUIRED_SOLAR_WIND_FEATURES)
        + list(SUPPORTING_OMNI2_FEATURES)
        + ["missing_flag"]
        + list(PHYSICS_FEATURES)
        + lag_cols
    )


def get_no_dst_feature_columns(feature_cols: List[str] | None = None) -> List[str]:
    """Return the 45-feature subset with all autoregressive Dst features removed."""
    cols = feature_cols if feature_cols is not None else get_feature_columns()
    excluded = set(AUTOREGRESSIVE_DST_FEATURES)
    return [c for c in cols if c not in excluded]


def load_and_replace_fill_values(parquet_path=DATA_INTERIM_PATH) -> pd.DataFrame:
    """Load interim OMNI2 parquet read-only, replace fill values with NaN, and compute missing_flag."""
    df = pd.read_parquet(parquet_path)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df = df.set_index("timestamp_utc")

    for col, fill_val in OMNI2_FILL_VALUES.items():
        if col not in df.columns:
            continue
        series = df[col].astype("float64")
        mask = np.isclose(series.to_numpy(), float(fill_val), rtol=0.0, atol=1e-6)
        series = series.mask(mask, np.nan)
        df[col] = series

    # Compute missing_flag BEFORE any interpolation
    df["missing_flag"] = df[MISSING_FLAG_COLS].isna().any(axis=1).astype("float64")
    return df


def split_chronologically(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split DataFrame strictly by year into Train (2015-2021), Val (2022-2023), Test (2024-2025)."""
    splits: Dict[str, pd.DataFrame] = {}
    for split_name, (start_year, end_year) in SPLIT_YEARS.items():
        mask = (df["year"] >= start_year) & (df["year"] <= end_year)
        splits[split_name] = df.loc[mask].copy()
    return splits


def _compute_eda_summary(splits_raw_nan: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute per-split and overall descriptive statistics on clean non-fill raw observations."""
    all_df = pd.concat([splits_raw_nan["train"], splits_raw_nan["val"], splits_raw_nan["test"]])
    groups = [("train", splits_raw_nan["train"]), ("val", splits_raw_nan["val"]), ("test", splits_raw_nan["test"]), ("all", all_df)]
    rows = []
    for name, sdf in groups:
        dst = sdf["dst"]
        rows.append(
            {
                "split": name,
                "start_utc": sdf.index.min().isoformat(),
                "end_utc": sdf.index.max().isoformat(),
                "n_hours": int(len(sdf)),
                "dst_mean": float(dst.mean()),
                "dst_std": float(dst.std()),
                "dst_min": float(dst.min()),
                "dst_median": float(dst.median()),
                "dst_max": float(dst.max()),
                "quiet_hours_gt_neg30": int((dst > -30.0).sum()),
                "weak_hours_neg50_to_neg30": int(((dst <= -30.0) & (dst > -50.0)).sum()),
                "moderate_hours_neg100_to_neg50": int(((dst <= -50.0) & (dst > -100.0)).sum()),
                "intense_hours_le_neg100": int((dst <= -100.0).sum()),
                "extreme_hours_lt_neg234": int((dst < EXTREME_DST_THRESHOLD).sum()),
                "bz_mean": float(sdf["bz_gsm"].mean()),
                "bz_min": float(sdf["bz_gsm"].min()),
                "vsw_mean": float(sdf["vsw"].mean()),
                "vsw_max": float(sdf["vsw"].max()),
                "missing_flag_count": int(sdf["missing_flag"].sum()),
                "missing_flag_pct": float(100.0 * sdf["missing_flag"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _compute_eda_kp_vs_dst(splits_raw_nan: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Quantify hourly continuity of Dst vs 3-hour step constancy of Kp*10."""
    all_df = pd.concat([splits_raw_nan["train"], splits_raw_nan["val"], splits_raw_nan["test"]])
    groups = [("train", splits_raw_nan["train"]), ("val", splits_raw_nan["val"]), ("test", splits_raw_nan["test"]), ("all", all_df)]
    rows = []
    for name, sdf in groups:
        block_ids = np.arange(len(sdf)) // 3
        dst_block_const = float(
            (sdf["dst"].groupby(block_ids).nunique() == 1).mean() * 100.0
        )
        kp_block_const = float(
            (sdf["kp_10"].groupby(block_ids).nunique() == 1).mean() * 100.0
        )
        dst_step_repeat = float((sdf["dst"].diff() == 0).iloc[1:].mean() * 100.0)
        kp_step_repeat = float((sdf["kp_10"].diff() == 0).iloc[1:].mean() * 100.0)
        rows.append(
            {
                "split": name,
                "n_hours": int(len(sdf)),
                "dst_unique_values": int(sdf["dst"].nunique()),
                "kp10_unique_values": int(sdf["kp_10"].nunique()),
                "dst_3h_block_constancy_pct": dst_block_const,
                "kp10_3h_block_constancy_pct": kp_block_const,
                "dst_consecutive_equal_pct": dst_step_repeat,
                "kp10_consecutive_equal_pct": kp_step_repeat,
                "pearson_r_dst_vs_kp10": float(sdf["dst"].corr(sdf["kp_10"], method="pearson")),
                "spearman_r_dst_vs_kp10": float(sdf["dst"].corr(sdf["kp_10"], method="spearman")),
            }
        )
    return pd.DataFrame(rows)


def _compute_eda_cross_correlation(train_raw_nan: pd.DataFrame) -> pd.DataFrame:
    """Compute causal lag cross-correlations corr(driver(t - lag), dst(t)) on Train (2015-2021)."""
    df_tmp = train_raw_nan.copy()
    df_tmp["bs"] = np.maximum(0.0, -df_tmp["bz_gsm"])
    df_tmp["vbs"] = df_tmp["vsw"] * df_tmp["bs"] / 1000.0
    drivers = ["bz_gsm", "bs", "vbs", "ey", "vsw", "pdyn", "b_scalar", "ae", "dst"]
    rows = []
    for driver in drivers:
        for lag in range(0, 13):
            shifted = df_tmp[driver].shift(lag)
            valid = shifted.notna() & df_tmp["dst"].notna()
            r_val = float(shifted.loc[valid].corr(df_tmp["dst"].loc[valid]))
            rows.append(
                {
                    "split": "train",
                    "driver": driver,
                    "lag_hours": lag,
                    "pearson_r_with_dst": r_val,
                    "abs_r": abs(r_val),
                    "n_pairs": int(valid.sum()),
                }
            )
    return pd.DataFrame(rows)


def _engineer_single_split(
    split_name: str,
    split_raw: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Interpolate <=6h internal gaps, create causal physics + lag features, and build targets inside one split."""
    df = split_raw.copy()
    core_interp_cols = list(REQUIRED_SOLAR_WIND_FEATURES) + list(SUPPORTING_OMNI2_FEATURES)
    n_initial = len(df)
    nan_rows_before_interp = int(df[core_interp_cols].isna().any(axis=1).sum())
    nan_cells_before_interp = int(df[core_interp_cols].isna().sum().sum())

    # Limited linear interpolation (<=6 consecutive hours inside split)
    df[core_interp_cols] = df[core_interp_cols].interpolate(
        method="linear",
        limit=INTERPOLATION_LIMIT_HOURS,
        limit_area="inside",
    )

    nan_rows_after_interp = int(df[core_interp_cols].isna().any(axis=1).sum())
    nan_cells_after_interp = int(df[core_interp_cols].isna().sum().sum())

    # 9 causal physics features (Gonzalez 1994 & Ye 2025)
    df["bs"] = np.maximum(0.0, -df["bz_gsm"])
    df["vbs"] = df["vsw"] * df["bs"] / 1000.0
    df["bz_trend_6h"] = df["bz_gsm"] - df["bz_gsm"].shift(6)
    df["delta_dst_1h"] = df["dst"] - df["dst"].shift(1)
    df["delta_dst_3h"] = df["dst"] - df["dst"].shift(3)
    df["rolling_min_bz_6h"] = df["bz_gsm"].rolling(6, min_periods=6).min()
    df["rolling_mean_vsw_6h"] = df["vsw"].rolling(6, min_periods=6).mean()
    df["accum_energy_6h"] = (df["vsw"] * (df["bs"] ** 2) / 1e5).rolling(6, min_periods=6).sum()
    df["bs_duration_6h"] = (df["bs"] > 0).astype("float64").where(df["bs"].notna()).rolling(6, min_periods=6).sum()

    # 30 causal lag features (1, 2, 3, 6, 12h)
    for col in LAG_BASE_COLS:
        for lag in LAGS:
            df[f"{col}_lag_{lag}h"] = df[col].shift(lag)

    # 6 direct forecast targets
    for h in HORIZONS:
        df[f"dst_t+{h}"] = df["dst"].shift(-h)

    required_cols = feature_cols + target_cols
    df_clean = df.dropna(subset=required_cols).copy()
    n_final = len(df_clean)

    audit_row = {
        "split": split_name,
        "initial_hours": n_initial,
        "nan_rows_before_interp": nan_rows_before_interp,
        "nan_cells_before_interp": nan_cells_before_interp,
        "nan_rows_after_6h_interp": nan_rows_after_interp,
        "nan_cells_after_6h_interp": nan_cells_after_interp,
        "cells_interpolated": nan_cells_before_interp - nan_cells_after_interp,
        "rows_dropped_lag_target_or_long_gap": n_initial - n_final,
        "final_complete_rows": n_final,
        "retention_pct": 100.0 * n_final / n_initial,
        "missing_flag_1_in_final": int(df_clean["missing_flag"].sum()),
    }
    return df_clean, audit_row


def prepare_datasets(save_tables: bool = True) -> PreparedData:
    """Run full leak-free data preparation pipeline and optionally export EDA/cleaning CSVs."""
    feature_cols = get_feature_columns()
    no_dst_feature_cols = get_no_dst_feature_columns(feature_cols)
    target_cols = [f"dst_t+{h}" for h in HORIZONS]

    df_nan = load_and_replace_fill_values()
    splits_raw_nan = split_chronologically(df_nan)

    eda_summary = _compute_eda_summary(splits_raw_nan)
    eda_kp_vs_dst = _compute_eda_kp_vs_dst(splits_raw_nan)
    eda_cross_corr = _compute_eda_cross_correlation(splits_raw_nan["train"])

    splits_df: Dict[str, pd.DataFrame] = {}
    X_raw: Dict[str, pd.DataFrame] = {}
    y: Dict[str, pd.DataFrame] = {}
    audit_rows: List[Dict[str, object]] = []

    for split_name in ["train", "val", "test"]:
        clean_df, audit_row = _engineer_single_split(
            split_name=split_name,
            split_raw=splits_raw_nan[split_name],
            feature_cols=feature_cols,
            target_cols=target_cols,
        )
        splits_df[split_name] = clean_df
        X_raw[split_name] = clean_df[feature_cols].copy()
        y[split_name] = clean_df[target_cols].copy()
        audit_rows.append(audit_row)

    cleaning_audit = pd.DataFrame(audit_rows)

    # Fit StandardScaler ONLY on Train
    scaler = StandardScaler()
    scaler.fit(X_raw["train"])

    X_scaled: Dict[str, pd.DataFrame] = {}
    for split_name in ["train", "val", "test"]:
        scaled_arr = scaler.transform(X_raw[split_name])
        X_scaled[split_name] = pd.DataFrame(
            scaled_arr,
            index=X_raw[split_name].index,
            columns=feature_cols,
        )

    if save_tables:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        eda_summary.to_csv(TABLES_DIR / "eda_summary.csv", index=False)
        eda_kp_vs_dst.to_csv(TABLES_DIR / "eda_kp_vs_dst.csv", index=False)
        eda_cross_corr.to_csv(TABLES_DIR / "eda_cross_correlation.csv", index=False)
        cleaning_audit.to_csv(TABLES_DIR / "cleaning_audit.csv", index=False)

    return PreparedData(
        feature_cols=feature_cols,
        no_dst_feature_cols=no_dst_feature_cols,
        target_cols=target_cols,
        splits_raw_nan=splits_raw_nan,
        splits_df=splits_df,
        X_raw=X_raw,
        X_scaled=X_scaled,
        y=y,
        scaler=scaler,
        eda_summary=eda_summary,
        eda_kp_vs_dst=eda_kp_vs_dst,
        eda_cross_correlation=eda_cross_corr,
        cleaning_audit=cleaning_audit,
    )
