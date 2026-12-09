"""Evaluation metrics, storm-only filtering, Gonzalez stratification, block bootstrap CIs, and 2024 case studies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    CASE_STUDIES_2024,
    EXTREME_DST_THRESHOLD,
    HORIZONS,
    RANDOM_STATE,
    STORM_PEAK_THRESHOLD,
    STORM_WINDOW_HOURS,
    TABLES_DIR,
)
from src.data_prep import PreparedData
from src.models import TrainedModelsBundle

MODEL_ORDER = [
    "Persistence Baseline",
    "Linear Regression",
    "Random Forest Regressor",
]


@dataclass
class EvaluationBundle:
    """Container for all evaluation tables."""

    global_val: pd.DataFrame
    global_test: pd.DataFrame
    storm_events_test: pd.DataFrame
    storm_only_test: pd.DataFrame
    stratified_test: pd.DataFrame
    bootstrap_ci_test: pd.DataFrame
    case_studies_2024: pd.DataFrame
    case_studies_summary: pd.DataFrame


def _compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MSE, R2, and Bias (mean(y_pred - y_true))."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 0 else float(np.nan),
        "bias": float(np.mean(y_pred - y_true)),
    }


def evaluate_global_splits(
    prepared: PreparedData,
    bundle: TrainedModelsBundle,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute global metrics across 3 models x 6 horizons on Validation and Test."""
    tables: Dict[str, pd.DataFrame] = {}
    for split_name, preds_dict in [("val", bundle.preds_val), ("test", bundle.preds_test)]:
        rows: List[Dict[str, object]] = []
        for h in HORIZONS:
            y_true = prepared.y[split_name][f"dst_t+{h}"].to_numpy(dtype=np.float64)
            for model_name in MODEL_ORDER:
                y_pred = preds_dict[model_name][h]
                m = _compute_metrics_dict(y_true, y_pred)
                rows.append({"split": split_name, "horizon": h, "model": model_name, **m})
        tables[split_name] = pd.DataFrame(rows)

    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        tables["val"].to_csv(TABLES_DIR / "metrics_global_val.csv", index=False)
        tables["test"].to_csv(TABLES_DIR / "metrics_global_test.csv", index=False)

    return tables["val"], tables["test"]


def identify_test_storm_windows(test_raw_nan: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Identify Test storm intervals around peaks dst <= -75 nT expanded +-24h and merge overlaps."""
    dst_series = test_raw_nan["dst"]
    storm_peaks_ts = dst_series.index[dst_series <= STORM_PEAK_THRESHOLD]

    intervals: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    pad = pd.Timedelta(hours=STORM_WINDOW_HOURS)
    t_min, t_max = dst_series.index.min(), dst_series.index.max()

    for ts in storm_peaks_ts:
        start = max(t_min, ts - pad)
        end = min(t_max, ts + pad)
        if not intervals or start > intervals[-1][1] + pd.Timedelta(hours=1):
            intervals.append((start, end))
        else:
            prev_s, prev_e = intervals[-1]
            intervals[-1] = (prev_s, max(prev_e, end))

    event_rows: List[Dict[str, object]] = []
    storm_ts_mask = pd.Series(False, index=dst_series.index)
    for idx, (start, end) in enumerate(intervals, start=1):
        sub = dst_series.loc[start:end]
        storm_ts_mask.loc[start:end] = True
        peak_ts = sub.idxmin()
        event_rows.append(
            {
                "event_id": idx,
                "start_utc": start.isoformat(),
                "end_utc": end.isoformat(),
                "duration_hours": int(len(sub)),
                "peak_utc": peak_ts.isoformat(),
                "min_dst_nT": float(sub.min()),
            }
        )

    events_df = pd.DataFrame(event_rows)
    storm_timestamps = dst_series.index[storm_ts_mask]
    return events_df, storm_timestamps


def evaluate_storm_only_test(
    prepared: PreparedData,
    bundle: TrainedModelsBundle,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, np.ndarray]]:
    """Evaluate Test metrics strictly inside merged storm windows (target timestamp t+h in storm interval)."""
    events_df, storm_timestamps = identify_test_storm_windows(prepared.splits_raw_nan["test"])
    storm_set = set(storm_timestamps)
    test_index = prepared.X_raw["test"].index

    storm_masks: Dict[int, np.ndarray] = {}
    rows: List[Dict[str, object]] = []
    for h in HORIZONS:
        target_ts = test_index + pd.Timedelta(hours=h)
        mask = np.array([ts in storm_set for ts in target_ts], dtype=bool)
        storm_masks[h] = mask
        y_true = prepared.y["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)[mask]

        for model_name in MODEL_ORDER:
            y_pred = bundle.preds_test[model_name][h][mask]
            m = _compute_metrics_dict(y_true, y_pred)
            rows.append({"split": "test_storm_only", "horizon": h, "model": model_name, **m})

    storm_df = pd.DataFrame(rows)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        events_df.to_csv(TABLES_DIR / "test_storm_events.csv", index=False)
        storm_df.to_csv(TABLES_DIR / "metrics_storm_only_test.csv", index=False)

    return events_df, storm_df, storm_masks


def evaluate_stratified_test(
    prepared: PreparedData,
    bundle: TrainedModelsBundle,
    save: bool = True,
) -> pd.DataFrame:
    """Evaluate Test metrics stratified by Gonzalez (1994) Dst classes plus Extreme (< -234 nT)."""
    rows: List[Dict[str, object]] = []
    for h in HORIZONS:
        y_true = prepared.y["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        strata_masks = [
            ("Quiet (> -30 nT)", y_true > -30.0),
            ("Weak (-50 to -30 nT]", (y_true <= -30.0) & (y_true > -50.0)),
            ("Moderate (-100 to -50 nT]", (y_true <= -50.0) & (y_true > -100.0)),
            ("Intense (<= -100 nT)", y_true <= -100.0),
            ("Extreme (< -234 nT)", y_true < EXTREME_DST_THRESHOLD),
        ]

        for stratum_name, mask in strata_masks:
            yt = y_true[mask]
            for model_name in MODEL_ORDER:
                yp = bundle.preds_test[model_name][h][mask]
                if len(yt) == 0:
                    continue
                rows.append(
                    {
                        "horizon": h,
                        "stratum": stratum_name,
                        "model": model_name,
                        "n": int(len(yt)),
                        "mae": float(mean_absolute_error(yt, yp)),
                        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
                        "bias": float(np.mean(yp - yt)),
                        "min_true": float(np.min(yt)),
                        "max_true": float(np.max(yt)),
                        "min_pred": float(np.min(yp)),
                        "max_pred": float(np.max(yp)),
                    }
                )

    strat_df = pd.DataFrame(rows)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        strat_df.to_csv(TABLES_DIR / "metrics_stratified_test.csv", index=False)
    return strat_df


def _block_bootstrap_metrics(
    timestamps: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    block_hours: int = 24,
    n_resamples: int = 1000,
    seed: int = RANDOM_STATE,
) -> Dict[str, Tuple[float, float, float]]:
    """Fast exact 24h moving/disjoint block bootstrap for MAE, RMSE, R2 via block-level sufficient statistics."""
    t0 = timestamps.min()
    block_ids = ((timestamps - t0).total_seconds() // (block_hours * 3600)).astype(np.int64)
    _, inverse_idx = np.unique(block_ids, return_inverse=True)
    n_blocks = int(inverse_idx.max() + 1)

    abs_err = np.abs(y_pred - y_true)
    sq_err = (y_pred - y_true) ** 2

    b_n = np.bincount(inverse_idx, minlength=n_blocks).astype(np.float64)
    b_abs = np.bincount(inverse_idx, weights=abs_err, minlength=n_blocks)
    b_sq = np.bincount(inverse_idx, weights=sq_err, minlength=n_blocks)
    b_y = np.bincount(inverse_idx, weights=y_true, minlength=n_blocks)
    b_y2 = np.bincount(inverse_idx, weights=y_true ** 2, minlength=n_blocks)

    rng = np.random.default_rng(seed)
    idx_samples = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))

    tot_n = b_n[idx_samples].sum(axis=1)
    tot_abs = b_abs[idx_samples].sum(axis=1)
    tot_sq = b_sq[idx_samples].sum(axis=1)
    tot_y = b_y[idx_samples].sum(axis=1)
    tot_y2 = b_y2[idx_samples].sum(axis=1)

    mae_dist = tot_abs / tot_n
    rmse_dist = np.sqrt(tot_sq / tot_n)
    ss_tot = tot_y2 - (tot_y ** 2) / tot_n
    r2_dist = 1.0 - (tot_sq / np.where(ss_tot > 0, ss_tot, np.nan))

    point = _compute_metrics_dict(y_true, y_pred)
    return {
        "mae": (point["mae"], float(np.nanpercentile(mae_dist, 2.5)), float(np.nanpercentile(mae_dist, 97.5))),
        "rmse": (point["rmse"], float(np.nanpercentile(rmse_dist, 2.5)), float(np.nanpercentile(rmse_dist, 97.5))),
        "r2": (point["r2"], float(np.nanpercentile(r2_dist, 2.5)), float(np.nanpercentile(r2_dist, 97.5))),
    }


def compute_bootstrap_ci_test(
    prepared: PreparedData,
    bundle: TrainedModelsBundle,
    storm_masks: Dict[int, np.ndarray],
    save: bool = True,
) -> pd.DataFrame:
    """Compute 24h block bootstrap 95% CIs (1,000 resamples, seed=42) for Global and Storm-Only Test."""
    test_index = prepared.X_raw["test"].index
    rows: List[Dict[str, object]] = []

    for h in HORIZONS:
        target_ts = test_index + pd.Timedelta(hours=h)
        y_true_all = prepared.y["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        mask_storm = storm_masks[h]

        for scope_name, mask in [("Global", slice(None)), ("Storm-Only", mask_storm)]:
            ts_sub = target_ts[mask]
            yt_sub = y_true_all[mask]
            for model_name in MODEL_ORDER:
                yp_sub = bundle.preds_test[model_name][h][mask]
                res = _block_bootstrap_metrics(ts_sub, yt_sub, yp_sub)
                for metric_name, (pt, lo, hi) in res.items():
                    rows.append(
                        {
                            "scope": scope_name,
                            "horizon": h,
                            "model": model_name,
                            "metric": metric_name,
                            "point_estimate": pt,
                            "ci95_low": lo,
                            "ci95_high": hi,
                            "n_samples": int(len(yt_sub)),
                            "n_resamples": 1000,
                            "block_hours": 24,
                        }
                    )

    ci_df = pd.DataFrame(rows)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        ci_df.to_csv(TABLES_DIR / "bootstrap_ci_test.csv", index=False)
    return ci_df


def evaluate_2024_case_studies(
    prepared: PreparedData,
    bundle: TrainedModelsBundle,
    horizons_to_export: Tuple[int, ...] = (1, 3, 6),
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract May 2024 G5 and Oct 2024 G4 operational case-study series and summary metrics."""
    test_raw = prepared.X_raw["test"]
    ts_rows: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, object]] = []

    for event_name, (start_str, end_str) in CASE_STUDIES_2024.items():
        start_ts = pd.Timestamp(start_str)
        end_ts = pd.Timestamp(end_str)

        for h in horizons_to_export:
            target_ts = test_raw.index + pd.Timedelta(hours=h)
            mask = (target_ts >= start_ts) & (target_ts <= end_ts)
            yt = prepared.y["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)[mask]

            # Concurrent solar wind at target time (from splits_raw_nan['test'] aligned to target_ts)
            sub_target_ts = target_ts[mask]
            sw_at_target = prepared.splits_raw_nan["test"].reindex(sub_target_ts)

            df_ev = pd.DataFrame(
                {
                    "event_name": event_name,
                    "horizon": h,
                    "issue_timestamp_utc": test_raw.index[mask].astype(str),
                    "target_timestamp_utc": sub_target_ts.astype(str),
                    "bz_gsm_at_target": sw_at_target["bz_gsm"].to_numpy(dtype=np.float64),
                    "vsw_at_target": sw_at_target["vsw"].to_numpy(dtype=np.float64),
                    "ey_at_target": sw_at_target["ey"].to_numpy(dtype=np.float64),
                    "pdyn_at_target": sw_at_target["pdyn"].to_numpy(dtype=np.float64),
                    "dst_observed": yt,
                    "pred_persistence": bundle.preds_test["Persistence Baseline"][h][mask],
                    "pred_lr": bundle.preds_test["Linear Regression"][h][mask],
                    "pred_rf": bundle.preds_test["Random Forest Regressor"][h][mask],
                }
            )
            ts_rows.append(df_ev)

            peak_idx = int(np.argmin(yt))
            peak_obs = float(yt[peak_idx])
            peak_ts = str(sub_target_ts[peak_idx].isoformat())

            for model_name, col_name in [
                ("Persistence Baseline", "pred_persistence"),
                ("Linear Regression", "pred_lr"),
                ("Random Forest Regressor", "pred_rf"),
            ]:
                yp = df_ev[col_name].to_numpy(dtype=np.float64)
                m = _compute_metrics_dict(yt, yp)
                pred_min = float(np.min(yp))
                pred_at_obs_peak = float(yp[peak_idx])
                summary_rows.append(
                    {
                        "event_name": event_name,
                        "horizon": h,
                        "model": model_name,
                        "n": m["n"],
                        "mae": m["mae"],
                        "rmse": m["rmse"],
                        "r2": m["r2"],
                        "bias": m["bias"],
                        "obs_peak_utc": peak_ts,
                        "obs_min_dst": peak_obs,
                        "pred_min_dst": pred_min,
                        "pred_at_obs_peak": pred_at_obs_peak,
                        "peak_amplitude_error_nT": pred_min - peak_obs,
                        "at_peak_error_nT": pred_at_obs_peak - peak_obs,
                    }
                )

    case_ts_df = pd.concat(ts_rows, ignore_index=True)
    case_sum_df = pd.DataFrame(summary_rows)

    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        case_ts_df.to_csv(TABLES_DIR / "case_studies_2024.csv", index=False)
        case_sum_df.to_csv(TABLES_DIR / "case_studies_summary.csv", index=False)

    return case_ts_df, case_sum_df


def run_all_evaluations(
    prepared: PreparedData,
    bundle: TrainedModelsBundle,
    save: bool = True,
) -> EvaluationBundle:
    """Execute full evaluation suite and export all tables."""
    global_val, global_test = evaluate_global_splits(prepared, bundle, save=save)
    storm_events_test, storm_only_test, storm_masks = evaluate_storm_only_test(prepared, bundle, save=save)
    stratified_test = evaluate_stratified_test(prepared, bundle, save=save)
    bootstrap_ci_test = compute_bootstrap_ci_test(prepared, bundle, storm_masks=storm_masks, save=save)
    case_studies_2024, case_studies_summary = evaluate_2024_case_studies(prepared, bundle, save=save)

    return EvaluationBundle(
        global_val=global_val,
        global_test=global_test,
        storm_events_test=storm_events_test,
        storm_only_test=storm_only_test,
        stratified_test=stratified_test,
        bootstrap_ci_test=bootstrap_ci_test,
        case_studies_2024=case_studies_2024,
        case_studies_summary=case_studies_summary,
    )
