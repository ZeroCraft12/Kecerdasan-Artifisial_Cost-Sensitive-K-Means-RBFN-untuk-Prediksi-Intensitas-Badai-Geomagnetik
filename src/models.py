"""Model training, VIF diagnostics, RF validation tuning, interpretability, and ablation."""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import HORIZONS, MODELS_DIR, RANDOM_STATE, TABLES_DIR
from src.data_prep import PreparedData


@dataclass
class TrainedModelsBundle:
    """Container for trained models, predictions, and diagnostic tables."""

    lr_models: Dict[int, LinearRegression]
    rf_models: Dict[int, RandomForestRegressor]
    best_rf_params: Dict[int, Dict[str, object]]
    preds_val: Dict[str, Dict[int, np.ndarray]]
    preds_test: Dict[str, Dict[int, np.ndarray]]
    vif_df: pd.DataFrame
    lr_coef_df: pd.DataFrame
    rf_tuning_df: pd.DataFrame
    rf_importance_df: pd.DataFrame
    ablation_df: pd.DataFrame
    compute_efficiency_df: pd.DataFrame


def _calc_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Return (MAE, RMSE, R2)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def compute_vif_and_collinearity(X_train_scaled: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Compute exact VIF via LinearRegression (1/(1-R^2_j)) and |r|>=0.90 pairs on X_train."""
    cols = list(X_train_scaled.columns)
    X_mat = X_train_scaled.to_numpy(dtype=np.float64)
    corr_mat = X_train_scaled.corr().abs()

    rows = []
    for idx, col in enumerate(cols):
        y_j = X_mat[:, idx]
        X_other = np.delete(X_mat, idx, axis=1)
        reg = LinearRegression()
        reg.fit(X_other, y_j)
        r2_j = float(reg.score(X_other, y_j))
        denom = 1.0 - r2_j
        vif_val = float(np.inf) if denom <= 1e-12 else float(1.0 / denom)

        corr_series = corr_mat[col].drop(labels=[col])
        max_partner = str(corr_series.idxmax())
        max_r = float(corr_series.max())

        signed_corr = X_train_scaled.corr()[col].drop(labels=[col])
        high_partners = signed_corr[signed_corr.abs() >= 0.90].sort_values(key=lambda s: s.abs(), ascending=False)
        high_str = "; ".join([f"{p} (r={v:+.3f})" for p, v in high_partners.items()])

        rows.append(
            {
                "feature": col,
                "r2_against_others": r2_j,
                "vif": vif_val,
                "max_abs_corr": max_r,
                "most_correlated_feature": max_partner,
                "num_pairs_abs_r_ge_090": int(len(high_partners)),
                "high_corr_partners_ge_090": high_str,
            }
        )

    vif_df = pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        vif_df.to_csv(TABLES_DIR / "multicollinearity_vif.csv", index=False)
    return vif_df


def train_linear_regression_models(
    prepared: PreparedData,
    save: bool = True,
) -> Tuple[Dict[int, LinearRegression], pd.DataFrame, Dict[int, float]]:
    """Fit LinearRegression on Train scaled features for h=1..6 and export standardized coefficients."""
    X_tr = prepared.X_scaled["train"].to_numpy(dtype=np.float64)
    feature_cols = prepared.feature_cols

    models: Dict[int, LinearRegression] = {}
    train_times: Dict[int, float] = {}
    coef_rows: List[Dict[str, object]] = []

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for h in HORIZONS:
        y_tr = prepared.y["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        t0 = time.perf_counter()
        lr = LinearRegression()
        lr.fit(X_tr, y_tr)
        train_times[h] = float(time.perf_counter() - t0)
        models[h] = lr

        if save:
            joblib.dump(lr, MODELS_DIR / f"lr_h{h}.joblib")

        abs_coefs = np.abs(lr.coef_)
        ranks = pd.Series(abs_coefs).rank(ascending=False, method="min").astype(int).to_numpy()
        for feat, coef_val, abs_val, rnk in zip(feature_cols, lr.coef_, abs_coefs, ranks):
            coef_rows.append(
                {
                    "horizon": h,
                    "intercept": float(lr.intercept_),
                    "feature": feat,
                    "coef_standardized": float(coef_val),
                    "abs_coef_standardized": float(abs_val),
                    "rank_abs_coef": int(rnk),
                }
            )

    coef_df = pd.DataFrame(coef_rows)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        coef_df.to_csv(TABLES_DIR / "linear_coefficients.csv", index=False)

    return models, coef_df, train_times


def _resolve_horizon_group(h: int) -> int:
    """Map each horizon to its tuning representative (1->1, 2->1, 3->3, 4->3, 5->6, 6->6)."""
    if h in (1, 2):
        return 1
    if h in (3, 4):
        return 3
    return 6


def tune_and_train_random_forest(
    prepared: PreparedData,
    use_cached: bool = False,
    save: bool = True,
) -> Tuple[Dict[int, RandomForestRegressor], pd.DataFrame, Dict[int, Dict[str, object]], Dict[int, float]]:
    """Systematically tune RF on Validation (2022-2023) across representative horizons, then refit 200-tree models on Train."""
    tuning_csv = TABLES_DIR / "rf_tuning_validation.csv"
    times_json = MODELS_DIR / "rf_train_times.json"
    cached_paths = [MODELS_DIR / f"rf_h{h}.joblib" for h in HORIZONS]

    if use_cached and tuning_csv.exists() and all(p.exists() for p in cached_paths):
        tuning_df = pd.read_csv(tuning_csv)
        models = {h: joblib.load(MODELS_DIR / f"rf_h{h}.joblib") for h in HORIZONS}
        saved_times = json.loads(times_json.read_text(encoding="utf-8")) if times_json.exists() else {}
        best_params: Dict[int, Dict[str, object]] = {}
        train_times: Dict[int, float] = {}
        for h in HORIZONS:
            rf = models[h]
            best_params[h] = {
                "max_depth": rf.max_depth,
                "min_samples_leaf": rf.min_samples_leaf,
                "max_features": rf.max_features,
                "n_estimators": rf.n_estimators,
            }
            train_times[h] = float(saved_times.get(str(h), np.nan))
        return models, tuning_df, best_params, train_times

    X_tr = prepared.X_scaled["train"].to_numpy(dtype=np.float64)
    X_va = prepared.X_scaled["val"].to_numpy(dtype=np.float64)

    param_grid = list(
        itertools.product(
            [12, 18, 24, None],  # max_depth
            [3, 8],               # min_samples_leaf
            ["sqrt", 0.35],       # max_features
        )
    )
    screen_horizons = [1, 3, 6]
    n_screen_trees = 50
    screen_max_samples = 0.5

    tuning_rows: List[Dict[str, object]] = []
    rep_best: Dict[int, Dict[str, object]] = {}

    for h in screen_horizons:
        y_tr = prepared.y["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        y_va = prepared.y["val"][f"dst_t+{h}"].to_numpy(dtype=np.float64)

        best_rmse = np.inf
        best_cfg: Dict[str, object] = {}

        for max_depth, min_samples_leaf, max_features in param_grid:
            t0 = time.perf_counter()
            rf_screen = RandomForestRegressor(
                n_estimators=n_screen_trees,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                max_samples=screen_max_samples,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            rf_screen.fit(X_tr, y_tr)
            fit_sec = float(time.perf_counter() - t0)

            pred_va = rf_screen.predict(X_va)
            val_mae, val_rmse, val_r2 = _calc_reg_metrics(y_va, pred_va)

            row = {
                "horizon": h,
                "max_depth": "None" if max_depth is None else int(max_depth),
                "min_samples_leaf": int(min_samples_leaf),
                "max_features": str(max_features),
                "n_estimators_screen": n_screen_trees,
                "max_samples_screen": screen_max_samples,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_r2": val_r2,
                "fit_time_sec": fit_sec,
                "is_selected": False,
            }
            tuning_rows.append(row)

            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_cfg = {
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "max_features": max_features,
                }

        rep_best[h] = best_cfg
        # Flag selected row for this screening horizon
        for row in reversed(tuning_rows):
            if (
                row["horizon"] == h
                and row["max_depth"] == ("None" if best_cfg["max_depth"] is None else int(best_cfg["max_depth"]))
                and row["min_samples_leaf"] == int(best_cfg["min_samples_leaf"])
                and row["max_features"] == str(best_cfg["max_features"])
            ):
                row["is_selected"] = True
                break

    tuning_df = pd.DataFrame(tuning_rows)

    # Refit best configuration per horizon with n_estimators=200 on full Train (no subsampling)
    rf_models: Dict[int, RandomForestRegressor] = {}
    best_params: Dict[int, Dict[str, object]] = {}
    train_times: Dict[int, float] = {}

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        tuning_df.to_csv(tuning_csv, index=False)

    for h in HORIZONS:
        rep_h = _resolve_horizon_group(h)
        cfg = rep_best[rep_h]
        y_tr = prepared.y["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)

        t0 = time.perf_counter()
        rf_final = RandomForestRegressor(
            n_estimators=200,
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf_final.fit(X_tr, y_tr)
        train_times[h] = float(time.perf_counter() - t0)

        rf_models[h] = rf_final
        best_params[h] = {**cfg, "n_estimators": 200, "tuned_from_horizon": rep_h}
        if save:
            joblib.dump(rf_final, MODELS_DIR / f"rf_h{h}.joblib")

    if save:
        times_json.write_text(json.dumps({str(k): v for k, v in train_times.items()}, indent=2), encoding="utf-8")

    return rf_models, tuning_df, best_params, train_times


def compute_rf_interpretability(
    rf_models: Dict[int, RandomForestRegressor],
    prepared: PreparedData,
    perm_horizons: Sequence[int] = (1, 3, 6),
    use_cached: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Compute MDI feature importances (h=1..6) and Validation permutation importance (h=1,3,6)."""
    imp_csv = TABLES_DIR / "rf_feature_importance.csv"
    if use_cached and imp_csv.exists():
        return pd.read_csv(imp_csv)

    feature_cols = prepared.feature_cols
    X_va = prepared.X_scaled["val"].to_numpy(dtype=np.float64)

    rows: List[Dict[str, object]] = []
    for h in HORIZONS:
        rf = rf_models[h]
        mdi = rf.feature_importances_
        mdi_ranks = pd.Series(mdi).rank(ascending=False, method="min").astype(int).to_numpy()

        if h in perm_horizons:
            y_va = prepared.y["val"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
            perm_res = permutation_importance(
                rf,
                X_va,
                y_va,
                scoring="neg_root_mean_squared_error",
                n_repeats=5,
                max_samples=0.3,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
            perm_mean = perm_res.importances_mean
            perm_std = perm_res.importances_std
            perm_ranks = pd.Series(perm_mean).rank(ascending=False, method="min").astype(int).to_numpy()
        else:
            perm_mean = np.full(len(feature_cols), np.nan)
            perm_std = np.full(len(feature_cols), np.nan)
            perm_ranks = np.full(len(feature_cols), np.nan)

        for feat, m_val, m_rnk, p_mean, p_std, p_rnk in zip(
            feature_cols, mdi, mdi_ranks, perm_mean, perm_std, perm_ranks
        ):
            rows.append(
                {
                    "horizon": h,
                    "feature": feat,
                    "mdi_importance": float(m_val),
                    "mdi_rank": int(m_rnk),
                    "perm_importance_mean": float(p_mean) if np.isfinite(p_mean) else np.nan,
                    "perm_importance_std": float(p_std) if np.isfinite(p_std) else np.nan,
                    "perm_rank": int(p_rnk) if np.isfinite(p_rnk) else np.nan,
                }
            )

    imp_df = pd.DataFrame(rows)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        imp_df.to_csv(imp_csv, index=False)
    return imp_df


def run_ablation_no_dst(
    prepared: PreparedData,
    lr_models_full: Dict[int, LinearRegression],
    rf_models_full: Dict[int, RandomForestRegressor],
    best_rf_params: Dict[int, Dict[str, object]],
    ablation_horizons: Sequence[int] = (3, 6),
    use_cached: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Compare Full (53 features) vs Solar-Wind-Only / No-Autoregressive-Dst (45 features) on h=3,6."""
    ablation_csv = TABLES_DIR / "ablation_autoregressive_dst.csv"
    if use_cached and ablation_csv.exists():
        return pd.read_csv(ablation_csv)

    no_dst_cols = prepared.no_dst_feature_cols
    X_tr_full = prepared.X_scaled["train"].to_numpy(dtype=np.float64)
    X_va_full = prepared.X_scaled["val"].to_numpy(dtype=np.float64)
    X_te_full = prepared.X_scaled["test"].to_numpy(dtype=np.float64)

    X_tr_nodst = prepared.X_scaled["train"][no_dst_cols].to_numpy(dtype=np.float64)
    X_va_nodst = prepared.X_scaled["val"][no_dst_cols].to_numpy(dtype=np.float64)
    X_te_nodst = prepared.X_scaled["test"][no_dst_cols].to_numpy(dtype=np.float64)

    rows: List[Dict[str, object]] = []
    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for h in ablation_horizons:
        y_tr = prepared.y["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        y_va = prepared.y["val"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        y_te = prepared.y["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)

        # Full models (already trained)
        for model_name, mdl in [
            ("Linear Regression", lr_models_full[h]),
            ("Random Forest Regressor", rf_models_full[h]),
        ]:
            va_mae, va_rmse, va_r2 = _calc_reg_metrics(y_va, mdl.predict(X_va_full))
            te_mae, te_rmse, te_r2 = _calc_reg_metrics(y_te, mdl.predict(X_te_full))
            rows.append(
                {
                    "horizon": h,
                    "feature_set": "With Autoregressive Dst (53)",
                    "n_features": len(prepared.feature_cols),
                    "model": model_name,
                    "val_mae": va_mae,
                    "val_rmse": va_rmse,
                    "val_r2": va_r2,
                    "test_mae": te_mae,
                    "test_rmse": te_rmse,
                    "test_r2": te_r2,
                }
            )

        # No-Dst Linear Regression
        lr_nd = LinearRegression()
        lr_nd.fit(X_tr_nodst, y_tr)
        if save:
            joblib.dump(lr_nd, MODELS_DIR / f"lr_no_dst_h{h}.joblib")
        va_mae, va_rmse, va_r2 = _calc_reg_metrics(y_va, lr_nd.predict(X_va_nodst))
        te_mae, te_rmse, te_r2 = _calc_reg_metrics(y_te, lr_nd.predict(X_te_nodst))
        rows.append(
            {
                "horizon": h,
                "feature_set": "No Autoregressive Dst (45)",
                "n_features": len(no_dst_cols),
                "model": "Linear Regression",
                "val_mae": va_mae,
                "val_rmse": va_rmse,
                "val_r2": va_r2,
                "test_mae": te_mae,
                "test_rmse": te_rmse,
                "test_r2": te_r2,
            }
        )

        # No-Dst Random Forest Regressor
        cfg = best_rf_params[h]
        rf_nd = RandomForestRegressor(
            n_estimators=200,
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf_nd.fit(X_tr_nodst, y_tr)
        if save:
            joblib.dump(rf_nd, MODELS_DIR / f"rf_no_dst_h{h}.joblib")
        va_mae, va_rmse, va_r2 = _calc_reg_metrics(y_va, rf_nd.predict(X_va_nodst))
        te_mae, te_rmse, te_r2 = _calc_reg_metrics(y_te, rf_nd.predict(X_te_nodst))
        rows.append(
            {
                "horizon": h,
                "feature_set": "No Autoregressive Dst (45)",
                "n_features": len(no_dst_cols),
                "model": "Random Forest Regressor",
                "val_mae": va_mae,
                "val_rmse": va_rmse,
                "val_r2": va_r2,
                "test_mae": te_mae,
                "test_rmse": te_rmse,
                "test_r2": te_r2,
            }
        )

    ablation_df = pd.DataFrame(rows)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        ablation_df.to_csv(ablation_csv, index=False)
    return ablation_df


def _measure_infer_ms_per_1k(predict_fn, X_input: np.ndarray, n_repeats: int = 5) -> float:
    """Measure median inference latency in milliseconds per 1,000 samples."""
    n_samples = len(X_input)
    timings = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = predict_fn(X_input)
        timings.append(time.perf_counter() - t0)
    median_sec = float(np.median(timings))
    return (median_sec * 1000.0) / (n_samples / 1000.0)


def train_or_load_all_models(
    prepared: PreparedData,
    use_cached_rf: bool = False,
    save: bool = True,
) -> TrainedModelsBundle:
    """Run VIF, train LR, tune/train RF, compute interpretability & ablation, and collect predictions."""
    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(prepared.scaler, MODELS_DIR / "standard_scaler.joblib")

    vif_df = compute_vif_and_collinearity(prepared.X_scaled["train"], save=save)
    lr_models, lr_coef_df, lr_train_times = train_linear_regression_models(prepared, save=save)
    rf_models, rf_tuning_df, best_rf_params, rf_train_times = tune_and_train_random_forest(
        prepared,
        use_cached=use_cached_rf,
        save=save,
    )
    rf_importance_df = compute_rf_interpretability(
        rf_models,
        prepared,
        perm_horizons=(1, 3, 6),
        use_cached=use_cached_rf,
        save=save,
    )
    ablation_df = run_ablation_no_dst(
        prepared,
        lr_models_full=lr_models,
        rf_models_full=rf_models,
        best_rf_params=best_rf_params,
        ablation_horizons=(3, 6),
        use_cached=use_cached_rf,
        save=save,
    )

    X_va = prepared.X_scaled["val"].to_numpy(dtype=np.float64)
    X_te = prepared.X_scaled["test"].to_numpy(dtype=np.float64)
    dst_va = prepared.X_raw["val"]["dst"].to_numpy(dtype=np.float64)
    dst_te = prepared.X_raw["test"]["dst"].to_numpy(dtype=np.float64)

    preds_val: Dict[str, Dict[int, np.ndarray]] = {
        "Persistence Baseline": {},
        "Linear Regression": {},
        "Random Forest Regressor": {},
    }
    preds_test: Dict[str, Dict[int, np.ndarray]] = {
        "Persistence Baseline": {},
        "Linear Regression": {},
        "Random Forest Regressor": {},
    }

    eff_csv = TABLES_DIR / "compute_efficiency.csv"
    eff_rows: List[Dict[str, object]] = []
    cached_eff = pd.read_csv(eff_csv) if (use_cached_rf and eff_csv.exists()) else None

    for h in HORIZONS:
        preds_val["Persistence Baseline"][h] = dst_va.copy()
        preds_test["Persistence Baseline"][h] = dst_te.copy()

        preds_val["Linear Regression"][h] = lr_models[h].predict(X_va)
        preds_test["Linear Regression"][h] = lr_models[h].predict(X_te)

        preds_val["Random Forest Regressor"][h] = rf_models[h].predict(X_va)
        preds_test["Random Forest Regressor"][h] = rf_models[h].predict(X_te)

        pers_inf = _measure_infer_ms_per_1k(lambda arr: dst_te, X_te)
        lr_inf = _measure_infer_ms_per_1k(lr_models[h].predict, X_te)
        rf_inf = _measure_infer_ms_per_1k(rf_models[h].predict, X_te)

        rf_tr_time = rf_train_times[h]
        if not np.isfinite(rf_tr_time) and cached_eff is not None:
            m = cached_eff[(cached_eff["horizon"] == h) & (cached_eff["model"] == "Random Forest Regressor")]
            if not m.empty:
                rf_tr_time = float(m["train_time_sec"].iloc[0])

        for model_name, tr_t, inf_ms in [
            ("Persistence Baseline", 0.0, pers_inf),
            ("Linear Regression", lr_train_times[h], lr_inf),
            ("Random Forest Regressor", rf_tr_time, rf_inf),
        ]:
            eff_rows.append(
                {
                    "horizon": h,
                    "model": model_name,
                    "train_time_sec": float(tr_t),
                    "infer_ms_per_1k": float(inf_ms),
                }
            )

    compute_efficiency_df = pd.DataFrame(eff_rows)
    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        compute_efficiency_df.to_csv(eff_csv, index=False)

    return TrainedModelsBundle(
        lr_models=lr_models,
        rf_models=rf_models,
        best_rf_params=best_rf_params,
        preds_val=preds_val,
        preds_test=preds_test,
        vif_df=vif_df,
        lr_coef_df=lr_coef_df,
        rf_tuning_df=rf_tuning_df,
        rf_importance_df=rf_importance_df,
        ablation_df=ablation_df,
        compute_efficiency_df=compute_efficiency_df,
    )
