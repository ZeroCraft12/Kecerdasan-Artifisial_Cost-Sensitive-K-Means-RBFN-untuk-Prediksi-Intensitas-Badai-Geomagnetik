"""Reproduce Jalur B using the existing pipeline without replacing shared artifacts."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from src.config import HORIZONS, RANDOM_STATE, SPLIT_YEARS
from src.data_prep import prepare_datasets
from src.evaluation import evaluate_global_splits
from src import models as modeling

DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "jalur_b"
MODEL_ORDER = ("Persistence Baseline", "Linear Regression", "Random Forest Regressor")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protected_hashes() -> dict[str, str]:
    """Record the shared inputs, source, notebook, and pre-existing result folders."""
    paths = []
    for folder in ("src", "data", "artifacts/tables", "artifacts/models", "artifacts/figures"):
        paths.extend((PROJECT_ROOT / folder).rglob("*"))
    paths.extend([
        PROJECT_ROOT / "scripts/run_pipeline.py",
        PROJECT_ROOT / "scripts/fetch_and_parse_omni2.py",
        PROJECT_ROOT / "scripts/build_docs.py",
        PROJECT_ROOT / "notebooks/01_master_dst_forecasting_pipeline.ipynb",
        PROJECT_ROOT / "konteks_projek_regresi_dst_solar_wind.md",
        PROJECT_ROOT / ".gitignore",
    ])
    return {
        str(path.relative_to(PROJECT_ROOT)): _sha256(path)
        for path in sorted(set(paths))
        if path.is_file() and "__pycache__" not in path.parts
    }


@contextmanager
def _separate_outputs(output_dir: Path):
    """Redirect only the model module's output paths for this invocation."""
    original_tables, original_models = modeling.TABLES_DIR, modeling.MODELS_DIR
    modeling.TABLES_DIR = output_dir / "tables"
    modeling.MODELS_DIR = output_dir / "models"
    try:
        yield
    finally:
        modeling.TABLES_DIR, modeling.MODELS_DIR = original_tables, original_models


def _validate_prepared(prepared) -> None:
    if len(prepared.feature_cols) != 53 or len(prepared.no_dst_feature_cols) != 45:
        raise ValueError("Expected the proposal's 53 full / 45 ablation features.")
    if prepared.target_cols != [f"dst_t+{h}" for h in HORIZONS]:
        raise ValueError("Unexpected direct multi-horizon targets.")
    expected_counts = {"train": 60844, "val": 17227, "test": 17317}
    for split, expected_count in expected_counts.items():
        X, y = prepared.X_scaled[split], prepared.y[split]
        raw = prepared.splits_raw_nan[split]
        if len(X) != expected_count or not X.index.equals(y.index):
            raise ValueError(f"Changed data contract for {split}; inspect before training.")
        if list(X.columns) != prepared.feature_cols or not X.index.is_unique:
            raise ValueError(f"Unexpected columns or duplicate timestamps in {split}.")
        if not np.isfinite(X.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
            raise ValueError(f"Nonfinite input or target in {split}.")
        for h in HORIZONS:
            target_times = X.index + pd.Timedelta(hours=h)
            expected = raw["dst"].reindex(target_times).to_numpy()
            np.testing.assert_array_equal(y[f"dst_t+{h}"].to_numpy(), expected)
        first_year, last_year = SPLIT_YEARS[split]
        if X.index.min().year != first_year or X.index.max().year != last_year:
            raise ValueError(f"Changed chronological boundaries for {split}.")
    np.testing.assert_allclose(
        prepared.scaler.mean_, prepared.X_raw["train"].mean().to_numpy(), rtol=1e-12,
    )
    if int(prepared.scaler.n_samples_seen_) != expected_counts["train"]:
        raise ValueError("Scaler was not fitted exclusively on the expected Train rows.")


def _validate_models(prepared, bundle) -> None:
    if set(bundle.lr_models) != set(HORIZONS) or set(bundle.rf_models) != set(HORIZONS):
        raise ValueError("Expected six independent LR and six independent RF estimators.")
    if len({id(m) for m in bundle.lr_models.values()}) != 6:
        raise ValueError("LR horizons must have separate estimator instances.")
    if len({id(m) for m in bundle.rf_models.values()}) != 6:
        raise ValueError("RF horizons must have separate estimator instances.")
    grid = bundle.rf_tuning_df
    if len(grid) != 48 or grid.groupby("horizon").size().to_dict() != {1: 16, 3: 16, 6: 16}:
        raise ValueError("Expected the original 48 RF screening experiments.")
    for _, group in grid.groupby("horizon"):
        selected = group[group["is_selected"]]
        if len(selected) != 1 or selected.iloc[0]["val_rmse"] != group["val_rmse"].min():
            raise ValueError("Selected RF configuration does not minimize Validation RMSE.")
    if len(bundle.lr_coef_df) != 318 or len(bundle.rf_importance_df) != 318:
        raise ValueError("Expected 53 features x 6 horizons for coefficients and MDI.")
    for h in HORIZONS:
        rf = bundle.rf_models[h]
        if rf.n_estimators != 200 or rf.random_state != RANDOM_STATE or rf.max_samples is not None:
            raise ValueError("Final RF settings differ from the proposal.")
        imp = bundle.rf_importance_df.query("horizon == @h")
        np.testing.assert_allclose(imp["mdi_importance"].sum(), 1.0)
        if imp["perm_importance_mean"].notna().sum() != (53 if h in (1, 3, 6) else 0):
            raise ValueError("Unexpected permutation importance coverage.")
        for split, predictions in (("val", bundle.preds_val), ("test", bundle.preds_test)):
            dst = prepared.X_raw[split]["dst"].to_numpy()
            np.testing.assert_array_equal(predictions[MODEL_ORDER[0]][h], dst)
            for name in MODEL_ORDER:
                pred = predictions[name][h]
                if len(pred) != len(dst) or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid predictions: {split}, {name}, h={h}.")


def _compare_reference(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare calculations, not hardware-dependent times or tied feature ranks."""
    specs = {
        "cleaning_audit.csv": (["split"], ["final_complete_rows", "cells_interpolated"]),
        "rf_tuning_validation.csv": (
            ["horizon", "max_depth", "min_samples_leaf", "max_features"],
            ["val_mae", "val_rmse", "val_r2", "is_selected"],
        ),
        "metrics_global_val.csv": (["horizon", "model"], ["mae", "rmse", "r2", "bias"]),
        "metrics_global_test.csv": (["horizon", "model"], ["mae", "rmse", "r2", "bias"]),
        "linear_coefficients.csv": (["horizon", "feature"], ["intercept", "coef_standardized"]),
        "rf_feature_importance.csv": (
            ["horizon", "feature"], ["mdi_importance", "perm_importance_mean", "perm_importance_std"],
        ),
        "ablation_autoregressive_dst.csv": (
            ["horizon", "feature_set", "model"],
            ["val_mae", "val_rmse", "val_r2", "test_mae", "test_rmse", "test_r2"],
        ),
    }
    rows = []
    for filename, (keys, columns) in specs.items():
        reference = pd.read_csv(PROJECT_ROOT / "artifacts/tables" / filename, keep_default_na=False)
        current = tables[filename].copy()
        for key in keys:
            reference[key] = reference[key].astype(str)
            current[key] = current[key].astype(str)
        joined = current.merge(reference, on=keys, suffixes=("_new", "_reference"), how="outer", indicator=True, validate="one_to_one")
        same_keys = joined["_merge"].eq("both").all()
        for column in columns:
            new = pd.to_numeric(joined[f"{column}_new"], errors="coerce").to_numpy(dtype=float)
            old = pd.to_numeric(joined[f"{column}_reference"], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(new) & np.isfinite(old)
            max_diff = float(np.max(np.abs(new[finite] - old[finite]))) if finite.any() else 0.0
            rows.append({
                "table": filename,
                "column": column,
                "max_abs_difference": max_diff,
                "matches_reference": bool(same_keys and np.allclose(new, old, rtol=1e-7, atol=1e-8, equal_nan=True)),
                "rtol": 1e-7,
                "atol": 1e-8,
            })
    return pd.DataFrame(rows)


def _save_predictions(prepared, bundle, folder: Path) -> None:
    folder.mkdir()
    names = dict(zip(MODEL_ORDER, ("persistence", "linear_regression", "random_forest")))
    for split, predictions in (("val", bundle.preds_val), ("test", bundle.preds_test)):
        frame = prepared.y[split].copy()
        frame.insert(0, "dst_t", prepared.X_raw[split]["dst"])
        for name, horizons in predictions.items():
            for h, pred in horizons.items():
                frame[f"{names[name]}_t+{h}"] = pred
        frame.index.name = "forecast_origin_utc"
        frame.to_parquet(folder / f"predictions_{split}.parquet")


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict:
    """Run the original experiment once into a new, dedicated directory."""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}. Choose a new --output-dir.")
    if not output_dir.is_relative_to(PROJECT_ROOT / "artifacts"):
        raise ValueError("Use a new directory beneath artifacts/ to keep results in this project.")
    protected = _protected_hashes()
    output_dir.mkdir(parents=True)
    (output_dir / ".gitignore").write_text("models/rf_*.joblib\n", encoding="utf-8")
    tables_dir = output_dir / "tables"
    tables_dir.mkdir()
    started = time.perf_counter()
    print("[1/5] Membaca PreparedData asli tanpa menulis ulang data atau tabel bersama.", flush=True)
    prepared = prepare_datasets(save_tables=False)
    _validate_prepared(prepared)
    print("      Kontrak lulus: 53 fitur, 45 fitur ablasi, Train/Val/Test 60844/17227/17317.", flush=True)
    print("[2/5] Pipeline model asli: 6 LR, 48 percobaan RF, 6 RF final, importance, dan ablasi.", flush=True)
    with _separate_outputs(output_dir):
        bundle = modeling.train_or_load_all_models(prepared, use_cached_rf=False, save=True)
    _validate_models(prepared, bundle)
    print("[3/5] Metrik dan prediksi serah terima; Test hanya dievaluasi setelah parameter dipilih.", flush=True)
    val_metrics, test_metrics = evaluate_global_splits(prepared, bundle, save=False)
    tables = {
        "cleaning_audit.csv": prepared.cleaning_audit,
        "rf_tuning_validation.csv": bundle.rf_tuning_df,
        "metrics_global_val.csv": val_metrics,
        "metrics_global_test.csv": test_metrics,
        "linear_coefficients.csv": bundle.lr_coef_df,
        "rf_feature_importance.csv": bundle.rf_importance_df,
        "ablation_autoregressive_dst.csv": bundle.ablation_df,
        "compute_efficiency.csv": bundle.compute_efficiency_df,
    }
    for filename, frame in tables.items():
        frame.to_csv(tables_dir / filename, index=False)
    _save_predictions(prepared, bundle, output_dir / "predictions")
    print("[4/5] Membandingkan hasil dengan CSV referensi tanpa mengganti angka lama.", flush=True)
    comparison = _compare_reference(tables)
    comparison.to_csv(tables_dir / "reference_comparison.csv", index=False)
    print("[5/5] Memverifikasi integritas berkas bersama dan mencatat lingkungan eksekusi.", flush=True)
    changed = [name for name, digest in protected.items() if not (PROJECT_ROOT / name).exists() or _sha256(PROJECT_ROOT / name) != digest]
    report = {
        "owner": "Najwan Farhan Kusuma - Jalur B",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "random_state": RANDOM_STATE,
        "split_years": SPLIT_YEARS,
        "n_features": len(prepared.feature_cols),
        "feature_order": prepared.feature_cols,
        "target_order": prepared.target_cols,
        "sample_counts": {key: len(value) for key, value in prepared.y.items()},
        "rf_screening_experiments": len(bundle.rf_tuning_df),
        "rf_best_params": bundle.best_rf_params,
        "screening_fit_time_sec_total": float(bundle.rf_tuning_df["fit_time_sec"].sum()),
        "elapsed_sec": time.perf_counter() - started,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib", "threadpoolctl")},
        "threadpools": threadpool_info(),
        "thread_environment": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "reference_comparison_passed": bool(comparison["matches_reference"].all()),
        "protected_file_count": len(protected),
        "changed_shared_files": changed,
        "protected_sha256": protected,
        "limitations": [
            "Preprocessing asli dipertahankan: interpolasi linear internal dapat memakai pengamatan setelah waktu prediksi; belum membuktikan kausalitas operasional.",
            "limit=6 pada interpolasi dapat mengisi sebagian celah yang panjang totalnya melebihi 6 jam.",
            "Audit waktu memakai implementasi asli: infer_ms_per_1k adalah normalisasi batch Test penuh, median 5 pengulangan, tanpa warm-up eksplisit.",
            "Pengukuran Persistence asli mengembalikan array tersedia; tidak mengukur biaya pembentukan atau penyalinan prediksi.",
            "Waktu komputasi bergantung mesin; angka baru tidak mengganti waktu atau metrik pada proposal dan CSV bersama.",
            "Koefisien LR dalam nT per 1 SD fitur; target tidak distandardisasi dan fitur memiliki multikolinearitas.",
            "Permutation importance mengikuti implementasi asli: Validation h=1,3,6; 5 pengulangan; max_samples=0.3.",
        ],
    }
    (output_dir / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if changed:
        raise RuntimeError(f"Shared files changed during execution: {changed}")
    print(f"Selesai. Kecocokan referensi: {report['reference_comparison_passed']}; berkas bersama berubah: {len(changed)}.", flush=True)
    print(f"Hasil: {output_dir}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="New directory under artifacts/; existing outputs are never overwritten.")
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
