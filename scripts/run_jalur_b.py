"""Reproduksi Jalur B memakai pipeline yang ada tanpa menimpa artefak bersama."""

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

AKAR_PROYEK = Path(__file__).resolve().parent.parent
if str(AKAR_PROYEK) not in sys.path:
    sys.path.insert(0, str(AKAR_PROYEK))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from src.config import HORIZON, SEED_ACAK, TAHUN_SPLIT
from src.data_prep import siapkan_dataset
from src.evaluation import evaluasi_split_global
from src import models as pemodelan

KELUARAN_DEFAULT = AKAR_PROYEK / "artifacts" / "jalur_b"
URUTAN_MODEL = ("Persistence Baseline", "Linear Regression", "Random Forest Regressor")


def _sidik_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidik_berkas_dilindungi() -> dict[str, str]:
    """Rekam masukan bersama, kode sumber, notebook, dan folder hasil yang sudah ada."""
    paths = []
    for folder in ("src", "data", "artifacts/tables", "artifacts/models", "artifacts/figures"):
        paths.extend((AKAR_PROYEK / folder).rglob("*"))
    paths.extend([
        AKAR_PROYEK / "scripts/run_pipeline.py",
        AKAR_PROYEK / "scripts/fetch_and_parse_omni2.py",
        AKAR_PROYEK / "scripts/build_docs.py",
        AKAR_PROYEK / "notebooks/01_master_dst_forecasting_pipeline.ipynb",
        AKAR_PROYEK / "konteks_projek_regresi_dst_solar_wind.md",
        AKAR_PROYEK / ".gitignore",
    ])
    return {
        str(path.relative_to(AKAR_PROYEK)): _sidik_sha256(path)
        for path in sorted(set(paths))
        if path.is_file() and "__pycache__" not in path.parts
    }


@contextmanager
def _pisahkan_keluaran(output_dir: Path):
    """Arahkan hanya path keluaran modul model untuk eksekusi ini."""
    tabel_asli, model_asli = pemodelan.DIREKTORI_TABEL, pemodelan.DIREKTORI_MODEL
    pemodelan.DIREKTORI_TABEL = output_dir / "tables"
    pemodelan.DIREKTORI_MODEL = output_dir / "models"
    try:
        yield
    finally:
        pemodelan.DIREKTORI_TABEL, pemodelan.DIREKTORI_MODEL = tabel_asli, model_asli


def _validasi_data_siap(data_siap) -> None:
    """Pastikan kontrak data 53/45 fitur dan split kronologis tidak berubah."""
    if len(data_siap.kolom_fitur) != 53 or len(data_siap.kolom_fitur_tanpa_dst) != 45:
        raise ValueError("Diharapkan 53 fitur penuh / 45 fitur ablasi sesuai proposal.")
    if data_siap.kolom_target != [f"dst_t+{h}" for h in HORIZON]:
        raise ValueError("Target direct multi-horizon tidak sesuai.")
    jumlah_diharapkan = {"train": 60844, "val": 17227, "test": 17317}
    for split, jumlah in jumlah_diharapkan.items():
        X, y = data_siap.X_skala[split], data_siap.target[split]
        mentah = data_siap.split_mentah_nan[split]
        if len(X) != jumlah or not X.index.equals(y.index):
            raise ValueError(f"Kontrak data {split} berubah; periksa sebelum melatih.")
        if list(X.columns) != data_siap.kolom_fitur or not X.index.is_unique:
            raise ValueError(f"Kolom atau timestamp duplikat tidak sesuai pada {split}.")
        if not np.isfinite(X.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
            raise ValueError(f"Masukan atau target nonfinit pada {split}.")
        for h in HORIZON:
            waktu_target = X.index + pd.Timedelta(hours=h)
            diharapkan = mentah["dst"].reindex(waktu_target).to_numpy()
            np.testing.assert_array_equal(y[f"dst_t+{h}"].to_numpy(), diharapkan)
        tahun_awal, tahun_akhir = TAHUN_SPLIT[split]
        if X.index.min().year != tahun_awal or X.index.max().year != tahun_akhir:
            raise ValueError(f"Batas kronologis {split} berubah.")
    np.testing.assert_allclose(
        data_siap.penskala.mean_, data_siap.X_mentah["train"].mean().to_numpy(), rtol=1e-12,
    )
    if int(data_siap.penskala.n_samples_seen_) != jumlah_diharapkan["train"]:
        raise ValueError("Penskala tidak di-fit hanya pada baris Train yang diharapkan.")


def _validasi_model(data_siap, kumpulan_model) -> None:
    """Pastikan enam LR dan enam RF terpisah, tuning konsisten, dan prediksi valid."""
    if set(kumpulan_model.model_lr) != set(HORIZON) or set(kumpulan_model.model_rf) != set(HORIZON):
        raise ValueError("Diharapkan enam estimator LR dan enam RF independen.")
    if len({id(m) for m in kumpulan_model.model_lr.values()}) != 6:
        raise ValueError("Setiap horizon LR harus memakai instance estimator terpisah.")
    if len({id(m) for m in kumpulan_model.model_rf.values()}) != 6:
        raise ValueError("Setiap horizon RF harus memakai instance estimator terpisah.")
    grid = kumpulan_model.tabel_tuning_rf
    if len(grid) != 48 or grid.groupby("horizon").size().to_dict() != {1: 16, 3: 16, 6: 16}:
        raise ValueError("Diharapkan 48 percobaan penyaringan RF.")
    for _, grup in grid.groupby("horizon"):
        terpilih = grup[grup["is_selected"]]
        if len(terpilih) != 1 or terpilih.iloc[0]["val_rmse"] != grup["val_rmse"].min():
            raise ValueError("Konfigurasi RF terpilih tidak meminimalkan RMSE Validation.")
    if len(kumpulan_model.tabel_koefisien_lr) != 318 or len(kumpulan_model.tabel_kepentingan_rf) != 318:
        raise ValueError("Diharapkan 53 fitur x 6 horizon untuk koefisien dan MDI.")
    for h in HORIZON:
        rf = kumpulan_model.model_rf[h]
        if rf.n_estimators != 200 or rf.random_state != SEED_ACAK or rf.max_samples is not None:
            raise ValueError("Pengaturan RF final berbeda dari proposal.")
        imp = kumpulan_model.tabel_kepentingan_rf.query("horizon == @h")
        np.testing.assert_allclose(imp["mdi_importance"].sum(), 1.0)
        if imp["perm_importance_mean"].notna().sum() != (53 if h in (1, 3, 6) else 0):
            raise ValueError("Cakupan permutation importance tidak sesuai.")
        for split, prediksi in (("val", kumpulan_model.prediksi_val), ("test", kumpulan_model.prediksi_test)):
            dst = data_siap.X_mentah[split]["dst"].to_numpy()
            np.testing.assert_array_equal(prediksi[URUTAN_MODEL[0]][h], dst)
            for nama in URUTAN_MODEL:
                pred = prediksi[nama][h]
                if len(pred) != len(dst) or not np.isfinite(pred).all():
                    raise ValueError(f"Prediksi tidak valid: {split}, {nama}, h={h}.")


def _bandingkan_referensi(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bandingkan perhitungan, bukan waktu yang bergantung perangkat keras atau peringkat fitur yang seri."""
    spesifikasi = {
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
    baris = []
    for nama_berkas, (kunci, kolom) in spesifikasi.items():
        referensi = pd.read_csv(AKAR_PROYEK / "artifacts/tables" / nama_berkas, keep_default_na=False)
        terkini = tables[nama_berkas].copy()
        for k in kunci:
            referensi[k] = referensi[k].astype(str)
            terkini[k] = terkini[k].astype(str)
        gabung = terkini.merge(referensi, on=kunci, suffixes=("_baru", "_referensi"), how="outer", indicator=True, validate="one_to_one")
        kunci_sama = gabung["_merge"].eq("both").all()
        for nama_kolom in kolom:
            baru = pd.to_numeric(gabung[f"{nama_kolom}_baru"], errors="coerce").to_numpy(dtype=float)
            lama = pd.to_numeric(gabung[f"{nama_kolom}_referensi"], errors="coerce").to_numpy(dtype=float)
            finit = np.isfinite(baru) & np.isfinite(lama)
            selisih_maks = float(np.max(np.abs(baru[finit] - lama[finit]))) if finit.any() else 0.0
            baris.append({
                "table": nama_berkas,
                "column": nama_kolom,
                "max_abs_difference": selisih_maks,
                "matches_reference": bool(kunci_sama and np.allclose(baru, lama, rtol=1e-7, atol=1e-8, equal_nan=True)),
                "rtol": 1e-7,
                "atol": 1e-8,
            })
    return pd.DataFrame(baris)


def _simpan_prediksi(data_siap, kumpulan_model, folder: Path) -> None:
    """Simpan prediksi berindeks waktu sebagai parquet serah terima (skema kolom tetap)."""
    folder.mkdir()
    nama_kolom = dict(zip(URUTAN_MODEL, ("persistence", "linear_regression", "random_forest")))
    for split, prediksi in (("val", kumpulan_model.prediksi_val), ("test", kumpulan_model.prediksi_test)):
        frame = data_siap.target[split].copy()
        frame.insert(0, "dst_t", data_siap.X_mentah[split]["dst"])
        for nama, horizon in prediksi.items():
            for h, pred in horizon.items():
                frame[f"{nama_kolom[nama]}_t+{h}"] = pred
        frame.index.name = "forecast_origin_utc"
        frame.to_parquet(folder / f"predictions_{split}.parquet")


def jalankan(output_dir: Path = KELUARAN_DEFAULT) -> dict:
    """Jalankan eksperimen asli sekali ke direktori baru yang khusus."""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output sudah ada: {output_dir}. Pilih --output-dir baru.")
    if not output_dir.is_relative_to(AKAR_PROYEK / "artifacts"):
        raise ValueError("Gunakan direktori baru di bawah artifacts/ agar hasil tetap di proyek ini.")
    dilindungi = _sidik_berkas_dilindungi()
    output_dir.mkdir(parents=True)
    (output_dir / ".gitignore").write_text("models/rf_*.joblib\n", encoding="utf-8")
    direktori_tabel = output_dir / "tables"
    direktori_tabel.mkdir()
    mulai = time.perf_counter()
    print("[1/5] Membaca DataSiap asli tanpa menulis ulang data atau tabel bersama.", flush=True)
    data_siap = siapkan_dataset(save_tables=False)
    _validasi_data_siap(data_siap)
    print("      Kontrak lulus: 53 fitur, 45 fitur ablasi, Train/Val/Test 60844/17227/17317.", flush=True)
    print("[2/5] Pipeline model asli: 6 LR, 48 percobaan RF, 6 RF final, importance, dan ablasi.", flush=True)
    with _pisahkan_keluaran(output_dir):
        kumpulan_model = pemodelan.latih_atau_muat_semua_model(data_siap, use_cached_rf=False, save=True)
    _validasi_model(data_siap, kumpulan_model)
    print("[3/5] Metrik dan prediksi serah terima; Test hanya dievaluasi setelah parameter dipilih.", flush=True)
    metrik_val, metrik_test = evaluasi_split_global(data_siap, kumpulan_model, save=False)
    tables = {
        "cleaning_audit.csv": data_siap.audit_pembersihan,
        "rf_tuning_validation.csv": kumpulan_model.tabel_tuning_rf,
        "metrics_global_val.csv": metrik_val,
        "metrics_global_test.csv": metrik_test,
        "linear_coefficients.csv": kumpulan_model.tabel_koefisien_lr,
        "rf_feature_importance.csv": kumpulan_model.tabel_kepentingan_rf,
        "ablation_autoregressive_dst.csv": kumpulan_model.tabel_ablasi,
        "compute_efficiency.csv": kumpulan_model.tabel_efisiensi,
    }
    for nama_berkas, frame in tables.items():
        frame.to_csv(direktori_tabel / nama_berkas, index=False)
    _simpan_prediksi(data_siap, kumpulan_model, output_dir / "predictions")
    print("[4/5] Membandingkan hasil dengan CSV referensi tanpa mengganti angka lama.", flush=True)
    perbandingan = _bandingkan_referensi(tables)
    perbandingan.to_csv(direktori_tabel / "reference_comparison.csv", index=False)
    print("[5/5] Memverifikasi integritas berkas bersama dan mencatat lingkungan eksekusi.", flush=True)
    berubah = [nama for nama, sidik in dilindungi.items() if not (AKAR_PROYEK / nama).exists() or _sidik_sha256(AKAR_PROYEK / nama) != sidik]
    report = {
        "owner": "Najwan Farhan Kusuma - Jalur B",
        "output_dir": str(output_dir.relative_to(AKAR_PROYEK)),
        "random_state": SEED_ACAK,
        "split_years": TAHUN_SPLIT,
        "n_features": len(data_siap.kolom_fitur),
        "feature_order": data_siap.kolom_fitur,
        "target_order": data_siap.kolom_target,
        "sample_counts": {key: len(value) for key, value in data_siap.target.items()},
        "rf_screening_experiments": len(kumpulan_model.tabel_tuning_rf),
        "rf_best_params": kumpulan_model.parameter_rf_terbaik,
        "screening_fit_time_sec_total": float(kumpulan_model.tabel_tuning_rf["fit_time_sec"].sum()),
        "elapsed_sec": time.perf_counter() - mulai,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib", "threadpoolctl")},
        "threadpools": threadpool_info(),
        "thread_environment": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "reference_comparison_passed": bool(perbandingan["matches_reference"].all()),
        "protected_file_count": len(dilindungi),
        "changed_shared_files": berubah,
        "protected_sha256": dilindungi,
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
    if berubah:
        raise RuntimeError(f"Berkas bersama berubah selama eksekusi: {berubah}")
    print(f"Selesai. Kecocokan referensi: {report['reference_comparison_passed']}; berkas bersama berubah: {len(berubah)}.", flush=True)
    print(f"Hasil: {output_dir}", flush=True)
    return report


def utama() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=KELUARAN_DEFAULT, help="Direktori baru di bawah artifacts/; hasil lama tidak pernah ditimpa.")
    args = parser.parse_args()
    jalankan(args.output_dir)


if __name__ == "__main__":
    utama()
