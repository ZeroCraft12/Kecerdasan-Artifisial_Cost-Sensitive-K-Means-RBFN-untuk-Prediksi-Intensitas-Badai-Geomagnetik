"""Reproduksi Jalur C (evaluasi Test Set) dari prediksi serah terima Jalur B tanpa menimpa artefak bersama."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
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

import src.evaluation as evaluasi
import src.plotting as plotting
from src.config import (
    AMBANG_DST_EKSTREM,
    DIREKTORI_GAMBAR,
    DIREKTORI_TABEL,
    HORIZON,
    SEED_ACAK,
    TAHUN_SPLIT,
)
from src.data_prep import siapkan_dataset
from src.evaluation import URUTAN_MODEL, jalankan_semua_evaluasi

KELUARAN_DEFAULT = AKAR_PROYEK / "artifacts" / "jalur_c"
PREDIKSI_DEFAULT = AKAR_PROYEK / "artifacts" / "jalur_b" / "predictions"
PREFIKS_PREDIKSI = {
    "Persistence Baseline": "persistence",
    "Linear Regression": "linear_regression",
    "Random Forest Regressor": "random_forest",
}


@dataclass
class KumpulanSerahTerima:
    """Wadah minimal yang dikonsumsi fungsi evaluasi dan plotting bersama."""

    prediksi_val: dict[str, dict[int, np.ndarray]]
    prediksi_test: dict[str, dict[int, np.ndarray]]
    tabel_koefisien_lr: pd.DataFrame
    tabel_kepentingan_rf: pd.DataFrame
    tabel_ablasi: pd.DataFrame


def _sidik_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidik_berkas_dilindungi() -> dict[str, str]:
    """Rekam masukan bersama, kode sumber, notebook, dan folder hasil yang sudah ada."""
    paths: list[Path] = []
    for folder in (
        "src",
        "data",
        "artifacts/tables",
        "artifacts/figures",
        "artifacts/models",
        "artifacts/jalur_b",
    ):
        paths.extend((AKAR_PROYEK / folder).rglob("*"))
    paths.extend(
        [
            AKAR_PROYEK / "scripts/run_pipeline.py",
            AKAR_PROYEK / "scripts/run_jalur_b.py",
            AKAR_PROYEK / "scripts/fetch_and_parse_omni2.py",
            AKAR_PROYEK / "scripts/build_docs.py",
            AKAR_PROYEK / "notebooks/01_master_dst_forecasting_pipeline.ipynb",
            AKAR_PROYEK / "notebooks/02_jalur_b_najwan.ipynb",
            AKAR_PROYEK / "konteks_projek_regresi_dst_solar_wind.md",
            AKAR_PROYEK / ".gitignore",
        ]
    )
    return {
        str(path.relative_to(AKAR_PROYEK)): _sidik_sha256(path)
        for path in sorted(set(paths))
        if path.is_file() and "__pycache__" not in path.parts
    }


@contextmanager
def _pisahkan_keluaran(output_dir: Path):
    """Arahkan hanya path keluaran modul evaluasi/plotting untuk eksekusi ini."""
    tabel_asli, gambar_asli = evaluasi.DIREKTORI_TABEL, plotting.DIREKTORI_GAMBAR
    evaluasi.DIREKTORI_TABEL = output_dir / "tables"
    plotting.DIREKTORI_GAMBAR = output_dir / "figures"
    try:
        yield
    finally:
        evaluasi.DIREKTORI_TABEL, plotting.DIREKTORI_GAMBAR = tabel_asli, gambar_asli


def _muat_prediksi(split: str, direktori_prediksi: Path) -> pd.DataFrame:
    path = direktori_prediksi / f"predictions_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Prediksi serah terima tidak ditemukan: {path}. Jalankan `python scripts/run_jalur_b.py` "
            "atau arahkan --predictions-dir ke direktori `artifacts/jalur_b/predictions`."
        )
    return pd.read_parquet(path)


def _muat_kumpulan_serah_terima(data_siap, direktori_prediksi: Path) -> tuple[KumpulanSerahTerima, dict[str, pd.DataFrame]]:
    """Susun kumpulan prediksi dari serah terima Jalur B dan tabel diagnostik bersama."""
    frame = {split: _muat_prediksi(split, direktori_prediksi) for split in ("val", "test")}
    prediksi = {"val": {}, "test": {}}

    for split, tabel in frame.items():
        if not tabel.index.equals(data_siap.X_mentah[split].index):
            raise ValueError(f"Indeks prediksi {split} tidak selaras dengan indeks DataSiap {split}.")
        for h in HORIZON:
            np.testing.assert_array_equal(
                tabel[f"dst_t+{h}"].to_numpy(),
                data_siap.target[split][f"dst_t+{h}"].to_numpy(),
                err_msg=f"Target {split} h={h} tidak cocok dengan prediksi serah terima.",
            )
        for nama_model, prefiks in PREFIKS_PREDIKSI.items():
            prediksi[split][nama_model] = {
                h: tabel[f"{prefiks}_t+{h}"].to_numpy(dtype=np.float64) for h in HORIZON
            }
        dst = data_siap.X_mentah[split]["dst"].to_numpy(dtype=np.float64)
        for h in HORIZON:
            np.testing.assert_array_equal(prediksi[split]["Persistence Baseline"][h], dst)

    kumpulan = KumpulanSerahTerima(
        prediksi_val=prediksi["val"],
        prediksi_test=prediksi["test"],
        tabel_koefisien_lr=pd.read_csv(DIREKTORI_TABEL / "linear_coefficients.csv"),
        tabel_kepentingan_rf=pd.read_csv(DIREKTORI_TABEL / "rf_feature_importance.csv"),
        tabel_ablasi=pd.read_csv(DIREKTORI_TABEL / "ablation_autoregressive_dst.csv"),
    )
    return kumpulan, frame


def _validasi_evaluasi(kumpulan_eval, tabel_diagnostik: pd.DataFrame) -> dict:
    """Periksa invariant terdokumentasi Jalur C terhadap tabel evaluasi yang baru dihitung."""
    global_test = kumpulan_eval.global_test
    hanya_badai = kumpulan_eval.hanya_badai_test
    berstrata = kumpulan_eval.berstrata_test
    bootstrap = kumpulan_eval.bootstrap_ci_test

    if len(global_test) != len(HORIZON) * len(URUTAN_MODEL):
        raise ValueError("Metrik Global Test tidak lengkap (harus 6 horizon x 3 model).")
    if global_test["n"].ne(17317).any():
        raise ValueError("Metrik Global Test harus memakai seluruh 17.317 jam Test.")
    if len(kumpulan_eval.kejadian_badai_test) != 25:
        raise ValueError("Protokol Storm-Only harus menghasilkan tepat 25 episode badai.")

    extreme = berstrata[berstrata["stratum"] == f"Extreme (< {AMBANG_DST_EKSTREM:.0f} nT)"]
    if extreme.empty or extreme.groupby("horizon")["n"].first().ne(33).any():
        raise ValueError("Rezim Extreme harus berisi 33 jam pada setiap horizon.")

    # RF tersaturasi di batas data latih, sedangkan LR dapat mengekstrapolasi melewatinya.
    saturasi = {}
    for h in HORIZON:
        pada_h = extreme[extreme["horizon"] == h]
        rf_min = float(pada_h[pada_h["model"] == URUTAN_MODEL[2]]["min_pred"].iloc[0])
        lr_min = float(pada_h[pada_h["model"] == URUTAN_MODEL[1]]["min_pred"].iloc[0])
        if rf_min < AMBANG_DST_EKSTREM:
            raise ValueError(f"RF diduga mengekstrapolasi di luar daun data latih pada h={h} (min_pred={rf_min}).")
        if lr_min >= AMBANG_DST_EKSTREM:
            raise ValueError(f"LR tidak mengekstrapolasi melewati batas latih pada h={h} (min_pred={lr_min}).")
        saturasi[h] = {"rf_min_pred": rf_min, "lr_min_pred": lr_min}

    if not bootstrap["n_resamples"].eq(1000).all() or not bootstrap["block_hours"].eq(24).all():
        raise ValueError("Block Bootstrap harus memakai 24 jam blok dan 1.000 resampel.")
    if len(bootstrap) != len(HORIZON) * 2 * len(URUTAN_MODEL) * 3:
        raise ValueError("Tabel Bootstrap 95% CI tidak lengkap.")

    jumlah_badai = hanya_badai.groupby("horizon")["n"].first().to_dict()
    return {
        "storm_events": int(len(kumpulan_eval.kejadian_badai_test)),
        "extreme_hours_per_horizon": int(extreme["n"].iloc[0]),
        "global_test_rows": int(len(global_test)),
        "bootstrap_rows": int(len(bootstrap)),
        "storm_only_n_per_horizon": {int(k): int(v) for k, v in jumlah_badai.items()},
        "extrapolation_min_pred": {int(k): v for k, v in saturasi.items()},
        "stratified_n_per_horizon": {
            int(h): int(v) for h, v in tabel_diagnostik.groupby("horizon").size().items()
        },
    }


def _bandingkan_referensi(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bandingkan perhitungan Jalur C terhadap CSV referensi bersama."""
    spesifikasi = {
        "metrics_global_test.csv": (
            ["horizon", "model"],
            ["n", "mae", "rmse", "mse", "r2", "bias"],
        ),
        "metrics_storm_only_test.csv": (
            ["horizon", "model"],
            ["n", "mae", "rmse", "mse", "r2", "bias"],
        ),
        "metrics_stratified_test.csv": (
            ["horizon", "stratum", "model"],
            ["n", "mae", "rmse", "bias", "min_true", "max_true", "min_pred", "max_pred"],
        ),
        "bootstrap_ci_test.csv": (
            ["scope", "horizon", "model", "metric"],
            ["point_estimate", "ci95_low", "ci95_high", "n_samples"],
        ),
        "test_storm_events.csv": (
            ["event_id"],
            ["duration_hours", "min_dst_nT"],
        ),
        "case_studies_summary.csv": (
            ["event_name", "horizon", "model"],
            [
                "n",
                "mae",
                "rmse",
                "r2",
                "bias",
                "obs_min_dst",
                "pred_min_dst",
                "pred_at_obs_peak",
                "peak_amplitude_error_nT",
                "at_peak_error_nT",
            ],
        ),
        "case_studies_2024.csv": (
            ["event_name", "horizon", "issue_timestamp_utc", "target_timestamp_utc"],
            [
                "bz_gsm_at_target",
                "vsw_at_target",
                "ey_at_target",
                "pdyn_at_target",
                "dst_observed",
                "pred_persistence",
                "pred_lr",
                "pred_rf",
            ],
        ),
    }
    baris = []
    for nama_berkas, (kunci, kolom) in spesifikasi.items():
        referensi = pd.read_csv(AKAR_PROYEK / "artifacts/tables" / nama_berkas, keep_default_na=False)
        terkini = tables[nama_berkas].copy()
        for k in kunci:
            referensi[k] = referensi[k].astype(str)
            terkini[k] = terkini[k].astype(str)
        gabung = terkini.merge(
            referensi,
            on=kunci,
            suffixes=("_baru", "_referensi"),
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        kunci_sama = gabung["_merge"].eq("both").all()
        for nama_kolom in kolom:
            baru = pd.to_numeric(gabung[f"{nama_kolom}_baru"], errors="coerce").to_numpy(dtype=float)
            lama = pd.to_numeric(gabung[f"{nama_kolom}_referensi"], errors="coerce").to_numpy(dtype=float)
            finit = np.isfinite(baru) & np.isfinite(lama)
            selisih_maks = float(np.max(np.abs(baru[finit] - lama[finit]))) if finit.any() else 0.0
            baris.append(
                {
                    "table": nama_berkas,
                    "column": nama_kolom,
                    "max_abs_difference": selisih_maks,
                    "matches_reference": bool(
                        kunci_sama and np.allclose(baru, lama, rtol=1e-7, atol=1e-8, equal_nan=True)
                    ),
                    "rtol": 1e-7,
                    "atol": 1e-8,
                }
            )
    return pd.DataFrame(baris)


def jalankan(output_dir: Path = KELUARAN_DEFAULT, direktori_prediksi: Path = PREDIKSI_DEFAULT) -> dict:
    """Reproduksi seluruh evaluasi Jalur C dari prediksi serah terima bersama."""
    output_dir = output_dir.resolve()
    direktori_prediksi = direktori_prediksi.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output sudah ada: {output_dir}. Gunakan --output-dir baru.")
    if not output_dir.is_relative_to(AKAR_PROYEK / "artifacts"):
        raise ValueError("Gunakan direktori baru di bawah artifacts/ agar hasil tetap di proyek ini.")

    dilindungi = _sidik_berkas_dilindungi()
    output_dir.mkdir(parents=True)
    (output_dir / "tables").mkdir()
    (output_dir / "figures").mkdir()
    (output_dir / "predictions").mkdir()
    mulai = time.perf_counter()

    print("[1/5] Membaca DataSiap asli tanpa menulis ulang data atau tabel bersama.", flush=True)
    data_siap = siapkan_dataset(save_tables=False)
    print(
        f"      Train/Val/Test = {len(data_siap.target['train']):,}/{len(data_siap.target['val']):,}/"
        f"{len(data_siap.target['test']):,} | fitur = {len(data_siap.kolom_fitur)}.",
        flush=True,
    )

    print("[2/5] Memuat prediksi serah terima Jalur B (indeks waktu UTC, 3 model x 6 horizon).", flush=True)
    kumpulan, frame = _muat_kumpulan_serah_terima(data_siap, direktori_prediksi)
    for split, tabel in frame.items():
        tabel.to_parquet(output_dir / "predictions" / f"predictions_{split}.parquet")
    print(f"      Sumber prediksi: {direktori_prediksi.relative_to(AKAR_PROYEK)}", flush=True)

    print("[3/5] Menjalankan evaluasi Global, Storm-Only, Berstrata, Bootstrap CI, dan studi kasus 2024.", flush=True)
    with _pisahkan_keluaran(output_dir):
        kumpulan_eval = jalankan_semua_evaluasi(data_siap, kumpulan, save=True)
    invariant = _validasi_evaluasi(kumpulan_eval, kumpulan_eval.berstrata_test)
    print(
        f"      Episode badai = {invariant['storm_events']} | jam Extreme = {invariant['extreme_hours_per_horizon']} "
        f"| baris Bootstrap = {invariant['bootstrap_rows']}.",
        flush=True,
    )

    print("[4/5] Membuat 8 grafik 300 DPI dan membandingkan angka dengan CSV referensi.", flush=True)
    with _pisahkan_keluaran(output_dir):
        daftar_grafik = plotting.buat_semua_grafik(data_siap, kumpulan, kumpulan_eval)
    tables = {
        "metrics_global_test.csv": kumpulan_eval.global_test,
        "metrics_storm_only_test.csv": kumpulan_eval.hanya_badai_test,
        "metrics_stratified_test.csv": kumpulan_eval.berstrata_test,
        "bootstrap_ci_test.csv": kumpulan_eval.bootstrap_ci_test,
        "test_storm_events.csv": kumpulan_eval.kejadian_badai_test,
        "case_studies_2024.csv": kumpulan_eval.studi_kasus_2024,
        "case_studies_summary.csv": kumpulan_eval.ringkasan_studi_kasus,
    }
    for nama_berkas, tabel in tables.items():
        tabel.to_csv(output_dir / "tables" / nama_berkas, index=False)
    perbandingan = _bandingkan_referensi(tables)
    perbandingan.to_csv(output_dir / "tables" / "reference_comparison.csv", index=False)
    lulus = bool(perbandingan["matches_reference"].all())
    print(f"      Grafik dibuat = {len(daftar_grafik)} | seluruh perbandingan cocok = {lulus}.", flush=True)

    print("[5/5] Memverifikasi integritas berkas bersama dan mencatat lingkungan eksekusi.", flush=True)
    berubah = [
        nama
        for nama, sidik in dilindungi.items()
        if not (AKAR_PROYEK / nama).exists() or _sidik_sha256(AKAR_PROYEK / nama) != sidik
    ]
    report = {
        "owner": "Muhammad Irfan Pratama - Jalur C",
        "output_dir": str(output_dir.relative_to(AKAR_PROYEK)),
        "predictions_source": str(direktori_prediksi.relative_to(AKAR_PROYEK)),
        "random_state": SEED_ACAK,
        "split_years": TAHUN_SPLIT,
        "n_features": len(data_siap.kolom_fitur),
        "sample_counts": {key: len(value) for key, value in data_siap.target.items()},
        "invariants": invariant,
        "figures": [Path(p).name for p in daftar_grafik],
        "elapsed_sec": time.perf_counter() - mulai,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow")
        },
        "reference_comparison_passed": lulus,
        "protected_file_count": len(dilindungi),
        "changed_shared_files": berubah,
        "protected_sha256": dilindungi,
        "limitations": [
            "Jalur C mengevaluasi prediksi serah terima Jalur B; pelatihan model tetap milik Jalur A dan Jalur B.",
            "Interpolasi linear internal preprocessing asli dapat memakai observasi setelah waktu prediksi; belum membuktikan kausalitas operasional.",
            "Block Bootstrap 24 jam mengasumsikan autokorelasi stasioner di dalam blok dan tidak menghapus ketergantungan antarblok secara sempurna.",
            "Episode badai didefinisikan dari dst <= -75 nT pada data Test yang diperluas +-24 jam lalu digabung; definisi ini memengaruhi ukuran sampel Storm-Only.",
            "Ambang Extreme (< -234 nT) mengikuti nilai minimum Dst data Train, bukan ambang fisik universal.",
        ],
    }
    (output_dir / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if berubah:
        raise RuntimeError(f"Berkas bersama berubah selama eksekusi: {berubah}")
    print(f"Selesai. Berkas bersama berubah: {len(berubah)}. Hasil: {output_dir}", flush=True)
    return report


def utama() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=KELUARAN_DEFAULT,
        help="Direktori baru di bawah artifacts/; hasil lama tidak pernah ditimpa.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=PREDIKSI_DEFAULT,
        help="Direktori prediksi serah terima Jalur B (predictions_val/test.parquet).",
    )
    args = parser.parse_args()
    jalankan(args.output_dir, args.predictions_dir)


if __name__ == "__main__":
    utama()
