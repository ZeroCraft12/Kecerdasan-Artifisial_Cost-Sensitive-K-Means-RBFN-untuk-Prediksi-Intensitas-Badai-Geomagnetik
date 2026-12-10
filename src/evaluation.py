"""Metrik evaluasi, penyaringan Storm-Only, stratifikasi Gonzalez, Block Bootstrap CI, dan studi kasus 2024."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    AMBANG_DST_EKSTREM,
    AMBANG_PUNCAK_BADAI,
    DIREKTORI_TABEL,
    HORIZON,
    JAM_JENDELA_BADAI,
    SEED_ACAK,
    STUDI_KASUS_2024,
)
from src.data_prep import DataSiap
from src.models import KumpulanModelTerlatih

# Urutan model yang dipakai di seluruh tabel dan grafik.
URUTAN_MODEL = [
    "Persistence Baseline",
    "Linear Regression",
    "Random Forest Regressor",
]


@dataclass
class KumpulanEvaluasi:
    """Wadah seluruh tabel evaluasi.

    Nama kolom CSV tetap memakai istilah teknis (mae, rmse, r2, bias, dst_*)
    agar cocok dengan laporan dan pemeriksaan reproduksi antarjalur.
    """

    global_val: pd.DataFrame
    global_test: pd.DataFrame
    kejadian_badai_test: pd.DataFrame
    hanya_badai_test: pd.DataFrame
    berstrata_test: pd.DataFrame
    bootstrap_ci_test: pd.DataFrame
    studi_kasus_2024: pd.DataFrame
    ringkasan_studi_kasus: pd.DataFrame


def _hitung_metrik(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Hitung MAE, RMSE, MSE, R2, dan Bias (mean(y_pred - y_true))."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 0 else float(np.nan),
        "bias": float(np.mean(y_pred - y_true)),
    }


def evaluasi_split_global(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hitung metrik global 3 model x 6 horizon pada Validation dan Test."""
    tabel: Dict[str, pd.DataFrame] = {}
    for nama_split, kamus_prediksi in [("val", kumpulan_model.prediksi_val), ("test", kumpulan_model.prediksi_test)]:
        baris: List[Dict[str, object]] = []
        for h in HORIZON:
            y_true = data_siap.target[nama_split][f"dst_t+{h}"].to_numpy(dtype=np.float64)
            for nama_model in URUTAN_MODEL:
                y_pred = kamus_prediksi[nama_model][h]
                metrik = _hitung_metrik(y_true, y_pred)
                baris.append({"split": nama_split, "horizon": h, "model": nama_model, **metrik})
        tabel[nama_split] = pd.DataFrame(baris)

    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        tabel["val"].to_csv(DIREKTORI_TABEL / "metrics_global_val.csv", index=False)
        tabel["test"].to_csv(DIREKTORI_TABEL / "metrics_global_test.csv", index=False)

    return tabel["val"], tabel["test"]


def identifikasi_jendela_badai_test(test_mentah_nan: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Identifikasi interval badai Test di sekitar puncak dst <= -75 nT diperluas +-24 jam, lalu gabung yang tumpang tindih."""
    deret_dst = test_mentah_nan["dst"]
    timestamp_puncak = deret_dst.index[deret_dst <= AMBANG_PUNCAK_BADAI]

    interval: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    padding = pd.Timedelta(hours=JAM_JENDELA_BADAI)
    t_min, t_maks = deret_dst.index.min(), deret_dst.index.max()

    for ts in timestamp_puncak:
        awal = max(t_min, ts - padding)
        akhir = min(t_maks, ts + padding)
        if not interval or awal > interval[-1][1] + pd.Timedelta(hours=1):
            interval.append((awal, akhir))
        else:
            awal_sebelum, akhir_sebelum = interval[-1]
            interval[-1] = (awal_sebelum, max(akhir_sebelum, akhir))

    baris_kejadian: List[Dict[str, object]] = []
    mask_badai = pd.Series(False, index=deret_dst.index)
    for indeks, (awal, akhir) in enumerate(interval, start=1):
        sub = deret_dst.loc[awal:akhir]
        mask_badai.loc[awal:akhir] = True
        ts_puncak = sub.idxmin()
        baris_kejadian.append(
            {
                "event_id": indeks,
                "start_utc": awal.isoformat(),
                "end_utc": akhir.isoformat(),
                "duration_hours": int(len(sub)),
                "peak_utc": ts_puncak.isoformat(),
                "min_dst_nT": float(sub.min()),
            }
        )

    df_kejadian = pd.DataFrame(baris_kejadian)
    timestamp_badai = deret_dst.index[mask_badai]
    return df_kejadian, timestamp_badai


def evaluasi_hanya_badai_test(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, np.ndarray]]:
    """Evaluasi Test hanya di dalam jendela badai (timestamp target t+h berada di interval badai)."""
    df_kejadian, timestamp_badai = identifikasi_jendela_badai_test(data_siap.split_mentah_nan["test"])
    himpunan_badai = set(timestamp_badai)
    indeks_test = data_siap.X_mentah["test"].index

    mask_per_horizon: Dict[int, np.ndarray] = {}
    baris: List[Dict[str, object]] = []
    for h in HORIZON:
        timestamp_target = indeks_test + pd.Timedelta(hours=h)
        mask = np.array([ts in himpunan_badai for ts in timestamp_target], dtype=bool)
        mask_per_horizon[h] = mask
        y_true = data_siap.target["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)[mask]

        for nama_model in URUTAN_MODEL:
            y_pred = kumpulan_model.prediksi_test[nama_model][h][mask]
            metrik = _hitung_metrik(y_true, y_pred)
            baris.append({"split": "test_storm_only", "horizon": h, "model": nama_model, **metrik})

    df_badai = pd.DataFrame(baris)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        df_kejadian.to_csv(DIREKTORI_TABEL / "test_storm_events.csv", index=False)
        df_badai.to_csv(DIREKTORI_TABEL / "metrics_storm_only_test.csv", index=False)

    return df_kejadian, df_badai, mask_per_horizon


def evaluasi_berstrata_test(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    save: bool = True,
) -> pd.DataFrame:
    """Evaluasi metrik Test per strata Dst Gonzalez (1994) ditambah rezim Extreme (< -234 nT)."""
    baris: List[Dict[str, object]] = []
    for h in HORIZON:
        y_true = data_siap.target["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        strata_mask = [
            ("Quiet (> -30 nT)", y_true > -30.0),
            ("Weak (-50 to -30 nT]", (y_true <= -30.0) & (y_true > -50.0)),
            ("Moderate (-100 to -50 nT]", (y_true <= -50.0) & (y_true > -100.0)),
            ("Intense (<= -100 nT)", y_true <= -100.0),
            ("Extreme (< -234 nT)", y_true < AMBANG_DST_EKSTREM),
        ]

        for nama_strata, mask in strata_mask:
            yt = y_true[mask]
            for nama_model in URUTAN_MODEL:
                yp = kumpulan_model.prediksi_test[nama_model][h][mask]
                if len(yt) == 0:
                    continue
                baris.append(
                    {
                        "horizon": h,
                        "stratum": nama_strata,
                        "model": nama_model,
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

    df_strata = pd.DataFrame(baris)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        df_strata.to_csv(DIREKTORI_TABEL / "metrics_stratified_test.csv", index=False)
    return df_strata


def _metrik_block_bootstrap(
    timestamp: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    jam_blok: int = 24,
    jumlah_resampel: int = 1000,
    seed: int = SEED_ACAK,
) -> Dict[str, Tuple[float, float, float]]:
    """Block Bootstrap 24 jam eksak untuk MAE, RMSE, R2 memakai statistik cukup per blok.

    Pendekatan ini menghindari penyalinan matriks besar: cukup agregasi per blok,
    lalu resampel indeks blok. Hasil identik dengan resampling baris per blok.
    """
    t0 = timestamp.min()
    id_blok = ((timestamp - t0).total_seconds() // (jam_blok * 3600)).astype(np.int64)
    _, indeks_terbalik = np.unique(id_blok, return_inverse=True)
    jumlah_blok = int(indeks_terbalik.max() + 1)

    galat_abs = np.abs(y_pred - y_true)
    galat_kuadrat = (y_pred - y_true) ** 2

    b_n = np.bincount(indeks_terbalik, minlength=jumlah_blok).astype(np.float64)
    b_abs = np.bincount(indeks_terbalik, weights=galat_abs, minlength=jumlah_blok)
    b_sq = np.bincount(indeks_terbalik, weights=galat_kuadrat, minlength=jumlah_blok)
    b_y = np.bincount(indeks_terbalik, weights=y_true, minlength=jumlah_blok)
    b_y2 = np.bincount(indeks_terbalik, weights=y_true ** 2, minlength=jumlah_blok)

    rng = np.random.default_rng(seed)
    indeks_sampel = rng.integers(0, jumlah_blok, size=(jumlah_resampel, jumlah_blok))

    total_n = b_n[indeks_sampel].sum(axis=1)
    total_abs = b_abs[indeks_sampel].sum(axis=1)
    total_sq = b_sq[indeks_sampel].sum(axis=1)
    total_y = b_y[indeks_sampel].sum(axis=1)
    total_y2 = b_y2[indeks_sampel].sum(axis=1)

    distribusi_mae = total_abs / total_n
    distribusi_rmse = np.sqrt(total_sq / total_n)
    ss_total = total_y2 - (total_y ** 2) / total_n
    distribusi_r2 = 1.0 - (total_sq / np.where(ss_total > 0, ss_total, np.nan))

    titik = _hitung_metrik(y_true, y_pred)
    return {
        "mae": (titik["mae"], float(np.nanpercentile(distribusi_mae, 2.5)), float(np.nanpercentile(distribusi_mae, 97.5))),
        "rmse": (titik["rmse"], float(np.nanpercentile(distribusi_rmse, 2.5)), float(np.nanpercentile(distribusi_rmse, 97.5))),
        "r2": (titik["r2"], float(np.nanpercentile(distribusi_r2, 2.5)), float(np.nanpercentile(distribusi_r2, 97.5))),
    }


def hitung_bootstrap_ci_test(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    mask_badai: Dict[int, np.ndarray],
    save: bool = True,
) -> pd.DataFrame:
    """Hitung 24h Block Bootstrap 95% CI (1.000 resampel, seed=42) untuk Global dan Storm-Only Test."""
    indeks_test = data_siap.X_mentah["test"].index
    baris: List[Dict[str, object]] = []

    for h in HORIZON:
        timestamp_target = indeks_test + pd.Timedelta(hours=h)
        y_true_semua = data_siap.target["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        mask_storm = mask_badai[h]

        for nama_scope, mask in [("Global", slice(None)), ("Storm-Only", mask_storm)]:
            ts_sub = timestamp_target[mask]
            yt_sub = y_true_semua[mask]
            for nama_model in URUTAN_MODEL:
                yp_sub = kumpulan_model.prediksi_test[nama_model][h][mask]
                hasil = _metrik_block_bootstrap(ts_sub, yt_sub, yp_sub)
                for nama_metrik, (titik, bawah, atas) in hasil.items():
                    baris.append(
                        {
                            "scope": nama_scope,
                            "horizon": h,
                            "model": nama_model,
                            "metric": nama_metrik,
                            "point_estimate": titik,
                            "ci95_low": bawah,
                            "ci95_high": atas,
                            "n_samples": int(len(yt_sub)),
                            "n_resamples": 1000,
                            "block_hours": 24,
                        }
                    )

    df_ci = pd.DataFrame(baris)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        df_ci.to_csv(DIREKTORI_TABEL / "bootstrap_ci_test.csv", index=False)
    return df_ci


def evaluasi_studi_kasus_2024(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    horizon_ekspor: Tuple[int, ...] = (1, 3, 6),
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ambil deret waktu dan ringkasan metrik studi kasus operasional Badai G5 Mei dan G4 Oktober 2024."""
    test_mentah = data_siap.X_mentah["test"]
    baris_deret: List[pd.DataFrame] = []
    baris_ringkasan: List[Dict[str, object]] = []

    for nama_event, (teks_awal, teks_akhir) in STUDI_KASUS_2024.items():
        ts_awal = pd.Timestamp(teks_awal)
        ts_akhir = pd.Timestamp(teks_akhir)

        for h in horizon_ekspor:
            timestamp_target = test_mentah.index + pd.Timedelta(hours=h)
            mask = (timestamp_target >= ts_awal) & (timestamp_target <= ts_akhir)
            yt = data_siap.target["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)[mask]

            # Angin surya sesaat pada timestamp target (dari split mentah Test).
            ts_target_sub = timestamp_target[mask]
            angin_surya = data_siap.split_mentah_nan["test"].reindex(ts_target_sub)

            df_event = pd.DataFrame(
                {
                    "event_name": nama_event,
                    "horizon": h,
                    "issue_timestamp_utc": test_mentah.index[mask].astype(str),
                    "target_timestamp_utc": ts_target_sub.astype(str),
                    "bz_gsm_at_target": angin_surya["bz_gsm"].to_numpy(dtype=np.float64),
                    "vsw_at_target": angin_surya["vsw"].to_numpy(dtype=np.float64),
                    "ey_at_target": angin_surya["ey"].to_numpy(dtype=np.float64),
                    "pdyn_at_target": angin_surya["pdyn"].to_numpy(dtype=np.float64),
                    "dst_observed": yt,
                    "pred_persistence": kumpulan_model.prediksi_test["Persistence Baseline"][h][mask],
                    "pred_lr": kumpulan_model.prediksi_test["Linear Regression"][h][mask],
                    "pred_rf": kumpulan_model.prediksi_test["Random Forest Regressor"][h][mask],
                }
            )
            baris_deret.append(df_event)

            indeks_puncak = int(np.argmin(yt))
            nilai_puncak = float(yt[indeks_puncak])
            ts_puncak = str(ts_target_sub[indeks_puncak].isoformat())

            for nama_model, nama_kolom in [
                ("Persistence Baseline", "pred_persistence"),
                ("Linear Regression", "pred_lr"),
                ("Random Forest Regressor", "pred_rf"),
            ]:
                yp = df_event[nama_kolom].to_numpy(dtype=np.float64)
                metrik = _hitung_metrik(yt, yp)
                pred_min = float(np.min(yp))
                pred_pada_puncak = float(yp[indeks_puncak])
                baris_ringkasan.append(
                    {
                        "event_name": nama_event,
                        "horizon": h,
                        "model": nama_model,
                        "n": metrik["n"],
                        "mae": metrik["mae"],
                        "rmse": metrik["rmse"],
                        "r2": metrik["r2"],
                        "bias": metrik["bias"],
                        "obs_peak_utc": ts_puncak,
                        "obs_min_dst": nilai_puncak,
                        "pred_min_dst": pred_min,
                        "pred_at_obs_peak": pred_pada_puncak,
                        "peak_amplitude_error_nT": pred_min - nilai_puncak,
                        "at_peak_error_nT": pred_pada_puncak - nilai_puncak,
                    }
                )

    df_deret = pd.concat(baris_deret, ignore_index=True)
    df_ringkasan = pd.DataFrame(baris_ringkasan)

    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        df_deret.to_csv(DIREKTORI_TABEL / "case_studies_2024.csv", index=False)
        df_ringkasan.to_csv(DIREKTORI_TABEL / "case_studies_summary.csv", index=False)

    return df_deret, df_ringkasan


def jalankan_semua_evaluasi(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    save: bool = True,
) -> KumpulanEvaluasi:
    """Jalankan seluruh rangkaian evaluasi dan ekspor semua tabel."""
    global_val, global_test = evaluasi_split_global(data_siap, kumpulan_model, save=save)
    kejadian_badai_test, hanya_badai_test, mask_badai = evaluasi_hanya_badai_test(data_siap, kumpulan_model, save=save)
    berstrata_test = evaluasi_berstrata_test(data_siap, kumpulan_model, save=save)
    bootstrap_ci_test = hitung_bootstrap_ci_test(data_siap, kumpulan_model, mask_badai=mask_badai, save=save)
    studi_kasus_2024, ringkasan_studi_kasus = evaluasi_studi_kasus_2024(data_siap, kumpulan_model, save=save)

    return KumpulanEvaluasi(
        global_val=global_val,
        global_test=global_test,
        kejadian_badai_test=kejadian_badai_test,
        hanya_badai_test=hanya_badai_test,
        berstrata_test=berstrata_test,
        bootstrap_ci_test=bootstrap_ci_test,
        studi_kasus_2024=studi_kasus_2024,
        ringkasan_studi_kasus=ringkasan_studi_kasus,
    )
