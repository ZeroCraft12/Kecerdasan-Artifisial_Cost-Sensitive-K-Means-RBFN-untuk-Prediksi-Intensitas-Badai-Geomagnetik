"""Pelatihan model, diagnostik VIF, penyetelan RF pada Validation, interpretabilitas, dan ablasi."""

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

from src.config import DIREKTORI_MODEL, DIREKTORI_TABEL, HORIZON, SEED_ACAK
from src.data_prep import DataSiap


@dataclass
class KumpulanModelTerlatih:
    """Wadah model terlatih, prediksi, dan tabel diagnostik.

    Catatan kontrak: nama kolom CSV dan nama berkas tidak diubah agar tetap
    cocok dengan laporan, notebook, dan pemeriksaan reproduksi Jalur B/Jalur C.
    """

    model_lr: Dict[int, LinearRegression]
    model_rf: Dict[int, RandomForestRegressor]
    parameter_rf_terbaik: Dict[int, Dict[str, object]]
    prediksi_val: Dict[str, Dict[int, np.ndarray]]
    prediksi_test: Dict[str, Dict[int, np.ndarray]]
    tabel_vif: pd.DataFrame
    tabel_koefisien_lr: pd.DataFrame
    tabel_tuning_rf: pd.DataFrame
    tabel_kepentingan_rf: pd.DataFrame
    tabel_ablasi: pd.DataFrame
    tabel_efisiensi: pd.DataFrame


def _hitung_metrik_regresi(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Kembalikan (MAE, RMSE, R2)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def hitung_vif_dan_kolinearitas(X_train_skala: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Hitung VIF eksak via LinearRegression (1/(1-R^2_j)) dan pasangan |r|>=0.90 pada X_train."""
    kolom = list(X_train_skala.columns)
    X_matriks = X_train_skala.to_numpy(dtype=np.float64)
    matriks_korelasi = X_train_skala.corr().abs()

    baris = []
    for idx, nama_kolom in enumerate(kolom):
        y_j = X_matriks[:, idx]
        X_lain = np.delete(X_matriks, idx, axis=1)
        regresi = LinearRegression()
        regresi.fit(X_lain, y_j)
        r2_j = float(regresi.score(X_lain, y_j))
        penyebut = 1.0 - r2_j
        nilai_vif = float(np.inf) if penyebut <= 1e-12 else float(1.0 / penyebut)

        deret_korelasi = matriks_korelasi[nama_kolom].drop(labels=[nama_kolom])
        pasangan_maks = str(deret_korelasi.idxmax())
        r_maks = float(deret_korelasi.max())

        korelasi_bertanda = X_train_skala.corr()[nama_kolom].drop(labels=[nama_kolom])
        pasangan_tinggi = korelasi_bertanda[korelasi_bertanda.abs() >= 0.90].sort_values(
            key=lambda s: s.abs(), ascending=False
        )
        teks_tinggi = "; ".join([f"{p} (r={v:+.3f})" for p, v in pasangan_tinggi.items()])

        baris.append(
            {
                "feature": nama_kolom,
                "r2_against_others": r2_j,
                "vif": nilai_vif,
                "max_abs_corr": r_maks,
                "most_correlated_feature": pasangan_maks,
                "num_pairs_abs_r_ge_090": int(len(pasangan_tinggi)),
                "high_corr_partners_ge_090": teks_tinggi,
            }
        )

    tabel_vif = pd.DataFrame(baris).sort_values("vif", ascending=False).reset_index(drop=True)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        tabel_vif.to_csv(DIREKTORI_TABEL / "multicollinearity_vif.csv", index=False)
    return tabel_vif


def latih_model_regresi_linear(
    data_siap: DataSiap,
    save: bool = True,
) -> Tuple[Dict[int, LinearRegression], pd.DataFrame, Dict[int, float]]:
    """Fit LinearRegression pada fitur Train berskala untuk h=1..6 dan ekspor koefisien terstandardisasi."""
    X_train = data_siap.X_skala["train"].to_numpy(dtype=np.float64)
    kolom_fitur = data_siap.kolom_fitur

    model: Dict[int, LinearRegression] = {}
    waktu_latih: Dict[int, float] = {}
    baris_koefisien: List[Dict[str, object]] = []

    if save:
        DIREKTORI_MODEL.mkdir(parents=True, exist_ok=True)

    for h in HORIZON:
        y_train = data_siap.target["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        t0 = time.perf_counter()
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        waktu_latih[h] = float(time.perf_counter() - t0)
        model[h] = lr

        if save:
            joblib.dump(lr, DIREKTORI_MODEL / f"lr_h{h}.joblib")

        koef_abs = np.abs(lr.coef_)
        peringkat = pd.Series(koef_abs).rank(ascending=False, method="min").astype(int).to_numpy()
        for nama_fitur, nilai_koef, nilai_abs, peringkat_ke in zip(kolom_fitur, lr.coef_, koef_abs, peringkat):
            baris_koefisien.append(
                {
                    "horizon": h,
                    "intercept": float(lr.intercept_),
                    "feature": nama_fitur,
                    "coef_standardized": float(nilai_koef),
                    "abs_coef_standardized": float(nilai_abs),
                    "rank_abs_coef": int(peringkat_ke),
                }
            )

    tabel_koefisien = pd.DataFrame(baris_koefisien)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        tabel_koefisien.to_csv(DIREKTORI_TABEL / "linear_coefficients.csv", index=False)

    return model, tabel_koefisien, waktu_latih


def _tentukan_kelompok_horizon(h: int) -> int:
    """Petakan horizon ke perwakilan penyetelan (1->1, 2->1, 3->3, 4->3, 5->6, 6->6)."""
    if h in (1, 2):
        return 1
    if h in (3, 4):
        return 3
    return 6


def setel_dan_latih_random_forest(
    data_siap: DataSiap,
    use_cached: bool = False,
    save: bool = True,
) -> Tuple[Dict[int, RandomForestRegressor], pd.DataFrame, Dict[int, Dict[str, object]], Dict[int, float]]:
    """Setel RF pada Validation (2022-2023) di horizon perwakilan, lalu latih ulang 200 pohon pada Train."""
    csv_tuning = DIREKTORI_TABEL / "rf_tuning_validation.csv"
    json_waktu = DIREKTORI_MODEL / "rf_train_times.json"
    path_cache = [DIREKTORI_MODEL / f"rf_h{h}.joblib" for h in HORIZON]

    # Jalur cepat: pakai kembali hasil tuning dan model RF yang sudah tersimpan.
    if use_cached and csv_tuning.exists() and all(p.exists() for p in path_cache):
        tabel_tuning = pd.read_csv(csv_tuning)
        model = {h: joblib.load(DIREKTORI_MODEL / f"rf_h{h}.joblib") for h in HORIZON}
        waktu_tersimpan = json.loads(json_waktu.read_text(encoding="utf-8")) if json_waktu.exists() else {}
        parameter_terbaik: Dict[int, Dict[str, object]] = {}
        waktu_latih: Dict[int, float] = {}
        for h in HORIZON:
            rf = model[h]
            parameter_terbaik[h] = {
                "max_depth": rf.max_depth,
                "min_samples_leaf": rf.min_samples_leaf,
                "max_features": rf.max_features,
                "n_estimators": rf.n_estimators,
            }
            waktu_latih[h] = float(waktu_tersimpan.get(str(h), np.nan))
        return model, tabel_tuning, parameter_terbaik, waktu_latih

    X_train = data_siap.X_skala["train"].to_numpy(dtype=np.float64)
    X_val = data_siap.X_skala["val"].to_numpy(dtype=np.float64)

    # Grid 16 kombinasi: 4 max_depth x 2 min_samples_leaf x 2 max_features.
    grid_parameter = list(
        itertools.product(
            [12, 18, 24, None],  # max_depth
            [3, 8],               # min_samples_leaf
            ["sqrt", 0.35],       # max_features
        )
    )
    horizon_penyaringan = [1, 3, 6]
    pohon_penyaringan = 50
    max_samples_penyaringan = 0.5

    baris_tuning: List[Dict[str, object]] = []
    terbaik_per_horizon: Dict[int, Dict[str, object]] = {}

    for h in horizon_penyaringan:
        y_train = data_siap.target["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        y_val = data_siap.target["val"][f"dst_t+{h}"].to_numpy(dtype=np.float64)

        rmse_terbaik = np.inf
        konfigurasi_terbaik: Dict[str, object] = {}

        for max_depth, min_samples_leaf, max_features in grid_parameter:
            t0 = time.perf_counter()
            rf_uji = RandomForestRegressor(
                n_estimators=pohon_penyaringan,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                max_samples=max_samples_penyaringan,
                random_state=SEED_ACAK,
                n_jobs=-1,
            )
            rf_uji.fit(X_train, y_train)
            detik_fit = float(time.perf_counter() - t0)

            pred_val = rf_uji.predict(X_val)
            val_mae, val_rmse, val_r2 = _hitung_metrik_regresi(y_val, pred_val)

            baris = {
                "horizon": h,
                "max_depth": "None" if max_depth is None else int(max_depth),
                "min_samples_leaf": int(min_samples_leaf),
                "max_features": str(max_features),
                "n_estimators_screen": pohon_penyaringan,
                "max_samples_screen": max_samples_penyaringan,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_r2": val_r2,
                "fit_time_sec": detik_fit,
                "is_selected": False,
            }
            baris_tuning.append(baris)

            if val_rmse < rmse_terbaik:
                rmse_terbaik = val_rmse
                konfigurasi_terbaik = {
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "max_features": max_features,
                }

        terbaik_per_horizon[h] = konfigurasi_terbaik
        # Tandai baris yang terpilih pada horizon penyaringan ini.
        for baris in reversed(baris_tuning):
            if (
                baris["horizon"] == h
                and baris["max_depth"] == ("None" if konfigurasi_terbaik["max_depth"] is None else int(konfigurasi_terbaik["max_depth"]))
                and baris["min_samples_leaf"] == int(konfigurasi_terbaik["min_samples_leaf"])
                and baris["max_features"] == str(konfigurasi_terbaik["max_features"])
            ):
                baris["is_selected"] = True
                break

    tabel_tuning = pd.DataFrame(baris_tuning)

    # Latih ulang konfigurasi terbaik per horizon dengan 200 pohon pada Train penuh (tanpa subsampling).
    model_rf: Dict[int, RandomForestRegressor] = {}
    parameter_terbaik: Dict[int, Dict[str, object]] = {}
    waktu_latih: Dict[int, float] = {}

    if save:
        DIREKTORI_MODEL.mkdir(parents=True, exist_ok=True)
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        tabel_tuning.to_csv(csv_tuning, index=False)

    for h in HORIZON:
        horizon_perwakilan = _tentukan_kelompok_horizon(h)
        konfigurasi = terbaik_per_horizon[horizon_perwakilan]
        y_train = data_siap.target["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)

        t0 = time.perf_counter()
        rf_final = RandomForestRegressor(
            n_estimators=200,
            max_depth=konfigurasi["max_depth"],
            min_samples_leaf=konfigurasi["min_samples_leaf"],
            max_features=konfigurasi["max_features"],
            random_state=SEED_ACAK,
            n_jobs=-1,
        )
        rf_final.fit(X_train, y_train)
        waktu_latih[h] = float(time.perf_counter() - t0)

        model_rf[h] = rf_final
        parameter_terbaik[h] = {
            **konfigurasi,
            "n_estimators": 200,
            "tuned_from_horizon": horizon_perwakilan,
        }
        if save:
            joblib.dump(rf_final, DIREKTORI_MODEL / f"rf_h{h}.joblib")

    if save:
        json_waktu.write_text(json.dumps({str(k): v for k, v in waktu_latih.items()}, indent=2), encoding="utf-8")

    return model_rf, tabel_tuning, parameter_terbaik, waktu_latih


def hitung_interpretabilitas_rf(
    model_rf: Dict[int, RandomForestRegressor],
    data_siap: DataSiap,
    horizon_permutasi: Sequence[int] = (1, 3, 6),
    use_cached: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Hitung MDI (h=1..6) dan permutation importance pada Validation (h=1,3,6)."""
    csv_kepentingan = DIREKTORI_TABEL / "rf_feature_importance.csv"
    if use_cached and csv_kepentingan.exists():
        return pd.read_csv(csv_kepentingan)

    kolom_fitur = data_siap.kolom_fitur
    X_val = data_siap.X_skala["val"].to_numpy(dtype=np.float64)

    baris: List[Dict[str, object]] = []
    for h in HORIZON:
        rf = model_rf[h]
        mdi = rf.feature_importances_
        peringkat_mdi = pd.Series(mdi).rank(ascending=False, method="min").astype(int).to_numpy()

        if h in horizon_permutasi:
            y_val = data_siap.target["val"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
            hasil_permutasi = permutation_importance(
                rf,
                X_val,
                y_val,
                scoring="neg_root_mean_squared_error",
                n_repeats=5,
                max_samples=0.3,
                random_state=SEED_ACAK,
                n_jobs=1,
            )
            rerata_permutasi = hasil_permutasi.importances_mean
            std_permutasi = hasil_permutasi.importances_std
            peringkat_permutasi = pd.Series(rerata_permutasi).rank(ascending=False, method="min").astype(int).to_numpy()
        else:
            rerata_permutasi = np.full(len(kolom_fitur), np.nan)
            std_permutasi = np.full(len(kolom_fitur), np.nan)
            peringkat_permutasi = np.full(len(kolom_fitur), np.nan)

        for nama_fitur, nilai_mdi, peringkat_m, rata_p, std_p, peringkat_p in zip(
            kolom_fitur, mdi, peringkat_mdi, rerata_permutasi, std_permutasi, peringkat_permutasi
        ):
            baris.append(
                {
                    "horizon": h,
                    "feature": nama_fitur,
                    "mdi_importance": float(nilai_mdi),
                    "mdi_rank": int(peringkat_m),
                    "perm_importance_mean": float(rata_p) if np.isfinite(rata_p) else np.nan,
                    "perm_importance_std": float(std_p) if np.isfinite(std_p) else np.nan,
                    "perm_rank": int(peringkat_p) if np.isfinite(peringkat_p) else np.nan,
                }
            )

    tabel_kepentingan = pd.DataFrame(baris)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        tabel_kepentingan.to_csv(csv_kepentingan, index=False)
    return tabel_kepentingan


def jalankan_ablasi_tanpa_dst(
    data_siap: DataSiap,
    model_lr_penuh: Dict[int, LinearRegression],
    model_rf_penuh: Dict[int, RandomForestRegressor],
    parameter_rf_terbaik: Dict[int, Dict[str, object]],
    horizon_ablasi: Sequence[int] = (3, 6),
    use_cached: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Bandingkan Full (53 fitur) vs tanpa histori Dst (45 fitur) pada h=3,6."""
    csv_ablasi = DIREKTORI_TABEL / "ablation_autoregressive_dst.csv"
    if use_cached and csv_ablasi.exists():
        return pd.read_csv(csv_ablasi)

    kolom_tanpa_dst = data_siap.kolom_fitur_tanpa_dst
    X_train_penuh = data_siap.X_skala["train"].to_numpy(dtype=np.float64)
    X_val_penuh = data_siap.X_skala["val"].to_numpy(dtype=np.float64)
    X_test_penuh = data_siap.X_skala["test"].to_numpy(dtype=np.float64)

    X_train_tanpa_dst = data_siap.X_skala["train"][kolom_tanpa_dst].to_numpy(dtype=np.float64)
    X_val_tanpa_dst = data_siap.X_skala["val"][kolom_tanpa_dst].to_numpy(dtype=np.float64)
    X_test_tanpa_dst = data_siap.X_skala["test"][kolom_tanpa_dst].to_numpy(dtype=np.float64)

    baris: List[Dict[str, object]] = []
    if save:
        DIREKTORI_MODEL.mkdir(parents=True, exist_ok=True)

    for h in horizon_ablasi:
        y_train = data_siap.target["train"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        y_val = data_siap.target["val"][f"dst_t+{h}"].to_numpy(dtype=np.float64)
        y_test = data_siap.target["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)

        # Model penuh (sudah terlatih)
        for nama_model, mdl in [
            ("Linear Regression", model_lr_penuh[h]),
            ("Random Forest Regressor", model_rf_penuh[h]),
        ]:
            va_mae, va_rmse, va_r2 = _hitung_metrik_regresi(y_val, mdl.predict(X_val_penuh))
            te_mae, te_rmse, te_r2 = _hitung_metrik_regresi(y_test, mdl.predict(X_test_penuh))
            baris.append(
                {
                    "horizon": h,
                    "feature_set": "With Autoregressive Dst (53)",
                    "n_features": len(data_siap.kolom_fitur),
                    "model": nama_model,
                    "val_mae": va_mae,
                    "val_rmse": va_rmse,
                    "val_r2": va_r2,
                    "test_mae": te_mae,
                    "test_rmse": te_rmse,
                    "test_r2": te_r2,
                }
            )

        # Linear Regression tanpa histori Dst
        lr_tanpa_dst = LinearRegression()
        lr_tanpa_dst.fit(X_train_tanpa_dst, y_train)
        if save:
            joblib.dump(lr_tanpa_dst, DIREKTORI_MODEL / f"lr_no_dst_h{h}.joblib")
        va_mae, va_rmse, va_r2 = _hitung_metrik_regresi(y_val, lr_tanpa_dst.predict(X_val_tanpa_dst))
        te_mae, te_rmse, te_r2 = _hitung_metrik_regresi(y_test, lr_tanpa_dst.predict(X_test_tanpa_dst))
        baris.append(
            {
                "horizon": h,
                "feature_set": "No Autoregressive Dst (45)",
                "n_features": len(kolom_tanpa_dst),
                "model": "Linear Regression",
                "val_mae": va_mae,
                "val_rmse": va_rmse,
                "val_r2": va_r2,
                "test_mae": te_mae,
                "test_rmse": te_rmse,
                "test_r2": te_r2,
            }
        )

        # Random Forest tanpa histori Dst memakai parameter model penuh.
        konfigurasi = parameter_rf_terbaik[h]
        rf_tanpa_dst = RandomForestRegressor(
            n_estimators=200,
            max_depth=konfigurasi["max_depth"],
            min_samples_leaf=konfigurasi["min_samples_leaf"],
            max_features=konfigurasi["max_features"],
            random_state=SEED_ACAK,
            n_jobs=-1,
        )
        rf_tanpa_dst.fit(X_train_tanpa_dst, y_train)
        if save:
            joblib.dump(rf_tanpa_dst, DIREKTORI_MODEL / f"rf_no_dst_h{h}.joblib")
        va_mae, va_rmse, va_r2 = _hitung_metrik_regresi(y_val, rf_tanpa_dst.predict(X_val_tanpa_dst))
        te_mae, te_rmse, te_r2 = _hitung_metrik_regresi(y_test, rf_tanpa_dst.predict(X_test_tanpa_dst))
        baris.append(
            {
                "horizon": h,
                "feature_set": "No Autoregressive Dst (45)",
                "n_features": len(kolom_tanpa_dst),
                "model": "Random Forest Regressor",
                "val_mae": va_mae,
                "val_rmse": va_rmse,
                "val_r2": va_r2,
                "test_mae": te_mae,
                "test_rmse": te_rmse,
                "test_r2": te_r2,
            }
        )

    tabel_ablasi = pd.DataFrame(baris)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        tabel_ablasi.to_csv(csv_ablasi, index=False)
    return tabel_ablasi


def _ukur_latensi_inferensi_ms_per_1k(fungsi_prediksi, X_masukan: np.ndarray, n_ulang: int = 5) -> float:
    """Ukur median latensi inferensi dalam milidetik per 1.000 sampel."""
    n_sampel = len(X_masukan)
    waktu = []
    for _ in range(n_ulang):
        t0 = time.perf_counter()
        _ = fungsi_prediksi(X_masukan)
        waktu.append(time.perf_counter() - t0)
    detik_median = float(np.median(waktu))
    return (detik_median * 1000.0) / (n_sampel / 1000.0)


def latih_atau_muat_semua_model(
    data_siap: DataSiap,
    use_cached_rf: bool = False,
    save: bool = True,
) -> KumpulanModelTerlatih:
    """Jalankan VIF, latih LR, setel/latih RF, hitung interpretabilitas & ablasi, lalu kumpulkan prediksi."""
    if save:
        DIREKTORI_MODEL.mkdir(parents=True, exist_ok=True)
        joblib.dump(data_siap.penskala, DIREKTORI_MODEL / "standard_scaler.joblib")

    tabel_vif = hitung_vif_dan_kolinearitas(data_siap.X_skala["train"], save=save)
    model_lr, tabel_koefisien_lr, waktu_latih_lr = latih_model_regresi_linear(data_siap, save=save)
    model_rf, tabel_tuning_rf, parameter_rf_terbaik, waktu_latih_rf = setel_dan_latih_random_forest(
        data_siap,
        use_cached=use_cached_rf,
        save=save,
    )
    tabel_kepentingan_rf = hitung_interpretabilitas_rf(
        model_rf,
        data_siap,
        horizon_permutasi=(1, 3, 6),
        use_cached=use_cached_rf,
        save=save,
    )
    tabel_ablasi = jalankan_ablasi_tanpa_dst(
        data_siap,
        model_lr_penuh=model_lr,
        model_rf_penuh=model_rf,
        parameter_rf_terbaik=parameter_rf_terbaik,
        horizon_ablasi=(3, 6),
        use_cached=use_cached_rf,
        save=save,
    )

    X_val = data_siap.X_skala["val"].to_numpy(dtype=np.float64)
    X_test = data_siap.X_skala["test"].to_numpy(dtype=np.float64)
    dst_val = data_siap.X_mentah["val"]["dst"].to_numpy(dtype=np.float64)
    dst_test = data_siap.X_mentah["test"]["dst"].to_numpy(dtype=np.float64)

    prediksi_val: Dict[str, Dict[int, np.ndarray]] = {
        "Persistence Baseline": {},
        "Linear Regression": {},
        "Random Forest Regressor": {},
    }
    prediksi_test: Dict[str, Dict[int, np.ndarray]] = {
        "Persistence Baseline": {},
        "Linear Regression": {},
        "Random Forest Regressor": {},
    }

    csv_efisiensi = DIREKTORI_TABEL / "compute_efficiency.csv"
    baris_efisiensi: List[Dict[str, object]] = []
    efisiensi_cache = pd.read_csv(csv_efisiensi) if (use_cached_rf and csv_efisiensi.exists()) else None

    for h in HORIZON:
        # Baseline Persistence: prediksi = Dst pada waktu asal prediksi.
        prediksi_val["Persistence Baseline"][h] = dst_val.copy()
        prediksi_test["Persistence Baseline"][h] = dst_test.copy()

        prediksi_val["Linear Regression"][h] = model_lr[h].predict(X_val)
        prediksi_test["Linear Regression"][h] = model_lr[h].predict(X_test)

        prediksi_val["Random Forest Regressor"][h] = model_rf[h].predict(X_val)
        prediksi_test["Random Forest Regressor"][h] = model_rf[h].predict(X_test)

        latensi_persistence = _ukur_latensi_inferensi_ms_per_1k(lambda arr: dst_test, X_test)
        latensi_lr = _ukur_latensi_inferensi_ms_per_1k(model_lr[h].predict, X_test)
        latensi_rf = _ukur_latensi_inferensi_ms_per_1k(model_rf[h].predict, X_test)

        waktu_latih_rf_h = waktu_latih_rf[h]
        if not np.isfinite(waktu_latih_rf_h) and efisiensi_cache is not None:
            cocok = efisiensi_cache[(efisiensi_cache["horizon"] == h) & (efisiensi_cache["model"] == "Random Forest Regressor")]
            if not cocok.empty:
                waktu_latih_rf_h = float(cocok["train_time_sec"].iloc[0])

        for nama_model, waktu_latih_model, latensi_ms in [
            ("Persistence Baseline", 0.0, latensi_persistence),
            ("Linear Regression", waktu_latih_lr[h], latensi_lr),
            ("Random Forest Regressor", waktu_latih_rf_h, latensi_rf),
        ]:
            baris_efisiensi.append(
                {
                    "horizon": h,
                    "model": nama_model,
                    "train_time_sec": float(waktu_latih_model),
                    "infer_ms_per_1k": float(latensi_ms),
                }
            )

    tabel_efisiensi = pd.DataFrame(baris_efisiensi)
    if save:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        tabel_efisiensi.to_csv(csv_efisiensi, index=False)

    return KumpulanModelTerlatih(
        model_lr=model_lr,
        model_rf=model_rf,
        parameter_rf_terbaik=parameter_rf_terbaik,
        prediksi_val=prediksi_val,
        prediksi_test=prediksi_test,
        tabel_vif=tabel_vif,
        tabel_koefisien_lr=tabel_koefisien_lr,
        tabel_tuning_rf=tabel_tuning_rf,
        tabel_kepentingan_rf=tabel_kepentingan_rf,
        tabel_ablasi=tabel_ablasi,
        tabel_efisiensi=tabel_efisiensi,
    )
