"""Pemuatan data, pembersihan OMNI2 NASA, rekayasa split bebas kebocoran, penskalaan, dan EDA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    AMBANG_DST_EKSTREM,
    BATAS_JAM_INTERPOLASI,
    DIREKTORI_TABEL,
    FITUR_AUTOREGRESIF_DST,
    FITUR_FISIKA,
    FITUR_INTI_ANGIN_SURYA,
    FITUR_PENDUKUNG_OMNI2,
    HORIZON,
    KOLOM_DASAR_LAG,
    KOLOM_FLAG_HILANG,
    LAG,
    NILAI_CACAT_OMNI2,
    PATH_DATA_INTERIM,
    TAHUN_SPLIT,
)


@dataclass
class DataSiap:
    """Wadah data per split, matriks berskala, dan metadata hasil persiapan.

    Semua atribut bersifat hasil akhir; tidak ada perhitungan yang bergantung
    pada data Test selain pemisahan dan transformasi memakai penskala dari Train.
    """

    kolom_fitur: List[str]
    kolom_fitur_tanpa_dst: List[str]
    kolom_target: List[str]
    split_mentah_nan: Dict[str, pd.DataFrame]
    split_bersih: Dict[str, pd.DataFrame]
    X_mentah: Dict[str, pd.DataFrame]
    X_skala: Dict[str, pd.DataFrame]
    target: Dict[str, pd.DataFrame]
    penskala: StandardScaler
    ringkasan_eda: pd.DataFrame
    eda_kp_vs_dst: pd.DataFrame
    korelasi_silang_eda: pd.DataFrame
    audit_pembersihan: pd.DataFrame


def daftar_kolom_fitur() -> List[str]:
    """Kembalikan daftar 53 fitur masukan dengan urutan tetap.

    Urutan ini harus sama dengan urutan kolom saat penskalaan dan pelatihan.
    """
    kolom_lag = [f"{kolom}_lag_{lag}h" for kolom in KOLOM_DASAR_LAG for lag in LAG]
    return (
        list(FITUR_INTI_ANGIN_SURYA)
        + list(FITUR_PENDUKUNG_OMNI2)
        + ["missing_flag"]
        + list(FITUR_FISIKA)
        + kolom_lag
    )


def daftar_kolom_fitur_tanpa_dst(kolom_fitur: List[str] | None = None) -> List[str]:
    """Kembalikan subset 45 fitur tanpa seluruh fitur autoregresif Dst.

    Dipakai pada uji ablasi untuk melihat ketergantungan model pada histori Dst.
    """
    kolom = kolom_fitur if kolom_fitur is not None else daftar_kolom_fitur()
    dikecualikan = set(FITUR_AUTOREGRESIF_DST)
    return [nama for nama in kolom if nama not in dikecualikan]


def muat_dan_ganti_nilai_cacat(path_parquet=PATH_DATA_INTERIM) -> pd.DataFrame:
    """Muat parquet interim, ganti nilai cacat NASA dengan NaN, dan hitung missing_flag.

    missing_flag dihitung SEBELUM interpolasi agar menandai jam yang benar-benar
    mengalami cacat sensor, bukan jam hasil isian interpolasi.
    """
    df = pd.read_parquet(path_parquet)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df = df.set_index("timestamp_utc")

    for kolom, nilai_cacat in NILAI_CACAT_OMNI2.items():
        if kolom not in df.columns:
            continue
        deret = df[kolom].astype("float64")
        mask = np.isclose(deret.to_numpy(), float(nilai_cacat), rtol=0.0, atol=1e-6)
        deret = deret.mask(mask, np.nan)
        df[kolom] = deret

    # Flag kualitas: 1 jika minimal satu kolom sensor cacat pada jam tersebut.
    df["missing_flag"] = df[KOLOM_FLAG_HILANG].isna().any(axis=1).astype("float64")
    return df


def pisah_kronologis(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Pisahkan DataFrame strictly per tahun: Train (2015-2021), Val (2022-2023), Test (2024-2025)."""
    split: Dict[str, pd.DataFrame] = {}
    for nama_split, (tahun_awal, tahun_akhir) in TAHUN_SPLIT.items():
        mask = (df["year"] >= tahun_awal) & (df["year"] <= tahun_akhir)
        split[nama_split] = df.loc[mask].copy()
    return split


def _hitung_ringkasan_eda(split_mentah_nan: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Hitung statistik deskriptif per split dan keseluruhan pada pengamatan bersih."""
    semua_df = pd.concat([split_mentah_nan["train"], split_mentah_nan["val"], split_mentah_nan["test"]])
    grup = [
        ("train", split_mentah_nan["train"]),
        ("val", split_mentah_nan["val"]),
        ("test", split_mentah_nan["test"]),
        ("all", semua_df),
    ]
    baris = []
    for nama, sdf in grup:
        dst = sdf["dst"]
        baris.append(
            {
                "split": nama,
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
                "extreme_hours_lt_neg234": int((dst < AMBANG_DST_EKSTREM).sum()),
                "bz_mean": float(sdf["bz_gsm"].mean()),
                "bz_min": float(sdf["bz_gsm"].min()),
                "vsw_mean": float(sdf["vsw"].mean()),
                "vsw_max": float(sdf["vsw"].max()),
                "missing_flag_count": int(sdf["missing_flag"].sum()),
                "missing_flag_pct": float(100.0 * sdf["missing_flag"].mean()),
            }
        )
    return pd.DataFrame(baris)


def _hitung_eda_kp_vs_dst(split_mentah_nan: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Kuantifikasi kontinuitas Dst per jam vs konstansi 3 jam Kp*10.

    Hasilnya membuktikan bahwa Dst lebih informatif untuk regresi jangka pendek.
    """
    semua_df = pd.concat([split_mentah_nan["train"], split_mentah_nan["val"], split_mentah_nan["test"]])
    grup = [
        ("train", split_mentah_nan["train"]),
        ("val", split_mentah_nan["val"]),
        ("test", split_mentah_nan["test"]),
        ("all", semua_df),
    ]
    baris = []
    for nama, sdf in grup:
        id_blok = np.arange(len(sdf)) // 3
        dst_konstan_blok = float(
            (sdf["dst"].groupby(id_blok).nunique() == 1).mean() * 100.0
        )
        kp_konstan_blok = float(
            (sdf["kp_10"].groupby(id_blok).nunique() == 1).mean() * 100.0
        )
        dst_ulang = float((sdf["dst"].diff() == 0).iloc[1:].mean() * 100.0)
        kp_ulang = float((sdf["kp_10"].diff() == 0).iloc[1:].mean() * 100.0)
        baris.append(
            {
                "split": nama,
                "n_hours": int(len(sdf)),
                "dst_unique_values": int(sdf["dst"].nunique()),
                "kp10_unique_values": int(sdf["kp_10"].nunique()),
                "dst_3h_block_constancy_pct": dst_konstan_blok,
                "kp10_3h_block_constancy_pct": kp_konstan_blok,
                "dst_consecutive_equal_pct": dst_ulang,
                "kp10_consecutive_equal_pct": kp_ulang,
                "pearson_r_dst_vs_kp10": float(sdf["dst"].corr(sdf["kp_10"], method="pearson")),
                "spearman_r_dst_vs_kp10": float(sdf["dst"].corr(sdf["kp_10"], method="spearman")),
            }
        )
    return pd.DataFrame(baris)


def _hitung_korelasi_silang_eda(train_mentah_nan: pd.DataFrame) -> pd.DataFrame:
    """Hitung korelasi silang kausal corr(pemicu(t - lag), Dst(t)) pada Train (2015-2021)."""
    df_sementara = train_mentah_nan.copy()
    df_sementara["bs"] = np.maximum(0.0, -df_sementara["bz_gsm"])
    df_sementara["vbs"] = df_sementara["vsw"] * df_sementara["bs"] / 1000.0
    pemicu = ["bz_gsm", "bs", "vbs", "ey", "vsw", "pdyn", "b_scalar", "ae", "dst"]
    baris = []
    for nama_pemicu in pemicu:
        for lag in range(0, 13):
            tergeser = df_sementara[nama_pemicu].shift(lag)
            valid = tergeser.notna() & df_sementara["dst"].notna()
            nilai_r = float(tergeser.loc[valid].corr(df_sementara["dst"].loc[valid]))
            baris.append(
                {
                    "split": "train",
                    "driver": nama_pemicu,
                    "lag_hours": lag,
                    "pearson_r_with_dst": nilai_r,
                    "abs_r": abs(nilai_r),
                    "n_pairs": int(valid.sum()),
                }
            )
    return pd.DataFrame(baris)


def _rekayasa_satu_split(
    nama_split: str,
    split_mentah: pd.DataFrame,
    kolom_fitur: List[str],
    kolom_target: List[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Interpolasi celah internal <=6 jam, buat fitur fisika + lag, lalu bentuk target.

    Seluruh operasi dilakukan di dalam satu split agar tidak memakai informasi
    dari split lain. Baris yang masih memiliki NaN pada fitur atau target dibuang.
    """
    df = split_mentah.copy()
    kolom_interp = list(FITUR_INTI_ANGIN_SURYA) + list(FITUR_PENDUKUNG_OMNI2)
    n_awal = len(df)
    baris_nan_sebelum = int(df[kolom_interp].isna().any(axis=1).sum())
    sel_nan_sebelum = int(df[kolom_interp].isna().sum().sum())

    # Interpolasi linear terbatas untuk celah pendek di dalam split.
    df[kolom_interp] = df[kolom_interp].interpolate(
        method="linear",
        limit=BATAS_JAM_INTERPOLASI,
        limit_area="inside",
    )

    baris_nan_setelah = int(df[kolom_interp].isna().any(axis=1).sum())
    sel_nan_setelah = int(df[kolom_interp].isna().sum().sum())

    # 9 fitur fisika kausal (Gonzalez 1994 & Ye 2025)
    df["bs"] = np.maximum(0.0, -df["bz_gsm"])
    df["vbs"] = df["vsw"] * df["bs"] / 1000.0
    df["bz_trend_6h"] = df["bz_gsm"] - df["bz_gsm"].shift(6)
    df["delta_dst_1h"] = df["dst"] - df["dst"].shift(1)
    df["delta_dst_3h"] = df["dst"] - df["dst"].shift(3)
    df["rolling_min_bz_6h"] = df["bz_gsm"].rolling(6, min_periods=6).min()
    df["rolling_mean_vsw_6h"] = df["vsw"].rolling(6, min_periods=6).mean()
    df["accum_energy_6h"] = (df["vsw"] * (df["bs"] ** 2) / 1e5).rolling(6, min_periods=6).sum()
    df["bs_duration_6h"] = (df["bs"] > 0).astype("float64").where(df["bs"].notna()).rolling(6, min_periods=6).sum()

    # 30 fitur lag kausal untuk lag 1, 2, 3, 6, dan 12 jam.
    for kolom in KOLOM_DASAR_LAG:
        for lag in LAG:
            df[f"{kolom}_lag_{lag}h"] = df[kolom].shift(lag)

    # 6 target peramalan langsung: Dst(t+h) untuk h = 1..6 jam.
    for h in HORIZON:
        df[f"dst_t+{h}"] = df["dst"].shift(-h)

    kolom_wajib = kolom_fitur + kolom_target
    df_bersih = df.dropna(subset=kolom_wajib).copy()
    n_akhir = len(df_bersih)

    baris_audit = {
        "split": nama_split,
        "initial_hours": n_awal,
        "nan_rows_before_interp": baris_nan_sebelum,
        "nan_cells_before_interp": sel_nan_sebelum,
        "nan_rows_after_6h_interp": baris_nan_setelah,
        "nan_cells_after_6h_interp": sel_nan_setelah,
        "cells_interpolated": sel_nan_sebelum - sel_nan_setelah,
        "rows_dropped_lag_target_or_long_gap": n_awal - n_akhir,
        "final_complete_rows": n_akhir,
        "retention_pct": 100.0 * n_akhir / n_awal,
        "missing_flag_1_in_final": int(df_bersih["missing_flag"].sum()),
    }
    return df_bersih, baris_audit


def siapkan_dataset(save_tables: bool = True) -> DataSiap:
    """Jalankan seluruh persiapan data bebas kebocoran dan opsional ekspor CSV EDA/pembersihan."""
    kolom_fitur = daftar_kolom_fitur()
    kolom_fitur_tanpa_dst = daftar_kolom_fitur_tanpa_dst(kolom_fitur)
    kolom_target = [f"dst_t+{h}" for h in HORIZON]

    df_nan = muat_dan_ganti_nilai_cacat()
    split_mentah_nan = pisah_kronologis(df_nan)

    ringkasan_eda = _hitung_ringkasan_eda(split_mentah_nan)
    eda_kp_vs_dst = _hitung_eda_kp_vs_dst(split_mentah_nan)
    korelasi_silang = _hitung_korelasi_silang_eda(split_mentah_nan["train"])

    split_bersih: Dict[str, pd.DataFrame] = {}
    X_mentah: Dict[str, pd.DataFrame] = {}
    target: Dict[str, pd.DataFrame] = {}
    baris_audit: List[Dict[str, object]] = []

    for nama_split in ["train", "val", "test"]:
        df_bersih, baris = _rekayasa_satu_split(
            nama_split=nama_split,
            split_mentah=split_mentah_nan[nama_split],
            kolom_fitur=kolom_fitur,
            kolom_target=kolom_target,
        )
        split_bersih[nama_split] = df_bersih
        X_mentah[nama_split] = df_bersih[kolom_fitur].copy()
        target[nama_split] = df_bersih[kolom_target].copy()
        baris_audit.append(baris)

    audit_pembersihan = pd.DataFrame(baris_audit)

    # Penskala HANYA di-fit pada Train agar tidak ada kebocoran statistik.
    penskala = StandardScaler()
    penskala.fit(X_mentah["train"])

    X_skala: Dict[str, pd.DataFrame] = {}
    for nama_split in ["train", "val", "test"]:
        matriks_skala = penskala.transform(X_mentah[nama_split])
        X_skala[nama_split] = pd.DataFrame(
            matriks_skala,
            index=X_mentah[nama_split].index,
            columns=kolom_fitur,
        )

    if save_tables:
        DIREKTORI_TABEL.mkdir(parents=True, exist_ok=True)
        ringkasan_eda.to_csv(DIREKTORI_TABEL / "eda_summary.csv", index=False)
        eda_kp_vs_dst.to_csv(DIREKTORI_TABEL / "eda_kp_vs_dst.csv", index=False)
        korelasi_silang.to_csv(DIREKTORI_TABEL / "eda_cross_correlation.csv", index=False)
        audit_pembersihan.to_csv(DIREKTORI_TABEL / "cleaning_audit.csv", index=False)

    return DataSiap(
        kolom_fitur=kolom_fitur,
        kolom_fitur_tanpa_dst=kolom_fitur_tanpa_dst,
        kolom_target=kolom_target,
        split_mentah_nan=split_mentah_nan,
        split_bersih=split_bersih,
        X_mentah=X_mentah,
        X_skala=X_skala,
        target=target,
        penskala=penskala,
        ringkasan_eda=ringkasan_eda,
        eda_kp_vs_dst=eda_kp_vs_dst,
        korelasi_silang_eda=korelasi_silang,
        audit_pembersihan=audit_pembersihan,
    )
