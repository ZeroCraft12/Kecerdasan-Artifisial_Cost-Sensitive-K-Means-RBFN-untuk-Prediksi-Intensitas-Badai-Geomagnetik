"""Ekspor grafik kualitas publikasi 300 DPI untuk EDA, evaluasi multi-horizon, studi kasus, dan interpretabilitas."""

from __future__ import annotations

from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import AMBANG_DST_EKSTREM, DIREKTORI_GAMBAR, HORIZON
from src.data_prep import DataSiap
from src.evaluation import KumpulanEvaluasi, URUTAN_MODEL
from src.models import KumpulanModelTerlatih

# Warna dan penanda konsisten antar grafik untuk tiap model.
WARNA_MODEL = {
    "Persistence Baseline": "#64748b",
    "Linear Regression": "#2563eb",
    "Random Forest Regressor": "#d97706",
}
PENANDA_MODEL = {
    "Persistence Baseline": "s",
    "Linear Regression": "o",
    "Random Forest Regressor": "^",
}


def _terapkan_gaya_bersih() -> None:
    """Atur gaya matplotlib yang ringkas dan mudah dibaca."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def grafik_01_timeline_eda(data_siap: DataSiap) -> str:
    """Grafik lini masa Dst per jam 2015-2025 dengan bayangan split kronologis dan ambang badai."""
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    split = data_siap.split_mentah_nan

    metadata_split = [
        ("train", "Train (2015-2021)", "#e0f2fe", "#0284c7"),
        ("val", "Validation (2022-2023)", "#fef3c7", "#d97706"),
        ("test", "Test (2024-2025)", "#fee2e2", "#dc2626"),
    ]
    for kunci, label, warna_latar, warna_garis in metadata_split:
        sdf = split[kunci]
        ax.axvspan(sdf.index.min(), sdf.index.max(), color=warna_latar, alpha=0.45)
        ax.plot(sdf.index, sdf["dst"], color=warna_garis, lw=0.65, label=label, alpha=0.9)

    ax.axhline(-50, color="#64748b", ls=":", lw=1.0, label="Moderate (-50 nT)")
    ax.axhline(-100, color="#334155", ls="--", lw=1.0, label="Intense (-100 nT)")
    ax.axhline(AMBANG_DST_EKSTREM, color="#991b1b", ls="-.", lw=1.1, label="Train Min (-234 nT)")

    # Anotasi puncak badai penting.
    ax.annotate(
        "St. Patrick's Day 2015\n(-234 nT)",
        xy=(pd.Timestamp("2015-03-17 22:00:00+00:00"), -234),
        xytext=(pd.Timestamp("2015-09-01"), -310),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9),
        fontsize=8.5,
        fontweight="bold",
    )
    ax.annotate(
        "May 2024 G5\n(-406 nT)",
        xy=(pd.Timestamp("2024-05-11 02:00:00+00:00"), -406),
        xytext=(pd.Timestamp("2021-10-01"), -405),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9),
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
    )
    ax.annotate(
        "Oct 2024 G4\n(-333 nT)",
        xy=(pd.Timestamp("2024-10-11 01:00:00+00:00"), -333),
        xytext=(pd.Timestamp("2024-11-15"), -355),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9),
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
    )

    ax.set_title("NASA OMNI2 Hourly Dst Index Timeline (2015-2025) & Chronological Splits")
    ax.set_ylabel("Dst Index (nT)")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylim(-440, 90)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.9)

    out_path = DIREKTORI_GAMBAR / "fig01_eda_dst_timeline_splits.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def grafik_02_dst_vs_kp10_dan_ccf(data_siap: DataSiap) -> str:
    """Grafik Dst per jam vs Kp*10 konstan 3 jam (kiri) dan korelasi silang kausal di Train (kanan)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Panel kiri: jendela 48 jam Mei 2024 untuk membandingkan Dst per jam vs Kp*10 per 3 jam.
    ax1 = axes[0]
    test_mentah = data_siap.split_mentah_nan["test"]
    sub = test_mentah.loc["2024-05-10 06:00:00+00:00":"2024-05-12 06:00:00+00:00"]
    l1 = ax1.plot(sub.index, sub["dst"], color="#0f172a", lw=2.0, marker="o", ms=3, label="Dst (1-h continuous, nT)")
    ax1.set_ylabel("Dst Index (nT)", color="#0f172a")
    ax1.set_xlabel("UTC Time (May 2024 Storm)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %Hh"))
    ax1.tick_params(axis="x", rotation=25)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.step(sub.index, sub["kp_10"], where="post", color="#dc2626", lw=1.8, ls="--", label="Kp*10 (3-h step constant)")
    ax1_r.set_ylabel("Kp * 10 (discrete 3-h)", color="#dc2626")
    ax1_r.tick_params(axis="y", labelcolor="#dc2626")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True, framealpha=0.9)
    ax1.set_title("Hourly Dst Continuity vs 3-Hour Step-Constant Kp*10")

    # Panel kanan: korelasi silang kausal pada Train (2015-2021).
    ax2 = axes[1]
    ccf = data_siap.korelasi_silang_eda
    gaya_pemicu = [
        ("bz_gsm", "Bz GSM", "#2563eb", "-"),
        ("bs", "Southward Bs = max(0,-Bz)", "#dc2626", "-"),
        ("vbs", "Vsw * Bs (mV/m proxy)", "#d97706", "-"),
        ("ey", "Electric Field Ey", "#059669", "--"),
        ("vsw", "Solar Wind Speed Vsw", "#7c3aed", "-."),
        ("pdyn", "Dynamic Pressure Pdyn", "#475569", ":"),
    ]
    for pemicu, label, warna, gaya_garis in gaya_pemicu:
        sub_ccf = ccf[ccf["driver"] == pemicu].sort_values("lag_hours")
        ax2.plot(sub_ccf["lag_hours"], sub_ccf["pearson_r_with_dst"], color=warna, ls=gaya_garis, marker="o", ms=3.5, lw=1.8, label=label)

    ax2.axhline(0, color="#0f172a", lw=0.8)
    ax2.set_xticks(range(0, 13))
    ax2.set_ylim(-0.78, 0.50)
    ax2.set_xlabel("Causal Lag k (hours): corr(Driver(t - k), Dst(t))")
    ax2.set_ylabel("Pearson Correlation r (Train 2015-2021)")
    ax2.set_title("Causal Solar Wind-Dst Coupling Across Lags 0-12h")
    ax2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    out_path = DIREKTORI_GAMBAR / "fig02_eda_dst_vs_kp10_and_ccf.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def grafik_03_degradasi_multihorizon(kumpulan_eval: KumpulanEvaluasi) -> str:
    """Grafik RMSE & R2 Global dan Storm-Only lintas horizon h=1..6 dengan 95% Bootstrap CI."""
    df_ci = kumpulan_eval.bootstrap_ci_test
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True)

    panel = [
        (0, 0, "Global", "rmse", "Global Test (2024-2025): RMSE (nT)", "RMSE (nT)"),
        (0, 1, "Storm-Only", "rmse", "Storm-Only Test (Dst <= -75 +-24h): RMSE (nT)", "RMSE (nT)"),
        (1, 0, "Global", "r2", "Global Test (2024-2025): R2 Score", "R2"),
        (1, 1, "Storm-Only", "r2", "Storm-Only Test (Dst <= -75 +-24h): R2 Score", "R2"),
    ]

    for indeks_baris, indeks_kolom, scope, metrik, judul, label_y in panel:
        ax = axes[indeks_baris, indeks_kolom]
        for nama_model in URUTAN_MODEL:
            sub = df_ci[
                (df_ci["scope"] == scope)
                & (df_ci["metric"] == metrik)
                & (df_ci["model"] == nama_model)
            ].sort_values("horizon")
            x = sub["horizon"].to_numpy()
            y_titik = sub["point_estimate"].to_numpy()
            y_bawah = sub["ci95_low"].to_numpy()
            y_atas = sub["ci95_high"].to_numpy()

            warna = WARNA_MODEL[nama_model]
            penanda = PENANDA_MODEL[nama_model]
            ax.plot(x, y_titik, color=warna, marker=penanda, lw=2.0, ms=5.5, label=nama_model)
            ax.fill_between(x, y_bawah, y_atas, color=warna, alpha=0.14)

        ax.set_title(judul)
        ax.set_ylabel(label_y)
        ax.set_xticks(HORIZON)
        if indeks_baris == 1:
            ax.set_xlabel("Forecast Horizon h (hours ahead)")
        ax.legend(loc="best", frameon=True, framealpha=0.9)

    fig.suptitle("Multi-Horizon Forecasting Degradation & 95% Block Bootstrap CIs (Test 2024-2025)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = DIREKTORI_GAMBAR / "fig03_multihorizon_degradation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def grafik_04_berstrata_dan_ekstrapolasi(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    kumpulan_eval: KumpulanEvaluasi,
) -> str:
    """Grafik RMSE berstrata (kiri) dan sebaran observasi vs prediksi h=3 (kanan) untuk melihat ekstrapolasi."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Kiri: RMSE berstrata pada h=3 untuk 5 rezim termasuk Extreme (< -234 nT).
    ax1 = axes[0]
    strata_h3 = kumpulan_eval.berstrata_test[kumpulan_eval.berstrata_test["horizon"] == 3].copy()
    urutan_strata = [
        "Quiet (> -30 nT)",
        "Weak (-50 to -30 nT]",
        "Moderate (-100 to -50 nT]",
        "Intense (<= -100 nT)",
        "Extreme (< -234 nT)",
    ]
    label_pendek = ["Quiet\n(> -30)", "Weak\n(-50,-30]", "Moderate\n(-100,-50]", "Intense\n(<= -100)", "Extreme\n(< -234)"]
    x = np.arange(len(urutan_strata))
    lebar = 0.25

    for indeks, nama_model in enumerate(URUTAN_MODEL):
        nilai = []
        for nama_strata in urutan_strata:
            baris = strata_h3[(strata_h3["stratum"] == nama_strata) & (strata_h3["model"] == nama_model)]
            nilai.append(float(baris["rmse"].iloc[0]) if not baris.empty else np.nan)
        batang = ax1.bar(x + (indeks - 1) * lebar, nilai, width=lebar, color=WARNA_MODEL[nama_model], label=nama_model, alpha=0.9)
        for b, v in zip(batang, nilai):
            if np.isfinite(v):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(label_pendek)
    ax1.set_ylabel("Test RMSE at h = 3h (nT)")
    ax1.set_title("Stratified Test RMSE by Storm Intensity (Gonzalez 1994 + Extreme)")
    ax1.legend(loc="upper left", frameon=True)

    # Kanan: sebaran observasi vs prediksi pada h=3, menyorot ekstrapolasi di bawah -234 nT.
    ax2 = axes[1]
    y_true = data_siap.target["test"]["dst_t+3"].to_numpy(dtype=np.float64)
    pred_lr = kumpulan_model.prediksi_test["Linear Regression"][3]
    pred_rf = kumpulan_model.prediksi_test["Random Forest Regressor"][3]

    ax2.scatter(y_true, pred_lr, s=8, alpha=0.35, color=WARNA_MODEL["Linear Regression"], label=f"Linear Regression (min pred = {pred_lr.min():.1f} nT)")
    ax2.scatter(y_true, pred_rf, s=8, alpha=0.35, color=WARNA_MODEL["Random Forest Regressor"], label=f"Random Forest (min pred = {pred_rf.min():.1f} nT)")

    batas = [-430, 80]
    ax2.plot(batas, batas, "k--", lw=1.2, label="Perfect Forecast (y = x)")
    ax2.axvline(AMBANG_DST_EKSTREM, color="#991b1b", ls="-.", lw=1.1, label="Train Min (-234 nT)")
    ax2.axhline(AMBANG_DST_EKSTREM, color="#991b1b", ls=":", lw=1.0)
    ax2.set_xlim(batas)
    ax2.set_ylim(batas)
    ax2.set_xlabel("Observed Dst(t + 3h) (nT)")
    ax2.set_ylabel("Predicted Dst(t + 3h) (nT)")
    ax2.set_title("Extrapolation Behavior at h = 3h (Test 2024-2025)")
    ax2.legend(loc="upper left", frameon=True, markerscale=2.0, fontsize=8.3)

    fig.tight_layout()
    out_path = DIREKTORI_GAMBAR / "fig04_stratified_and_extrapolation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _grafik_studi_kasus(kumpulan_eval: KumpulanEvaluasi, nama_event: str, awalan_judul: str, nama_berkas: str) -> str:
    """Helper grafik studi kasus badai 3 panel (angin surya, h=1/3, h=6)."""
    df_event = kumpulan_eval.studi_kasus_2024[kumpulan_eval.studi_kasus_2024["event_name"] == nama_event].copy()
    df_event["target_dt"] = pd.to_datetime(df_event["target_timestamp_utc"])

    h1 = df_event[df_event["horizon"] == 1].sort_values("target_dt")
    h3 = df_event[df_event["horizon"] == 3].sort_values("target_dt")
    h6 = df_event[df_event["horizon"] == 6].sort_values("target_dt")

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35, 1.35]})

    # Panel atas: Bz dan Vsw angin surya.
    ax0 = axes[0]
    l_bz = ax0.plot(h1["target_dt"], h1["bz_gsm_at_target"], color="#2563eb", lw=1.4, label="IMF Bz GSM (nT)")
    ax0.axhline(0, color="#64748b", lw=0.7, ls="--")
    ax0.set_ylabel("Bz GSM (nT)", color="#2563eb")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    l_v = ax0_r.plot(h1["target_dt"], h1["vsw_at_target"], color="#dc2626", lw=1.3, alpha=0.85, label="Solar Wind Speed Vsw (km/s)")
    ax0_r.set_ylabel("Vsw (km/s)", color="#dc2626")
    lines = l_bz + l_v
    ax0.legend(lines, [l.get_label() for l in lines], loc="upper left", ncol=2, frameon=True)
    ax0.set_title(f"{awalan_judul}: Solar Wind Drivers & Multi-Horizon Dst Forecasts")

    # Panel tengah: h=1 dan h=3.
    ax1 = axes[1]
    ax1.plot(h3["target_dt"], h3["dst_observed"], color="#0f172a", lw=2.2, label="Observed Dst")
    ax1.plot(h1["target_dt"], h1["pred_lr"], color=WARNA_MODEL["Linear Regression"], ls=":", lw=1.4, label="LR (h=1h)")
    ax1.plot(h3["target_dt"], h3["pred_lr"], color=WARNA_MODEL["Linear Regression"], ls="-", lw=1.7, label="LR (h=3h)")
    ax1.plot(h3["target_dt"], h3["pred_rf"], color=WARNA_MODEL["Random Forest Regressor"], ls="-", lw=1.7, label="RF (h=3h)")
    ax1.plot(h3["target_dt"], h3["pred_persistence"], color=WARNA_MODEL["Persistence Baseline"], ls="--", lw=1.2, alpha=0.85, label="Persistence (h=3h)")
    ax1.axhline(AMBANG_DST_EKSTREM, color="#991b1b", ls="-.", lw=0.9, alpha=0.7, label="Train Min (-234 nT)")
    ax1.set_ylabel("Dst (nT)")
    ax1.set_title("Short & Medium Lead-Time Forecast (h = 1h, 3h)")
    ax1.legend(loc="lower left", ncol=3, frameon=True, fontsize=8.3)

    # Panel bawah: h=6.
    ax2 = axes[2]
    ax2.plot(h6["target_dt"], h6["dst_observed"], color="#0f172a", lw=2.2, label="Observed Dst")
    ax2.plot(h6["target_dt"], h6["pred_persistence"], color=WARNA_MODEL["Persistence Baseline"], ls="--", lw=1.3, alpha=0.85, label="Persistence (h=6h)")
    ax2.plot(h6["target_dt"], h6["pred_lr"], color=WARNA_MODEL["Linear Regression"], ls="-", lw=1.8, label="Linear Regression (h=6h)")
    ax2.plot(h6["target_dt"], h6["pred_rf"], color=WARNA_MODEL["Random Forest Regressor"], ls="-", lw=1.8, label="Random Forest (h=6h)")
    ax2.axhline(AMBANG_DST_EKSTREM, color="#991b1b", ls="-.", lw=0.9, alpha=0.7, label="Train Min (-234 nT)")
    ax2.set_ylabel("Dst (nT)")
    ax2.set_xlabel("Target Timestamp (UTC)")
    ax2.set_title("6-Hour Ahead Operational Forecast (h = 6h)")
    y_min = min(float(h6["dst_observed"].min()), float(h6["pred_lr"].min())) - 75.0
    ax2.set_ylim(y_min, 90)
    ax2.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.92, fontsize=8.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%Hh"))

    fig.tight_layout()
    out_path = DIREKTORI_GAMBAR / nama_berkas
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def grafik_05_mei_2024(kumpulan_eval: KumpulanEvaluasi) -> str:
    """Grafik studi kasus Badai G5 Mei 2024 (puncak -406 nT)."""
    return _grafik_studi_kasus(
        kumpulan_eval,
        nama_event="May_2024_G5",
        awalan_judul="Case Study 1: May 2024 G5 Superstorm (Peak -406 nT)",
        nama_berkas="fig05_case_study_may2024_storm.png",
    )


def grafik_06_oktober_2024(kumpulan_eval: KumpulanEvaluasi) -> str:
    """Grafik studi kasus Badai G4 Oktober 2024 (puncak -333 nT)."""
    return _grafik_studi_kasus(
        kumpulan_eval,
        nama_event="Oct_2024_G4",
        awalan_judul="Case Study 2: October 2024 G4 Severe Storm (Peak -333 nT)",
        nama_berkas="fig06_case_study_oct2024_storm.png",
    )


def grafik_07_interpretabilitas_fitur(kumpulan_model: KumpulanModelTerlatih) -> str:
    """Grafik Top 12 permutation importance RF (Validation) dan Top 12 |koef| LR terstandardisasi pada h=3."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Kiri: permutation importance RF pada Validation (h=3).
    ax1 = axes[0]
    imp_h3 = (
        kumpulan_model.tabel_kepentingan_rf[kumpulan_model.tabel_kepentingan_rf["horizon"] == 3]
        .sort_values("perm_importance_mean", ascending=False)
        .head(12)
        .iloc[::-1]
    )
    ax1.barh(
        imp_h3["feature"],
        imp_h3["perm_importance_mean"],
        xerr=imp_h3["perm_importance_std"],
        color="#d97706",
        alpha=0.88,
        capsize=3,
    )
    ax1.set_xlabel("Permutation Importance (RMSE Increase on Val, nT)")
    ax1.set_title("Random Forest Top 12 Features (h = 3h, Validation)")

    # Kanan: koefisien LR terstandardisasi (h=3).
    ax2 = axes[1]
    koef_h3 = (
        kumpulan_model.tabel_koefisien_lr[kumpulan_model.tabel_koefisien_lr["horizon"] == 3]
        .sort_values("abs_coef_standardized", ascending=False)
        .head(12)
        .iloc[::-1]
    )
    warna = ["#dc2626" if v < 0 else "#2563eb" for v in koef_h3["coef_standardized"]]
    ax2.barh(koef_h3["feature"], koef_h3["coef_standardized"], color=warna, alpha=0.88)
    ax2.axvline(0, color="#0f172a", lw=0.9)
    ax2.set_xlabel("Standardized Coefficient (nT per 1 SD)")
    ax2.set_title("Linear Regression Top 12 Standardized Coefs (h = 3h)")

    fig.tight_layout()
    out_path = DIREKTORI_GAMBAR / "fig07_feature_interpretability.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def grafik_08_ablasi(kumpulan_model: KumpulanModelTerlatih, kumpulan_eval: KumpulanEvaluasi) -> str:
    """Grafik perbandingan ablasi dengan vs tanpa histori Dst pada Test (h=3 dan h=6)."""
    abl = kumpulan_model.tabel_ablasi
    global_test = kumpulan_eval.global_test

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    horizon_ablasi = [3, 6]
    x = np.arange(len(horizon_ablasi))
    lebar = 0.19

    spesifikasi_seri = [
        ("Linear Regression", "With Autoregressive Dst (53)", "LR (Full 53)", "#1d4ed8"),
        ("Linear Regression", "No Autoregressive Dst (45)", "LR (No Dst 45)", "#93c5fd"),
        ("Random Forest Regressor", "With Autoregressive Dst (53)", "RF (Full 53)", "#d97706"),
        ("Random Forest Regressor", "No Autoregressive Dst (45)", "RF (No Dst 45)", "#fcd34d"),
    ]

    for ax, kolom_metrik, label_y, judul in [
        (axes[0], "test_rmse", "Test RMSE (nT)", "Ablation Impact on Test RMSE (h = 3h, 6h)"),
        (axes[1], "test_r2", "Test R2", "Ablation Impact on Test R2 (h = 3h, 6h)"),
    ]:
        for indeks, (nama_model, himpunan_fitur, label, warna) in enumerate(spesifikasi_seri):
            nilai = []
            for h in horizon_ablasi:
                baris = abl[(abl["horizon"] == h) & (abl["model"] == nama_model) & (abl["feature_set"] == himpunan_fitur)]
                nilai.append(float(baris[kolom_metrik].iloc[0]))
            batang = ax.bar(x + (indeks - 1.5) * lebar, nilai, width=lebar, color=warna, label=label, edgecolor="#1e293b", linewidth=0.5)
            for b, v in zip(batang, nilai):
                format_teks = f"{v:.2f}" if kolom_metrik == "test_rmse" else f"{v:.3f}"
                ax.text(b.get_x() + b.get_width() / 2, v + (0.35 if kolom_metrik == "test_rmse" else 0.015), format_teks, ha="center", va="bottom", fontsize=7.8)

        # Tambahkan garis acuan Persistence Baseline.
        metrik_persistence = "rmse" if kolom_metrik == "test_rmse" else "r2"
        nilai_persistence = [
            float(global_test[(global_test["horizon"] == h) & (global_test["model"] == "Persistence Baseline")][metrik_persistence].iloc[0])
            for h in horizon_ablasi
        ]
        ax.plot(x, nilai_persistence, color="#475569", ls="--", marker="s", lw=1.6, label="Persistence Baseline")

        ax.set_xticks(x)
        ax.set_xticklabels([f"h = {h}h" for h in horizon_ablasi])
        ax.set_ylabel(label_y)
        ax.set_title(judul)
        if kolom_metrik == "test_rmse":
            ax.set_ylim(0, 23.8)
        else:
            ax.set_ylim(0, 1.13)
        ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    out_path = DIREKTORI_GAMBAR / "fig08_ablation_with_vs_without_dst.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def buat_semua_grafik(
    data_siap: DataSiap,
    kumpulan_model: KumpulanModelTerlatih,
    kumpulan_eval: KumpulanEvaluasi,
) -> List[str]:
    """Buat dan simpan seluruh 8 grafik 300 DPI ke direktori gambar."""
    DIREKTORI_GAMBAR.mkdir(parents=True, exist_ok=True)
    _terapkan_gaya_bersih()
    paths = [
        grafik_01_timeline_eda(data_siap),
        grafik_02_dst_vs_kp10_dan_ccf(data_siap),
        grafik_03_degradasi_multihorizon(kumpulan_eval),
        grafik_04_berstrata_dan_ekstrapolasi(data_siap, kumpulan_model, kumpulan_eval),
        grafik_05_mei_2024(kumpulan_eval),
        grafik_06_oktober_2024(kumpulan_eval),
        grafik_07_interpretabilitas_fitur(kumpulan_model),
        grafik_08_ablasi(kumpulan_model, kumpulan_eval),
    ]
    return paths
