"""Konstanta konfigurasi, pemetaan nilai cacat NASA OMNI2, dan definisi pembagian data.

Berkas ini menjadi satu-satunya sumber kebenaran untuk path, ambang evaluasi,
kelompok fitur, dan pembagian kronologis. Modul lain mengimpor nama-nama di sini
agar tidak ada angka atau path yang ditulis ulang di banyak tempat.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Path proyek dan direktori keluaran
# ---------------------------------------------------------------------------
AKAR_PROYEK = Path(__file__).resolve().parent.parent
PATH_DATA_INTERIM = AKAR_PROYEK / "data" / "interim" / "omni2_raw_2015_2025.parquet"
DIREKTORI_ARTEFAK = AKAR_PROYEK / "artifacts"
DIREKTORI_TABEL = DIREKTORI_ARTEFAK / "tables"
DIREKTORI_GAMBAR = DIREKTORI_ARTEFAK / "figures"
DIREKTORI_MODEL = DIREKTORI_ARTEFAK / "models"

# Horizon peramalan (jam ke depan) dan panjang lag yang dipakai fitur kausal.
HORIZON = [1, 2, 3, 4, 5, 6]
LAG = [1, 2, 3, 6, 12]
SEED_ACAK = 42

# Nilai cacat sensor resmi NASA per variabel OMNI2.
# Nilai ini diganti NaN sebelum interpolasi agar tidak dianggap pengamatan nyata.
NILAI_CACAT_OMNI2 = {
    "b_scalar": 999.9,
    "bx_gse_gsm": 999.9,
    "by_gsm": 999.9,
    "bz_gsm": 999.9,
    "sigma_b_scalar": 999.9,
    "sigma_bz": 999.9,
    "proton_density": 999.9,
    "alfven_mach": 999.9,
    "f10_7": 999.9,
    "proton_temp": 9999999.0,
    "vsw": 9999.0,
    "pdyn": 99.99,
    "ey": 999.99,
    "plasma_beta": 999.99,
    "kp_10": 99,
    "sunspot_r": 999,
    "dst": 99999,
    "ae": 9999,
}

# Batas tahun pembagian kronologis (inklusif). Data dipisah lebih dulu,
# sebelum interpolasi, pembuatan lag, dan penskalaan, untuk mencegah kebocoran.
TAHUN_SPLIT = {
    "train": (2015, 2021),
    "val": (2022, 2023),
    "test": (2024, 2025),
}

# ---------------------------------------------------------------------------
# Kelompok fitur (total 53 fitur)
# ---------------------------------------------------------------------------
FITUR_INTI_ANGIN_SURYA = ["bz_gsm", "vsw", "ey", "pdyn", "b_scalar"]
FITUR_PENDUKUNG_OMNI2 = [
    "bx_gse_gsm",
    "by_gsm",
    "proton_density",
    "proton_temp",
    "plasma_beta",
    "alfven_mach",
    "ae",
    "dst",
]
KOLOM_FLAG_HILANG = [
    "bz_gsm",
    "vsw",
    "ey",
    "pdyn",
    "b_scalar",
    "bx_gse_gsm",
    "by_gsm",
    "proton_density",
    "proton_temp",
    "plasma_beta",
    "alfven_mach",
    "ae",
]
KOLOM_DASAR_LAG = ["bz_gsm", "vsw", "ey", "pdyn", "b_scalar", "dst"]
FITUR_FISIKA = [
    "bs",
    "vbs",
    "bz_trend_6h",
    "delta_dst_1h",
    "delta_dst_3h",
    "rolling_min_bz_6h",
    "rolling_mean_vsw_6h",
    "accum_energy_6h",
    "bs_duration_6h",
]
# Delapan fitur autoregresif Dst yang dihapus pada uji ablasi (53 -> 45 fitur).
FITUR_AUTOREGRESIF_DST = [
    "dst",
    "delta_dst_1h",
    "delta_dst_3h",
    *[f"dst_lag_{lag}h" for lag in LAG],
]

# ---------------------------------------------------------------------------
# Ambang evaluasi dan jendela studi kasus
# ---------------------------------------------------------------------------
AMBANG_PUNCAK_BADAI = -75.0      # syarat puncak badai untuk protokol Storm-Only
JAM_JENDELA_BADAI = 24           # perluasan +-24 jam di sekitar puncak
AMBANG_DST_EKSTREM = -234.0      # minimum Dst data Train; batas ekstrapolasi RF
BATAS_JAM_INTERPOLASI = 6        # panjang maksimum celah yang diinterpolasi (jam)

STUDI_KASUS_2024 = {
    "May_2024_G5": ("2024-05-09 00:00:00+00:00", "2024-05-14 23:00:00+00:00"),
    "Oct_2024_G4": ("2024-10-09 00:00:00+00:00", "2024-10-14 23:00:00+00:00"),
}

# Urutan strata intensitas Dst menurut Gonzalez dkk. (1994).
URUTAN_STRATA_DST = [
    "Quiet (> -30 nT)",
    "Weak (-50 to -30 nT]",
    "Moderate (-100 to -50 nT]",
    "Intense (<= -100 nT)",
]
