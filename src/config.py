"""Configuration constants, NASA OMNI2 fill-value mappings, and split definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "omni2_raw_2015_2025.parquet"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TABLES_DIR = ARTIFACTS_DIR / "tables"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODELS_DIR = ARTIFACTS_DIR / "models"

HORIZONS = [1, 2, 3, 4, 5, 6]
LAGS = [1, 2, 3, 6, 12]
RANDOM_STATE = 42

# Exact NASA SPDF OMNI2 fill values per variable
OMNI2_FILL_VALUES = {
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

# Chronological split boundaries (inclusive years)
SPLIT_YEARS = {
    "train": (2015, 2021),
    "val": (2022, 2023),
    "test": (2024, 2025),
}

# Feature groups
REQUIRED_SOLAR_WIND_FEATURES = ["bz_gsm", "vsw", "ey", "pdyn", "b_scalar"]
SUPPORTING_OMNI2_FEATURES = [
    "bx_gse_gsm",
    "by_gsm",
    "proton_density",
    "proton_temp",
    "plasma_beta",
    "alfven_mach",
    "ae",
    "dst",
]
MISSING_FLAG_COLS = [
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
LAG_BASE_COLS = ["bz_gsm", "vsw", "ey", "pdyn", "b_scalar", "dst"]
PHYSICS_FEATURES = [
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
AUTOREGRESSIVE_DST_FEATURES = [
    "dst",
    "delta_dst_1h",
    "delta_dst_3h",
    *[f"dst_lag_{lag}h" for lag in LAGS],
]

# Evaluation thresholds & case studies
STORM_PEAK_THRESHOLD = -75.0
STORM_WINDOW_HOURS = 24
EXTREME_DST_THRESHOLD = -234.0
INTERPOLATION_LIMIT_HOURS = 6

CASE_STUDIES_2024 = {
    "May_2024_G5": ("2024-05-09 00:00:00+00:00", "2024-05-14 23:00:00+00:00"),
    "Oct_2024_G4": ("2024-10-09 00:00:00+00:00", "2024-10-14 23:00:00+00:00"),
}

# Stratified Dst bins (Gonzalez et al., 1994)
DST_STRATA_ORDER = [
    "Quiet (> -30 nT)",
    "Weak (-50 to -30 nT]",
    "Moderate (-100 to -50 nT]",
    "Intense (<= -100 nT)",
]
