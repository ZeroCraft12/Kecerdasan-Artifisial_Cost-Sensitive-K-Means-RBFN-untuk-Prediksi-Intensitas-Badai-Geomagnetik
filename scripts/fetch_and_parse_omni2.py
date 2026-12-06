"""Fetch, parse, and audit NASA SPDF OMNI2 hourly raw data (2015-2025).

Downloads omni2.text and omni2_YYYY.dat files idempotently from NASA SPDF,
extracts the 21 verified solar wind / IMF / geomagnetic columns without
mutating raw NASA fill values, exports interim Parquet and CSV datasets,
and writes a structured markdown audit report.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/"
YEARS = list(range(2015, 2026))
PARQUET_FILENAME = "omni2_raw_2015_2025.parquet"
CSV_FILENAME = "omni2_raw_2015_2025.csv"
AUDIT_FILENAME = "raw_data_audit.md"


@dataclass(frozen=True)
class ColumnSpec:
    """Verified column specification from NASA OMNI2 omni2.text."""

    name: str
    official_label: str
    index_1based: int
    index_0based: int
    fortran_format: str
    dtype: str
    unit: str
    fill_value: int | float | None
    fill_code_str: str


# Verified against data/raw/omni2.text (WORD 1..55).
COLUMN_SPECS: tuple[ColumnSpec, ...] = (
    ColumnSpec("year", "Year", 1, 0, "I4", "int64", "year", None, "None"),
    ColumnSpec("doy", "Decimal Day", 2, 1, "I4", "int64", "day (Jan 1 = 1)", None, "None"),
    ColumnSpec("hour", "Hour", 3, 2, "I3", "int64", "hour (0-23 UTC)", None, "None"),
    ColumnSpec("b_scalar", "Field Magnitude Average |B|", 9, 8, "F6.1", "float64", "nT", 999.9, "999.9"),
    ColumnSpec("bx_gse_gsm", "Bx GSE, GSM", 13, 12, "F6.1", "float64", "nT", 999.9, "999.9"),
    ColumnSpec("by_gsm", "By GSM", 16, 15, "F6.1", "float64", "nT", 999.9, "999.9"),
    ColumnSpec("bz_gsm", "Bz GSM", 17, 16, "F6.1", "float64", "nT", 999.9, "999.9"),
    ColumnSpec("sigma_b_scalar", "sigma|B|", 18, 17, "F6.1", "float64", "nT", 999.9, "999.9"),
    ColumnSpec("sigma_bz", "sigma Bz", 22, 21, "F6.1", "float64", "nT", 999.9, "999.9"),
    ColumnSpec("proton_temp", "Proton temperature", 23, 22, "F9.0", "float64", "Degrees, K", 9999999.0, "9999999."),
    ColumnSpec("proton_density", "Proton Density", 24, 23, "F6.1", "float64", "N/cm^3", 999.9, "999.9"),
    ColumnSpec("vsw", "Plasma (Flow) speed", 25, 24, "F6.0", "float64", "km/s", 9999.0, "9999."),
    ColumnSpec("pdyn", "Flow Pressure", 29, 28, "F6.2", "float64", "nPa", 99.99, "99.99"),
    ColumnSpec("ey", "Electric field", 36, 35, "F7.2", "float64", "mV/m", 999.99, "999.99"),
    ColumnSpec("plasma_beta", "Plasma beta", 37, 36, "F7.2", "float64", "dimensionless", 999.99, "999.99"),
    ColumnSpec("alfven_mach", "Alfven mach number", 38, 37, "F6.1", "float64", "dimensionless", 999.9, "999.9"),
    ColumnSpec("kp_10", "Kp", 39, 38, "I3", "int64", "Kp*10 (e.g. 3+ = 33, 9o = 90)", 99, "99"),
    ColumnSpec("sunspot_r", "R", 40, 39, "I4", "int64", "count (new version 2)", 999, "999"),
    ColumnSpec("dst", "DST Index", 41, 40, "I6", "int64", "nT", 99999, "99999"),
    ColumnSpec("ae", "AE-index", 42, 41, "I5", "int64", "nT", 9999, "9999"),
    ColumnSpec("f10_7", "f10.7_index", 51, 50, "F6.1", "float64", "sfu (10^-22 W m^-2 Hz^-1)", 999.9, "999.9"),
)

DST_FILL_VALUE = 99999
DST_CLASS_ORDER = ("Quiet", "Minor", "Moderate", "Severe")


def ensure_directories(base_dir: Path | None = None) -> dict[str, Path]:
    """Create required workspace directories if they do not exist."""
    root = Path(__file__).resolve().parent.parent if base_dir is None else Path(base_dir)
    paths = {
        "root": root,
        "raw_dir": root / "data" / "raw",
        "interim_dir": root / "data" / "interim",
        "scripts_dir": root / "scripts",
    }
    for key in ("raw_dir", "interim_dir", "scripts_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def download_file(url: str, dest_path: Path, timeout: int = 60) -> tuple[bool, str]:
    """Download a file idempotently; skip if destination already exists and size > 0."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        size = dest_path.stat().st_size
        print(f"[SKIP] {dest_path.as_posix()} already exists ({size:,} bytes)")
        return True, f"skipped_existing ({size} bytes)"

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        if not response.content:
            print(f"[WARN] Empty response body from {url}; skipping write.")
            return False, "failed_empty_body"
        part_path.write_bytes(response.content)
        part_path.replace(dest_path)
        size = dest_path.stat().st_size
        print(f"[OK]   Downloaded {dest_path.as_posix()} ({size:,} bytes)")
        return True, f"downloaded ({size} bytes)"
    except (requests.RequestException, OSError) as exc:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        print(f"[WARN] Could not download {url}: {exc}")
        return False, f"warning_failed ({exc})"


def fetch_omni2_raw(raw_dir: Path, years: Sequence[int] = YEARS) -> dict[str, str]:
    """Download omni2.text and yearly omni2_YYYY.dat files idempotently."""
    statuses: dict[str, str] = {}
    ok_doc, doc_status = download_file(f"{BASE_URL}omni2.text", raw_dir / "omni2.text")
    statuses["omni2.text"] = doc_status
    if not ok_doc:
        print("[WARN] omni2.text unavailable; proceeding only if local copy exists.")

    for year in years:
        filename = f"omni2_{year}.dat"
        _, status = download_file(f"{BASE_URL}{filename}", raw_dir / filename)
        statuses[filename] = status
    return statuses


def parse_expected_col_count(spec_path: Path) -> int:
    """Parse OMNI2_YYYY.DAT WORD count from omni2.text and verify selected indices."""
    if not spec_path.exists() or spec_path.stat().st_size == 0:
        raise FileNotFoundError(f"Required OMNI2 format spec not found or empty: {spec_path}")

    text = spec_path.read_text(encoding="utf-8", errors="replace")
    start_marker = "OMNI2_YYYY.DAT FORMAT DESCRIPTION"
    end_marker = "OMNI_MYYYY.DAT FORMAT DESCRIPTION"
    start_idx = text.find(start_marker)
    end_idx = text.find(end_marker)
    if start_idx == -1:
        raise ValueError(f"Section '{start_marker}' not found in {spec_path}")
    section = text[start_idx : end_idx if end_idx != -1 else len(text)]

    comments_idx = section.find("C O M M E N T S")
    if comments_idx != -1:
        section = section[:comments_idx]

    word_lines: dict[int, str] = {}
    pattern = re.compile(r"^\s*(\d+)\s+[IF]\d+(?:[.\s]\d+)?\s+(.*)$")
    for line in section.splitlines():
        match = pattern.match(line)
        if match:
            word_num = int(match.group(1))
            word_lines[word_num] = line

    if not word_lines:
        raise ValueError(f"No WORD format definitions parsed from {spec_path}")

    expected_ncols = max(word_lines)
    if sorted(word_lines) != list(range(1, expected_ncols + 1)):
        raise ValueError(f"Non-contiguous WORD indices in {spec_path}: {sorted(word_lines)}")

    for spec in COLUMN_SPECS:
        line = word_lines.get(spec.index_1based)
        if line is None:
            raise ValueError(f"WORD {spec.index_1based} ({spec.name}) missing in {spec_path}")
        if spec.fill_value is not None and spec.fill_code_str not in line:
            raise ValueError(
                f"Fill value mismatch for {spec.name} (WORD {spec.index_1based}): "
                f"expected '{spec.fill_code_str}' in line '{line.strip()}'"
            )

    return expected_ncols


def _is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _fill_mask(series: pd.Series, spec: ColumnSpec) -> pd.Series:
    """Return boolean mask of fill-value rows without modifying the underlying series."""
    if spec.fill_value is None:
        return pd.Series(False, index=series.index)
    if spec.dtype == "int64":
        return series == int(spec.fill_value)
    return pd.Series(
        np.isclose(series.to_numpy(dtype=np.float64), float(spec.fill_value), rtol=0.0, atol=1e-6),
        index=series.index,
    )


def load_and_parse_omni2_files(
    raw_dir: Path,
    years: Sequence[int],
    expected_ncols: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all available omni2_YYYY.dat files, verify schema, and build UTC timestamps."""
    yearly_frames: list[pd.DataFrame] = []
    per_year_meta: list[dict[str, Any]] = []
    selected_indices = [spec.index_0based for spec in COLUMN_SPECS]
    selected_names = [spec.name for spec in COLUMN_SPECS]

    for year in years:
        filename = f"omni2_{year}.dat"
        file_path = raw_dir / filename
        expected_hours = 8784 if _is_leap_year(year) else 8760

        if not file_path.exists() or file_path.stat().st_size == 0:
            print(f"[WARN] Missing or empty file skipped: {file_path.as_posix()}")
            per_year_meta.append(
                {
                    "year": year,
                    "filename": filename,
                    "status": "missing_or_empty",
                    "raw_rows": 0,
                    "expected_hours": expected_hours,
                }
            )
            continue

        raw_df = pd.read_csv(file_path, sep=r"\s+", header=None)
        if raw_df.shape[1] != expected_ncols:
            raise ValueError(
                f"Column count mismatch in {filename}: found {raw_df.shape[1]}, "
                f"expected {expected_ncols} per omni2.text"
            )

        sub_df = raw_df.iloc[:, selected_indices].copy()
        sub_df.columns = selected_names
        for spec in COLUMN_SPECS:
            sub_df[spec.name] = sub_df[spec.name].astype(spec.dtype)

        yearly_frames.append(sub_df)
        per_year_meta.append(
            {
                "year": year,
                "filename": filename,
                "status": "loaded",
                "raw_rows": len(sub_df),
                "expected_hours": expected_hours,
            }
        )

    if not yearly_frames:
        raise RuntimeError("No valid omni2_YYYY.dat files were loaded.")

    combined = pd.concat(yearly_frames, ignore_index=True)

    # Construct UTC-aware timestamp from 1-based DOY and 0-23 Hour.
    doy_str = combined["year"].astype(str) + combined["doy"].astype(str).str.zfill(3)
    timestamp_utc = pd.to_datetime(doy_str, format="%Y%j", utc=True) + pd.to_timedelta(
        combined["hour"], unit="h"
    )
    combined.insert(0, "timestamp_utc", timestamp_utc)

    combined = combined.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    duplicate_count = int(combined.duplicated(subset=["timestamp_utc"]).sum())
    if duplicate_count > 0:
        print(f"[WARN] Dropping {duplicate_count} duplicate timestamp_utc rows (keeping first).")
        combined = combined.drop_duplicates(subset=["timestamp_utc"], keep="first").reset_index(drop=True)
    else:
        print("[OK]   Duplicate timestamp_utc check: 0 duplicates found.")

    final_year_counts = combined["year"].value_counts().to_dict()
    for entry in per_year_meta:
        entry["final_rows"] = int(final_year_counts.get(entry["year"], 0))
        entry["completeness_pct"] = (
            100.0 * entry["final_rows"] / entry["expected_hours"] if entry["expected_hours"] > 0 else 0.0
        )

    meta = {
        "expected_ncols": expected_ncols,
        "per_year": per_year_meta,
        "duplicate_count": duplicate_count,
        "total_rows": len(combined),
        "min_timestamp": combined["timestamp_utc"].min(),
        "max_timestamp": combined["timestamp_utc"].max(),
    }
    return combined, meta


def compute_fill_value_stats(df: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    """Compute per-column, per-year fill-value percentages without mutating df."""
    rows: list[dict[str, Any]] = []
    year_masks = {year: (df["year"] == year) for year in years}
    total_rows = len(df)

    for spec in COLUMN_SPECS:
        mask_all = _fill_mask(df[spec.name], spec)
        total_fill = int(mask_all.sum())
        record: dict[str, Any] = {
            "column": spec.name,
            "fill_code": spec.fill_code_str,
            "total_fill_count": total_fill,
            "total_fill_pct": (100.0 * total_fill / total_rows) if total_rows > 0 else 0.0,
        }
        for year in years:
            ymask = year_masks[year]
            y_total = int(ymask.sum())
            if y_total == 0:
                record[str(year)] = float("nan")
            else:
                y_fill = int((mask_all & ymask).sum())
                record[str(year)] = 100.0 * y_fill / y_total
        rows.append(record)

    return pd.DataFrame(rows)


def _classify_dst_series(dst: pd.Series) -> pd.Series:
    """Assign Dst severity class strings on a Series (valid rows only; fill labeled 'Fill')."""
    conditions = [
        dst == DST_FILL_VALUE,
        dst > -30,
        (dst > -50) & (dst <= -30),
        (dst > -100) & (dst <= -50),
        dst <= -100,
    ]
    choices = ["Fill", "Quiet", "Minor", "Moderate", "Severe"]
    return pd.Series(np.select(conditions, choices, default="Unknown"), index=dst.index)


def _extract_distinct_storm_peaks(valid_df: pd.DataFrame, top_n: int = 5, window_hours: int = 48) -> pd.DataFrame:
    """Select top_n most negative Dst peaks separated by at least window_hours."""
    sorted_df = valid_df.sort_values(["dst", "timestamp_utc"], ascending=[True, True])
    selected_indices: list[int] = []
    selected_times: list[pd.Timestamp] = []

    for idx, row in sorted_df.iterrows():
        ts = row["timestamp_utc"]
        if all(abs((ts - prev_ts).total_seconds()) > window_hours * 3600 for prev_ts in selected_times):
            selected_indices.append(idx)
            selected_times.append(ts)
            if len(selected_indices) >= top_n:
                break

    return valid_df.loc[selected_indices].copy()


def compute_dst_distribution(df: pd.DataFrame, years: Sequence[int]) -> dict[str, Any]:
    """Compute Dst class distribution, per-year storm counts, and extreme event verification."""
    dst_classes = _classify_dst_series(df["dst"])
    total_rows = len(df)
    fill_mask = dst_classes == "Fill"
    valid_mask = ~fill_mask
    fill_count = int(fill_mask.sum())
    valid_count = int(valid_mask.sum())

    overall_classes = []
    for cls_name in DST_CLASS_ORDER:
        cnt = int((dst_classes == cls_name).sum())
        pct_valid = 100.0 * cnt / valid_count if valid_count > 0 else 0.0
        pct_total = 100.0 * cnt / total_rows if total_rows > 0 else 0.0
        overall_classes.append(
            {
                "class": cls_name,
                "count": cnt,
                "pct_valid": pct_valid,
                "pct_total": pct_total,
            }
        )

    per_year_rows = []
    for year in years:
        ymask = df["year"] == year
        y_classes = dst_classes[ymask]
        y_total = int(ymask.sum())
        y_fill = int((y_classes == "Fill").sum())
        y_valid = y_total - y_fill
        per_year_rows.append(
            {
                "year": year,
                "total": y_total,
                "valid": y_valid,
                "fill": y_fill,
                "Quiet": int((y_classes == "Quiet").sum()),
                "Minor": int((y_classes == "Minor").sum()),
                "Moderate": int((y_classes == "Moderate").sum()),
                "Severe": int((y_classes == "Severe").sum()),
            }
        )

    valid_df = df.loc[valid_mask].copy()
    may24_mask = (
        (valid_df["timestamp_utc"] >= pd.Timestamp("2024-05-10 00:00:00+00:00"))
        & (valid_df["timestamp_utc"] <= pd.Timestamp("2024-05-12 23:59:59+00:00"))
    )
    may24_df = valid_df.loc[may24_mask].sort_values(["dst", "timestamp_utc"], ascending=[True, True])
    may24_peak = may24_df.iloc[0] if not may24_df.empty else None
    may24_top_hours = may24_df.head(5).copy()

    top5_hourly = valid_df.sort_values(["dst", "timestamp_utc"], ascending=[True, True]).head(5).copy()
    top5_distinct = _extract_distinct_storm_peaks(valid_df, top_n=5, window_hours=48)

    return {
        "total_rows": total_rows,
        "valid_count": valid_count,
        "fill_count": fill_count,
        "fill_pct": (100.0 * fill_count / total_rows) if total_rows > 0 else 0.0,
        "overall_classes": overall_classes,
        "per_year": per_year_rows,
        "may24_peak": may24_peak,
        "may24_top_hours": may24_top_hours,
        "top5_hourly": top5_hourly,
        "top5_distinct": top5_distinct,
    }


def _format_scalar(val: Any, fmt: str = ".2f") -> str:
    if pd.isna(val):
        return "N/A"
    if isinstance(val, (int, np.integer)):
        return f"{int(val)}"
    return f"{float(val):{fmt}}"


def generate_audit_report(
    audit_path: Path,
    parse_meta: dict[str, Any],
    download_statuses: dict[str, str],
    fill_stats_df: pd.DataFrame,
    dst_stats: dict[str, Any],
    years: Sequence[int],
    output_files: dict[str, Path],
) -> str:
    """Build and write raw_data_audit.md containing sections (a)-(d)."""
    lines: list[str] = []
    lines.append("# Audit Data Mentah NASA OMNI2 (2015–2025)")
    lines.append("")
    lines.append(
        "Laporan ini dihasilkan secara otomatis oleh `scripts/fetch_and_parse_omni2.py` "
        "dari data mentah resmi NASA SPDF (`omni2.text` dan `omni2_2015.dat`–`omni2_2025.dat`) "
        "tanpa penggantian *fill value* ke `NaN`, tanpa imputasi, tanpa *scaling*, dan tanpa fitur *lag*."
    )
    lines.append("")

    # (a) Rentang Tanggal & Kelengkapan Baris
    lines.append("## (a) Rentang Tanggal & Kelengkapan Baris")
    lines.append("")
    lines.append(f"- **Timestamp Minimum (UTC):** `{parse_meta['min_timestamp'].isoformat()}`")
    lines.append(f"- **Timestamp Maksimum (UTC):** `{parse_meta['max_timestamp'].isoformat()}`")
    lines.append(f"- **Total Baris Dataset Final:** `{parse_meta['total_rows']:,}` baris")
    lines.append(f"- **Jumlah Kolom per Baris (File `.dat` Mentah):** `{parse_meta['expected_ncols']}` kolom (terverifikasi terhadap `omni2.text`)")
    lines.append(f"- **Jumlah Kolom Dataset Interim:** `22` kolom (`timestamp_utc` + `21` variabel terpilih)")
    lines.append(f"- **Duplikat `timestamp_utc` Ditemukan/Dihapus:** `{parse_meta['duplicate_count']}`")
    for label, path in output_files.items():
        if path.exists():
            lines.append(f"- **Output {label}:** `{path.as_posix()}` (`{path.stat().st_size:,}` bytes)")
    lines.append("")

    lines.append("### Kelengkapan Baris per Tahun (2015–2025)")
    lines.append("")
    lines.append("| Tahun | Nama File | Status Unduhan | Status Parsing | Baris Aktual | Jam Diharapkan | Kelengkapan (%) |")
    lines.append("|---:|---|---|---|---:|---:|---:|")
    for entry in parse_meta["per_year"]:
        dl_status = download_statuses.get(entry["filename"], "N/A")
        lines.append(
            f"| {entry['year']} | `{entry['filename']}` | {dl_status} | {entry['status']} "
            f"| {entry['final_rows']:,} | {entry['expected_hours']:,} | {entry['completeness_pct']:.2f}% |"
        )
    lines.append("")

    # (b) Spesifikasi Kolom Terpilih
    lines.append("## (b) Spesifikasi Kolom Terpilih")
    lines.append("")
    lines.append(
        "Kolom ke-0 pada dataset tersimpan adalah `timestamp_utc` (UTC-aware `datetime64[ns, UTC]`), "
        "yang dibentuk dari `year`, `doy` (1-based), dan `hour` (0–23 UTC). "
        "Berikut 21 variabel mentah terpilih berdasarkan `data/raw/omni2.text`:"
    )
    lines.append("")
    lines.append("| # | `snake_case` | Label Resmi `omni2.text` | Indeks 1-based | Indeks 0-based | Format / Dtype | Satuan | Kode Fill Value |")
    lines.append("|---:|---|---|---:|---:|---|---|---|")
    for idx, spec in enumerate(COLUMN_SPECS, start=1):
        escaped_label = spec.official_label.replace("|", "\\|")
        lines.append(
            f"| {idx} | `{spec.name}` | `{escaped_label}` | {spec.index_1based} | {spec.index_0based} "
            f"| `{spec.fortran_format}` / `{spec.dtype}` | {spec.unit} | `{spec.fill_code_str}` |"
        )
    lines.append("")

    # (c) Persentase Fill Values (Missing Sensor) per Kolom per Tahun
    lines.append("## (c) Persentase Fill Values (Missing Sensor) per Kolom per Tahun")
    lines.append("")
    lines.append(
        "Persentase dihitung pada data mentah tanpa mutasi DataFrame (menggunakan kesetaraan eksak untuk `int64` "
        "dan `np.isclose(..., rtol=0.0, atol=1e-6)` untuk `float64`)."
    )
    lines.append("")
    year_headers = " | ".join(str(y) for y in years)
    year_align = " | ".join("---:" for _ in years)
    lines.append(f"| Kolom | Fill Code | {year_headers} | Total 2015–2025 (%) | Total Fill Rows |")
    lines.append(f"|---|---| {year_align} |---:|---:|")
    for _, row in fill_stats_df.iterrows():
        year_cells = " | ".join(
            f"{row[str(y)]:.2f}%" if not pd.isna(row[str(y)]) else "N/A" for y in years
        )
        lines.append(
            f"| `{row['column']}` | `{row['fill_code']}` | {year_cells} | "
            f"{row['total_fill_pct']:.2f}% | {int(row['total_fill_count']):,} |"
        )
    lines.append("")

    # (d) Distribusi Awal Kelas Dst & Verifikasi Peristiwa Ekstrem
    lines.append("## (d) Distribusi Awal Kelas Dst & Verifikasi Peristiwa Ekstrem")
    lines.append("")
    lines.append(
        f"- **Total Baris Dataset:** `{dst_stats['total_rows']:,}`\n"
        f"- **Baris Dst Valid (`dst != 99999`):** `{dst_stats['valid_count']:,}` "
        f"(`{100.0 * dst_stats['valid_count'] / dst_stats['total_rows']:.2f}%`)\n"
        f"- **Baris Dst Fill Value (`dst == 99999`):** `{dst_stats['fill_count']:,}` "
        f"(`{dst_stats['fill_pct']:.2f}%`)"
    )
    lines.append("")
    lines.append("### Distribusi Kelas Dst (Baris Valid Non-Fill)")
    lines.append("")
    lines.append("| Kelas | Ambang Batas Dst | Jumlah Jam | % dari Dst Valid | % dari Total Baris |")
    lines.append("|---|---|---:|---:|---:|")
    thresholds = {
        "Quiet": "`Dst > -30 nT`",
        "Minor": "`-50 < Dst <= -30 nT`",
        "Moderate": "`-100 < Dst <= -50 nT`",
        "Severe": "`Dst <= -100 nT`",
    }
    for item in dst_stats["overall_classes"]:
        cls_name = item["class"]
        lines.append(
            f"| {cls_name} | {thresholds[cls_name]} | {item['count']:,} | "
            f"{item['pct_valid']:.2f}% | {item['pct_total']:.2f}% |"
        )
    lines.append("")

    lines.append("### Distribusi Kelas Dst per Tahun")
    lines.append("")
    lines.append("| Tahun | Total | Valid Dst | Fill Dst | Quiet | Minor | Moderate | Severe |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for yr in dst_stats["per_year"]:
        lines.append(
            f"| {yr['year']} | {yr['total']:,} | {yr['valid']:,} | {yr['fill']:,} | "
            f"{yr['Quiet']:,} | {yr['Minor']:,} | {yr['Moderate']:,} | {yr['Severe']:,} |"
        )
    lines.append("")

    lines.append("### Verifikasi Badai Geomagnetik Ekstrem G5 Mei 2024 (10–12 Mei 2024)")
    lines.append("")
    peak = dst_stats["may24_peak"]
    if peak is not None:
        lines.append(
            f"- **Puncak Minimum Dst (10–12 Mei 2024):** `{int(peak['dst'])} nT` pada `{peak['timestamp_utc'].isoformat()}`\n"
            f"- **Parameter Konkuren pada Jam Puncak:** `bz_gsm = {_format_scalar(peak['bz_gsm'], '.1f')} nT`, "
            f"`vsw = {_format_scalar(peak['vsw'], '.0f')} km/s`, `kp_10 = {int(peak['kp_10'])}`, "
            f"`pdyn = {_format_scalar(peak['pdyn'], '.2f')} nPa`, `ey = {_format_scalar(peak['ey'], '.2f')} mV/m`, "
            f"`ae = {int(peak['ae'])} nT`"
        )
        lines.append("")
        lines.append("Top 5 jam terdalam selama badai 10–12 Mei 2024:")
        lines.append("")
        lines.append("| Timestamp (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `pdyn` (nPa) | `ey` (mV/m) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for _, row in dst_stats["may24_top_hours"].iterrows():
            lines.append(
                f"| `{row['timestamp_utc'].isoformat()}` | {int(row['dst'])} | {_format_scalar(row['bz_gsm'], '.1f')} | "
                f"{_format_scalar(row['vsw'], '.0f')} | {int(row['kp_10'])} | {_format_scalar(row['pdyn'], '.2f')} | "
                f"{_format_scalar(row['ey'], '.2f')} |"
            )
    else:
        lines.append("- Tidak ada data valid pada rentang 10–12 Mei 2024.")
    lines.append("")

    lines.append("### Top 5 Jam dengan Nilai Dst Negatif Paling Ekstrem (2015–2025)")
    lines.append("")
    lines.append("| Peringkat | Timestamp (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `ae` (nT) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for rank, (_, row) in enumerate(dst_stats["top5_hourly"].iterrows(), start=1):
        lines.append(
            f"| {rank} | `{row['timestamp_utc'].isoformat()}` | {int(row['dst'])} | "
            f"{_format_scalar(row['bz_gsm'], '.1f')} | {_format_scalar(row['vsw'], '.0f')} | "
            f"{int(row['kp_10'])} | {int(row['ae'])} |"
        )
    lines.append("")

    lines.append("### Top 5 Peristiwa Badai Terpisah (Jarak Antar-Puncak > 48 Jam)")
    lines.append("")
    lines.append("| Peringkat | Timestamp Puncak (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `ae` (nT) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for rank, (_, row) in enumerate(dst_stats["top5_distinct"].iterrows(), start=1):
        lines.append(
            f"| {rank} | `{row['timestamp_utc'].isoformat()}` | {int(row['dst'])} | "
            f"{_format_scalar(row['bz_gsm'], '.1f')} | {_format_scalar(row['vsw'], '.0f')} | "
            f"{int(row['kp_10'])} | {int(row['ae'])} |"
        )
    lines.append("")

    report_text = "\n".join(lines)
    audit_path.write_text(report_text, encoding="utf-8")
    return report_text


def main() -> int:
    """Run the full OMNI2 fetch, raw parse, export, and audit pipeline."""
    dirs = ensure_directories()
    raw_dir = dirs["raw_dir"]
    interim_dir = dirs["interim_dir"]

    download_statuses = fetch_omni2_raw(raw_dir, YEARS)
    expected_ncols = parse_expected_col_count(raw_dir / "omni2.text")
    print(f"[OK]   Verified omni2.text schema: {expected_ncols} columns per row.")

    df, parse_meta = load_and_parse_omni2_files(raw_dir, YEARS, expected_ncols)

    parquet_path = interim_dir / PARQUET_FILENAME
    csv_path = interim_dir / CSV_FILENAME
    audit_path = interim_dir / AUDIT_FILENAME

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    fill_stats_df = compute_fill_value_stats(df, YEARS)
    dst_stats = compute_dst_distribution(df, YEARS)

    generate_audit_report(
        audit_path=audit_path,
        parse_meta=parse_meta,
        download_statuses=download_statuses,
        fill_stats_df=fill_stats_df,
        dst_stats=dst_stats,
        years=YEARS,
        output_files={"Parquet": parquet_path, "CSV": csv_path},
    )

    print(
        f"[OK]   Saved {len(df):,} rows x {df.shape[1]} cols "
        f"({parse_meta['min_timestamp'].isoformat()} .. {parse_meta['max_timestamp'].isoformat()})"
    )
    print(f"[OK]   Parquet: {parquet_path.as_posix()} ({parquet_path.stat().st_size:,} bytes)")
    print(f"[OK]   CSV:     {csv_path.as_posix()} ({csv_path.stat().st_size:,} bytes)")
    print(f"[OK]   Audit:   {audit_path.as_posix()} ({audit_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
