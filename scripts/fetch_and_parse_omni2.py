"""Unduh, urai, dan audit data mentah NASA SPDF OMNI2 per jam (2015-2025).

Berkas ini mengunduh `omni2.text` dan `omni2_YYYY.dat` secara idempoten dari NASA SPDF,
mengambil 21 kolom angin surya / IMF / geomagnetik terverifikasi tanpa mengubah kode
nilai cacat asli NASA, mengekspor dataset interim (Parquet dan CSV), lalu menulis laporan
audit markdown terstruktur. Nama kolom fisik dan nama berkas tetap dipertahankan agar
kompatibel dengan modul persiapan data dan laporan proyek.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests

URL_DASAR = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/"
TAHUN = list(range(2015, 2026))
NAMA_BERKAS_PARQUET = "omni2_raw_2015_2025.parquet"
NAMA_BERKAS_CSV = "omni2_raw_2015_2025.csv"
NAMA_BERKAS_AUDIT = "raw_data_audit.md"


@dataclass(frozen=True)
class SpesifikasiKolom:
    """Spesifikasi kolom terverifikasi dari berkas `omni2.text` NASA OMNI2."""

    nama: str
    label_resmi: str
    indeks_1: int
    indeks_0: int
    format_fortran: str
    tipe_data: str
    satuan: str
    nilai_cacat: int | float | None
    teks_kode_cacat: str


# Terverifikasi terhadap data/raw/omni2.text (WORD 1..55).
SPESIFIKASI_KOLOM: tuple[SpesifikasiKolom, ...] = (
    SpesifikasiKolom("year", "Year", 1, 0, "I4", "int64", "year", None, "None"),
    SpesifikasiKolom("doy", "Decimal Day", 2, 1, "I4", "int64", "day (Jan 1 = 1)", None, "None"),
    SpesifikasiKolom("hour", "Hour", 3, 2, "I3", "int64", "hour (0-23 UTC)", None, "None"),
    SpesifikasiKolom("b_scalar", "Field Magnitude Average |B|", 9, 8, "F6.1", "float64", "nT", 999.9, "999.9"),
    SpesifikasiKolom("bx_gse_gsm", "Bx GSE, GSM", 13, 12, "F6.1", "float64", "nT", 999.9, "999.9"),
    SpesifikasiKolom("by_gsm", "By GSM", 16, 15, "F6.1", "float64", "nT", 999.9, "999.9"),
    SpesifikasiKolom("bz_gsm", "Bz GSM", 17, 16, "F6.1", "float64", "nT", 999.9, "999.9"),
    SpesifikasiKolom("sigma_b_scalar", "sigma|B|", 18, 17, "F6.1", "float64", "nT", 999.9, "999.9"),
    SpesifikasiKolom("sigma_bz", "sigma Bz", 22, 21, "F6.1", "float64", "nT", 999.9, "999.9"),
    SpesifikasiKolom("proton_temp", "Proton temperature", 23, 22, "F9.0", "float64", "Degrees, K", 9999999.0, "9999999."),
    SpesifikasiKolom("proton_density", "Proton Density", 24, 23, "F6.1", "float64", "N/cm^3", 999.9, "999.9"),
    SpesifikasiKolom("vsw", "Plasma (Flow) speed", 25, 24, "F6.0", "float64", "km/s", 9999.0, "9999."),
    SpesifikasiKolom("pdyn", "Flow Pressure", 29, 28, "F6.2", "float64", "nPa", 99.99, "99.99"),
    SpesifikasiKolom("ey", "Electric field", 36, 35, "F7.2", "float64", "mV/m", 999.99, "999.99"),
    SpesifikasiKolom("plasma_beta", "Plasma beta", 37, 36, "F7.2", "float64", "dimensionless", 999.99, "999.99"),
    SpesifikasiKolom("alfven_mach", "Alfven mach number", 38, 37, "F6.1", "float64", "dimensionless", 999.9, "999.9"),
    SpesifikasiKolom("kp_10", "Kp", 39, 38, "I3", "int64", "Kp*10 (e.g. 3+ = 33, 9o = 90)", 99, "99"),
    SpesifikasiKolom("sunspot_r", "R", 40, 39, "I4", "int64", "count (new version 2)", 999, "999"),
    SpesifikasiKolom("dst", "DST Index", 41, 40, "I6", "int64", "nT", 99999, "99999"),
    SpesifikasiKolom("ae", "AE-index", 42, 41, "I5", "int64", "nT", 9999, "9999"),
    SpesifikasiKolom("f10_7", "f10.7_index", 51, 50, "F6.1", "float64", "sfu (10^-22 W m^-2 Hz^-1)", 999.9, "999.9"),
)

NILAI_CACAT_DST = 99999
URUTAN_KELAS_DST = ("Quiet", "Minor", "Moderate", "Severe")


def pastikan_direktori(base_dir: Path | None = None) -> dict[str, Path]:
    """Buat direktori kerja yang diperlukan bila belum ada."""
    akar = Path(__file__).resolve().parent.parent if base_dir is None else Path(base_dir)
    paths = {
        "root": akar,
        "raw_dir": akar / "data" / "raw",
        "interim_dir": akar / "data" / "interim",
        "scripts_dir": akar / "scripts",
    }
    for kunci in ("raw_dir", "interim_dir", "scripts_dir"):
        paths[kunci].mkdir(parents=True, exist_ok=True)
    return paths


def unduh_berkas(url: str, path_tujuan: Path, timeout: int = 60) -> tuple[bool, str]:
    """Unduh berkas secara idempoten; lewati jika tujuan sudah ada dan berukuran > 0."""
    if path_tujuan.exists() and path_tujuan.stat().st_size > 0:
        ukuran = path_tujuan.stat().st_size
        print(f"[SKIP] {path_tujuan.as_posix()} sudah ada ({ukuran:,} byte)")
        return True, f"skipped_existing ({ukuran} bytes)"

    path_sementara = path_tujuan.with_suffix(path_tujuan.suffix + ".part")
    try:
        respons = requests.get(url, timeout=timeout)
        respons.raise_for_status()
        if not respons.content:
            print(f"[WARN] Respons kosong dari {url}; penulisan dilewati.")
            return False, "failed_empty_body"
        path_sementara.write_bytes(respons.content)
        path_sementara.replace(path_tujuan)
        ukuran = path_tujuan.stat().st_size
        print(f"[OK]   Berhasil mengunduh {path_tujuan.as_posix()} ({ukuran:,} byte)")
        return True, f"downloaded ({ukuran} bytes)"
    except (requests.RequestException, OSError) as exc:
        if path_sementara.exists():
            path_sementara.unlink(missing_ok=True)
        print(f"[WARN] Tidak dapat mengunduh {url}: {exc}")
        return False, f"warning_failed ({exc})"


def ambil_omni2_mentah(direktori_mentah: Path, tahun: Sequence[int] = TAHUN) -> dict[str, str]:
    """Unduh `omni2.text` dan berkas tahunan `omni2_YYYY.dat` secara idempoten."""
    status: dict[str, str] = {}
    ok_dok, status_dok = unduh_berkas(f"{URL_DASAR}omni2.text", direktori_mentah / "omni2.text")
    status["omni2.text"] = status_dok
    if not ok_dok:
        print("[WARN] omni2.text tidak tersedia; lanjut hanya jika salinan lokal ada.")

    for th in tahun:
        nama_berkas = f"omni2_{th}.dat"
        _, status_berkas = unduh_berkas(f"{URL_DASAR}{nama_berkas}", direktori_mentah / nama_berkas)
        status[nama_berkas] = status_berkas
    return status


def urai_jumlah_kolom_diharapkan(path_spesifikasi: Path) -> int:
    """Urai jumlah WORD OMNI2_YYYY.DAT dari omni2.text dan verifikasi indeks kolom terpilih."""
    if not path_spesifikasi.exists() or path_spesifikasi.stat().st_size == 0:
        raise FileNotFoundError(f"Spesifikasi format OMNI2 wajib tidak ditemukan atau kosong: {path_spesifikasi}")

    teks = path_spesifikasi.read_text(encoding="utf-8", errors="replace")
    penanda_awal = "OMNI2_YYYY.DAT FORMAT DESCRIPTION"
    penanda_akhir = "OMNI_MYYYY.DAT FORMAT DESCRIPTION"
    indeks_awal = teks.find(penanda_awal)
    indeks_akhir = teks.find(penanda_akhir)
    if indeks_awal == -1:
        raise ValueError(f"Bagian '{penanda_awal}' tidak ditemukan pada {path_spesifikasi}")
    bagian = teks[indeks_awal : indeks_akhir if indeks_akhir != -1 else len(teks)]

    indeks_komentar = bagian.find("C O M M E N T S")
    if indeks_komentar != -1:
        bagian = bagian[:indeks_komentar]

    baris_word: dict[int, str] = {}
    pola = re.compile(r"^\s*(\d+)\s+[IF]\d+(?:[.\s]\d+)?\s+(.*)$")
    for baris in bagian.splitlines():
        cocok = pola.match(baris)
        if cocok:
            nomor_word = int(cocok.group(1))
            baris_word[nomor_word] = baris

    if not baris_word:
        raise ValueError(f"Tidak ada definisi format WORD yang terurai dari {path_spesifikasi}")

    jumlah_kolom = max(baris_word)
    if sorted(baris_word) != list(range(1, jumlah_kolom + 1)):
        raise ValueError(f"Indeks WORD tidak berurutan pada {path_spesifikasi}: {sorted(baris_word)}")

    for spec in SPESIFIKASI_KOLOM:
        baris = baris_word.get(spec.indeks_1)
        if baris is None:
            raise ValueError(f"WORD {spec.indeks_1} ({spec.nama}) tidak ada pada {path_spesifikasi}")
        if spec.nilai_cacat is not None and spec.teks_kode_cacat not in baris:
            raise ValueError(
                f"Kode nilai cacat tidak cocok untuk {spec.nama} (WORD {spec.indeks_1}): "
                f"diharapkan '{spec.teks_kode_cacat}' pada baris '{baris.strip()}'"
            )

    return jumlah_kolom


def _tahun_kabisat(tahun: int) -> bool:
    """True bila tahun adalah tahun kabisat (366 hari)."""
    return tahun % 4 == 0 and (tahun % 100 != 0 or tahun % 400 == 0)


def _mask_nilai_cacat(deret: pd.Series, spec: SpesifikasiKolom) -> pd.Series:
    """Kembalikan mask boolean baris nilai cacat tanpa mengubah deret asli."""
    if spec.nilai_cacat is None:
        return pd.Series(False, index=deret.index)
    if spec.tipe_data == "int64":
        return deret == int(spec.nilai_cacat)
    return pd.Series(
        np.isclose(deret.to_numpy(dtype=np.float64), float(spec.nilai_cacat), rtol=0.0, atol=1e-6),
        index=deret.index,
    )


def muat_dan_urai_berkas_omni2(
    direktori_mentah: Path,
    tahun: Sequence[int],
    jumlah_kolom_diharapkan: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Muat semua berkas omni2_YYYY.dat yang tersedia, verifikasi skema, dan bentuk timestamp UTC."""
    frame_tahunan: list[pd.DataFrame] = []
    meta_per_tahun: list[dict[str, Any]] = []
    indeks_terpilih = [spec.indeks_0 for spec in SPESIFIKASI_KOLOM]
    nama_terpilih = [spec.nama for spec in SPESIFIKASI_KOLOM]

    for th in tahun:
        nama_berkas = f"omni2_{th}.dat"
        path_berkas = direktori_mentah / nama_berkas
        jam_diharapkan = 8784 if _tahun_kabisat(th) else 8760

        if not path_berkas.exists() or path_berkas.stat().st_size == 0:
            print(f"[WARN] Berkas hilang atau kosong dilewati: {path_berkas.as_posix()}")
            meta_per_tahun.append(
                {
                    "year": th,
                    "filename": nama_berkas,
                    "status": "missing_or_empty",
                    "raw_rows": 0,
                    "expected_hours": jam_diharapkan,
                }
            )
            continue

        df_mentah = pd.read_csv(path_berkas, sep=r"\s+", header=None)
        if df_mentah.shape[1] != jumlah_kolom_diharapkan:
            raise ValueError(
                f"Jumlah kolom tidak cocok pada {nama_berkas}: ditemukan {df_mentah.shape[1]}, "
                f"diharapkan {jumlah_kolom_diharapkan} menurut omni2.text"
            )

        df_sub = df_mentah.iloc[:, indeks_terpilih].copy()
        df_sub.columns = nama_terpilih
        for spec in SPESIFIKASI_KOLOM:
            df_sub[spec.nama] = df_sub[spec.nama].astype(spec.tipe_data)

        frame_tahunan.append(df_sub)
        meta_per_tahun.append(
            {
                "year": th,
                "filename": nama_berkas,
                "status": "loaded",
                "raw_rows": len(df_sub),
                "expected_hours": jam_diharapkan,
            }
        )

    if not frame_tahunan:
        raise RuntimeError("Tidak ada berkas omni2_YYYY.dat valid yang dimuat.")

    gabungan = pd.concat(frame_tahunan, ignore_index=True)

    # Bentuk timestamp UTC dari DOY (1-based) dan Hour (0-23).
    teks_doy = gabungan["year"].astype(str) + gabungan["doy"].astype(str).str.zfill(3)
    timestamp_utc = pd.to_datetime(teks_doy, format="%Y%j", utc=True) + pd.to_timedelta(
        gabungan["hour"], unit="h"
    )
    gabungan.insert(0, "timestamp_utc", timestamp_utc)

    gabungan = gabungan.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    jumlah_duplikat = int(gabungan.duplicated(subset=["timestamp_utc"]).sum())
    if jumlah_duplikat > 0:
        print(f"[WARN] Menghapus {jumlah_duplikat} baris timestamp_utc duplikat (menyisakan yang pertama).")
        gabungan = gabungan.drop_duplicates(subset=["timestamp_utc"], keep="first").reset_index(drop=True)
    else:
        print("[OK]   Pemeriksaan timestamp_utc duplikat: 0 duplikat.")

    jumlah_final_per_tahun = gabungan["year"].value_counts().to_dict()
    for entri in meta_per_tahun:
        entri["final_rows"] = int(jumlah_final_per_tahun.get(entri["year"], 0))
        entri["completeness_pct"] = (
            100.0 * entri["final_rows"] / entri["expected_hours"] if entri["expected_hours"] > 0 else 0.0
        )

    meta = {
        "expected_ncols": jumlah_kolom_diharapkan,
        "per_year": meta_per_tahun,
        "duplicate_count": jumlah_duplikat,
        "total_rows": len(gabungan),
        "min_timestamp": gabungan["timestamp_utc"].min(),
        "max_timestamp": gabungan["timestamp_utc"].max(),
    }
    return gabungan, meta


def hitung_statistik_nilai_cacat(df: pd.DataFrame, tahun: Sequence[int]) -> pd.DataFrame:
    """Hitung persentase nilai cacat per kolom dan per tahun tanpa mengubah df."""
    baris: list[dict[str, Any]] = []
    mask_tahun = {th: (df["year"] == th) for th in tahun}
    total_baris = len(df)

    for spec in SPESIFIKASI_KOLOM:
        mask_semua = _mask_nilai_cacat(df[spec.nama], spec)
        total_cacat = int(mask_semua.sum())
        catatan: dict[str, Any] = {
            "column": spec.nama,
            "fill_code": spec.teks_kode_cacat,
            "total_fill_count": total_cacat,
            "total_fill_pct": (100.0 * total_cacat / total_baris) if total_baris > 0 else 0.0,
        }
        for th in tahun:
            mask_tahun_ini = mask_tahun[th]
            total_tahun = int(mask_tahun_ini.sum())
            if total_tahun == 0:
                catatan[str(th)] = float("nan")
            else:
                cacat_tahun = int((mask_semua & mask_tahun_ini).sum())
                catatan[str(th)] = 100.0 * cacat_tahun / total_tahun
        baris.append(catatan)

    return pd.DataFrame(baris)


def _klasifikasi_deret_dst(dst: pd.Series) -> pd.Series:
    """Beri label kelas keparahan Dst pada deret (baris valid; nilai cacat berlabel 'Fill')."""
    kondisi = [
        dst == NILAI_CACAT_DST,
        dst > -30,
        (dst > -50) & (dst <= -30),
        (dst > -100) & (dst <= -50),
        dst <= -100,
    ]
    pilihan = ["Fill", "Quiet", "Minor", "Moderate", "Severe"]
    return pd.Series(np.select(kondisi, pilihan, default="Unknown"), index=dst.index)


def _ambil_puncak_badai_terpisah(df_valid: pd.DataFrame, top_n: int = 5, window_hours: int = 48) -> pd.DataFrame:
    """Pilih top_n puncak Dst paling negatif yang berjarak minimal window_hours."""
    df_urut = df_valid.sort_values(["dst", "timestamp_utc"], ascending=[True, True])
    indeks_terpilih: list[int] = []
    waktu_terpilih: list[pd.Timestamp] = []

    for idx, baris in df_urut.iterrows():
        ts = baris["timestamp_utc"]
        if all(abs((ts - ts_sebelum).total_seconds()) > window_hours * 3600 for ts_sebelum in waktu_terpilih):
            indeks_terpilih.append(idx)
            waktu_terpilih.append(ts)
            if len(indeks_terpilih) >= top_n:
                break

    return df_valid.loc[indeks_terpilih].copy()


def hitung_distribusi_dst(df: pd.DataFrame, tahun: Sequence[int]) -> dict[str, Any]:
    """Hitung distribusi kelas Dst, jumlah badai per tahun, dan verifikasi peristiwa ekstrem."""
    kelas_dst = _klasifikasi_deret_dst(df["dst"])
    total_baris = len(df)
    mask_cacat = kelas_dst == "Fill"
    mask_valid = ~mask_cacat
    jumlah_cacat = int(mask_cacat.sum())
    jumlah_valid = int(mask_valid.sum())

    kelas_keseluruhan = []
    for nama_kelas in URUTAN_KELAS_DST:
        jumlah = int((kelas_dst == nama_kelas).sum())
        persen_valid = 100.0 * jumlah / jumlah_valid if jumlah_valid > 0 else 0.0
        persen_total = 100.0 * jumlah / total_baris if total_baris > 0 else 0.0
        kelas_keseluruhan.append(
            {
                "class": nama_kelas,
                "count": jumlah,
                "pct_valid": persen_valid,
                "pct_total": persen_total,
            }
        )

    baris_per_tahun = []
    for th in tahun:
        mask_tahun = df["year"] == th
        kelas_tahun = kelas_dst[mask_tahun]
        total_tahun = int(mask_tahun.sum())
        cacat_tahun = int((kelas_tahun == "Fill").sum())
        valid_tahun = total_tahun - cacat_tahun
        baris_per_tahun.append(
            {
                "year": th,
                "total": total_tahun,
                "valid": valid_tahun,
                "fill": cacat_tahun,
                "Quiet": int((kelas_tahun == "Quiet").sum()),
                "Minor": int((kelas_tahun == "Minor").sum()),
                "Moderate": int((kelas_tahun == "Moderate").sum()),
                "Severe": int((kelas_tahun == "Severe").sum()),
            }
        )

    df_valid = df.loc[mask_valid].copy()
    mask_mei24 = (
        (df_valid["timestamp_utc"] >= pd.Timestamp("2024-05-10 00:00:00+00:00"))
        & (df_valid["timestamp_utc"] <= pd.Timestamp("2024-05-12 23:59:59+00:00"))
    )
    df_mei24 = df_valid.loc[mask_mei24].sort_values(["dst", "timestamp_utc"], ascending=[True, True])
    puncak_mei24 = df_mei24.iloc[0] if not df_mei24.empty else None
    jam_teratas_mei24 = df_mei24.head(5).copy()

    top5_per_jam = df_valid.sort_values(["dst", "timestamp_utc"], ascending=[True, True]).head(5).copy()
    top5_terpisah = _ambil_puncak_badai_terpisah(df_valid, top_n=5, window_hours=48)

    return {
        "total_rows": total_baris,
        "valid_count": jumlah_valid,
        "fill_count": jumlah_cacat,
        "fill_pct": (100.0 * jumlah_cacat / total_baris) if total_baris > 0 else 0.0,
        "overall_classes": kelas_keseluruhan,
        "per_year": baris_per_tahun,
        "may24_peak": puncak_mei24,
        "may24_top_hours": jam_teratas_mei24,
        "top5_hourly": top5_per_jam,
        "top5_distinct": top5_terpisah,
    }


def _format_skalar(nilai: Any, fmt: str = ".2f") -> str:
    """Format skalar untuk tabel markdown; nilai NaN menjadi 'N/A'."""
    if pd.isna(nilai):
        return "N/A"
    if isinstance(nilai, (int, np.integer)):
        return f"{int(nilai)}"
    return f"{float(nilai):{fmt}}"


def buat_laporan_audit(
    path_audit: Path,
    meta_urai: dict[str, Any],
    status_unduhan: dict[str, str],
    df_statistik_cacat: pd.DataFrame,
    statistik_dst: dict[str, Any],
    tahun: Sequence[int],
    berkas_keluaran: dict[str, Path],
) -> str:
    """Bangun dan tulis raw_data_audit.md berisi bagian (a)-(d)."""
    baris: list[str] = []
    baris.append("# Audit Data Mentah NASA OMNI2 (2015–2025)")
    baris.append("")
    baris.append(
        "Laporan ini dihasilkan secara otomatis oleh `scripts/fetch_and_parse_omni2.py` "
        "dari data mentah resmi NASA SPDF (`omni2.text` dan `omni2_2015.dat`–`omni2_2025.dat`) "
        "tanpa penggantian *fill value* ke `NaN`, tanpa imputasi, tanpa *scaling*, dan tanpa fitur *lag*."
    )
    baris.append("")

    # (a) Rentang Tanggal & Kelengkapan Baris
    baris.append("## (a) Rentang Tanggal & Kelengkapan Baris")
    baris.append("")
    baris.append(f"- **Timestamp Minimum (UTC):** `{meta_urai['min_timestamp'].isoformat()}`")
    baris.append(f"- **Timestamp Maksimum (UTC):** `{meta_urai['max_timestamp'].isoformat()}`")
    baris.append(f"- **Total Baris Dataset Final:** `{meta_urai['total_rows']:,}` baris")
    baris.append(f"- **Jumlah Kolom per Baris (File `.dat` Mentah):** `{meta_urai['expected_ncols']}` kolom (terverifikasi terhadap `omni2.text`)")
    baris.append(f"- **Jumlah Kolom Dataset Interim:** `22` kolom (`timestamp_utc` + `21` variabel terpilih)")
    baris.append(f"- **Duplikat `timestamp_utc` Ditemukan/Dihapus:** `{meta_urai['duplicate_count']}`")
    for label, path in berkas_keluaran.items():
        if path.exists():
            baris.append(f"- **Output {label}:** `{path.as_posix()}` (`{path.stat().st_size:,}` bytes)")
    baris.append("")

    baris.append("### Kelengkapan Baris per Tahun (2015–2025)")
    baris.append("")
    baris.append("| Tahun | Nama File | Status Unduhan | Status Parsing | Baris Aktual | Jam Diharapkan | Kelengkapan (%) |")
    baris.append("|---:|---|---|---|---:|---:|---:|")
    for entri in meta_urai["per_year"]:
        status_dl = status_unduhan.get(entri["filename"], "N/A")
        baris.append(
            f"| {entri['year']} | `{entri['filename']}` | {status_dl} | {entri['status']} "
            f"| {entri['final_rows']:,} | {entri['expected_hours']:,} | {entri['completeness_pct']:.2f}% |"
        )
    baris.append("")

    # (b) Spesifikasi Kolom Terpilih
    baris.append("## (b) Spesifikasi Kolom Terpilih")
    baris.append("")
    baris.append(
        "Kolom ke-0 pada dataset tersimpan adalah `timestamp_utc` (UTC-aware `datetime64[ns, UTC]`), "
        "yang dibentuk dari `year`, `doy` (1-based), dan `hour` (0–23 UTC). "
        "Berikut 21 variabel mentah terpilih berdasarkan `data/raw/omni2.text`:"
    )
    baris.append("")
    baris.append("| # | `snake_case` | Label Resmi `omni2.text` | Indeks 1-based | Indeks 0-based | Format / Dtype | Satuan | Kode Fill Value |")
    baris.append("|---:|---|---|---:|---:|---|---|---|")
    for idx, spec in enumerate(SPESIFIKASI_KOLOM, start=1):
        label_aman = spec.label_resmi.replace("|", "\\|")
        baris.append(
            f"| {idx} | `{spec.nama}` | `{label_aman}` | {spec.indeks_1} | {spec.indeks_0} "
            f"| `{spec.format_fortran}` / `{spec.tipe_data}` | {spec.satuan} | `{spec.teks_kode_cacat}` |"
        )
    baris.append("")

    # (c) Persentase Fill Values (Missing Sensor) per Kolom per Tahun
    baris.append("## (c) Persentase Fill Values (Missing Sensor) per Kolom per Tahun")
    baris.append("")
    baris.append(
        "Persentase dihitung pada data mentah tanpa mutasi DataFrame (menggunakan kesetaraan eksak untuk `int64` "
        "dan `np.isclose(..., rtol=0.0, atol=1e-6)` untuk `float64`)."
    )
    baris.append("")
    header_tahun = " | ".join(str(y) for y in tahun)
    rata_tahun = " | ".join("---:" for _ in tahun)
    baris.append(f"| Kolom | Fill Code | {header_tahun} | Total 2015–2025 (%) | Total Fill Rows |")
    baris.append(f"|---|---| {rata_tahun} |---:|---:|")
    for _, record in df_statistik_cacat.iterrows():
        sel_tahun = " | ".join(
            f"{record[str(y)]:.2f}%" if not pd.isna(record[str(y)]) else "N/A" for y in tahun
        )
        baris.append(
            f"| `{record['column']}` | `{record['fill_code']}` | {sel_tahun} | "
            f"{record['total_fill_pct']:.2f}% | {int(record['total_fill_count']):,} |"
        )
    baris.append("")

    # (d) Distribusi Awal Kelas Dst & Verifikasi Peristiwa Ekstrem
    baris.append("## (d) Distribusi Awal Kelas Dst & Verifikasi Peristiwa Ekstrem")
    baris.append("")
    baris.append(
        f"- **Total Baris Dataset:** `{statistik_dst['total_rows']:,}`\n"
        f"- **Baris Dst Valid (`dst != 99999`):** `{statistik_dst['valid_count']:,}` "
        f"(`{100.0 * statistik_dst['valid_count'] / statistik_dst['total_rows']:.2f}%`)\n"
        f"- **Baris Dst Fill Value (`dst == 99999`):** `{statistik_dst['fill_count']:,}` "
        f"(`{statistik_dst['fill_pct']:.2f}%`)"
    )
    baris.append("")
    baris.append("### Distribusi Kelas Dst (Baris Valid Non-Fill)")
    baris.append("")
    baris.append("| Kelas | Ambang Batas Dst | Jumlah Jam | % dari Dst Valid | % dari Total Baris |")
    baris.append("|---|---|---:|---:|---:|")
    ambang = {
        "Quiet": "`Dst > -30 nT`",
        "Minor": "`-50 < Dst <= -30 nT`",
        "Moderate": "`-100 < Dst <= -50 nT`",
        "Severe": "`Dst <= -100 nT`",
    }
    for item in statistik_dst["overall_classes"]:
        nama_kelas = item["class"]
        baris.append(
            f"| {nama_kelas} | {ambang[nama_kelas]} | {item['count']:,} | "
            f"{item['pct_valid']:.2f}% | {item['pct_total']:.2f}% |"
        )
    baris.append("")

    baris.append("### Distribusi Kelas Dst per Tahun")
    baris.append("")
    baris.append("| Tahun | Total | Valid Dst | Fill Dst | Quiet | Minor | Moderate | Severe |")
    baris.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for yr in statistik_dst["per_year"]:
        baris.append(
            f"| {yr['year']} | {yr['total']:,} | {yr['valid']:,} | {yr['fill']:,} | "
            f"{yr['Quiet']:,} | {yr['Minor']:,} | {yr['Moderate']:,} | {yr['Severe']:,} |"
        )
    baris.append("")

    baris.append("### Verifikasi Badai Geomagnetik Ekstrem G5 Mei 2024 (10–12 Mei 2024)")
    baris.append("")
    puncak = statistik_dst["may24_peak"]
    if puncak is not None:
        baris.append(
            f"- **Puncak Minimum Dst (10–12 Mei 2024):** `{int(puncak['dst'])} nT` pada `{puncak['timestamp_utc'].isoformat()}`\n"
            f"- **Parameter Konkuren pada Jam Puncak:** `bz_gsm = {_format_skalar(puncak['bz_gsm'], '.1f')} nT`, "
            f"`vsw = {_format_skalar(puncak['vsw'], '.0f')} km/s`, `kp_10 = {int(puncak['kp_10'])}`, "
            f"`pdyn = {_format_skalar(puncak['pdyn'], '.2f')} nPa`, `ey = {_format_skalar(puncak['ey'], '.2f')} mV/m`, "
            f"`ae = {int(puncak['ae'])} nT`"
        )
        baris.append("")
        baris.append("Top 5 jam terdalam selama badai 10–12 Mei 2024:")
        baris.append("")
        baris.append("| Timestamp (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `pdyn` (nPa) | `ey` (mV/m) |")
        baris.append("|---|---:|---:|---:|---:|---:|---:|")
        for _, record in statistik_dst["may24_top_hours"].iterrows():
            baris.append(
                f"| `{record['timestamp_utc'].isoformat()}` | {int(record['dst'])} | {_format_skalar(record['bz_gsm'], '.1f')} | "
                f"{_format_skalar(record['vsw'], '.0f')} | {int(record['kp_10'])} | {_format_skalar(record['pdyn'], '.2f')} | "
                f"{_format_skalar(record['ey'], '.2f')} |"
            )
    else:
        baris.append("- Tidak ada data valid pada rentang 10–12 Mei 2024.")
    baris.append("")

    baris.append("### Top 5 Jam dengan Nilai Dst Negatif Paling Ekstrem (2015–2025)")
    baris.append("")
    baris.append("| Peringkat | Timestamp (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `ae` (nT) |")
    baris.append("|---:|---|---:|---:|---:|---:|---:|")
    for peringkat, (_, record) in enumerate(statistik_dst["top5_hourly"].iterrows(), start=1):
        baris.append(
            f"| {peringkat} | `{record['timestamp_utc'].isoformat()}` | {int(record['dst'])} | "
            f"{_format_skalar(record['bz_gsm'], '.1f')} | {_format_skalar(record['vsw'], '.0f')} | "
            f"{int(record['kp_10'])} | {int(record['ae'])} |"
        )
    baris.append("")

    baris.append("### Top 5 Peristiwa Badai Terpisah (Jarak Antar-Puncak > 48 Jam)")
    baris.append("")
    baris.append("| Peringkat | Timestamp Puncak (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `ae` (nT) |")
    baris.append("|---:|---|---:|---:|---:|---:|---:|")
    for peringkat, (_, record) in enumerate(statistik_dst["top5_distinct"].iterrows(), start=1):
        baris.append(
            f"| {peringkat} | `{record['timestamp_utc'].isoformat()}` | {int(record['dst'])} | "
            f"{_format_skalar(record['bz_gsm'], '.1f')} | {_format_skalar(record['vsw'], '.0f')} | "
            f"{int(record['kp_10'])} | {int(record['ae'])} |"
        )
    baris.append("")

    teks_laporan = "\n".join(baris)
    path_audit.write_text(teks_laporan, encoding="utf-8")
    return teks_laporan


def utama() -> int:
    """Jalankan seluruh pipeline unduh, urai mentah, ekspor, dan audit OMNI2."""
    direktori = pastikan_direktori()
    direktori_mentah = direktori["raw_dir"]
    direktori_interim = direktori["interim_dir"]

    status_unduhan = ambil_omni2_mentah(direktori_mentah, TAHUN)
    jumlah_kolom = urai_jumlah_kolom_diharapkan(direktori_mentah / "omni2.text")
    print(f"[OK]   Skema omni2.text terverifikasi: {jumlah_kolom} kolom per baris.")

    df, meta_urai = muat_dan_urai_berkas_omni2(direktori_mentah, TAHUN, jumlah_kolom)

    path_parquet = direktori_interim / NAMA_BERKAS_PARQUET
    path_csv = direktori_interim / NAMA_BERKAS_CSV
    path_audit = direktori_interim / NAMA_BERKAS_AUDIT

    df.to_parquet(path_parquet, index=False)
    df.to_csv(path_csv, index=False, encoding="utf-8")

    df_statistik_cacat = hitung_statistik_nilai_cacat(df, TAHUN)
    statistik_dst = hitung_distribusi_dst(df, TAHUN)

    buat_laporan_audit(
        path_audit=path_audit,
        meta_urai=meta_urai,
        status_unduhan=status_unduhan,
        df_statistik_cacat=df_statistik_cacat,
        statistik_dst=statistik_dst,
        tahun=TAHUN,
        berkas_keluaran={"Parquet": path_parquet, "CSV": path_csv},
    )

    print(
        f"[OK]   Menyimpan {len(df):,} baris x {df.shape[1]} kolom "
        f"({meta_urai['min_timestamp'].isoformat()} .. {meta_urai['max_timestamp'].isoformat()})"
    )
    print(f"[OK]   Parquet: {path_parquet.as_posix()} ({path_parquet.stat().st_size:,} bytes)")
    print(f"[OK]   CSV:     {path_csv.as_posix()} ({path_csv.stat().st_size:,} bytes)")
    print(f"[OK]   Audit:   {path_audit.as_posix()} ({path_audit.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(utama())
