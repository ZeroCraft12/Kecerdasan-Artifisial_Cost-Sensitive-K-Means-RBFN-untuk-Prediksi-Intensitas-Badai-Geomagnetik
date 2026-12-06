# Audit Data Mentah NASA OMNI2 (2015–2025)

Laporan ini dihasilkan secara otomatis oleh `scripts/fetch_and_parse_omni2.py` dari data mentah resmi NASA SPDF (`omni2.text` dan `omni2_2015.dat`–`omni2_2025.dat`) tanpa penggantian *fill value* ke `NaN`, tanpa imputasi, tanpa *scaling*, dan tanpa fitur *lag*.

## (a) Rentang Tanggal & Kelengkapan Baris

- **Timestamp Minimum (UTC):** `2015-01-01T00:00:00+00:00`
- **Timestamp Maksimum (UTC):** `2025-12-31T23:00:00+00:00`
- **Total Baris Dataset Final:** `96,432` baris
- **Jumlah Kolom per Baris (File `.dat` Mentah):** `55` kolom (terverifikasi terhadap `omni2.text`)
- **Jumlah Kolom Dataset Interim:** `22` kolom (`timestamp_utc` + `21` variabel terpilih)
- **Duplikat `timestamp_utc` Ditemukan/Dihapus:** `0`
- **Output Parquet:** `C:/Zero's Project/KA_UAS/data/interim/omni2_raw_2015_2025.parquet` (`3,117,548` bytes)
- **Output CSV:** `C:/Zero's Project/KA_UAS/data/interim/omni2_raw_2015_2025.csv` (`11,583,441` bytes)

### Kelengkapan Baris per Tahun (2015–2025)

| Tahun | Nama File | Status Unduhan | Status Parsing | Baris Aktual | Jam Diharapkan | Kelengkapan (%) |
|---:|---|---|---|---:|---:|---:|
| 2015 | `omni2_2015.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |
| 2016 | `omni2_2016.dat` | skipped_existing (2881152 bytes) | loaded | 8,784 | 8,784 | 100.00% |
| 2017 | `omni2_2017.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |
| 2018 | `omni2_2018.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |
| 2019 | `omni2_2019.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |
| 2020 | `omni2_2020.dat` | skipped_existing (2881152 bytes) | loaded | 8,784 | 8,784 | 100.00% |
| 2021 | `omni2_2021.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |
| 2022 | `omni2_2022.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |
| 2023 | `omni2_2023.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |
| 2024 | `omni2_2024.dat` | skipped_existing (2881152 bytes) | loaded | 8,784 | 8,784 | 100.00% |
| 2025 | `omni2_2025.dat` | skipped_existing (2873280 bytes) | loaded | 8,760 | 8,760 | 100.00% |

## (b) Spesifikasi Kolom Terpilih

Kolom ke-0 pada dataset tersimpan adalah `timestamp_utc` (UTC-aware `datetime64[ns, UTC]`), yang dibentuk dari `year`, `doy` (1-based), dan `hour` (0–23 UTC). Berikut 21 variabel mentah terpilih berdasarkan `data/raw/omni2.text`:

| # | `snake_case` | Label Resmi `omni2.text` | Indeks 1-based | Indeks 0-based | Format / Dtype | Satuan | Kode Fill Value |
|---:|---|---|---:|---:|---|---|---|
| 1 | `year` | `Year` | 1 | 0 | `I4` / `int64` | year | `None` |
| 2 | `doy` | `Decimal Day` | 2 | 1 | `I4` / `int64` | day (Jan 1 = 1) | `None` |
| 3 | `hour` | `Hour` | 3 | 2 | `I3` / `int64` | hour (0-23 UTC) | `None` |
| 4 | `b_scalar` | `Field Magnitude Average \|B\|` | 9 | 8 | `F6.1` / `float64` | nT | `999.9` |
| 5 | `bx_gse_gsm` | `Bx GSE, GSM` | 13 | 12 | `F6.1` / `float64` | nT | `999.9` |
| 6 | `by_gsm` | `By GSM` | 16 | 15 | `F6.1` / `float64` | nT | `999.9` |
| 7 | `bz_gsm` | `Bz GSM` | 17 | 16 | `F6.1` / `float64` | nT | `999.9` |
| 8 | `sigma_b_scalar` | `sigma\|B\|` | 18 | 17 | `F6.1` / `float64` | nT | `999.9` |
| 9 | `sigma_bz` | `sigma Bz` | 22 | 21 | `F6.1` / `float64` | nT | `999.9` |
| 10 | `proton_temp` | `Proton temperature` | 23 | 22 | `F9.0` / `float64` | Degrees, K | `9999999.` |
| 11 | `proton_density` | `Proton Density` | 24 | 23 | `F6.1` / `float64` | N/cm^3 | `999.9` |
| 12 | `vsw` | `Plasma (Flow) speed` | 25 | 24 | `F6.0` / `float64` | km/s | `9999.` |
| 13 | `pdyn` | `Flow Pressure` | 29 | 28 | `F6.2` / `float64` | nPa | `99.99` |
| 14 | `ey` | `Electric field` | 36 | 35 | `F7.2` / `float64` | mV/m | `999.99` |
| 15 | `plasma_beta` | `Plasma beta` | 37 | 36 | `F7.2` / `float64` | dimensionless | `999.99` |
| 16 | `alfven_mach` | `Alfven mach number` | 38 | 37 | `F6.1` / `float64` | dimensionless | `999.9` |
| 17 | `kp_10` | `Kp` | 39 | 38 | `I3` / `int64` | Kp*10 (e.g. 3+ = 33, 9o = 90) | `99` |
| 18 | `sunspot_r` | `R` | 40 | 39 | `I4` / `int64` | count (new version 2) | `999` |
| 19 | `dst` | `DST Index` | 41 | 40 | `I6` / `int64` | nT | `99999` |
| 20 | `ae` | `AE-index` | 42 | 41 | `I5` / `int64` | nT | `9999` |
| 21 | `f10_7` | `f10.7_index` | 51 | 50 | `F6.1` / `float64` | sfu (10^-22 W m^-2 Hz^-1) | `999.9` |

## (c) Persentase Fill Values (Missing Sensor) per Kolom per Tahun

Persentase dihitung pada data mentah tanpa mutasi DataFrame (menggunakan kesetaraan eksak untuk `int64` dan `np.isclose(..., rtol=0.0, atol=1e-6)` untuk `float64`).

| Kolom | Fill Code | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Total 2015–2025 (%) | Total Fill Rows |
|---|---| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |---:|---:|
| `year` | `None` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| `doy` | `None` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| `hour` | `None` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| `b_scalar` | `999.9` | 0.00% | 0.01% | 0.07% | 0.00% | 0.00% | 0.00% | 2.48% | 0.00% | 0.55% | 0.36% | 0.55% | 0.37% | 352 |
| `bx_gse_gsm` | `999.9` | 0.00% | 0.01% | 0.07% | 0.00% | 0.00% | 0.00% | 2.48% | 0.00% | 0.55% | 0.36% | 0.55% | 0.37% | 352 |
| `by_gsm` | `999.9` | 0.00% | 0.01% | 0.37% | 0.00% | 0.00% | 0.00% | 2.48% | 0.00% | 0.55% | 0.36% | 0.55% | 0.39% | 378 |
| `bz_gsm` | `999.9` | 0.00% | 0.01% | 0.37% | 0.00% | 0.00% | 0.00% | 2.48% | 0.00% | 0.55% | 0.36% | 0.55% | 0.39% | 378 |
| `sigma_b_scalar` | `999.9` | 0.00% | 0.01% | 0.07% | 0.00% | 0.00% | 0.00% | 2.48% | 0.00% | 0.55% | 0.36% | 0.55% | 0.37% | 352 |
| `sigma_bz` | `999.9` | 0.00% | 0.01% | 0.07% | 0.00% | 0.00% | 0.00% | 2.48% | 0.00% | 0.55% | 0.36% | 0.55% | 0.37% | 352 |
| `proton_temp` | `9999999.` | 0.08% | 0.05% | 0.14% | 0.00% | 0.03% | 0.02% | 2.42% | 0.46% | 2.28% | 2.40% | 0.76% | 0.79% | 758 |
| `proton_density` | `999.9` | 0.34% | 0.26% | 0.11% | 0.02% | 0.63% | 0.06% | 2.68% | 0.42% | 2.18% | 2.31% | 0.70% | 0.88% | 852 |
| `vsw` | `9999.` | 0.00% | 0.00% | 0.07% | 0.00% | 0.00% | 0.01% | 2.42% | 0.42% | 2.18% | 2.31% | 0.70% | 0.74% | 711 |
| `pdyn` | `99.99` | 0.39% | 0.26% | 0.11% | 0.07% | 0.63% | 0.06% | 2.68% | 0.42% | 2.18% | 2.31% | 0.70% | 0.89% | 860 |
| `ey` | `999.99` | 0.00% | 0.00% | 0.37% | 0.00% | 0.00% | 0.01% | 2.76% | 0.42% | 2.36% | 2.44% | 0.83% | 0.84% | 806 |
| `plasma_beta` | `999.99` | 0.45% | 0.31% | 0.18% | 0.07% | 0.65% | 0.07% | 3.03% | 0.46% | 2.47% | 2.53% | 0.90% | 1.01% | 973 |
| `alfven_mach` | `999.9` | 0.39% | 0.26% | 0.11% | 0.07% | 0.63% | 0.06% | 3.03% | 0.42% | 2.36% | 2.44% | 0.83% | 0.96% | 929 |
| `kp_10` | `99` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| `sunspot_r` | `999` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| `dst` | `99999` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| `ae` | `9999` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 |
| `f10_7` | `999.9` | 0.27% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.27% | 0.00% | 0.00% | 0.00% | 0.00% | 0.05% | 48 |

## (d) Distribusi Awal Kelas Dst & Verifikasi Peristiwa Ekstrem

- **Total Baris Dataset:** `96,432`
- **Baris Dst Valid (`dst != 99999`):** `96,432` (`100.00%`)
- **Baris Dst Fill Value (`dst == 99999`):** `0` (`0.00%`)

### Distribusi Kelas Dst (Baris Valid Non-Fill)

| Kelas | Ambang Batas Dst | Jumlah Jam | % dari Dst Valid | % dari Total Baris |
|---|---|---:|---:|---:|
| Quiet | `Dst > -30 nT` | 85,725 | 88.90% | 88.90% |
| Minor | `-50 < Dst <= -30 nT` | 7,619 | 7.90% | 7.90% |
| Moderate | `-100 < Dst <= -50 nT` | 2,694 | 2.79% | 2.79% |
| Severe | `Dst <= -100 nT` | 394 | 0.41% | 0.41% |

### Distribusi Kelas Dst per Tahun

| Tahun | Total | Valid Dst | Fill Dst | Quiet | Minor | Moderate | Severe |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 8,760 | 8,760 | 0 | 6,687 | 1,363 | 631 | 79 |
| 2016 | 8,784 | 8,784 | 0 | 7,699 | 848 | 227 | 10 |
| 2017 | 8,760 | 8,760 | 0 | 7,650 | 884 | 201 | 25 |
| 2018 | 8,760 | 8,760 | 0 | 8,303 | 371 | 76 | 10 |
| 2019 | 8,760 | 8,760 | 0 | 8,426 | 307 | 27 | 0 |
| 2020 | 8,784 | 8,784 | 0 | 8,520 | 241 | 23 | 0 |
| 2021 | 8,760 | 8,760 | 0 | 8,381 | 325 | 52 | 2 |
| 2022 | 8,760 | 8,760 | 0 | 7,937 | 655 | 168 | 0 |
| 2023 | 8,760 | 8,760 | 0 | 7,457 | 897 | 342 | 64 |
| 2024 | 8,784 | 8,784 | 0 | 7,538 | 646 | 466 | 134 |
| 2025 | 8,760 | 8,760 | 0 | 7,127 | 1,082 | 481 | 70 |

### Verifikasi Badai Geomagnetik Ekstrem G5 Mei 2024 (10–12 Mei 2024)

- **Puncak Minimum Dst (10–12 Mei 2024):** `-406 nT` pada `2024-05-11T02:00:00+00:00`
- **Parameter Konkuren pada Jam Puncak:** `bz_gsm = -20.5 nT`, `vsw = 738 km/s`, `kp_10 = 90`, `pdyn = 48.76 nPa`, `ey = 15.13 mV/m`, `ae = 1014 nT`

Top 5 jam terdalam selama badai 10–12 Mei 2024:

| Timestamp (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `pdyn` (nPa) | `ey` (mV/m) |
|---|---:|---:|---:|---:|---:|---:|
| `2024-05-11T02:00:00+00:00` | -406 | -20.5 | 738 | 90 | 48.76 | 15.13 |
| `2024-05-11T03:00:00+00:00` | -395 | -22.8 | 748 | 83 | 23.68 | 17.05 |
| `2024-05-11T01:00:00+00:00` | -390 | -34.0 | 732 | 90 | 33.37 | 24.89 |
| `2024-05-11T04:00:00+00:00` | -389 | -18.9 | 704 | 83 | 10.40 | 13.31 |
| `2024-05-11T07:00:00+00:00` | -374 | -18.0 | 689 | 83 | 42.57 | 12.40 |

### Top 5 Jam dengan Nilai Dst Negatif Paling Ekstrem (2015–2025)

| Peringkat | Timestamp (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `ae` (nT) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `2024-05-11T02:00:00+00:00` | -406 | -20.5 | 738 | 90 | 1014 |
| 2 | `2024-05-11T03:00:00+00:00` | -395 | -22.8 | 748 | 83 | 717 |
| 3 | `2024-05-11T01:00:00+00:00` | -390 | -34.0 | 732 | 90 | 926 |
| 4 | `2024-05-11T04:00:00+00:00` | -389 | -18.9 | 704 | 83 | 845 |
| 5 | `2024-05-11T07:00:00+00:00` | -374 | -18.0 | 689 | 83 | 1515 |

### Top 5 Peristiwa Badai Terpisah (Jarak Antar-Puncak > 48 Jam)

| Peringkat | Timestamp Puncak (UTC) | `dst` (nT) | `bz_gsm` (nT) | `vsw` (km/s) | `kp_10` | `ae` (nT) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `2024-05-11T02:00:00+00:00` | -406 | -20.5 | 738 | 90 | 1014 |
| 2 | `2024-10-11T01:00:00+00:00` | -333 | -27.6 | 684 | 83 | 742 |
| 3 | `2015-03-17T22:00:00+00:00` | -234 | -16.5 | 558 | 77 | 457 |
| 4 | `2025-11-12T04:00:00+00:00` | -217 | -5.4 | 793 | 87 | 417 |
| 5 | `2023-04-24T05:00:00+00:00` | -213 | -26.6 | 559 | 80 | 875 |
