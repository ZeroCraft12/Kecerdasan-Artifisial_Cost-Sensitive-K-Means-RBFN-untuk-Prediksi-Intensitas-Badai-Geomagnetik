# Prediksi Badai Geomagnetik Menggunakan Linear Regression dan Random Forest Regressor Berbasis Fitur Lag Solar Wind

Project Akhir Mata Kuliah **Kecerdasan Artifisial** (Semester Gasal 2026/2027)  
Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya

**Dosen Pengampu:** Dr. Heri Purnawan, S.Si., M.Si.

**Ringkasan Proyek:** Peramalan kontinu indeks badai geomagnetik **Disturbance Storm-Time (`Dst`)** pada horizon **1 hingga 6 jam ke depan (`t+1` s.d. `t+6` jam)** menggunakan strategi *direct multi-horizon* dari data observasi angin surya per jam **NASA SPDF OMNI2 (2015-2025)**. Seluruh alur dijalankan secara kronologis tanpa kebocoran data (*anti-leakage*) untuk membandingkan tiga model terkunci: **Persistence Baseline**, **Linear Regression**, dan **Random Forest Regressor**.

## Anggota Tim

1. **Fathan Faqrurozi** (NIM `25031554107`) - Jalur A: Data engineering OMNI2 (2015-2025), pembersihan *fill value*, rekayasa 53 fitur kausal & *lag*, split kronologis, EDA (`Dst` vs `Kp`), diagnosis VIF, serta uji ablasi tanpa `Dst`.
2. **Najwan Farhan Kusuma** (NIM `25031554045`) - Jalur B: Implementasi *direct multi-horizon* (`h = 1..6` jam) untuk `Persistence Baseline` dan `Linear Regression`, tuning sistematis `Random Forest Regressor` pada *Validation Set* (2022-2023), evaluasi koefisien terstandardisasi serta MDI/permutation importance, dan audit efisiensi komputasi. Pelatihan model ablasi dikoordinasikan bersama Jalur A sesuai dokumen pembagian tugas.
3. **Muhammad Irfan Pratama** (NIM `25031554135`) - Jalur C: Evaluasi *Test Set* (2024-2025) mencakup metrik Global, *Storm-Only* (`25` episode), evaluasi berstrata Gonzalez & rezim *Extreme* (`< -234 nT`), *24h Block Bootstrap 95% CI*, studi kasus badai Mei & Oktober 2024, visualisasi, serta integrasi dokumentasi.

## Struktur Repositori

```text
KA_UAS/
├── data/
│   ├── raw/                  # Dokumentasi omni2.text (berkas .dat diabaikan oleh .gitignore)
│   ├── interim/              # omni2_raw_2015_2025.parquet & raw_data_audit.md
│   └── kamus_data.txt        # Spesifikasi 22 kolom OMNI2, 53 fitur kausal, & 6 target Dst
├── src/
│   ├── config.py             # Path proyek, fill values NASA, batas split, & grup fitur
│   ├── data_prep.py          # Pembersihan anti-leakage, interpolasi <=6 jam, 53 fitur, StandardScaler, EDA
│   ├── models.py             # VIF, Linear Regression, tuning & training Random Forest, ablasi, efisiensi
│   ├── evaluation.py         # Global, Storm-Only, Stratified, Block Bootstrap 95% CI, & studi kasus 2024
│   └── plotting.py           # Generator 8 grafik evaluasi 300 DPI
├── scripts/
│   ├── fetch_and_parse_omni2.py  # Unduh & parsing idempoten data NASA SPDF OMNI2 (2015-2025)
│   ├── run_pipeline.py           # Eksekusi end-to-end pipeline regresi Dst 1-6 jam
│   ├── run_jalur_b.py            # Reproduksi Jalur B (pemodelan) tanpa menimpa artefak bersama
│   ├── run_jalur_c.py            # Reproduksi Jalur C (evaluasi Test) dari prediksi serah terima Jalur B
│   └── build_docs.py             # Generator Proposal & Pembagian Tugas (.docx + .pdf)
├── notebooks/
│   ├── 01_master_dst_forecasting_pipeline.ipynb  # Master notebook tereksekusi (0 galat)
│   ├── 02_jalur_b_najwan.ipynb                   # Notebook khusus Jalur B
│   └── 03_jalur_c_irfan.ipynb                    # Notebook khusus Jalur C
├── artifacts/
│   ├── tables/               # 18 berkas CSV (EDA, VIF, metrik, Bootstrap CI, ablasi, studi kasus)
│   ├── figures/              # 8 grafik PNG 300 DPI (fig01 s.d. fig08)
│   ├── models/               # Model terlatih (.joblib) & standard_scaler.joblib
│   ├── jalur_b/              # Model, prediksi, & tabel reproduksi Jalur B
│   └── jalur_c/              # Tabel evaluasi, grafik, & prediksi reproduksi Jalur C
├── docs/
│   ├── diagrams/             # gambar1_arsitektur_multi_horizon & gambar2_diagram_alir (.drawio/.png)
│   ├── proposal/             # Proposal_Project_Akhir_KA_Dst_Forecasting.{docx,pdf}
│   ├── Laporan_Jalur_B_Najwan.md
│   ├── Laporan_Jalur_C_Irfan.md
│   └── Pembagian_Tugas_Project_Akhir_KA.{docx,pdf}
├── konteks_projek_regresi_dst_solar_wind.md
├── README.md
└── .gitignore
```

## Ringkasan Hasil Evaluasi Test Set (2024-2025, `n = 17.317` Jam)

Sumber angka: [`artifacts/tables/metrics_global_test.csv`](artifacts/tables/metrics_global_test.csv), [`artifacts/tables/metrics_storm_only_test.csv`](artifacts/tables/metrics_storm_only_test.csv), dan [`artifacts/tables/metrics_stratified_test.csv`](artifacts/tables/metrics_stratified_test.csv).

| Horizon | Model | Global MAE (nT) | Global RMSE (nT) | Global R2 | Storm-Only RMSE (nT) | Extreme `< -234 nT` RMSE (nT) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`t+1`** | Persistence Baseline | 3,38 | 5,56 | 0,958 | 12,20 | 37,62 |
| **`t+1`** | **Linear Regression** | **2,75** | **4,38** | **0,974** | **9,23** | **33,17** |
| **`t+1`** | Random Forest Regressor | 3,10 | 7,47 | 0,924 | 20,52 | 133,24 |
| **`t+3`** | Persistence Baseline | 6,76 | 11,31 | 0,825 | 25,99 | 79,41 |
| **`t+3`** | **Linear Regression** | **6,16** | **9,81** | **0,869** | **21,68** | **79,93** |
| **`t+3`** | Random Forest Regressor | 6,52 | 11,87 | 0,808 | 29,22 | 162,10 |
| **`t+6`** | Persistence Baseline | 9,54 | 16,69 | 0,620 | 40,95 | 160,89 |
| **`t+6`** | **Linear Regression** | **8,62** | **14,33** | **0,719** | **33,85** | **136,74** |
| **`t+6`** | Random Forest Regressor | 8,87 | 15,44 | 0,675 | 37,53 | 191,24 |

**Temuan Kunci:**
* `Linear Regression` konsisten mencatat galat terendah secara Global dan *Storm-Only* pada seluruh horizon `h = 1..6` jam, serta mampu melakukan **ekstrapolasi** hingga puncak Badai G5 Mei 2024 (`-406 nT`, prediksi minimum LR `-442,00 nT` di `h=1`).
* `Random Forest Regressor` lebih unggul pada badai skala menengah (`Moderate: -100 < Dst <= -50 nT`) untuk `h = 2..6` jam (misalnya `h=3`: RMSE `15,03` vs `15,52`), namun tersaturasi pada batas minimum data latih (`-234 nT`; `min_pred` RF hanya `-194,69 nT` di `h=1`), sehingga mengalami galat besar pada 33 jam ekstrem Siklus Matahari ke-25.

## Konvensi Penamaan Kode (Bahasa Indonesia)

Seluruh berkas Python (`src/`, `scripts/`) dan sel kode notebook memakai **identifier berbahasa Indonesia** beserta komentar penjelas agar mudah ditinjau di luar tim. Contoh: `siapkan_dataset`, `latih_atau_muat_semua_model`, `jalankan_semua_evaluasi`, `DataSiap`, `KumpulanModelTerlatih`, `KumpulanEvaluasi`.

Nama yang merupakan **kontrak data** tetap dipertahankan dalam bahasa Inggris agar kompatibel dan dapat direproduksi, yaitu nama kolom OMNI2 (`bz_gsm`, `vsw`, `dst`, ...), nama kolom CSV (`mae`, `rmse`, `r2`, `bias`, `min_pred`, ...), nama berkas keluaran (`metrics_global_test.csv`, `predictions_test.parquet`, `fig_*.png`), serta label model (`Persistence Baseline`, `Linear Regression`, `Random Forest Regressor`). Kunci JSON pada `run_summary.json` juga dipertahankan agar notebook dan pemeriksaan reproduksi antarjalur tetap cocok.

## Cara Menjalankan Proyek

Pastikan Python 3.10+ beserta pustaka `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `seaborn`, `scipy`, `joblib`, `requests`, `jupyter`, dan `python-docx` telah terpasang.

1. **(Opsional) Mengunduh & mem-parsing ulang data mentah NASA OMNI2:**
   ```bash
   python scripts/fetch_and_parse_omni2.py
   ```
2. **Menjalankan seluruh pipeline pelatihan, tuning, evaluasi, & pembuatan grafik:**
   ```bash
   python scripts/run_pipeline.py
   ```
   *(Gunakan `python scripts/run_pipeline.py --use-cached-rf` untuk mempercepat eksekusi ulang evaluasi & grafik memakai model Random Forest yang sudah tersimpan di `artifacts/models/`.)*
3. **Menjalankan ulang Master Notebook secara non-interaktif:**
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_master_dst_forecasting_pipeline.ipynb
   ```
4. **Membangun ulang dokumen Proposal dan Pembagian Tugas (`.docx` dan `.pdf`):**
   ```bash
   python scripts/build_docs.py
   ```

## Menjalankan Unit Test

Suite unit test memakai `unittest` bawaan Python (tanpa dependensi tambahan) dan tidak melatih ulang Random Forest:

```bash
python -m unittest discover -s tests -v
```

Cakupan: kontrak 53/45 fitur, pembersihan nilai cacat NASA, split kronologis, jumlah baris bersih, metrik regresi, pemetaan horizon, VIF, deteksi jendela badai, Block Bootstrap deterministik, stratifikasi Gonzalez/Extreme, helper parsing OMNI2, dan pembanding tabel referensi.

## Reproduksi Khusus Jalur B — Najwan Farhan Kusuma

Gunakan [scripts/run_jalur_b.py](scripts/run_jalur_b.py) untuk menjalankan kembali fungsi asli tanpa menimpa data, kode `src`, notebook master, atau artefak bersama. Dependensi khusus tersedia di [requirements-jalur-b.txt](requirements-jalur-b.txt); scikit-learn `1.8.0` mengikuti versi model tersimpan.

```bash
python -m pip install -r requirements-jalur-b.txt
python scripts/run_jalur_b.py
```

Hasil ditempatkan di `artifacts/jalur_b/`: model, prediksi Validation/Test berindeks waktu UTC, tabel tuning/koefisien/importance/ablasi/efisiensi, perbandingan dengan CSV referensi, serta `run_summary.json` berisi versi pustaka dan pemeriksaan SHA-256 berkas bersama. Direktori hasil yang sudah ada tidak ditimpa; untuk eksekusi baru gunakan `python scripts/run_jalur_b.py --output-dir artifacts/jalur_b_ulangan`.

Pembahasan dan pemeriksaan hasil tersedia di [notebooks/02_jalur_b_najwan.ipynb](notebooks/02_jalur_b_najwan.ipynb) dan [laporan Jalur B](docs/Laporan_Jalur_B_Najwan.md). Notebook menjalankan eksperimen jika belum ada hasil lengkap; jika sudah tersedia, hasil dibaca kembali. Grid tetap 48 percobaan (16 kombinasi pada h=1,3,6), model final RF tetap 200 pohon, 53 fitur, split kronologis, dan seed 42. Parameter dipilih pada Validation; metrik Test hanya dihitung setelah pemilihan untuk serah terima ke Jalur C. Angka hasil pada bagian sebelumnya tetap merujuk artefak bersama.

Reproduksi mempertahankan preprocessing asli milik Jalur A. Interpolasi linear internal dapat memakai observasi setelah waktu asal prediksi, dan `limit=6` dapat mengisi sebagian celah yang totalnya lebih panjang. Karena itu, keberhasilan reproduksi tidak membuktikan kausalitas operasional. Audit waktu juga mengikuti kode asli: median lima pengulangan pada batch Test penuh dinormalisasi per 1.000 sampel; pengukuran Persistence hanya mengembalikan array tersedia. Waktu dari eksekusi baru dicatat terpisah dari angka proposal.

## Reproduksi Khusus Jalur C — Muhammad Irfan Pratama

Gunakan [scripts/run_jalur_c.py](scripts/run_jalur_c.py) untuk menghitung ulang seluruh evaluasi Test Set tanpa menimpa data, kode `src`, notebook master, model, tabel, gambar, atau artefak bersama. Jalur C mengevaluasi **prediksi serah terima Jalur B** di [artifacts/jalur_b/predictions/](artifacts/jalur_b/predictions/), sehingga pelatihan model tidak diulang.

```bash
python scripts/run_jalur_c.py
```

Hasil ditempatkan di `artifacts/jalur_c/`: metrik Global/Storm-Only/Berstrata Test, Block Bootstrap 95% CI, 25 episode badai, studi kasus Mei & Oktober 2024, delapan grafik 300 DPI, salinan prediksi berindeks waktu, `reference_comparison.csv`, serta `run_summary.json` berisi invariant, versi pustaka, dan pemeriksaan SHA-256 berkas bersama. Direktori hasil yang sudah ada tidak ditimpa; untuk eksekusi baru gunakan `python scripts/run_jalur_c.py --output-dir artifacts/jalur_c_ulangan`, dan arahkan `--predictions-dir` bila prediksi serah terima berada di lokasi lain.

Pembahasan dan pemeriksaan hasil tersedia di [notebooks/03_jalur_c_irfan.ipynb](notebooks/03_jalur_c_irfan.ipynb) dan [laporan Jalur C](docs/Laporan_Jalur_C_Irfan.md). Notebook menjalankan evaluasi jika ringkasan belum tersedia; jika sudah tersedia, hasil dibaca kembali. Protokol tetap 25 episode Storm-Only (`Dst <= -75 nT` ±24 jam), strata Gonzalez dan rezim Extreme (`< -234 nT`, 33 jam), serta Block Bootstrap 24 jam dengan 1.000 resampel dan seed 42. Parameter model tidak disentuh karena seluruhnya merupakan hasil serah terima Jalur B.
