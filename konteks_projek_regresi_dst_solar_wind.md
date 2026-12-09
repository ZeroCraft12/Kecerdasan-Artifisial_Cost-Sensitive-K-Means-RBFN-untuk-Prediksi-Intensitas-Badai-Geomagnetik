# Konteks Projek Lengkap: Project Akhir Kecerdasan Artifisial

**Judul Projek:** *Prediksi Badai Geomagnetik Menggunakan Linear Regression dan Random Forest Regressor Berbasis Fitur Lag Solar Wind*

**Mata Kuliah:** Kecerdasan Artifisial (Semester Gasal 2026/2027)  
**Dosen Pengampu:** Dr. Heri Purnawan, S.Si., M.Si.  
**Institusi:** Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya  
**Repositori GitHub:** `https://github.com/ZeroCraft12/Kecerdasan-Artifisial_Prediksi-Badai-Geomagnetik-Linear-Regression-Random-Forest-Lag-Solar-Wind`

---

## 1. Identitas Tim (3 Jalur Paralel)

| Jalur | Nama Lengkap | NIM | Peran Utama |
| :---: | :--- | :---: | :--- |
| **Jalur A** | Fathan Faqrurozi | `25031554107` | Fondasi data deret waktu NASA OMNI2 (2015-2025), pembersihan *fill value*, rekayasa 53 fitur kausal & *lag*, split kronologis bebas kebocoran waktu, EDA (`Dst` vs `Kp`), serta analisis kolinearitas (VIF) dan uji ablasi tanpa `Dst`. |
| **Jalur B** | Najwan Farhan Kusuma | `25031554045` | Implementasi `Persistence Baseline` dan `Linear Regression` *direct multi-horizon* (`h = 1..6` jam), tuning sistematis `Random Forest Regressor` pada *Validation Set* (2022-2023), serta pengukuran efisiensi komputasi. |
| **Jalur C** | Muhammad Irfan Pratama | `25031554135` | Evaluasi komprehensif pada *Test Set* (2024-2025): metrik Global, *Storm-Only* (`25` episode), evaluasi berstrata Gonzalez & rezim *Extreme* (`< -234 nT`), *Block Bootstrap 95% CI*, studi kasus badai Mei & Oktober 2024, interpretabilitas fitur, serta integrasi dokumentasi. |

---

## 2. Ringkasan Eksekutif & Mengapa Regresi Kontinu Indeks Dst

Projek ini membangun sistem peramalan jangka pendek (*short-term forecasting*) indeks **Disturbance Storm-Time (`Dst`)** pada horizon **1 hingga 6 jam ke depan (`t+1` s.d. `t+6` jam)** secara kontinu (satuan nanotesla, `nT`) dari data observasi angin surya per jam **NASA SPDF OMNI2 (2015-2025)**.

Mengapa target dimodelkan sebagai regresi kontinu `Dst` dan bukan indeks `Kp` ataupun klasifikasi diskret?
1. **Resolusi Temporal Nyata:** Audit empiris pada `96.432` jam data (`artifacts/tables/eda_kp_vs_dst.csv`) membuktikan bahwa `kp_10` hanya memiliki **28** nilai diskret dan **100,00%** konstan di dalam tiap blok 3 jam UTC (hanya diulang oleh OMNI2 ke resolusi per jam). Sebaliknya, indeks `dst` memiliki **286** nilai unik (`-406` hingga `+71 nT`) dan hanya **2,68%** konstan dalam blok 3 jam, sehingga merekam dinamika penguatan dan pemulihan arus cincin (*ring current*) jam demi jam.
2. **Menghindari Hilangnya Informasi Ambang:** Mengubah `Dst` menjadi kelas diskret menghilangkan kedalaman absolut badai (misalnya badai `-105 nT` dan `-406 nT` disatukan ke satu kelas), padahal operator satelit dan jaringan listrik membutuhkan estimasi besarnya depresi medan magnet secara numerik.
3. **Pengujian Tiga Model Terkunci:** Projek ini membandingkan secara adil dan bebas kebocoran waktu (*chronological split*) tepat **3 model**:
   - **Persistence Baseline:** $\hat{D}_{st}(t+h) = D_{st}(t)$, yaitu acuan dasar tanpa parameter latih yang mengasumsikan kondisi jam depan sama dengan jam sekarang.
   - **Linear Regression:** model linear terstandardisasi yang mengombinasikan fitur angin surya dan histori `Dst` secara aditif, serta mampu melakukan **ekstrapolasi** di luar rentang nilai latih.
   - **Random Forest Regressor:** model ansambel pohon keputusan non-linear (*bagging*, Breiman 2001) yang disetel (*tuning*) di *Validation Set* (2022-2023), kuat menangkap pola non-linear di rentang data yang pernah dilihat, namun secara teoretis **terbatas pada rentang daun data latih** (tidak dapat mengekstrapolasi lebih dalam daripada nilai minimum `Dst` pada data latih).

Pendekatan **Direct Multi-Horizon** melatih **6 model terpisah** (masing-masing satu model untuk `h = 1, 2, 3, 4, 5, 6` jam) agar kesalahan prediksi pada `t+1` tidak ikut terbawa (*error accumulation*) ke prediksi `t+2` hingga `t+6`.

---

## 3. Rumusan Masalah & Pertanyaan Riset

1. **R1 (Degradasi Multi-Horizon 1-6 Jam):** Bagaimana perbandingan akurasi (`MAE`, `RMSE`, dan `R2`) antara `Persistence Baseline`, `Linear Regression`, dan `Random Forest Regressor` pada horizon `t+1` hingga `t+6` jam, baik secara global maupun khusus pada episode badai (*Storm-Only*)?
2. **R2 (Non-Linearitas vs Ekstrapolasi Ekstrem):** Sejauh mana keunggulan pola non-linear `Random Forest Regressor` pada kondisi badai menengah (*Moderate*, `-100 < Dst <= -50 nT`) berhadapan dengan keterbatasan ketidakmampuan ekstrapolasi saat menghadapi badai puncak Siklus Matahari ke-25 yang lebih dalam daripada nilai minimum data latih (`Dst < -234 nT`)?
3. **R3 (Peran Histori Dst vs Angin Surya Murni):** Seberapa besar ketergantungan kedua model terhadap fitur autoregresif `Dst` (riwayat `Dst` sebelumnya) dibandingkan kontribusi murni parameter angin surya (*solar wind*) melalui uji ablasi pada `h = 3` dan `h = 6` jam?
4. **R4 (Interpretabilitas Fisika & Efisiensi Komputasi):** Apakah fitur angin surya yang paling berpengaruh menurut koefisien terstandardisasi `Linear Regression` dan *MDI / Permutation Importance* `Random Forest Regressor` sejalan dengan fisika rekoneksi magnetosfer (`Bz` selatan, `Vsw`, `Ey`, `Pdyn`), serta bagaimana perbandingan waktu latih dan latensi inferensinya?

---

## 4. Dataset, Pembersihan & Skema 53 Fitur Kausal

### 4.1 Sumber Data & Status Final vs Provisional
* **Arsip Resmi:** NASA Goddard Space Flight Center (GSFC), SPDF OMNI2 Hourly (`https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/`, berkas `omni2_2015.dat` s.d. `omni2_2025.dat` dan spesifikasi `omni2.text`).
* **Skala Mentah:** `96.432` baris jam-jaman berurutan (`2015-01-01T00:00:00+00:00` s.d. `2025-12-31T23:00:00+00:00`), `0` duplikat waktu, `22` kolom interim (`data/interim/omni2_raw_2015_2025.parquet`).
* **Status WDC Kyoto untuk `dst`:** Rekaman `2015-2020` berstatus **Final Dst**, sedangkan `2021-2025` berstatus **Provisional Dst** (diakses 2026-12-06). Seluruh `96.432` jam `dst` terisi penuh (`0` fill value `99999`).

### 4.2 Pembersihan & Split Kronologis Anti-Leakage
Pemisahan data dilakukan **lebih dahulu** sebelum interpolasi, pembuatan *lag*/*rolling*, maupun penskalaan (`StandardScaler` di-*fit* **hanya** pada Train):
1. Penggantian kode cacat sensor resmi NASA (`999.9`, `999.99`, `9999.`, `9999999.`, `99.99`, `99`, `999`, `99999`, `9999`) menjadi `NaN`.
2. Pembuatan `missing_flag` (bernilai `1` jika minimal satu dari 12 kolom sensor angin surya/IMF/plasma/AE bernilai cacat pada jam `t`) **sebelum** interpolasi.
3. Interpolasi linear terbatas hanya untuk celah internal paling panjang **6 jam berurutan** di dalam tiap split.
4. Baris dengan `NaN` pada salah satu dari `53` fitur atau `6` target (`dst_t+1`..`dst_t+6`) dihapus sehingga ketiga model diuji pada himpunan baris yang **100% identik**:

| Split (Periode) | Baris Awal | Baris Bersih | Retensi | Sel Diinterpolasi | Mean Dst | Std Dst | Min Dst | Maks Dst | Jam Ekstrem (`< -234 nT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (2015-2021)** | 61.368 | 60.844 | 99,15% | 1.357 | -10,73 nT | 15,65 nT | -234 nT | +60 nT | 0 |
| **Validation (2022-2023)** | 17.520 | 17.227 | 98,33% | 959 | -10,81 nT | 18,47 nT | -213 nT | +42 nT | 0 |
| **Test (2024-2025)** | 17.544 | 17.317 | 98,71% | 1.678 | -13,45 nT | 26,95 nT | -406 nT | +71 nT | **33** (21 Mei, 12 Okt 2024) |

### 4.3 Daftar 53 Fitur Kausal (Hanya Informasi <= t)
* **5 Fitur Inti Angin Surya (`t`):** `bz_gsm`, `vsw`, `ey`, `pdyn`, `b_scalar`.
* **8 Fitur Pendukung OMNI2 (`t`):** `bx_gse_gsm`, `by_gsm`, `proton_density`, `proton_temp`, `plasma_beta`, `alfven_mach`, `ae`, `dst`.
* **1 Flag Kualitas Sensor (`t`):** `missing_flag`.
* **9 Fitur Turunan Fisika Kausal (`<= t`):** `bs = max(0, -bz_gsm)`, `vbs = vsw * bs / 1000`, `bz_trend_6h = bz_gsm(t) - bz_gsm(t-6)`, `delta_dst_1h`, `delta_dst_3h`, `rolling_min_bz_6h`, `rolling_mean_vsw_6h`, `accum_energy_6h = sum_6h(vsw * bs^2 / 1e5)`, dan `bs_duration_6h`.
* **30 Fitur Time-Lag (`t-1`, `t-2`, `t-3`, `t-6`, `t-12` jam):** diterapkan pada `bz_gsm`, `vsw`, `ey`, `pdyn`, `b_scalar`, dan `dst`.
* **Himpunan Ablasi Tanpa Histori `Dst` (45 Fitur):** menghapus 8 fitur autoregresif `Dst` (`dst`, `delta_dst_1h`, `delta_dst_3h`, `dst_lag_1h..12h`) untuk uji `h = 3` dan `h = 6`.

---

## 5. Hasil Eksperimen Empiris Terverifikasi (`artifacts/tables/`)

### 5.1 Eksplorasi Korelasi Tunda (EDA) & Kolinearitas (VIF)
* **Korelasi Silang pada Train (`eda_cross_correlation.csv`):** Penurunan `Dst` paling cepat berkorelasi dengan indeks elektrojet aurora `ae` pada lag `1` jam (`r = -0,6270`), diikuti oleh variabel kopling konveksi `vbs` (`r = -0,5368` di lag `2` jam), kecepatan angin surya `vsw` (`r = -0,5322` di lag `2` jam), komponen selatan `bs` (`r = -0,4746` di lag `2` jam), medan listrik `ey` (`r = -0,4167` di lag `2` jam), dan `bz_gsm` (`r = +0,4045` di lag `2` jam). Hal ini selaras dengan waktu tunda transportasi magnetosfer 1 hingga 2 jam dari titik L1 ke penguatan arus cincin.
* **Diagnosis Multikolinearitas (`multicollinearity_vif.csv`):** Sebanyak `8` fitur memiliki `VIF = inf` (kombinasi linear eksak dari selisih lag atau rumus `ey = -vsw * bz_gsm * 10^-3`), `36` fitur memiliki `VIF > 10` (`41` fitur `VIF > 5`, dan `12` fitur `VIF <= 5`), seperti `rolling_mean_vsw_6h` (`VIF = 1.307,02`) dan `ey` (`VIF = 104,92`; `r = -0,977` dengan `bz_gsm`). Kolinearitas ini tidak mengganggu akurasi prediksi `Linear Regression`, namun membuat bobot koefisien individual saling berbagi kontribusi antarfitur yang berkorelasi tinggi.

### 5.2 Penyetelan Random Forest Regressor (Validation 2022-2023)
Penyaringan grid `16` kombinasi (`max_depth` in `[12, 18, 24, None]`, `min_samples_leaf` in `[3, 8]`, `max_features` in `['sqrt', 0.35]`) dengan `50` pohon dan `max_samples = 0,5` pada horizon perwakilan `h = 1, 3, 6`, lalu di-refit penuh dengan `n_estimators = 200` pada seluruh Train:
* **`h = 1, 2`:** `max_depth = None`, `min_samples_leaf = 3`, `max_features = 0.35`, `n_estimators = 200` (Val RMSE penyaringan `h=1`: `3,6238`, Val R2: `0,9612`).
* **`h = 3, 4`:** `max_depth = None`, `min_samples_leaf = 8`, `max_features = 0.35`, `n_estimators = 200` (Val RMSE penyaringan `h=3`: `7,5988`, Val R2: `0,8296`).
* **`h = 5, 6`:** `max_depth = 24`, `min_samples_leaf = 8`, `max_features = 0.35`, `n_estimators = 200` (Val RMSE penyaringan `h=6`: `10,5019`, Val R2: `0,6751`).

### 5.3 Performa Global & Storm-Only di Test Set (2024-2025)
Evaluasi **Global** mencakup seluruh `17.317` jam Test Set, sedangkan **Storm-Only** (Ye et al., 2025) mengevaluasi `25` episode badai tergabung (`dst <= -75 nT` diperluas `+-24 jam`, `n = 1.851` s.d. `1.856` jam), dilengkapi **24h Block Bootstrap 95% CI** (`1.000` resampel):

| Horizon | Model | Global MAE | Global RMSE [95% CI] | Global R2 | Storm-Only MAE | Storm-Only RMSE [95% CI] | Storm-Only R2 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`t+1`** | Persistence Baseline | 3,38 | 5,56 [4,85; 6,37] | 0,958 | 7,20 | 12,20 [9,40; 15,13] | 0,950 |
| **`t+1`** | **Linear Regression** | **2,75** | **4,38 [3,86; 5,03]** | **0,974** | **5,49** | **9,23 [6,87; 11,63]** | **0,971** |
| **`t+1`** | Random Forest Regressor | 3,10 | 7,47 [4,31; 10,80] | 0,924 | 8,07 | 20,52 [8,07; 32,26] | 0,859 |
| **`t+2`** | Persistence Baseline | 5,42 | 8,93 [7,81; 10,22] | 0,891 | 11,80 | 19,92 [15,38; 24,52] | 0,867 |
| **`t+2`** | **Linear Regression** | **4,74** | **7,51 [6,56; 8,66]** | **0,923** | **9,66** | **16,23 [12,06; 20,40]** | **0,911** |
| **`t+2`** | Random Forest Regressor | 5,06 | 9,69 [6,88; 12,92] | 0,872 | 11,72 | 24,42 [12,35; 36,39] | 0,800 |
| **`t+3`** | Persistence Baseline | 6,76 | 11,31 [9,77; 13,03] | 0,825 | 15,34 | 25,99 [19,85; 31,90] | 0,773 |
| **`t+3`** | **Linear Regression** | **6,16** | **9,81 [8,50; 11,41]** | **0,869** | **13,05** | **21,68 [15,96; 27,61]** | **0,842** |
| **`t+3`** | Random Forest Regressor | 6,52 | 11,87 [8,83; 15,44] | 0,808 | 14,77 | 29,22 [16,06; 42,31] | 0,713 |
| **`t+4`** | Persistence Baseline | 7,80 | 13,35 [11,36; 15,53] | 0,756 | 18,59 | 31,69 [23,97; 39,20] | 0,662 |
| **`t+4`** | **Linear Regression** | **7,17** | **11,63 [9,94; 13,65]** | **0,815** | **15,80** | **26,51 [19,43; 33,82]** | **0,763** |
| **`t+4`** | Random Forest Regressor | 7,54 | 13,31 [10,27; 16,97] | 0,758 | 17,00 | 32,35 [18,75; 45,62] | 0,648 |
| **`t+5`** | Persistence Baseline | 8,71 | 15,11 [12,73; 17,67] | 0,688 | 21,62 | 36,59 [27,48; 45,56] | 0,549 |
| **`t+5`** | **Linear Regression** | **7,96** | **13,08 [11,06; 15,45]** | **0,766** | **18,09** | **30,47 [22,12; 38,85]** | **0,687** |
| **`t+5`** | Random Forest Regressor | 8,27 | 14,47 [11,22; 18,34] | 0,714 | 18,92 | 35,15 [21,37; 49,07] | 0,584 |
| **`t+6`** | Persistence Baseline | 9,54 | 16,69 [13,91; 19,68] | 0,620 | 24,55 | 40,95 [30,58; 51,17] | 0,435 |
| **`t+6`** | **Linear Regression** | **8,62** | **14,33 [12,02; 16,99]** | **0,719** | **20,12** | **33,85 [24,52; 43,27]** | **0,614** |
| **`t+6`** | Random Forest Regressor | 8,87 | 15,44 [12,07; 19,31] | 0,675 | 20,59 | 37,53 [23,20; 51,42] | 0,525 |

### 5.4 Temuan Utama: Non-Linearitas di Badai Menengah vs Kegagalan Ekstrapolasi Random Forest
* **Keunggulan Non-Linear di Strata *Moderate* (`-100 < Dst <= -50 nT`, `n=947`):** Pada badai menengah yang masih berada di dalam rentang data latih, `Random Forest Regressor` lebih unggul daripada `Linear Regression` pada horizon `h = 2..6` jam (misalnya `h = 3`: RF RMSE `15,03` vs LR `15,52`; `h = 6`: RF RMSE `22,27` vs LR `23,69`), dan sedikit lebih baik pada `Weak` `h = 1` (`4,95` vs `5,10`).
* **Kegagalan Ekstrapolasi di Rezim *Extreme* (`Dst < -234 nT`, `n=33`):** Nilai terdalam `Dst` di data latih (2015-2021) adalah `-234 nT`. Karena prediksi pohon keputusan merupakan rata-rata target pada simpul daun latih, `Random Forest Regressor` mengalami **saturasi keras** dengan `min_pred` hanya mencapai `-194,69 nT` (`h=1`), `-173,87 nT` (`h=3`), dan `-171,20 nT` (`h=6`). Akibatnya, pada 33 jam ekstrem Test Set, RF mengalami galat besar (`RMSE = 133,24 nT` pada `h=1`, `162,10 nT` pada `h=3`, `191,24 nT` pada `h=6`) dengan bias positif `+124,56` hingga `+178,41 nT` (meremehkan kedalaman badai). Sebaliknya, `Linear Regression` dapat mengekstrapolasi secara linear (`min_pred = -442,00 nT` di `h=1`, `-451,56 nT` di `h=3`, `-430,84 nT` di `h=6`), menekan RMSE ekstrem menjadi `33,17 nT` (`h=1`), `79,93 nT` (`h=3`), dan `136,74 nT` (`h=6`).

### 5.5 Studi Kasus Badai Ekstrem 2024 (`case_studies_summary.csv`, `n=144` jam)
* **Badai G5 Mei 2024 (puncak `-406 nT` pada `2024-05-11T02:00:00+00:00`):**
  - `h=1`: LR RMSE `17,32` (`R2 = 0,976`, `min_pred = -442,00 nT`) mengungguli Persistence `21,59` (`R2 = 0,963`) dan RF `58,00` (`R2 = 0,730`, `min_pred = -194,69 nT`).
  - `h=3`: LR RMSE `41,71` (`R2 = 0,861`) vs Persistence `43,97` vs RF `71,12`.
  - `h=6`: LR RMSE `66,55` (`R2 = 0,645`) vs Persistence `72,69` vs RF `81,89`.
* **Badai G4 Oktober 2024 (puncak `-333 nT` pada `2024-10-11T01:00:00+00:00`):**
  - `h=1`: LR RMSE `12,40` (`R2 = 0,975`, `min_pred = -347,72 nT`) vs Persistence `14,49` vs RF `32,89` (`min_pred = -187,87 nT`).
  - `h=3`: LR RMSE `30,79` (`R2 = 0,844`) vs Persistence `33,95` vs RF `45,61`.
  - `h=6`: LR RMSE `46,87` (`R2 = 0,639`) vs RF `56,38` vs Persistence `56,68`.

### 5.6 Uji Ablasi Tanpa Histori Dst & Efisiensi Komputasi
* **Ablasi (`ablation_autoregressive_dst.csv`):** Ketika 8 fitur autoregresif `Dst` dihapus (menyisakan 45 fitur murni angin surya dan indeks pendukung non-Dst), RMSE Test `Linear Regression` naik dari `9,81` menjadi `16,75 nT` (`R2` turun dari `0,869` ke `0,617`) pada `h=3`, dan dari `14,33` menjadi `18,41 nT` (`R2` `0,719` ke `0,537`) pada `h=6`. Pada `Random Forest`, RMSE Test naik dari `11,87` menjadi `16,97 nT` (`h=3`) dan dari `15,44` menjadi `18,47 nT` (`h=6`). Temuan ini membuktikan bahwa histori `Dst` sangat krusial untuk jangka sangat pendek (`1-3` jam), namun pada horizon `6` jam kontribusi murni parameter angin surya (`R2 > 0,53`) tetap kuat sebagai sinyal pendorong eksternal.
* **Efisiensi Komputasi (`compute_efficiency.csv`):** `Linear Regression` membutuhkan waktu latih hanya `0,20-0,22` detik per horizon dengan latensi inferensi `0,13-0,18 ms` per 1.000 sampel, sedangkan `Random Forest Regressor` (200 pohon) membutuhkan `39,45-53,85` detik waktu latih dan `13,73-23,00 ms` latensi inferensi per 1.000 sampel (~100 kali lebih lambat).

---

## 6. Struktur Repositori & Artefak Aktual

```text
KA_UAS/
├── data/
│   ├── raw/                  # omni2.text + omni2_2015.dat s.d. omni2_2025.dat (.dat diabaikan git)
│   ├── interim/              # omni2_raw_2015_2025.parquet & raw_data_audit.md
│   └── kamus_data.txt        # Spesifikasi 22 kolom mentah + 53 fitur kausal + 6 target Dst
├── src/
│   ├── config.py             # Konstanta, fill values NASA, batas split, & kelompok fitur
│   ├── data_prep.py          # Pembersihan anti-leakage, interpolasi <=6j, 53 fitur, StandardScaler, EDA
│   ├── models.py             # VIF, Linear Regression, tuning & training Random Forest, ablasi, efisiensi
│   ├── evaluation.py         # Global, Storm-Only, Stratified, Block Bootstrap 95% CI, studi kasus 2024
│   └── plotting.py           # Pembuatan 8 grafik analisis 300 DPI
├── scripts/
│   ├── fetch_and_parse_omni2.py  # Unduh & parsing idempoten NASA SPDF OMNI2 (2015-2025)
│   ├── run_pipeline.py           # Eksekusi end-to-end pipeline regresi Dst 1-6 jam
│   └── build_docs.py             # Generator Proposal & Pembagian Tugas (.docx + .pdf via Word COM)
├── notebooks/
│   └── 01_master_dst_forecasting_pipeline.ipynb  # Notebook master tereksekusi penuh (0 galat)
├── artifacts/
│   ├── tables/               # 18 berkas CSV hasil audit, EDA, VIF, metrik, Bootstrap CI, & ablasi
│   ├── figures/              # 8 berkas PNG resolusi 300 DPI (fig01 s.d. fig08)
│   └── models/               # Model terlatih (.joblib) & standard_scaler.joblib
├── docs/
│   ├── diagrams/             # gambar1_arsitektur_multi_horizon & gambar2_diagram_alir (.drawio/.png)
│   ├── proposal/             # Proposal_Project_Akhir_KA_Dst_Forecasting.{docx,pdf}
│   └── Pembagian_Tugas_Project_Akhir_KA.{docx,pdf}
├── konteks_projek_regresi_dst_solar_wind.md
└── README.md
```

---

## 7. Daftar Pustaka Terverifikasi (Tepat 5 Referensi)

1. Gonzalez, W. D., Joselyn, J. A., Kamide, Y., Kroehl, H. W., Rostoker, G., Tsurutani, B. T., & Vasyliunas, V. M. (1994). What is a geomagnetic storm? *Journal of Geophysical Research: Space Physics*, 99(A4), 5771–5792. https://doi.org/10.1029/93JA02867
2. King, J. H., & Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. *Journal of Geophysical Research: Space Physics*, 110(A2), A02104. https://doi.org/10.1029/2004JA010649
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
4. Xu, S. B., Huang, S. Y., Yuan, Z. G., Deng, X. H., & Jiang, K. (2020). Prediction of the Dst Index with Bagging Ensemble-learning Algorithm. *The Astrophysical Journal Supplement Series*, 248(1), 14. https://doi.org/10.3847/1538-4365/ab880e
5. Ye, Y., Liu, J., Hao, Y., Feng, X., & Cui, J. (2025). Robust Forecasting and Physical Interpretability of Geomagnetic Storms Using XGBoost and SHAP. *The Astrophysical Journal Supplement Series*, 281(2), 41. https://doi.org/10.3847/1538-4365/ae0b6b
