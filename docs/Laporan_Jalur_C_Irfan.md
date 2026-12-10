# Pelaksanaan Jalur C — Muhammad Irfan Pratama

Nama: **Muhammad Irfan Pratama** · NIM: **25031554135**

## Acuan dan batas pekerjaan

Pelaksanaan mengikuti [proposal regresi Dst](proposal/Proposal_Project_Akhir_KA_Dst_Forecasting.docx) dan [pembagian tugas](Pembagian_Tugas_Project_Akhir_KA.docx), khususnya bagian **2.3**. Fokus Jalur C adalah evaluasi independen pada **Test Set (2024-2025)** untuk tiga model terkunci: Persistence Baseline, Linear Regression, dan Random Forest Regressor pada horizon 1 sampai 6 jam.

Jalur A menyediakan data bersih, 53 fitur, dan scaler. Jalur B menyerahkan enam model Linear Regression, enam model Random Forest final, serta prediksi berindeks waktu UTC pada Validation dan Test. Jalur C tidak melatih ulang maupun menyetel model: peran Jalur C adalah menghitung metrik Global, Storm-Only, berstrata Gonzalez dan rezim Extreme, Block Bootstrap 95% CI, studi kasus 2024, menghasilkan grafik, dan memverifikasi konsistensi angka terhadap tabel bersama.

Reproduksi memakai prediksi serah terima `artifacts/jalur_b/predictions/predictions_{val,test}.parquet` dan fungsi asli `src/evaluation.py` serta `src/plotting.py`. Semua keluaran baru ditempatkan di `artifacts/jalur_c/` tanpa menimpa data, kode, notebook master, model, tabel, maupun gambar bersama.

## 1. Sumber evaluasi dan prediksi serah terima

Sumber angka adalah prediksi serah terima Jalur B untuk seluruh baris yang lolos preprocessing asli Jalur A. Indeks setiap prediksi adalah **waktu asal prediksi (UTC)**, sehingga target `dst_t+h` dibandingkan dengan observasi Dst pada timestamp asal ditambah `h` jam.

| Partisi | Periode | Baris | Penggunaan di Jalur C |
|---|---|---:|---|
| Validation | 2022-2023 | 17.227 | Pembanding metrik Global Validation pada laporan |
| Test | 2024-2025 | 17.317 | Dasar seluruh metrik, strata, bootstrap, dan studi kasus |

Pemeriksaan masukan mencakup keselarasan indeks prediksi dengan indeks `DataSiap`, kecocokan seluruh target `dst_t+h`, dan kesamaan prediksi Persistence dengan `Dst(t)` pada keenam horizon. Kedua partisi bersih dipakai apa adanya; tidak ada baris yang dibuang atau diinterpolasi ulang oleh Jalur C.

## 2. Evaluasi Global dan Storm-Only

Evaluasi **Global** mencakup seluruh 17.317 jam Test. Evaluasi **Storm-Only** mengikuti protokol Ye dkk. (2025): setiap puncak `dst <= -75 nT` diperluas `+-24` jam, jendela yang tumpang tindih digabung, lalu metrik dihitung hanya bila timestamp target `t+h` berada di dalam jendela badai. Protokol ini menghasilkan **25 episode** dengan ukuran sampel **1.851-1.856 jam** per horizon.

Metrik yang dilaporkan adalah MAE, RMSE, MSE, R², dan Bias (`mean(y_pred - y_true)`, positif berarti meremehkan kedalaman badai). Tabel lengkap tersedia pada `tables/metrics_global_test.csv` dan `tables/metrics_storm_only_test.csv`.

| Horizon | Model | Global MAE | Global RMSE | Global R² | Storm-Only RMSE | Storm-Only R² |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `t+1` | Persistence | 3,38 | 5,56 | 0,958 | 12,20 | 0,950 |
| `t+1` | **Linear Regression** | **2,75** | **4,38** | **0,974** | **9,23** | **0,971** |
| `t+1` | Random Forest | 3,10 | 7,47 | 0,924 | 20,52 | 0,859 |
| `t+3` | Persistence | 6,76 | 11,31 | 0,825 | 25,99 | 0,773 |
| `t+3` | **Linear Regression** | **6,16** | **9,81** | **0,869** | **21,68** | **0,842** |
| `t+3` | Random Forest | 6,52 | 11,87 | 0,808 | 29,22 | 0,713 |
| `t+6` | Persistence | 9,54 | 16,69 | 0,620 | 40,95 | 0,435 |
| `t+6` | **Linear Regression** | **8,62** | **14,33** | **0,719** | **33,85** | **0,614** |
| `t+6` | Random Forest | 8,87 | 15,44 | 0,675 | 37,53 | 0,525 |

Linear Regression mencatat galat terendah secara Global dan Storm-Only pada semua horizon. Keunggulan ini tidak diuji signifikansinya di sini; ketidakpastian diukur pada bagian 3.

## 3. Evaluasi Berstrata dan Block Bootstrap 95% CI

Evaluasi berstrata memakai kelas intensitas Gonzalez dkk. (1994) ditambah rezim **Extreme** yang didefinisikan dari nilai minimum Dst data Train, yaitu `Dst < -234 nT`. Strata dihitung dari nilai **target** pada Test, bukan dari prediksi, sehingga setiap model diuji pada himpunan baris yang sama. Rezim Extreme berisi **33 jam** per horizon.

Temuan non-linearitas dan kegagalan ekstrapolasi terbaca pada strata berikut (`tables/metrics_stratified_test.csv`):

* **Moderate (`-100 < Dst <= -50 nT`, n = 947):** Random Forest lebih unggul daripada Linear Regression pada `h = 2..6` jam, misalnya `h=3` RMSE **15,03** vs `15,52` dan `h=6` **22,27** vs `23,69`. Pada `h=1` Linear Regression masih unggul (`6,87` vs `7,24`).
* **Extreme (`Dst < -234 nT`, n = 33):** Random Forest terbatas pada rentang daun data latih, dengan `min_pred` hanya **-194,69 nT** (`h=1`), **-173,87 nT** (`h=3`), dan **-171,20 nT** (`h=6`). Akibatnya RMSE melonjak ke **133,24**, **162,10**, dan **191,24 nT** dengan bias positif besar. Linear Regression mengekstrapolasi hingga `min_pred` **-442,00**, **-451,56**, dan **-430,84 nT**, menekan RMSE menjadi **33,17**, **79,93**, dan **136,74 nT**.

**Block Bootstrap 95% CI** memakai blok 24 jam dan **1.000 resampel** (`seed=42`) untuk memperhitungkan autokorelasi temporal data per jam. Selang kepercayaan dihitung terhadap timestamp target. Sebagian contoh RMSE (`tables/bootstrap_ci_test.csv`):

| Scope | Horizon | Persistence | Linear Regression | Random Forest |
| :---: | :---: | :---: | :---: | :---: |
| Global | `t+1` | 5,56 [4,85; 6,37] | 4,38 [3,86; 5,03] | 7,47 [4,31; 10,80] |
| Global | `t+3` | 11,31 [9,77; 13,03] | 9,81 [8,50; 11,41] | 11,87 [8,83; 15,44] |
| Global | `t+6` | 16,69 [13,91; 19,68] | 14,33 [12,02; 16,99] | 15,44 [12,07; 19,31] |
| Storm-Only | `t+1` | 12,20 [9,40; 15,13] | 9,23 [6,87; 11,63] | 20,52 [8,07; 32,26] |
| Storm-Only | `t+3` | 25,99 [19,85; 31,90] | 21,68 [15,96; 27,61] | 29,22 [16,06; 42,31] |
| Storm-Only | `t+6` | 40,95 [30,58; 51,17] | 33,85 [24,52; 43,27] | 37,53 [23,20; 51,42] |

Selang Random Forest pada Storm-Only jauh lebih lebar daripada Linear Regression, konsisten dengan galat ekstrem yang tidak stabil karena saturasi prediksi.

## 4. Studi Kasus Badai Ekstrem 2024

Dua badai terbesar Siklus Matahari ke-25 dianalisis pada jendela operasional masing-masing (144 jam × 3 horizon): **Badai G5 Mei 2024** dengan puncak **-406 nT** (`2024-05-11T02:00Z`) dan **Badai G4 Oktober 2024** dengan puncak **-333 nT** (`2024-10-11T01:00Z`). Tabel lengkap ada pada `tables/case_studies_summary.csv` dan deret waktu pada `tables/case_studies_2024.csv`.

| Event | Horizon | Persistence RMSE | Linear Regression RMSE | Random Forest RMSE | LR `min_pred` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mei 2024 G5 (-406 nT) | `h=1` | 21,59 | **17,32** | 58,00 | -442,00 |
| Mei 2024 G5 (-406 nT) | `h=3` | 43,97 | **41,71** | 71,12 | -451,56 |
| Mei 2024 G5 (-406 nT) | `h=6` | 72,69 | **66,55** | 81,89 | -430,84 |
| Okt 2024 G4 (-333 nT) | `h=1` | 14,49 | **12,40** | 32,89 | -347,72 |
| Okt 2024 G4 (-333 nT) | `h=3` | 33,95 | **30,79** | 45,61 | -341,82 |
| Okt 2024 G4 (-333 nT) | `h=6` | 56,68 | **46,87** | 56,38 | -309,49 |

Pada kedua badai, Linear Regression menghasilkan prediksi minimum yang lebih dalam daripada puncak observasi, sedangkan Random Forest berhenti di sekitar `-161` sampai `-195 nT`. Ini memperlihatkan bahwa keunggulan pohon keputusan pada badai menengah tidak terbawa ke badai puncak yang melewati batas data latih.

## 5. Visualisasi 8 Grafik 300 DPI

Delapan grafik resolusi 300 DPI dihasilkan dari fungsi `src/plotting.py` dan disimpan di `artifacts/jalur_c/figures/`:

| Berkas | Isi |
|---|---|
| `fig01_eda_dst_timeline_splits.png` | Lini masa Dst 2015-2025 dan batas split kronologis. |
| `fig02_eda_dst_vs_kp10_and_ccf.png` | Kontinuitas Dst vs Kp*10 dan korelasi silang kausal. |
| `fig03_multihorizon_degradation.png` | Degradasi RMSE/R² Global dan Storm-Only beserta selang bootstrap. |
| `fig04_stratified_and_extrapolation.png` | RMSE berstrata dan perilaku ekstrapolasi `h=3`. |
| `fig05_case_study_may2024_storm.png` | Studi kasus Multi-Horizon Badai G5 Mei 2024. |
| `fig06_case_study_oct2024_storm.png` | Studi kasus Multi-Horizon Badai G4 Oktober 2024. |
| `fig07_feature_interpretability.png` | Permutation importance RF dan koefisien LR terstandardisasi. |
| `fig08_ablation_with_vs_without_dst.png` | Perbandingan ablasi dengan vs tanpa histori Dst. |

## 6. Pemeriksaan reproduksi dan integritas

`tables/reference_comparison.csv` membandingkan tujuh tabel Jalur C terhadap CSV bersama di `artifacts/tables/`: metrik Global Test, Storm-Only Test, Berstrata Test, Bootstrap 95% CI, episode badai Test, dan dua berkas studi kasus 2024. Toleransi numerik ditetapkan `rtol=1e-7` dan `atol=1e-8`. Kunci baris (horizon, model, stratum, scope, event) dicocokkan satu-ke-satu sebelum kolom numerik dibandingkan.

Selisih absolut terbesar yang teramati adalah **1,82 × 10⁻¹²** (kolom MSE Storm-Only), jauh di bawah toleransi. Dengan demikian, evaluasi Jalur C mereproduksi hitungan tabel bersama sampai galat pembulatan mesin.

Selain itu, SHA-256 dari **79 berkas** bersama (kode `src/`, data, `artifacts/tables/`, `artifacts/figures/`, `artifacts/models/`, `artifacts/jalur_b/`, notebook 01-02, konteks, dan `.gitignore`) direkam sebelum eksekusi dan diperiksa kembali sesudahnya. Daftar berkas yang berubah kosong.

Keterbatasan yang perlu dibaca bersama angka:

* Jalur C mengevaluasi **prediksi serah terima**; jalur ini tidak membuktikan bahwa pelatihan ulang model menghasilkan prediksi yang identik.
* Preprocessing Jalur A dipertahankan: interpolasi linear internal dapat memakai observasi setelah waktu asal prediksi, sehingga belum membuktikan kausalitas operasional.
* Block Bootstrap 24 jam mengurangi, tetapi tidak menghapus sepenuhnya, ketergantungan antarblok.
* Definisi episode badai (`<= -75 nT`, `+-24` jam) dan ambang Extreme (`< -234 nT`) memengaruhi ukuran sampel dan tidak universal.

## 7. Reproduksi dan serah terima

Dari root repositori, dengan dependensi pada `requirements.txt`:

```bash
python scripts/run_jalur_b.py            # bila prediksi serah terima belum tersedia
python scripts/run_jalur_c.py
```

Untuk eksekusi berikutnya gunakan direktori baru agar hasil lama tidak ditimpa:

```bash
python scripts/run_jalur_c.py --output-dir artifacts/jalur_c_ulangan
```

Skrip menolak direktori keluaran yang sudah ada dan memastikan keluaran tetap di bawah `artifacts/`. Sumber prediksi dapat diarahkan melalui `--predictions-dir`.

| Luaran di `artifacts/jalur_c/` | Kegunaan |
|---|---|
| `tables/metrics_global_test.csv`, `metrics_storm_only_test.csv` | Metrik Global dan Storm-Only Test. |
| `tables/metrics_stratified_test.csv` | Metrik berstrata Gonzalez dan rezim Extreme. |
| `tables/bootstrap_ci_test.csv` | Block Bootstrap 95% CI Global dan Storm-Only. |
| `tables/test_storm_events.csv` | Daftar 25 episode badai Test. |
| `tables/case_studies_summary.csv`, `case_studies_2024.csv` | Ringkasan dan deret waktu badai 2024. |
| `tables/reference_comparison.csv` | Perbandingan terhadap CSV bersama. |
| `figures/fig01..fig08*.png` | Delapan grafik 300 DPI. |
| `predictions/predictions_{val,test}.parquet` | Salinan prediksi serah terima berindeks waktu. |
| `run_summary.json` | Invariant, lingkungan, integritas, dan keterbatasan. |

## 8. Hasil eksekusi pada workspace ini

Eksekusi lengkap selesai dalam **7,75 detik** memakai prediksi serah terima Jalur B pada Python 3.14.4 dan scikit-learn 1.9.1. Seluruh **25 episode badai**, **33 jam Extreme per horizon**, **18 baris metrik Global**, dan **108 baris Bootstrap CI** terverifikasi oleh pemeriksaan invariant di dalam skrip.

Tujuh tabel evaluasi cocok dengan CSV bersama dalam toleransi `rtol=1e-7`, `atol=1e-8`, dengan selisih absolut terbesar **1,82 × 10⁻¹²**. Delapan grafik 300 DPI berhasil dibuat ulang, dan **0 dari 79 berkas bersama** berubah byte demi byte.

Kuartet temuan utama yang dilaporkan Jalur C:

1. Linear Regression konsisten terbaik secara Global dan Storm-Only pada `h = 1..6`, dengan RMSE Global **4,38 nT** (`h=1`) hingga **14,33 nT** (`h=6`).
2. Random Forest lebih unggul pada badai Moderate (`-100 < Dst <= -50 nT`) untuk `h = 2..6`, misalnya `h=3` RMSE **15,03** vs **15,52 nT**.
3. Random Forest tersaturasi pada batas data latih (`min_pred` sekitar `-171` sampai `-195 nT`) dan gagal pada 33 jam Extreme; Linear Regression dapat mengekstrapolasi hingga `-430` sampai `-453 nT`.
4. Selang Block Bootstrap Random Forest pada Storm-Only jauh lebih lebar, menandakan prediksi ekstrem yang tidak stabil dibanding Linear Regression.
