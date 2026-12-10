# Pelaksanaan Jalur B — Najwan Farhan Kusuma

Nama: **Najwan Farhan Kusuma** · NIM: **25031554045**

## Acuan dan batas pekerjaan

Pelaksanaan mengikuti [proposal regresi Dst](proposal/Proposal_Project_Akhir_KA_Dst_Forecasting.docx) dan [pembagian tugas](Pembagian_Tugas_Project_Akhir_KA.docx), khususnya bagian 2.2. Target tetap indeks Dst kontinu dalam nT, dengan tiga pembanding: Persistence Baseline, Linear Regression, dan Random Forest Regressor. Horizon tetap 1 sampai 6 jam.

Jalur A menyediakan data, fitur, scaler, dan diagnosis VIF. Jalur B melatih model, memilih parameter RF menggunakan Validation, menafsirkan koefisien/importance, dan mengaudit waktu komputasi. Pelatihan ablasi dikoordinasikan dengan Jalur A. Evaluasi rinci Test, Storm-Only, strata, bootstrap, studi kasus 2024, dan visualisasi akhir tetap diintegrasikan oleh Jalur C.

Reproduksi memakai fungsi asli tanpa mengubah `src`, data, notebook master, proposal, maupun tabel/model bersama. Semua hasil baru ditempatkan di `artifacts/jalur_b/`. Perubahan README menyelaraskan tanggung jawab dan menjelaskan cara reproduksi.

## 1. Sumber data dan pemeriksaan masukan

Sumber: NASA GSFC SPDF OMNI2 Hourly, <https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/>. Data lokal memakai `data/interim/omni2_raw_2015_2025.parquet` melalui `prepare_datasets(save_tables=False)`. Tidak dilakukan pengunduhan ulang atau perubahan data interim.

| Partisi | Periode | Baris setelah preprocessing asli | Penggunaan |
|---|---|---:|---|
| Train | 2015–2021 | 60.844 | Fit StandardScaler, LR, dan RF |
| Validation | 2022–2023 | 17.227 | Pemilihan parameter RF dan permutation importance |
| Test | 2024–2025 | 17.317 | Prediksi dan metrik setelah parameter dipilih; serah terima ke C |

Pemeriksaan eksekusi mencakup 53 fitur lengkap, 45 fitur ablasi, enam target, indeks waktu unik, keselarasan indeks X–y, dan tidak adanya nilai nonfinite. Setiap target `dst_t+h` dibandingkan langsung dengan observasi Dst pada timestamp asal ditambah h jam. Jumlah sampel dan mean scaler dibandingkan dengan Train.

Status Final/Provisional Dst mengikuti metadata dataset dan proposal yang sudah ada; reproduksi tidak memperbarui status data dari penyedia.

## 2. Persistence dan Linear Regression

Untuk setiap waktu asal t dan horizon h=1,…,6:

\[
y_h(t)=Dst(t+h),\qquad \widehat y_h^{Persistence}(t)=Dst(t).
\]

Persistence tidak dilatih dan memakai nilai Dst asli, bukan Dst yang sudah diskalakan. Keenam prediksinya diperiksa sama persis dengan Dst(t).

Linear Regression memiliki enam estimator terpisah. Setiap estimator di-fit pada fitur Train yang distandardisasi dan target horizonnya sendiri. Prediksi horizon lebih pendek tidak menjadi masukan horizon berikutnya. Target tetap dalam nT.

Koefisien disimpan pada `tables/linear_coefficients.csv`: 53 fitur × 6 horizon = 318 baris, dengan intercept, tanda koefisien, nilai absolut, dan peringkat. Koefisien berarti perubahan prediksi Dst dalam nT per kenaikan satu simpangan baku fitur, dengan fitur lain dianggap tetap. Diagnosis VIF dari A diperlukan karena hubungan aljabar dan korelasi antar-lag membuat koefisien individual tidak layak ditafsirkan sebagai pengaruh sebab-akibat.

## 3. Penyetelan Random Forest

| Komponen | Konfigurasi asli |
|---|---|
| `max_depth` | 12, 18, 24, None |
| `min_samples_leaf` | 3, 8 |
| `max_features` | sqrt, 0.35 |
| Horizon penyaringan | 1, 3, 6 |
| Jumlah percobaan | 16 kombinasi × 3 horizon = 48 |
| RF penyaringan | 50 pohon, `max_samples=0.5` |
| Kriteria pemilihan | RMSE Validation terkecil pada setiap horizon perwakilan |
| RF final | 200 pohon, `max_samples=None`, `random_state=42`, `n_jobs=-1` |

Setiap kandidat di-fit pada Train dan dinilai pada Validation. Parameter h=1 diterapkan ke h=1,2; parameter h=3 ke h=3,4; parameter h=6 ke h=5,6. Keenam model final tetap di-fit pada Train 2015–2021, bukan gabungan Train dan Validation.

Penyaringan dan model final mempunyai jumlah pohon serta subsampling berbeda. Oleh karena itu, `rf_tuning_validation.csv` berisi skor penyaringan, sedangkan `metrics_global_val.csv` berisi skor model final. Hasil Test tidak digunakan untuk mengubah grid, memilih parameter, atau memilih horizon perwakilan.

## 4. Interpretabilitas dan ablasi

MDI dihitung dari enam RF final dan menghasilkan 318 baris. Permutation importance memakai Validation untuk h=1,3,6, `scoring='neg_root_mean_squared_error'`, lima pengulangan, `max_samples=0.3`, dan seed 42. Mean dan simpangan baku disimpan bersama MDI pada `rf_feature_importance.csv`.

Nilai permutation positif menunjukkan penurunan skor ketika fitur diacak, yang berkaitan dengan kenaikan RMSE. Perbandingan tetap memperhatikan bahwa pengacakan dapat membentuk kombinasi fitur yang tidak lazim dan fitur berkorelasi dapat saling menggantikan informasi. MDI mengukur kontribusi pemisahan pohon pada data latih dan tidak otomatis menunjukkan pengaruh fisika terbesar.

Pada scikit-learn 1.8.0, skor baseline permutation dihitung pada seluruh Validation, sedangkan skor pengacakan dengan `max_samples=0.3` memakai subset. Perbedaan himpunan penilaian dapat memberi pergeseran nilai importance. Nilai negatif, terutama yang muncul pada h=6, tidak langsung membuktikan fitur merugikan model. Konfigurasi asli dipertahankan agar angka tetap dapat dibandingkan dengan referensi.

Pembahasan meninjau histori Dst bersama `bz_gsm`, `bs`, `vsw`, `ey`, `pdyn`, dan `vbs`. Bz selatan/Bs dan kopling Vsw–Bs terkait injeksi energi; Pdyn berkaitan dengan kompresi magnetosfer. Tanda koefisien kondisional dapat berbeda dari ekspektasi hubungan sederhana karena kolinearitas dan keberadaan fitur turunan.

Ablasi mengikuti fungsi asli pada h=3 dan h=6: hapus `dst`, `delta_dst_1h`, `delta_dst_3h`, dan lima lag Dst. Model menggunakan 45 fitur tersisa, termasuk indeks pendukung non-Dst; istilah ini tidak berarti seluruh fitur hanya sensor angin surya. RF ablasi memakai parameter model penuh sesuai rancangan yang sudah ada. Metrik Validation/Test disimpan tanpa menimpa hasil ablasi bersama.

## 5. Efisiensi komputasi

`compute_efficiency.csv` mencatat 18 kombinasi model–horizon. Waktu fit diukur menggunakan `time.perf_counter()`. Latensi inferensi memakai median lima pengulangan prediksi pada seluruh batch Test, kemudian dinormalisasi menjadi milidetik per 1.000 sampel. Total waktu fit 48 kandidat RF dicatat terpisah pada `run_summary.json`.

Rumus dan prosedur pengukuran asli dipertahankan. Batas interpretasinya:

- Tidak ada warm-up eksplisit pada fungsi pengukuran asli.
- Angka inferensi merupakan normalisasi batch besar, bukan latensi satu permintaan atau pengukuran langsung batch berukuran 1.000.
- Pengukuran Persistence mengembalikan array yang sudah ada, sehingga tidak mencakup pembentukan atau penyalinan prediksi.
- Waktu bergantung perangkat keras, thread, dan versi pustaka. Waktu eksekusi baru tidak menjadi pengganti angka pada proposal.

Versi Python/pustaka, platform, CPU, affinity, dan informasi thread disimpan dalam ringkasan eksekusi. Lingkungan eksekusi di sesi ini menggunakan virtual environment terpisah pada `/tmp/opencode/geomagnetic-b-venv`.

## 6. Pemeriksaan reproduksi dan integritas

`tables/reference_comparison.csv` membandingkan audit pembersihan, hasil 48 kandidat, metrik model final, koefisien, importance, dan ablasi dengan CSV bersama. Toleransi numerik ditetapkan `rtol=1e-7` dan `atol=1e-8`. Waktu komputasi dan peringkat fitur yang seri tidak menjadi syarat kesamaan. Kecocokan berarti hasil reproduksi mendekati perhitungan tersimpan pada toleransi tersebut, bukan jaminan validitas seluruh asumsi metodologi.

SHA-256 masukan, kode bersama, notebook master, serta tabel/model/gambar bersama direkam sebelum eksekusi lalu diperiksa kembali. Daftar berkas yang berubah harus kosong. Folder keluaran yang sudah ada ditolak agar eksekusi ulang tidak menimpa hasil sebelumnya.

Preprocessing A dipertahankan: interpolasi linear internal dapat memakai observasi setelah waktu asal prediksi; `limit=6` juga dapat mengisi sebagian celah yang panjang totalnya lebih dari enam jam. Pemisahan kronologis melindungi batas partisi, tetapi tidak cukup untuk membuktikan seluruh masukan tersedia secara operasional pada t. Keterbatasan ini dicatat tanpa mengubah perhitungan atau data anggota lain.

## 7. Reproduksi dan serah terima

Dari root repositori, dalam lingkungan Python yang memiliki pip:

```bash
python -m pip install -r requirements-jalur-b.txt
python scripts/run_jalur_b.py
```

Untuk eksekusi berikutnya gunakan direktori baru:

```bash
python scripts/run_jalur_b.py --output-dir artifacts/jalur_b_ulangan
```

Notebook [02_jalur_b_najwan.ipynb](../notebooks/02_jalur_b_najwan.ipynb) menjalankan eksperimen jika belum tersedia ringkasan lengkap, atau membaca hasil yang sudah ada. Direktori baru yang belum selesai memerlukan pemeriksaan sebelum eksekusi ulang; gunakan direktori lain agar hasil parsial tetap tersimpan.

| Luaran di `artifacts/jalur_b/` | Kegunaan |
|---|---|
| `models/lr_h1.joblib` … `lr_h6.joblib` | Enam model linear |
| `models/rf_h1.joblib` … `rf_h6.joblib` | Enam RF final |
| `models/*_no_dst_h3.joblib`, `*_no_dst_h6.joblib` | Model ablasi |
| `models/standard_scaler.joblib` | Scaler Train untuk urutan fitur yang tercatat |
| `predictions/predictions_val.parquet`, `predictions_test.parquet` | Target dan prediksi semua horizon, berindeks `forecast_origin_utc` |
| `tables/*.csv` | Tuning, validasi, koefisien, importance, ablasi, efisiensi, dan perbandingan |
| `run_summary.json` | Parameter final, urutan fitur/target, lingkungan, integritas, dan keterbatasan |

Model joblib berukuran besar diserahkan sebagai artefak lokal; pembuatan hasil tidak otomatis mengunggah atau melakukan commit. Jalur C dapat menggunakan prediksi berindeks waktu dan model tersebut untuk evaluasi rinci serta integrasi akhir.

## 8. Hasil eksekusi pada workspace ini

Eksekusi lengkap tanpa cache RF selesai dalam **331,19 detik**. Terdapat enam model LR, enam RF final, empat model ablasi, dan satu scaler tersimpan. Model serta scaler telah dimuat ulang dan prediksinya dicocokkan dengan berkas serah terima pada Validation/Test, termasuk timestamp target paling ekstrem.

Seluruh **25 pemeriksaan kolom numerik/pilihan konfigurasi** cocok dengan CSV referensi dalam toleransi yang ditetapkan. Selisih absolut terbesar koefisien LR sekitar **9,46 × 10⁻¹⁴**; selisih RMSE Global Validation/Test paling besar sekitar **3,55 × 10⁻¹⁵ nT**. Dengan demikian, hasil baru mereproduksi hitungan yang sudah ada sampai galat pembulatan numerik.

RMSE Validation model final, dalam nT:

| Horizon | Persistence | Linear Regression | Random Forest |
|---|---:|---:|---:|
| 1 jam | 4,3975 | 3,3884 | 3,5589 |
| 2 jam | 7,1111 | 5,7304 | 5,8110 |
| 3 jam | 8,9068 | 7,4896 | 7,5379 |
| 4 jam | 10,2529 | 8,7198 | 8,7509 |
| 5 jam | 11,4190 | 9,6346 | 9,6853 |
| 6 jam | 12,4769 | 10,4094 | 10,4959 |

Kedua model terlatih mengungguli Persistence pada keenam horizon Validation. LR menghasilkan RMSE sedikit lebih rendah daripada RF pada semua horizon tersebut. Besar selisih ini tidak dinyatakan sebagai bukti signifikansi statistik; evaluasi ketidakpastian Test tetap bagian C.

Konfigurasi RF terpilih kembali sama dengan proposal:

| Horizon final | `max_depth` | `min_samples_leaf` | `max_features` | RMSE Validation screening |
|---|---|---:|---:|---:|
| 1, 2 | None | 3 | 0,35 | 3,6238 |
| 3, 4 | None | 8 | 0,35 | 7,5988 |
| 5, 6 | 24 | 8 | 0,35 | 10,5019 |

MDI `dst` menurun dari **0,4225** pada h=1 menjadi **0,3710** pada h=3 dan **0,3016** pada h=6, tetapi tetap menduduki peringkat teratas. Lima fitur dengan MDI tertinggi pada ketiga horizon adalah `dst` dan lag Dst 1, 2, 3, serta 6 jam. Ini menunjukkan ketergantungan prediksi jangka pendek pada histori Dst. Di antara fitur fisika yang ditinjau, permutation h=1 menempatkan `vbs` dan `ey` di atas `bz_gsm`, `bs`, `pdyn`, dan `vsw`; pada h=3 `ey` dan `vbs` tetap memberi nilai positif. Koefisien LR `bs` dan `pdyn` pada h=3 masing-masing sekitar **−2,7226** dan **−2,5325 nT per SD**. Interpretasi tetap mempertimbangkan kolinearitas serta batas permutation di bagian 4.

Waktu fit 48 kandidat RF berjumlah **70,32 detik**. Pada mesin eksekusi ini, fit LR memerlukan **0,0875–0,1101 detik/horizon** dan RF final **12,94–17,79 detik/horizon**. Inferensi yang dinormalisasi per 1.000 sampel berada pada **0,0376–0,0499 ms** untuk LR dan **8,95–9,86 ms** untuk RF. Angka ini merupakan pengukuran mesin saat ini dengan prosedur asli, bukan perubahan efisiensi algoritma atau pengganti angka proposal.

Notebook khusus B selesai menjalankan **6 sel kode tanpa galat**. Pemeriksaan menyeluruh terhadap 74 berkas yang telah ada sebelum pekerjaan menemukan hanya **README.md** yang berubah; **73 berkas lainnya identik byte demi byte**, termasuk pekerjaan anggota 1. Bukti pemeriksaan tersimpan pada `artifacts/jalur_b/preservation_audit.json`. Audit internal pipeline juga memverifikasi 52 berkas bersama tanpa perubahan.
