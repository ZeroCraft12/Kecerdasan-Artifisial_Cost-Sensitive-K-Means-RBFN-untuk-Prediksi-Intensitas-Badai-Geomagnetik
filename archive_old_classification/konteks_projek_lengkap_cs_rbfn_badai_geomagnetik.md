# Konteks Projek Lengkap: Project Akhir Kecerdasan Artifisial

**Judul Projek:** *Klasifikasi Empat Kelas Intensitas Badai Geomagnetik dari Data Angin Surya NASA OMNI2 Menggunakan Cost-Sensitive K-Means RBFN*

**Mata Kuliah:** Kecerdasan Artifisial (Semester Gasal 2026/2027)  
**Program Studi:** S1 Sains Data, FMIPA, Universitas Negeri Surabaya  
**Skala Tim:** 3 Mahasiswa  

---

## 1. Ringkasan Eksekutif & Tujuan Ilmiah
Projek ini membangun sistem peringatan dini (*early warning forecasting*) intensitas badai geomagnetik untuk horizon waktu **3 jam ($t+3$) dan 6 jam ($t+6$) ke depan** menggunakan data observasi angin surya per jam dari **NASA OMNI2 (2015-2025)**.

Masalah inti yang diselesaikan adalah **ketimpangan kelas ekstrem (*extreme class imbalance*)** pada data cuaca antariksa, yaitu kondisi tenang (*Quiet*, $D_{st} > -30\text{ nT}$) mendominasi `88,90%` data (`85.725` jam), sementara badai intens (*Intense*, $D_{st} \le -100\text{ nT}$) hanya `0,41%` (`394` jam dari `96.432` jam) namun berdampak katastropik bagi satelit, GPS, dan jaringan listrik darat.

Projek ini memiliki dua poros kontribusi utama:
1. **Kontribusi Algoritmis (*From Scratch*):** Merancang dan mengimplementasikan **Cost-Sensitive K-Means Radial Basis Function Network (`CS-RBFN`)** dari nol di `NumPy` dengan menyatukan dua fondasi materi kuliah (**Stratified K-Means & Gaussian Similarity** + **Adaline / Weighted Ridge**) ditambah penalti biaya asimetris.
2. **Kontribusi Empiris (*Fair Benchmarking*):** Mengevaluasi `CS-RBFN` secara ketat dan bebas kebocoran waktu (*Chronological Split*) melawan **4 model pembanding** representatif lintas paradigma (**KNN**, **Random Forest**, **MLP**, dan **XGBoost**), dilengkapi estimasi interval kepercayaan **Bootstrap 95% CI** pada periode uji 2024-2025 serta audit interpretabilitas fisika (**TreeSHAP pada XGBoost vs sentroid CS-RBFN dan SOM**).

---

## 2. Rumusan Masalah & Hipotesis Riset
1. **R1 (Uji Ablasi CS-RBFN):** Seberapa besar peningkatan *True Skill Statistic (TSS)* dan *PR-AUC* kelas badai (*Moderate* dan *Intense*) saat beralih dari *Linear Adaline* (V0) $\rightarrow$ *Standard K-Means RBFN* (V1) $\rightarrow$ *CS-RBFN (Fixed $\sigma$)* (V2) $\rightarrow$ *CS-RBFN Final* (V3: *Stratified K-Means + Adaptive $\sigma_j$ + Cost Matrix*) pada horizon $t+3$ dan $t+6$ jam?
2. **R2 (Komparasi 5 Model):** Bagaimana performa `CS-RBFN` dibandingkan 4 model pembanding (`KNN`, `Random Forest`, `MLP`, dan `XGBoost`) pada *lead time* 3 dan 6 jam dengan protokol penyetelan dan penanganan *imbalance* yang setara?
3. **R3 (*Trade-Off* Komputasi & Generalisasi Siklus):** Bagaimana keseimbangan antara skor peringatan dini, kalibrasi probabilitas (*Brier Score*), waktu latih, dan latensi inferensi saat kelima model diuji pada puncak Siklus Matahari ke-25 (2024-2025)?
4. **R4 (Konsistensi Fisika / XAI):** Apakah fitur angin surya paling dominan menurut **TreeSHAP (XGBoost)** dan **sentroid CS-RBFN/SOM** konsisten dengan teori fisika rekoneksi magnetosfer (dominasi komponen $B_z$ selatan, $V_{sw}$, $E_y$, dan $P_{dyn}$)?

---

## 3. Spesifikasi Dataset & Strategi Anti-Leakage

### 3.1 Sumber Data Resmi (Non-Kaggle)
* **Nama Dataset:** NASA Goddard Space Flight Center (GSFC), **OMNI2 Hourly Dataset**
* **Direktori File Tahunan:** `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/` (`omni2_2015.dat` s.d. `omni2_2025.dat`)
* **Dokumentasi Kolom & *Fill Values*:** `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text`
* **Skala Data:** `96.432` baris mentah jam-jaman (`2015-01-01` s.d. `2025-12-31` UTC, `0` duplikat, `55` kolom mentah di `.dat`, `21` variabel terpilih plus `timestamp_utc`) sebelum rekayasa fitur *time-lag* dan *filtering* celah panjang (jauh melampaui syarat minimal 1.000 baris & 20 kolom).

### 3.2 Variabel Fisik Inti & Rekayasa Fitur
* **Medan Magnet Antarplanet (IMF):** $|B|$ (*Scalar B*), $B_x, B_y, B_z$ (koordinat GSM/GSE), $\sigma_{|B|}, \sigma_{B_z}$.
* **Plasma Angin Surya:** Kecepatan plasma ($V_{sw}$), kerapatan proton ($N_p$), suhu proton ($T_p$), tekanan dinamis ($P_{dyn}$), medan listrik ($E_y$), *Plasma Beta*, dan *Alfvén Mach Number*.
* **Indeks Geomagnetik & Aktivitas Surya (Waktu $\le t$):** $D_{st}(t)$, $K_p(t)$, $AE(t)$, fluks radio $F_{10.7}$, dan jumlah bintik matahari (*Sunspot Number*).
* **Fitur *Time-Lag* & Dinamika:** Nilai tunda $t-1, t-3, t-6, t-12$ jam untuk variabel kunci ($B_z, V_{sw}, P_{dyn}, E_y, D_{st}$), gradien perubahan ($\Delta B_z, \Delta D_{st}$), serta statistik jendela kausal (*rolling min* $B_z$ 6 jam dan *rolling mean* $V_{sw}$ 6 jam).

### 3.3 Definisi Target Multi-Kelas ($D_{st}$ pada $t+3$ dan $t+6$ jam)
Dataset NASA OMNI2 tidak menyediakan kolom label kelas badai bawaan. Kolom `dst` merupakan indeks numerik kontinu dalam satuan nT yang bersumber dari **World Data Center (WDC) for Geomagnetism, Kyoto University**. Label 4 kelas target (*Quiet*, *Weak*, *Moderate*, *Intense*) diturunkan langsung dari nilai `dst` pada horizon $t+3$ dan $t+6$ jam mengacu pada ambang batas standar **Gonzalez et al. (1994)** (`-30`, `-50`, dan `-100 nT`).

**Catatan Status Data *Provisional Dst*:** Berdasarkan dokumentasi NASA SPDF OMNIWeb dan WDC Kyoto (diakses saat akuisisi data 2026-12-06), rekaman `dst` tahun **2015-2020** berstatus **Final Dst**, sedangkan periode **2021-2025** (mencakup Train 2021, Validation 2022-2023, dan Test 2024-2025) berstatus **Provisional Dst** (telah melalui penyaringan derau visual, namun berpotensi mengalami penyesuaian garis dasar minor saat difinalisasi oleh WDC Kyoto).

| Kelas | Label | Ambang Indeks $D_{st}$ | Proporsi Total (2015-2025) | Proporsi Train (2015-2021) | Bobot Awal $c_y = \sqrt{n_{\text{Quiet}}/n_y}$ |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **0** | *Quiet* | $D_{st} > -30\text{ nT}$ | `88,90%` (85.725) | `90,71%` (55.666) | `1,00` |
| **1** | *Weak* | $-50 < D_{st} \le -30\text{ nT}$ | `7,90%` (7.619) | `7,07%` (4.339) | `3,58` |
| **2** | *Moderate* | $-100 < D_{st} \le -50\text{ nT}$ | `2,79%` (2.694) | `2,02%` (1.237) | `6,71` |
| **3** | *Intense* | $D_{st} \le -100\text{ nT}$ | `0,41%` (394) | `0,21%` (126) | `21,02` |

*Catatan bobot biaya:* Nilai $c_y = \sqrt{n_{\text{Quiet}} / n_y}$ (`1,00; 3,58; 6,71; 21,02`) diturunkan secara eksklusif dari himpunan **Train (2015-2021)** agar tidak terjadi kebocoran informasi distribusi validasi atau uji, lalu dapat disetel lebih lanjut pada *Validation Set* (2022-2023).

### 3.4 Aturan Pembersihan & Validasi Kronologis
1. **Konversi *Fill Values*:** Seluruh kode cacat sensor resmi NASA untuk 21 variabel terpilih sesuai spesifikasi `data/raw/omni2.text` (`999.9`, `999.99`, `9999.`, `9999999.`, `99.99`, `99`, `999`, `99999`, `9999`) wajib diubah menjadi `NaN`.
2. **Interpolasi Terbatas + *Missing Flag*:** Interpolasi linear hanya untuk celah $\le 3\text{-}6$ jam; tambahkan kolom biner `missing_flag` agar informasi gangguan instrumen tetap terekam. Baris dengan target $D_{st}(t+\text{lead})$ yang hilang dihapus.
3. **Chronological Split (Dilarang *Random Split*):**
   * **Train Set:** 2015-2021 (`61.368` baris / `63,64%`: `55.666` *Quiet*, `4.339` *Weak*, `1.237` *Moderate*, `126` *Intense*), untuk *fit* `RobustScaler`, sentroid K-Means/SOM, bobot biaya awal $c_y$, dan pelatihan model.
   * **Validation Set:** 2022-2023 (`17.520` baris / `18,17%`: `15.394` *Quiet*, `1.552` *Weak*, `510` *Moderate*, `64` *Intense*), untuk *hyperparameter tuning* (`Grid Search` / `Randomized Search`) dan penyetelan *cost weights*.
   * **Test Set Murni:** 2024-2025 (`17.544` baris / `18,19%`: `14.665` *Quiet*, `1.728` *Weak*, `947` *Moderate*, `204` *Intense*), bertepatan dengan puncak Siklus Matahari ke-25 (mencakup Badai G5 Mei 2024 dengan puncak `Dst = -406 nT` pada `2024-05-11T02:00:00+00:00`).

---

## 4. Formulasi Matematis Model Usulan (`CS-RBFN` From Scratch)

Arsitektur **Cost-Sensitive K-Means RBFN** terdiri dari dua lapisan:

1. **Lapisan 1: Stratified K-Means & Aktivasi Gaussian Lokal:**
   Untuk mencegah K-Means biasa menumpuk seluruh sentroid di kelas *Quiet*, jumlah sentroid $M$ dialokasikan secara terstratifikasi lintas 4 kelas ($\mu_1, \dots, \mu_M$). Lebar lokal $\sigma_j$ dihitung dari rata-rata jarak ke $k$ sentroid terdekat. Vektor fitur $x$ dipetakan menjadi:
   $$\Phi_j(x) = \exp\!\left(-\frac{\|x - \mu_j\|_2^2}{2\sigma_j^2}\right), \quad j = 1, \dots, M$$

2. **Lapisan 2: Cost-Sensitive Adaline / Weighted Ridge:**
   Fungsi rugi Adaline diberi bobot penalti kelas asimetris $c_{y_i}$ dan regularisasi $L_2$:
   $$\mathcal{L}(W) = \sum_{i=1}^{N} c_{y_i} \left\| y_i - W^T \Phi(x_i) \right\|_2^2 + \lambda \|W\|_F^2$$
   Solusi bentuk tertutup (*Weighted Ridge*):
   $$W^* = (\Phi^T C \Phi + \lambda I)^{-1} \Phi^T C Y$$
   *(Alternatif iteratif via Cost-Sensitive Delta Rule juga diuji sebagai pembanding konvergensi).*

### Skenario Uji Ablasi Internal
* **V0:** *Linear Adaline* polos (tanpa lapisan RBF, tanpa bobot biaya).
* **V1:** *Standard K-Means RBFN* (dengan lapisan Gaussian, biaya simetris).
* **V2:** *CS-RBFN (Fixed $\sigma$)* (dengan matriks biaya $c_y$, lebar $\sigma$ global).
* **V3 (Final):** *CS-RBFN (Stratified K-Means + Adaptive $\sigma_j$ + Cost Matrix)*.

---

## 5. Desain Benchmark 5 Model & Protokol Evaluasi

### 5.1 Daftar 5 Model & Analisis Topologi EDA
* **Usulan (1):** `CS-RBFN` (*from scratch* di `NumPy`).
* **Model Pembanding (4):** `KNN` (*K-Nearest Neighbors*), `Random Forest`, `MLP` (*Multi-Layer Perceptron*, `scikit-learn`) dengan pembobotan sampel atau *early stopping* di lingkungan CPU, dan `XGBoost`.
* **Analisis Topologi EDA:** `SOM` (*Self-Organizing Map*) digunakan pada tahap eksplorasi data latih (2015-2021) untuk memetakan topologi rezim angin surya dan memvisualisasikan *U-Matrix*.

### 5.2 Protokol *Tuning* & Metrik Evaluasi
* **Anggaran Tuning Adil:** `Grid Search` / `Randomized Search` sistematis pada *Validation Set* (2022-2023), dengan penanganan *class imbalance* (*class weights* / *sample weights*) yang seragam lintas model.
* **Metrik Primer:** **True Skill Statistic (TSS)** $= \text{TPR} - \text{FPR} \in [-1, +1]$ (kebal *imbalance*, tebakan konstan bernilai $0$).
* **Metrik Sekunder:** **PR-AUC** (khusus kelas *Moderate* & *Intense*), **Macro F1-Score**, **Brier Score** (kalibrasi probabilitas), serta **Waktu Latih (detik)** & **Latensi Inferensi (ms/1.000 sampel)**.
* **Estimasi Ketidakpastian:** **Bootstrap 95% Confidence Interval (CI)** terhadap skor TSS (`1.000` *resampel*) pada *Test Set* 2024-2025 untuk menguji signifikansi dan kestabilan selisih performa antarmodel.
* **Audit XAI Fisika:** Perbandingan fitur terpenting antara **TreeSHAP (XGBoost)** dan **sentroid CS-RBFN serta peta topologi SOM**.

---

## 6. Struktur Repositori Kode yang Disarankan
```text
space-weather-cs-rbfn/
├── data/
│   ├── raw/                  # omni2_2015.dat ... omni2_2025.dat + omni2.text
│   └── processed/            # omni2_clean_hourly.parquet, train/val/test.parquet
├── src/
│   ├── data_loader.py        # Parsing fixed-width NASA OMNI2 & konversi fill values
│   ├── features.py           # Rekayasa time-lag, rolling, pelabelan kelas, & chronological split
│   ├── cs_rbfn.py            # Implementasi CostSensitiveRBFN from scratch (NumPy)
│   ├── som_analysis.py       # Pemetaan topologi SOM & U-Matrix pada EDA
│   ├── train_baselines.py    # 4 model pembanding (KNN, RF, MLP, XGBoost) + Grid/Random Search
│   └── evaluate_stats.py     # TSS, PR-AUC, Brier, Bootstrap 95% CI, TreeSHAP
├── notebooks/
│   ├── 01_eda_omni2.ipynb
│   ├── 02_ablation_cs_rbfn.ipynb
│   └── 03_benchmark_and_xai.ipynb
└── docs/                     # Proposal, pembagian tugas, diagram, & laporan
```

---

## 7. Referensi Publikasi Internasional Acuan

Pembaruan 2026-12-07: perampingan daftar pustaka menjadi tepat **5 referensi inti** yang divalidasi melalui Consensus dan selaras 1-ke-1 dengan proposal akhir.

### 7.1 Status Verifikasi 5 Referensi Terpilih
| No. | Referensi | Status | Peran & Detail Verifikasi (Consensus) |
| :---: | :--- | :---: | :--- |
| 1 | Gonzalez, W. D., et al. (1994). *What is a geomagnetic storm?* JGR: Space Physics. | **VALID** | Terverifikasi via Consensus (`10.1029/93ja02867`), vol. 99(A4), hlm. 5771-5792. Dasar fisika badai geomagnetik ($B_z$ selatan, $V_{sw}$, $E_y$, $P_{dyn}$, arus cincin) serta ambang batas 4 kelas `Dst` (`-30`, `-50`, `-100 nT`). |
| 2 | Moody, J., & Darken, C. J. (1989). *Fast Learning in Networks of Locally-Tuned Processing Units.* Neural Computation. | **VALID** | Terverifikasi via Consensus (`10.1162/neco.1989.1.2.281`), vol. 1(2), hlm. 281-294. Fondasi RBFN hibrida dua tahap (K-Means + lebar Gaussian lokal adaptif + lapisan keluaran linear). |
| 3 | Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning.* IJCAI. | **VALID** | Terverifikasi via Consensus (`ijcai.org/proceedings/2001/133`), hlm. 973-977. Landasan pembelajaran *cost-sensitive* dengan bobot penalti kesalahan asimetris. |
| 4 | Wei, H. L., et al. (2007). *Forecasting the geomagnetic activity of the Dst index using multiscale radial basis function networks.* Advances in Space Research. | **VALID** | Terverifikasi via Consensus (`10.1016/j.asr.2007.02.080`), vol. 40(12), hlm. 1863-1870. Studi terdahulu RBFN pada peramalan `Dst` berbasis angin surya (celah riset: regresi kontinu tanpa matriks biaya asimetris). |
| 5 | Ye, Y., et al. (2025). *Robust Forecasting and Physical Interpretability of Geomagnetic Storms Using XGBoost and SHAP.* The Astrophysical Journal Supplement Series. | **VALID** | Terverifikasi via Consensus (`10.3847/1538-4365/ae0b6b`), vol. 281(2), hlm. 41. Rujukan terkini peramalan `Dst` dari rekaman angin surya kontinu menggunakan XGBoost (ketimpangan & data hilang) serta interpretabilitas SHAP. |

### 7.2 Daftar Pustaka Terverifikasi (5 Referensi)
1. Gonzalez, W. D., Joselyn, J. A., Kamide, Y., Kroehl, H. W., Rostoker, G., Tsurutani, B. T., & Vasyliunas, V. M. What is a geomagnetic storm? Journal of Geophysical Research: Space Physics, 99 (A4): 5771-5792, 1994. https://doi.org/10.1029/93ja02867
2. Moody, J., & Darken, C. J. Fast Learning in Networks of Locally-Tuned Processing Units. Neural Computation, 1 (2): 281-294, 1989. https://doi.org/10.1162/neco.1989.1.2.281
3. Elkan, C. The Foundations of Cost-Sensitive Learning. Proceedings of the Seventeenth International Joint Conference on Artificial Intelligence (IJCAI 2001): 973-977, 2001. https://ijcai.org/proceedings/2001/133
4. Wei, H. L., Zhu, D. Q., Billings, S. A., & Balikhin, M. A. Forecasting the geomagnetic activity of the Dst index using multiscale radial basis function networks. Advances in Space Research, 40 (12): 1863-1870, 2007. https://doi.org/10.1016/j.asr.2007.02.080
5. Ye, Y., Liu, J., Hao, Y., Feng, X., & Cui, J. Robust Forecasting and Physical Interpretability of Geomagnetic Storms Using XGBoost and SHAP. The Astrophysical Journal Supplement Series, 281 (2): 41, 2025. https://doi.org/10.3847/1538-4365/ae0b6b
