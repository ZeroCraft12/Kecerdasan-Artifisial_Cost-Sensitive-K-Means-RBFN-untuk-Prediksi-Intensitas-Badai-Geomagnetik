# Konteks Projek Lengkap — Project Akhir Kecerdasan Artifisial

**Judul Projek:** *Perancangan Cost-Sensitive K-Means RBFN (CS-RBFN) dari Nol untuk Prediksi Intensitas Badai Geomagnetik Berbasis Data Angin Surya NASA dan Komparasinya terhadap MLP, GBDT (XGBoost, LightGBM, CatBoost), TabNet, serta FT-Transformer*

**Mata Kuliah:** Kecerdasan Artifisial (Semester Gasal 2026/2027)  
**Program Studi:** S1 Sains Data, FMIPA, Universitas Negeri Surabaya  
**Skala Tim:** 3 Mahasiswa  

---

## 1. Ringkasan Eksekutif & Tujuan Ilmiah
Projek ini membangun sistem peringatan dini (*early warning forecasting*) intensitas badai geomagnetik untuk horizon waktu **3 jam ($t+3$) dan 6 jam ($t+6$) ke depan** menggunakan data observasi angin surya per jam dari **NASA OMNI2 (2015–2025)**.

Masalah inti yang diselesaikan adalah **ketimpangan kelas ekstrem (*extreme class imbalance*)** pada data cuaca antariksa, yaitu kondisi tenang (*Quiet*) mendominasi `88,90%` data, sementara badai berat (*Severe*, $D_{st} \le -100\text{ nT}$) hanya `0,41%` (394 jam dari 96.432 jam) namun berdampak katastropik bagi satelit, GPS, dan jaringan listrik darat.

Projek ini memiliki dua poros kontribusi utama:
1. **Kontribusi Algoritmis (*From Scratch*):** Merancang dan mengimplementasikan **Cost-Sensitive K-Means Radial Basis Function Network (`CS-RBFN`)** dari nol di `NumPy` dengan menyatukan dua fondasi materi kuliah (**K-Means & Gaussian Similarity** + **Adaline / Weighted Ridge**) ditambah penalti biaya asimetris.
2. **Kontribusi Empiris (*Fair Benchmarking*):** Mengadu `CS-RBFN` secara ketat dan bebas kebocoran waktu (*Chronological Split*) melawan 11 model lintas 3 generasi: **5 model kuliah KA**, **3 model GBDT modern**, dan **3 model Tabular Deep Learning**, dilengkapi uji signifikansi statistik **Friedman–Nemenyi** serta audit interpretabilitas fisika (**SHAP vs Attention Mask**).

---

## 2. Rumusan Masalah & Hipotesis Riset
1. **R1 (Uji Ablasi CS-RBFN):** Seberapa besar peningkatan *True Skill Statistic (TSS)* dan *PR-AUC* kelas badai saat beralih dari *Linear Adaline* $\rightarrow$ *Standard K-RBFN* $\rightarrow$ *CS-RBFN (Fixed $\sigma$)* $\rightarrow$ *CS-RBFN Final (Stratified K-Means + Adaptive $\sigma_j$ + Cost Matrix)*?
2. **R2 (Komparasi 12 Model):** Bagaimana performa `CS-RBFN` dibandingkan model kuliah KA (KNN, NB, CART, RF, LVQ), GBDT (XGBoost, LightGBM, CatBoost), dan Tabular Deep Learning (MLP, TabNet, FT-Transformer) pada *lead time* 3 dan 6 jam?
3. **R3 (*Trade-Off* Komputasi & Generalisasi Siklus):** Bagaimana keseimbangan antara skor peringatan dini, waktu latih, dan latensi inferensi saat model diuji pada puncak Siklus Matahari ke-25 (2024–2025)?
4. **R4 (Konsistensi Fisika / XAI):** Apakah fitur angin surya paling dominan menurut **SHAP (GBDT)**, **Attention Mask (TabNet)**, dan **sentroid CS-RBFN/SOM** konsisten dengan teori fisika rekoneksi magnetosfer (dominasi komponen $B_z$ selatan, $V_{sw}$, $E_y$, dan $P_{dyn}$)?

---

## 3. Spesifikasi Dataset & Strategi Anti-Leakage

### 3.1 Sumber Data Resmi (Non-Kaggle)
* **Nama Dataset:** NASA Goddard Space Flight Center (GSFC) — **OMNI2 Hourly Dataset**
* **Direktori File Tahunan:** `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/` (`omni2_2015.dat` s.d. `omni2_2025.dat`)
* **Dokumentasi Kolom & *Fill Values*:** `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text`
* **Skala Data:** `96.432` baris mentah jam-jaman (`2015-01-01` s.d. `2025-12-31` UTC, `0` duplikat, `55` kolom mentah di `.dat`, `21` variabel terpilih plus `timestamp_utc`) sebelum rekayasa fitur *time-lag* dan *filtering* celah panjang (jauh melampaui syarat minimal 1.000 baris & 20 kolom).

### 3.2 Variabel Fisik Inti & Rekayasa Fitur
* **Medan Magnet Antarplanet (IMF):** $|B|$ (*Scalar B*), $B_x, B_y, B_z$ (koordinat GSM/GSE), $\sigma_{|B|}, \sigma_{B_z}$.
* **Plasma Angin Surya:** Kecepatan plasma ($V_{sw}$), kerapatan proton ($N_p$), suhu proton ($T_p$), tekanan dinamis ($P_{dyn}$), medan listrik ($E_y$), *Plasma Beta*, dan *Alfvén Mach Number*.
* **Indeks Geomagnetik & Aktivitas Surya (Waktu $\le t$):** $D_{st}(t)$, $K_p(t)$, $AE(t)$, fluks radio $F_{10.7}$, dan jumlah bintik matahari (*Sunspot Number*).
* **Fitur *Time-Lag* & Dinamika:** Nilai tunda $t-1, t-3, t-6, t-12$ jam untuk variabel kunci ($B_z, V_{sw}, P_{dyn}, E_y, D_{st}$), gradien perubahan ($\Delta B_z, \Delta D_{st}$), serta statistik jendela (*rolling min* $B_z$ 6 jam dan *rolling mean* $V_{sw}$ 6 jam).

### 3.3 Definisi Target Multi-Kelas ($D_{st}$ pada $t+3$ dan $t+6$ jam)
| Kelas | Label | Ambang Indeks $D_{st}$ | Proporsi Audit Nyata (2015-2025) | Bobot Penalti Awal ($c_y$) |
| :---: | :--- | :--- | :---: | :---: |
| **0** | *Quiet* | $D_{st} > -30\text{ nT}$ | `88,90%` (85.725) | $1\times$ |
| **1** | *Minor / Unsettled* | $-50 < D_{st} \le -30\text{ nT}$ | `7,90%` (7.619) | $3\times$ |
| **2** | *Moderate Storm* | $-100 < D_{st} \le -50\text{ nT}$ | `2,79%` (2.694) | $8\times$ |
| **3** | *Severe / Extreme* | $D_{st} \le -100\text{ nT}$ | `0,41%` (394) | $20\times$ |

### 3.4 Aturan Pembersihan & Validasi Kronologis
1. **Konversi *Fill Values*:** Seluruh kode cacat sensor resmi NASA untuk 21 variabel terpilih sesuai spesifikasi `data/raw/omni2.text` (`999.9`, `999.99`, `9999.`, `9999999.`, `99.99`, `99`, `999`, `99999`, `9999`) wajib diubah menjadi `NaN`.
2. **Interpolasi Terbatas + *Missing Flag*:** Interpolasi linear hanya untuk celah $\le 3\text{–}6$ jam; tambahkan kolom biner `missing_flag` agar informasi gangguan instrumen tetap terekam. Baris dengan target $D_{st}(t+\text{lead})$ yang hilang dihapus.
3. **Chronological Split (Dilarang *Random Split*):**
   * **Train Set:** 2015-2021 (`61.368` baris / `63,6%`, 126 jam *Severe*), untuk *fit* `RobustScaler`, sentroid K-Means, dan pelatihan model.
   * **Validation Set:** 2022-2023 (`17.520` baris / `18,2%`, 64 jam *Severe*), untuk *hyperparameter tuning* (`Optuna`) dan pemilihan *threshold*.
   * **Test Set Murni:** 2024-2025 (`17.544` baris / `18,2%`, 204 jam *Severe*), bertepatan dengan puncak Siklus Matahari ke-25 (mencakup Badai G5 Mei 2024 dengan puncak `Dst = -406 nT` pada `2024-05-11T02:00:00+00:00`).

---

## 4. Formulasi Matematis Model Usulan (`CS-RBFN` From Scratch)

Arsitektur **Cost-Sensitive K-Means RBFN** terdiri dari dua lapisan:

1. **Lapisan 1 — Stratified K-Means & Aktivasi Gaussian Lokal:**
   Untuk mencegah K-Means biasa menumpuk seluruh sentroid di kelas *Quiet*, jumlah sentroid $M$ dialokasikan secara terstratifikasi lintas 4 kelas ($\mu_1, \dots, \mu_M$). Lebar lokal $\sigma_j$ dihitung dari rata-rata jarak ke $k$ sentroid terdekat. Vektor fitur $x$ dipetakan menjadi:
   $$\Phi_j(x) = \exp\!\left(-\frac{\|x - \mu_j\|_2^2}{2\sigma_j^2}\right), \quad j = 1, \dots, M$$

2. **Lapisan 2 — Cost-Sensitive Adaline / Weighted Ridge:**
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

## 5. Desain Benchmark 12 Model & Protokol Evaluasi

### 5.1 Daftar 12 Model
* **Usulan (1):** `CS-RBFN` (*from scratch* di `NumPy`).
* **Materi Kuliah KA (5 + SOM):** `KNN`, `Gaussian Naive Bayes`, `Decision Tree (CART)`, `Random Forest`, `LVQ1` (+ `SOM` untuk pemetaan topologi rezim angin surya).
* **Modern GBDT (3):** `XGBoost`, `LightGBM`, `CatBoost`.
* **Tabular Deep Learning (3 — GPU Colab T4):** `MLP` (*BatchNorm + Dropout + Cosine Annealing*), `TabNet`, `FT-Transformer`.

### 5.2 Protokol *Tuning* & Metrik Evaluasi
* **Anggaran Tuning Adil:** `Optuna` dengan **30 *trials* per model** pada *Validation Set* (2022–2023), dengan penanganan *class imbalance* (*class weights* / *focal loss*) yang seragam.
* **Metrik Primer:** **True Skill Statistic (TSS)** $= \text{TPR} - \text{FPR} \in [-1, +1]$ (kebal *imbalance*, tebakan konstan bernilai $0$).
* **Metrik Sekunder:** **PR-AUC** (khusus kelas *Moderate* & *Severe*), **Macro F1-Score**, **Brier Score** (kalibrasi probabilitas), serta **Waktu Latih (detik)** & **Latensi Inferensi (ms/1.000 sampel)**.
* **Uji Statistik:** **Friedman Rank Test** + **Nemenyi Post-Hoc (*Critical Difference Diagram*)** lintas blok bulanan pada periode uji 2024–2025 ($\alpha = 0{,}05$).
* **Audit XAI Fisika:** Perbandingan fitur terpenting antara **TreeSHAP (XGBoost/LightGBM)**, **Attention Mask (TabNet)**, dan **sentroid CS-RBFN/SOM**.

---

## 6. Struktur Repositori Kode yang Disarankan
```text
space-weather-cs-rbfn/
├── data/
│   ├── raw/                  # omni2_2015.dat ... omni2_2025.dat + omni2.text
│   └── processed/            # omni2_clean_hourly.parquet, train/val/test.parquet
├── src/
│   ├── data_loader.py        # Parsing fixed-width NASA OMNI2 & konversi fill values
│   ├── features.py           # Rekayasa time-lag, rolling, & chronological split
│   ├── cs_rbfn.py            # Implementasi CostSensitiveRBFN from scratch (NumPy)
│   ├── som_analysis.py       # Pemetaan topologi SOM & U-Matrix
│   ├── train_baselines.py    # 5 model kuliah + 3 GBDT + Optuna
│   ├── train_tabular_dl.py   # MLP, TabNet, FT-Transformer (GPU)
│   └── evaluate_stats.py     # TSS, PR-AUC, Brier, Friedman-Nemenyi, SHAP
├── notebooks/
│   ├── 01_eda_omni2.ipynb
│   ├── 02_ablation_cs_rbfn.ipynb
│   └── 03_benchmark_and_xai.ipynb
└── reports/                  # Figur, tabel hasil, proposal, & slide presentasi
```

---

## 7. Referensi Publikasi Internasional Acuan

Pembaruan 2026-12-06: verifikasi referensi via Consensus, Crossref API, serta sumber prosiding/jurnal resmi (NeurIPS, JMLR, IJCAI, Complex Systems); seluruh angka jumlah sitasi dihapus.

### 7.1 Status Verifikasi 5 Referensi Asli
| No. | Referensi Asli | Status | Alasan / Detail Verifikasi |
| :---: | :--- | :---: | :--- |
| 1 | Wei, H.-L., et al. (2007). *Forecasting the geomagnetic activity of the Dst index using multiscale radial basis function networks.* Advances in Space Research. | **VALID** | Terverifikasi via Consensus & Crossref (`10.1016/j.asr.2007.02.080`). Penulis lengkap: H. L. Wei, D. Q. Zhu, S. A. Billings, M. A. Balikhin; vol. 40(12), hlm. 1863-1870, 2007. Angka sitasi dihapus. |
| 2 | Nair, M. C., et al. (2023). *MagNet-A Data-Science Competition to Predict Disturbance Storm-Time Index (Dst) From Solar Wind Data.* Space Weather. | **VALID** | Terverifikasi via Consensus & Crossref (`10.1029/2023sw003514`). Penulis: M. Nair, R. Redmon, L.-Y. Young, A. Chulliat, B. Trotta, C. Chung, G. Lipstein, I. Slavitt; vol. 21(10), artikel `e2023SW003514`, 2023. Em dash pada judul diganti tanda hubung/titik dua dan angka sitasi dihapus. |
| 3 | Ye, Y., et al. (2025). *Robust Forecasting and Physical Interpretability of Geomagnetic Storms Using XGBoost and SHAP.* The Astrophysical Journal Supplement Series. | **VALID** | Terverifikasi via Consensus & Crossref (`10.3847/1538-4365/ae0b6b`). Penulis lengkap: Y. Ye, J. Liu, Y. Hao, X. Feng, J. Cui; vol. 281(2), hlm. 41, 2025. Angka sitasi dihapus. |
| 4 | Guastavino, S., et al. (2024). *Forecasting Geoffective Events from Solar Wind Data and Evaluating the Most Predictive Features through Machine Learning Approaches.* The Astrophysical Journal. | **VALID** | Terverifikasi via Consensus & Crossref (`10.3847/1538-4357/ad5b57`). Penulis lengkap (11 penulis, S. Guastavino dkk.); vol. 971(1), hlm. 94, 2024. Ejaan asli publikasi memang `Geoffective`; catatan isi: memakai `SYM-H < -50 nT` horizon 1 jam. Angka sitasi dihapus. |
| 5 | Grinsztajn, L., et al. (2022). *Why do tree-based models still outperform deep learning on tabular data?* arXiv / NeurIPS. | **DIKOREKSI** | Terverifikasi via Consensus, Crossref (`10.52202/068431-0037`), dan NeurIPS 35. Judul resmi terbitan NeurIPS 2022 memuat kata `Typical` (*Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?*), penulis L. Grinsztajn, E. Oyallon, G. Varoquaux, vol. 35, hlm. 507-520, 2022. Angka sitasi dihapus. |

### 7.2 Daftar Pustaka Terverifikasi (17 Referensi)
1. King, J. H., & Papitashvili, N. E. Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. Journal of Geophysical Research: Space Physics, 110 (A2): 2004JA010649, 2005. https://doi.org/10.1029/2004ja010649
2. Gonzalez, W. D., Joselyn, J. A., Kamide, Y., Kroehl, H. W., Rostoker, G., Tsurutani, B. T., & Vasyliunas, V. M. What is a geomagnetic storm? Journal of Geophysical Research: Space Physics, 99 (A4): 5771-5792, 1994. https://doi.org/10.1029/93ja02867
3. Burton, R. K., McPherron, R. L., & Russell, C. T. An empirical relationship between interplanetary conditions and Dst. Journal of Geophysical Research, 80 (31): 4204-4214, 1975. https://doi.org/10.1029/ja080i031p04204
4. Broomhead, D. S., & Lowe, D. Multivariable Functional Interpolation and Adaptive Networks. Complex Systems, 2 (3): 321-355, 1988. https://www.complex-systems.com/abstracts/v02_i03_a05/
5. Moody, J., & Darken, C. J. Fast Learning in Networks of Locally-Tuned Processing Units. Neural Computation, 1 (2): 281-294, 1989. https://doi.org/10.1162/neco.1989.1.2.281
6. Elkan, C. The Foundations of Cost-Sensitive Learning. Proceedings of the Seventeenth International Joint Conference on Artificial Intelligence (IJCAI 2001): 973-977, 2001. https://ijcai.org/proceedings/2001/133
7. Wei, H. L., Zhu, D. Q., Billings, S. A., & Balikhin, M. A. Forecasting the geomagnetic activity of the Dst index using multiscale radial basis function networks. Advances in Space Research, 40 (12): 1863-1870, 2007. https://doi.org/10.1016/j.asr.2007.02.080
8. Nair, M., Redmon, R., Young, L.-Y., Chulliat, A., Trotta, B., Chung, C., Lipstein, G., & Slavitt, I. MagNet: A Data-Science Competition to Predict Disturbance Storm-Time Index (Dst) From Solar Wind Data. Space Weather, 21 (10): e2023SW003514, 2023. https://doi.org/10.1029/2023sw003514
9. Guastavino, S., Bahamazava, K., Perracchione, E., Camattari, F., Audone, G., Telloni, D., Susino, R., Nicolini, G., Fineschi, S., Piana, M., & Massone, A. M. Forecasting Geoffective Events from Solar Wind Data and Evaluating the Most Predictive Features through Machine Learning Approaches. The Astrophysical Journal, 971 (1): 94, 2024. https://doi.org/10.3847/1538-4357/ad5b57
10. Ye, Y., Liu, J., Hao, Y., Feng, X., & Cui, J. Robust Forecasting and Physical Interpretability of Geomagnetic Storms Using XGBoost and SHAP. The Astrophysical Journal Supplement Series, 281 (2): 41, 2025. https://doi.org/10.3847/1538-4365/ae0b6b
11. Bloomfield, D. S., Higgins, P. A., McAteer, R. T. J., & Gallagher, P. T. Toward Reliable Benchmarking of Solar Flare Forecasting Methods. The Astrophysical Journal Letters, 747 (2): L41, 2012. https://doi.org/10.1088/2041-8205/747/2/l41
12. Demšar, J. Statistical Comparisons of Classifiers over Multiple Data Sets. Journal of Machine Learning Research, 7 (1): 1-30, 2006. https://jmlr.org/papers/v7/demsar06a.html
13. Chen, T., & Guestrin, C. XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining: 785-794, 2016. https://doi.org/10.1145/2939672.2939785
14. Lundberg, S. M., & Lee, S.-I. A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems, 30: 4765-4774, 2017. https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
15. Arık, S. Ö., & Pfister, T. TabNet: Attentive Interpretable Tabular Learning. Proceedings of the AAAI Conference on Artificial Intelligence, 35 (8): 6679-6687, 2021. https://doi.org/10.1609/aaai.v35i8.16826
16. Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. Revisiting Deep Learning Models for Tabular Data. Advances in Neural Information Processing Systems, 34: 18932-18943, 2021. https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html
17. Grinsztajn, L., Oyallon, E., & Varoquaux, G. Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data? Advances in Neural Information Processing Systems, 35: 507-520, 2022. https://doi.org/10.52202/068431-0037