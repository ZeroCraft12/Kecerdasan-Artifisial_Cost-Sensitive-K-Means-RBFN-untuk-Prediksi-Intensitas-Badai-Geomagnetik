# Klasifikasi Empat Kelas Intensitas Badai Geomagnetik dari Data Angin Surya NASA OMNI2 Menggunakan Cost-Sensitive K-Means RBFN

Project Akhir Mata Kuliah **Kecerdasan Artifisial** (Semester Gasal 2026/2027)  
Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya

**Dosen Pengampu:** Dr. Heri Purnawan, S.Si., M.Si.

**Status:** Tahap Proposal (Akuisisi & Audit Data Mentah NASA OMNI2 2015-2025, Kamus Data, Diagram Arsitektur & Alir, Pembagian Tugas, serta Proposal Resmi)

## Anggota Tim

1. **Fathan Faqrurozi** (NIM `2501554107`): Jalur A (Data engineering OMNI2 (2015-2025), pembersihan dan pembentukan label kelas berbasis rujukan, rekayasa fitur lag, split kronologis, EDA, serta pemetaan topologi SOM).
2. **Najwan Farhan Kusuma** (NIM `2501554045`): Jalur B (Desain dan implementasi CS-RBFN dari nol, uji ablasi V0-V3, serta penyetelan bobot biaya asimetris).
3. **Muhammad Irfan Pratama** (NIM `2501554135`): Jalur C (Pelatihan 4 model pembanding (KNN, Random Forest, MLP, XGBoost) beserta grid/random search, evaluasi metrik dan bootstrap 95% CI, analisis SHAP, studi kasus badai Mei 2024, dan integrasi akhir).

## Struktur Repositori

```text
KA_UAS/
├── data/
│   ├── raw/                  # Dokumentasi omni2.text (berkas .dat diabaikan oleh .gitignore)
│   ├── interim/              # omni2_raw_2015_2025.parquet & raw_data_audit.md (.csv diabaikan)
│   └── kamus_data.txt        # Kamus data lengkap 22 kolom, kelas Dst, & rencana fitur turunan
├── docs/
│   ├── diagrams/             # gambar1_diagram_alir (.drawio/.png) & gambar2_arsitektur_cs_rbfn (.drawio/.png)
│   ├── proposal/             # Proposal_Project_Akhir_KA_CS-RBFN.docx & .pdf
│   ├── Pembagian_Tugas_Project_Akhir_KA.docx
│   └── Pembagian_Tugas_Project_Akhir_KA.pdf
├── scripts/
│   └── fetch_and_parse_omni2.py
├── konteks_projek_lengkap_cs_rbfn_badai_geomagnetik.md
├── README.md
└── .gitignore
```

## Cara Mereproduksi Data Mentah

Pastikan Python 3.10+ bersama pustaka `requests`, `pandas`, `numpy`, dan `pyarrow` telah terpasang, lalu jalankan:

```bash
python scripts/fetch_and_parse_omni2.py
```

Skrip akan mengunduh `omni2.text` dan `omni2_2015.dat` s.d. `omni2_2025.dat` secara idempoten dari NASA SPDF, memvalidasi 55 kolom mentah, mengekstrak 21 variabel terpilih (`96.432` baris, `0` duplikat), mengekspor dataset interim ke `data/interim/`, serta menghasilkan laporan audit di `data/interim/raw_data_audit.md`.
