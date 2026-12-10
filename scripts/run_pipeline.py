"""Pipeline end-to-end pelatihan, evaluasi, dan plotting untuk peramalan Dst."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

AKAR_PROYEK = Path(__file__).resolve().parent.parent
if str(AKAR_PROYEK) not in sys.path:
    sys.path.insert(0, str(AKAR_PROYEK))

from src.data_prep import siapkan_dataset
from src.evaluation import jalankan_semua_evaluasi
from src.models import latih_atau_muat_semua_model
from src.plotting import buat_semua_grafik


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan pipeline peramalan Dst multi-horizon.")
    parser.add_argument(
        "--use-cached-rf",
        action="store_true",
        help="Pakai kembali model RF dan tabel tuning/importance/ablasi yang sudah ada bila tersedia.",
    )
    args = parser.parse_args()

    waktu_mulai = time.perf_counter()

    print("[1/4] Menyiapkan dataset bebas kebocoran & ringkasan EDA...", flush=True)
    t0 = time.perf_counter()
    data_siap = siapkan_dataset(save_tables=True)
    print(
        f"  Selesai dalam {time.perf_counter() - t0:.2f} detik | Fitur: {len(data_siap.kolom_fitur)} | "
        f"Train={len(data_siap.X_skala['train']):,}, Val={len(data_siap.X_skala['val']):,}, "
        f"Test={len(data_siap.X_skala['test']):,}",
        flush=True,
    )

    print("[2/4] Menghitung VIF, melatih LR, menyetel & melatih RF, interpretabilitas & ablasi...", flush=True)
    t0 = time.perf_counter()
    kumpulan_model = latih_atau_muat_semua_model(data_siap, use_cached_rf=args.use_cached_rf, save=True)
    print(f"  Selesai dalam {time.perf_counter() - t0:.2f} detik", flush=True)

    print("[3/4] Menjalankan evaluasi Global, Storm-Only, Berstrata, Block Bootstrap CI, & studi kasus 2024...", flush=True)
    t0 = time.perf_counter()
    kumpulan_eval = jalankan_semua_evaluasi(data_siap, kumpulan_model, save=True)
    print(f"  Selesai dalam {time.perf_counter() - t0:.2f} detik", flush=True)

    print("[4/4] Membuat 8 grafik 300 DPI...", flush=True)
    t0 = time.perf_counter()
    daftar_grafik = buat_semua_grafik(data_siap, kumpulan_model, kumpulan_eval)
    print(f"  Selesai dalam {time.perf_counter() - t0:.2f} detik | Grafik tersimpan: {len(daftar_grafik)}", flush=True)

    total_detik = time.perf_counter() - waktu_mulai
    print(f"\n=== PIPELINE SELESAI dalam {total_detik:.2f} detik ===")
    print("\nMetrik Global Test (2024-2025):")
    print(kumpulan_eval.global_test.to_string(index=False))
    print("\nMetrik Storm-Only Test (2024-2025):")
    print(kumpulan_eval.hanya_badai_test.to_string(index=False))


if __name__ == "__main__":
    main()
