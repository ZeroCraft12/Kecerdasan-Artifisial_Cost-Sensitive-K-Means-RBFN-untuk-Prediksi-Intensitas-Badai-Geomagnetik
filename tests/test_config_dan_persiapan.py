"""Unit test untuk konfigurasi dan persiapan data.

Fokus: memastikan kontrak 53 fitur / 45 fitur ablasi, pembagian kronologis,
penggantian nilai cacat NASA, dan jumlah baris bersih tidak berubah.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent.parent
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src import config
from src.data_prep import (
    daftar_kolom_fitur,
    daftar_kolom_fitur_tanpa_dst,
    muat_dan_ganti_nilai_cacat,
    pisah_kronologis,
    siapkan_dataset,
)


class TestKonfigurasi(unittest.TestCase):
    def test_horizon_dan_seed(self) -> None:
        self.assertEqual(config.HORIZON, [1, 2, 3, 4, 5, 6])
        self.assertEqual(config.SEED_ACAK, 42)
        self.assertEqual(config.LAG, [1, 2, 3, 6, 12])

    def test_ambang_evaluasi(self) -> None:
        self.assertEqual(config.AMBANG_PUNCAK_BADAI, -75.0)
        self.assertEqual(config.JAM_JENDELA_BADAI, 24)
        self.assertEqual(config.AMBANG_DST_EKSTREM, -234.0)
        self.assertEqual(config.BATAS_JAM_INTERPOLASI, 6)

    def test_tahun_split_berurutan(self) -> None:
        self.assertEqual(config.TAHUN_SPLIT["train"], (2015, 2021))
        self.assertEqual(config.TAHUN_SPLIT["val"], (2022, 2023))
        self.assertEqual(config.TAHUN_SPLIT["test"], (2024, 2025))


class TestDaftarFitur(unittest.TestCase):
    def test_jumlah_dan_keunikan_fitur(self) -> None:
        fitur = daftar_kolom_fitur()
        self.assertEqual(len(fitur), 53)
        self.assertEqual(len(set(fitur)), 53, "Nama fitur tidak boleh duplikat.")

    def test_lima_fitur_inti_di_awal(self) -> None:
        fitur = daftar_kolom_fitur()
        self.assertEqual(fitur[:5], config.FITUR_INTI_ANGIN_SURYA)

    def test_himpunan_ablasi_45_fitur(self) -> None:
        penuh = daftar_kolom_fitur()
        tanpa_dst = daftar_kolom_fitur_tanpa_dst(penuh)
        self.assertEqual(len(tanpa_dst), 45)
        self.assertEqual(len(set(penuh) - set(tanpa_dst)), 8)
        for nama in config.FITUR_AUTOREGRESIF_DST:
            self.assertNotIn(nama, tanpa_dst)
        self.assertTrue(set(tanpa_dst).issubset(set(penuh)))


class TestPemuatanData(unittest.TestCase):
    def test_ganti_nilai_cacat_dan_flag(self) -> None:
        df = muat_dan_ganti_nilai_cacat()
        self.assertEqual(len(df), 96432)
        self.assertTrue(df.index.is_unique)
        self.assertTrue(df.index.is_monotonic_increasing)
        self.assertIn("missing_flag", df.columns)
        # Nilai cacat Dst resmi (99999) harus sudah berubah menjadi NaN.
        self.assertFalse(np.isclose(df["dst"].to_numpy(dtype=float), 99999.0, atol=1e-6).any())
        self.assertTrue(set(np.unique(df["missing_flag"].dropna())) <= {0.0, 1.0})

    def test_pisah_kronologis(self) -> None:
        df = muat_dan_ganti_nilai_cacat()
        split = pisah_kronologis(df)
        harapan = {"train": 61368, "val": 17520, "test": 17544}
        for nama, jumlah in harapan.items():
            self.assertEqual(len(split[nama]), jumlah, nama)
        self.assertEqual(int(split["train"]["year"].min()), 2015)
        self.assertEqual(int(split["train"]["year"].max()), 2021)
        self.assertEqual(int(split["test"]["year"].min()), 2024)
        self.assertEqual(int(split["test"]["year"].max()), 2025)


class TestPersiapanDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = siapkan_dataset(save_tables=False)

    def test_jumlah_baris_bersih(self) -> None:
        self.assertEqual(len(self.data.target["train"]), 60844)
        self.assertEqual(len(self.data.target["val"]), 17227)
        self.assertEqual(len(self.data.target["test"]), 17317)

    def test_tidak_ada_nan_dan_indeks_selaras(self) -> None:
        for split in ("train", "val", "test"):
            X = self.data.X_skala[split]
            y = self.data.target[split]
            self.assertTrue(X.index.equals(y.index), split)
            self.assertTrue(np.isfinite(X.to_numpy()).all(), split)
            self.assertTrue(np.isfinite(y.to_numpy()).all(), split)
            self.assertEqual(list(X.columns), self.data.kolom_fitur)

    def test_penskala_hanya_di_fit_train(self) -> None:
        self.assertEqual(int(self.data.penskala.n_samples_seen_), 60844)
        np.testing.assert_allclose(
            self.data.penskala.mean_,
            self.data.X_mentah["train"].mean().to_numpy(),
            rtol=1e-12,
        )

    def test_target_adalah_dst_bergeser(self) -> None:
        X = self.data.X_skala["test"]
        for h in config.HORIZON:
            waktu_target = X.index + __import__("pandas").Timedelta(hours=h)
            diharapkan = self.data.split_mentah_nan["test"]["dst"].reindex(waktu_target).to_numpy()
            np.testing.assert_array_equal(
                self.data.target["test"][f"dst_t+{h}"].to_numpy(), diharapkan
            )


if __name__ == "__main__":
    unittest.main()
