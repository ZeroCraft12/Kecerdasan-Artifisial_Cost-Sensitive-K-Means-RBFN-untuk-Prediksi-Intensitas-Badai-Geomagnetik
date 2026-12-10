"""Unit test untuk src/models.py (tanpa pelatihan Random Forest penuh).

Fokus: metrik regresi, pemetaan horizon, latensi inferensi, dan deteksi
multikolinearitas VIF pada data sintetis kecil.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parent.parent
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.models import (
    _hitung_metrik_regresi,
    _tentukan_kelompok_horizon,
    _ukur_latensi_inferensi_ms_per_1k,
    hitung_vif_dan_kolinearitas,
)


class TestMetrikRegresi(unittest.TestCase):
    def test_prediksi_sempurna(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0])
        mae, rmse, r2 = _hitung_metrik_regresi(y, y.copy())
        self.assertAlmostEqual(mae, 0.0)
        self.assertAlmostEqual(rmse, 0.0)
        self.assertAlmostEqual(r2, 1.0)

    def test_nilai_terhitung(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([2.0, 2.0, 2.0, 2.0])
        mae, rmse, r2 = _hitung_metrik_regresi(y, pred)
        self.assertAlmostEqual(mae, 1.0)
        self.assertAlmostEqual(rmse, float(np.sqrt(1.5)))
        self.assertAlmostEqual(r2, -0.2)


class TestPemetaanHorizon(unittest.TestCase):
    def test_pemetaan_ke_perwakilan(self) -> None:
        harapan = {1: 1, 2: 1, 3: 3, 4: 3, 5: 6, 6: 6}
        for h, perwakilan in harapan.items():
            self.assertEqual(_tentukan_kelompok_horizon(h), perwakilan)


class TestLatensiInferensi(unittest.TestCase):
    def test_latensi_positif_dan_finit(self) -> None:
        X = np.zeros((100, 3))
        nilai = _ukur_latensi_inferensi_ms_per_1k(lambda arr: arr.sum(axis=1), X, n_ulang=2)
        self.assertTrue(np.isfinite(nilai))
        self.assertGreaterEqual(nilai, 0.0)


class TestVIF(unittest.TestCase):
    def test_kolinearitas_eksak_menghasilkan_inf(self) -> None:
        rng = np.random.default_rng(42)
        x1 = rng.normal(size=200)
        x2 = rng.normal(size=200)
        df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x1 + x2})
        tabel = hitung_vif_dan_kolinearitas(df, save=False)
        self.assertEqual(len(tabel), 3)
        self.assertEqual(set(tabel["feature"]), {"x1", "x2", "x3"})
        self.assertTrue(np.isinf(tabel["vif"]).any())
        # Kolom x3 adalah kombinasi linear eksak sehingga VIF-nya tak hingga.
        vif_x3 = float(tabel.loc[tabel["feature"] == "x3", "vif"].iloc[0])
        self.assertTrue(np.isinf(vif_x3))

    def test_kolom_independen_vif_finit(self) -> None:
        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {"a": rng.normal(size=300), "b": rng.normal(size=300)}
        )
        tabel = hitung_vif_dan_kolinearitas(df, save=False)
        self.assertTrue(np.isfinite(tabel["vif"]).all())
        self.assertTrue((tabel["vif"] >= 1.0 - 1e-9).all())


if __name__ == "__main__":
    unittest.main()
