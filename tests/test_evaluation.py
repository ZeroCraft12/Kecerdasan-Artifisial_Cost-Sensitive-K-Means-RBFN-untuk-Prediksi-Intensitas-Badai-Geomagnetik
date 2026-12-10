"""Unit test untuk src/evaluation.py memakai data sintetis kecil.

Fokus: perhitungan metrik, deteksi jendela badai (penggabungan tumpang tindih),
Block Bootstrap deterministik, dan stratifikasi Gonzalez termasuk rezim Extreme.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parent.parent
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.evaluation import (
    URUTAN_MODEL,
    _hitung_metrik,
    _metrik_block_bootstrap,
    evaluasi_berstrata_test,
    identifikasi_jendela_badai_test,
)


def _buat_deret_dst(peaks: dict[int, float], panjang: int = 200) -> pd.DataFrame:
    indeks = pd.date_range("2024-01-01", periods=panjang, freq="h", tz="UTC")
    dst = np.full(panjang, -10.0)
    for posisi, nilai in peaks.items():
        dst[posisi] = nilai
    return pd.DataFrame({"dst": dst}, index=indeks)


class TestHitungMetrik(unittest.TestCase):
    def test_kunci_dan_nilai(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([2.0, 2.0, 2.0, 2.0])
        metrik = _hitung_metrik(y, pred)
        self.assertEqual(set(metrik), {"n", "mae", "rmse", "mse", "r2", "bias"})
        self.assertEqual(metrik["n"], 4)
        self.assertAlmostEqual(metrik["mae"], 1.0)
        self.assertAlmostEqual(metrik["mse"], 1.5)
        self.assertAlmostEqual(metrik["rmse"], float(np.sqrt(1.5)))
        self.assertAlmostEqual(metrik["bias"], -0.5)

    def test_bias_tanda(self) -> None:
        y = np.array([-80.0, -90.0])
        pred = np.array([-60.0, -70.0])  # meremehkan kedalaman badai
        self.assertAlmostEqual(_hitung_metrik(y, pred)["bias"], 20.0)


class TestJendelaBadai(unittest.TestCase):
    def test_dua_badai_terpisah(self) -> None:
        df = _buat_deret_dst({50: -80.0, 150: -90.0})
        kejadian, timestamp = identifikasi_jendela_badai_test(df)
        self.assertEqual(len(kejadian), 2)
        self.assertEqual(list(kejadian["min_dst_nT"]), [-80.0, -90.0])
        self.assertEqual(int(kejadian.iloc[0]["duration_hours"]), 49)
        self.assertTrue(pd.Series(timestamp).is_unique)

    def test_jendela_tumpang_tindih_digabung(self) -> None:
        df = _buat_deret_dst({50: -80.0, 60: -100.0, 150: -90.0})
        kejadian, _ = identifikasi_jendela_badai_test(df)
        self.assertEqual(len(kejadian), 2)
        # Puncak -80 dan -100 berjarak 10 jam sehingga jendelanya bergabung.
        self.assertEqual(float(kejadian.iloc[0]["min_dst_nT"]), -100.0)
        self.assertEqual(int(kejadian.iloc[0]["duration_hours"]), 59)

    def test_tanpa_puncak_badai(self) -> None:
        df = _buat_deret_dst({})
        kejadian, timestamp = identifikasi_jendela_badai_test(df)
        self.assertEqual(len(kejadian), 0)
        self.assertEqual(len(timestamp), 0)


class TestBlockBootstrap(unittest.TestCase):
    def setUp(self) -> None:
        self.timestamp = pd.date_range("2024-01-01", periods=240, freq="h", tz="UTC")
        self.y_true = np.linspace(-100.0, -20.0, len(self.timestamp))
        self.y_pred = self.y_true + 2.0

    def test_deterministik_dengan_seed_sama(self) -> None:
        a = _metrik_block_bootstrap(self.timestamp, self.y_true, self.y_pred, seed=42)
        b = _metrik_block_bootstrap(self.timestamp, self.y_true, self.y_pred, seed=42)
        self.assertEqual(a, b)

    def test_titik_di_dalam_selang(self) -> None:
        hasil = _metrik_block_bootstrap(self.timestamp, self.y_true, self.y_pred, seed=42)
        self.assertEqual(set(hasil), {"mae", "rmse", "r2"})
        for nama, (titik, bawah, atas) in hasil.items():
            self.assertLessEqual(bawah, atas, nama)
            self.assertGreaterEqual(titik, bawah, nama)
            self.assertLessEqual(titik, atas, nama)
        self.assertAlmostEqual(hasil["mae"][0], 2.0)


class TestStratifikasi(unittest.TestCase):
    def test_strata_dan_extreme(self) -> None:
        y = np.array([-10.0, -40.0, -60.0, -120.0, -300.0] * 4)
        kolom_target = {f"dst_t+{h}": y.copy() for h in range(1, 7)}
        data = SimpleNamespace(target={"test": pd.DataFrame(kolom_target)})

        prediksi = {
            "Persistence Baseline": {h: y.copy() for h in range(1, 7)},
            "Linear Regression": {h: y.copy() for h in range(1, 7)},
            "Random Forest Regressor": {h: y + 10.0 for h in range(1, 7)},
        }
        model = SimpleNamespace(prediksi_test=prediksi)

        tabel = evaluasi_berstrata_test(data, model, save=False)
        self.assertEqual(len(tabel), 6 * 5 * len(URUTAN_MODEL))

        ekstrem = tabel[tabel["stratum"] == "Extreme (< -234 nT)"]
        self.assertTrue(ekstrem["n"].eq(4).all())

        moderate = tabel[tabel["stratum"] == "Moderate (-100 to -50 nT]"]
        self.assertTrue(moderate["n"].eq(4).all())

        lr = ekstrem[(ekstrem["horizon"] == 1) & (ekstrem["model"] == "Linear Regression")]
        rf = ekstrem[(ekstrem["horizon"] == 1) & (ekstrem["model"] == "Random Forest Regressor")]
        self.assertAlmostEqual(float(lr["rmse"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(rf["rmse"].iloc[0]), 10.0)
        for kolom in ("min_true", "max_true", "min_pred", "max_pred"):
            self.assertIn(kolom, tabel.columns)


if __name__ == "__main__":
    unittest.main()
