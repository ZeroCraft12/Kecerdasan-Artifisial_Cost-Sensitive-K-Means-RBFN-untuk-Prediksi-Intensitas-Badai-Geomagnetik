"""Unit test untuk scripts/fetch_and_parse_omni2.py dan scripts/run_jalur_c.py.

Fokus: helper parsing/format, klasifikasi Dst, pemilihan puncak badai terpisah,
validasi spesifikasi omni2.text, dan pembanding tabel referensi.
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

from scripts.fetch_and_parse_omni2 import (
    _ambil_puncak_badai_terpisah,
    _format_skalar,
    _klasifikasi_deret_dst,
    _tahun_kabisat,
    urai_jumlah_kolom_diharapkan,
)
from scripts.run_jalur_c import _bandingkan_referensi


class TestTahunKabisat(unittest.TestCase):
    def test_kabisat(self) -> None:
        self.assertTrue(_tahun_kabisat(2024))
        self.assertTrue(_tahun_kabisat(2000))
        self.assertFalse(_tahun_kabisat(2015))
        self.assertFalse(_tahun_kabisat(1900))


class TestFormatSkalar(unittest.TestCase):
    def test_bilangan_bulat(self) -> None:
        self.assertEqual(_format_skalar(5), "5")
        self.assertEqual(_format_skalar(np.int64(7)), "7")

    def test_pecahan_dan_nan(self) -> None:
        self.assertEqual(_format_skalar(1.234, ".2f"), "1.23")
        self.assertEqual(_format_skalar(float("nan")), "N/A")


class TestKlasifikasiDst(unittest.TestCase):
    def test_kelas_sesuai_ambang(self) -> None:
        deret = pd.Series([-10, -40, -60, -120, 99999])
        hasil = _klasifikasi_deret_dst(deret).tolist()
        self.assertEqual(hasil, ["Quiet", "Minor", "Moderate", "Severe", "Fill"])


class TestPuncakBadaiTerpisah(unittest.TestCase):
    def test_memilih_puncak_berjarak_minimal_48_jam(self) -> None:
        awal = pd.Timestamp("2015-01-01", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp_utc": [
                    awal,
                    awal + pd.Timedelta(hours=10),
                    awal + pd.Timedelta(hours=60),
                ],
                "dst": [-300.0, -290.0, -280.0],
            }
        )
        terpilih = _ambil_puncak_badai_terpisah(df, top_n=5, window_hours=48)
        self.assertEqual(len(terpilih), 2)
        self.assertEqual(sorted(terpilih["dst"].tolist()), [-300.0, -280.0])


class TestSpesifikasiOmni2(unittest.TestCase):
    def test_jumlah_kolom_terverifikasi(self) -> None:
        path = AKAR / "data" / "raw" / "omni2.text"
        if not path.exists():
            self.skipTest("data/raw/omni2.text tidak tersedia.")
        self.assertEqual(urai_jumlah_kolom_diharapkan(path), 55)


class TestPembandingReferensi(unittest.TestCase):
    def test_tabel_identik_dianggap_cocok(self) -> None:
        nama_tabel = [
            "metrics_global_test.csv",
            "metrics_storm_only_test.csv",
            "metrics_stratified_test.csv",
            "bootstrap_ci_test.csv",
            "test_storm_events.csv",
            "case_studies_summary.csv",
            "case_studies_2024.csv",
        ]
        tabel = {}
        for nama in nama_tabel:
            path = AKAR / "artifacts" / "tables" / nama
            if not path.exists():
                self.skipTest(f"Tabel referensi tidak tersedia: {nama}")
            tabel[nama] = pd.read_csv(path)
        hasil = _bandingkan_referensi(tabel)
        # 44 = jumlah kolom numerik yang diperiksa pada tujuh tabel evaluasi.
        self.assertEqual(len(hasil), 44)
        self.assertTrue(hasil["matches_reference"].all())
        self.assertLessEqual(float(hasil["max_abs_difference"].max()), 1e-8)


if __name__ == "__main__":
    unittest.main()
