"""Generator reproducible dokumen Proposal dan Pembagian Tugas (.docx + .pdf via Word COM).

Skrip ini membaca tabel empiris dari `artifacts/tables/`, mengisi template resmi UNESA,
lalu mengekspor berkas Word dan PDF. Nama berkas keluaran dan isi naskah akademik
dipertahankan; komentar di sini hanya menjelaskan alur kode agar mudah ditinjau.
"""

from __future__ import annotations

import copy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import docx
import pandas as pd
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

AKAR_PROYEK = Path(__file__).resolve().parent.parent
TEMPLAT_PROPOSAL = AKAR_PROYEK / "Template_Proposal_Project_Akhir_Mata_Kuliah (2).docx"
KELUARAN_PROPOSAL_DOCX = AKAR_PROYEK / "docs" / "proposal" / "Proposal_Project_Akhir_KA_Dst_Forecasting.docx"
KELUARAN_PROPOSAL_PDF = AKAR_PROYEK / "docs" / "proposal" / "Proposal_Project_Akhir_KA_Dst_Forecasting.pdf"
KELUARAN_TUGAS_DOCX = AKAR_PROYEK / "docs" / "Pembagian_Tugas_Project_Akhir_KA.docx"
KELUARAN_TUGAS_PDF = AKAR_PROYEK / "docs" / "Pembagian_Tugas_Project_Akhir_KA.pdf"

PATH_GAMBAR1 = AKAR_PROYEK / "docs" / "diagrams" / "gambar1_arsitektur_multi_horizon.png"
PATH_GAMBAR2 = AKAR_PROYEK / "docs" / "diagrams" / "gambar2_diagram_alir.png"
DIREKTORI_TABEL = AKAR_PROYEK / "artifacts" / "tables"

# Identitas & Metadata Baku
JUDUL_PROYEK = (
    "Prediksi Badai Geomagnetik Menggunakan Linear Regression dan Random Forest Regressor "
    "Berbasis Fitur Lag Solar Wind"
)
MATA_KULIAH = "Kecerdasan Artifisial"
SEMESTER = "Semester Gasal 2026/2027"
DOSEN_PENGAMPU = "Dr. Heri Purnawan, S.Si., M.Si."
INSTITUSI = "Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya"
URL_GITHUB = (
    "https://github.com/ZeroCraft12/"
    "Kecerdasan-Artifisial_Prediksi-Badai-Geomagnetik-Linear-Regression-Random-Forest-Lag-Solar-Wind"
)

ANGGOTA_TIM = [
    {
        "no": "1",
        "nama": "Fathan Faqrurozi",
        "nim": "25031554107",
        "jalur": "Jalur A",
        "fokus": "Data Engineering, Rekayasa 53 Fitur Lag & Fisika, Split Anti-Leakage, EDA & VIF",
        "tugas": (
            "Jalur A: Fondasi data NASA OMNI2 (2015-2025), pembersihan fill value dan interpolasi "
            "terbatas maksimal 6 jam, rekayasa 53 fitur kausal dan time-lag, split kronologis "
            "anti-leakage, EDA (perbandingan resolusi Dst vs Kp dan korelasi tunda), analisis "
            "multikolinearitas (VIF), serta uji ablasi tanpa fitur histori Dst."
        ),
        "artefak": "src/config.py, src/data_prep.py, data/kamus_data.txt, tabel EDA/cleaning/VIF & ablasi",
    },
    {
        "no": "2",
        "nama": "Najwan Farhan Kusuma",
        "nim": "25031554045",
        "jalur": "Jalur B",
        "fokus": "Pemodelan Direct Multi-Horizon (Persistence, Linear Regression, Random Forest Tuning)",
        "tugas": (
            "Jalur B: Implementasi strategi direct multi-horizon (h = 1 s.d. 6 jam) untuk "
            "Persistence Baseline dan Linear Regression, penyetelan sistematis (tuning) "
            "Random Forest Regressor pada Validation Set (2022-2023), evaluasi koefisien "
            "terstandardisasi serta MDI/permutation importance, dan audit efisiensi komputasi."
        ),
        "artefak": "src/models.py, artifacts/models/*.joblib, tabel tuning, koefisien & efisiensi",
    },
    {
        "no": "3",
        "nama": "Muhammad Irfan Pratama",
        "nim": "25031554135",
        "jalur": "Jalur C",
        "fokus": "Evaluasi Global/Storm-Only/Berstrata, Bootstrap 95% CI, Studi Kasus 2024 & Dokumentasi",
        "tugas": (
            "Jalur C: Evaluasi komprehensif Test Set (2024-2025) mencakup metrik Global dan "
            "Storm-Only (25 episode badai), evaluasi berstrata Gonzalez dan rezim Extreme (< -234 nT), "
            "24h Block Bootstrap 95% CI, studi kasus badai Mei (-406 nT) dan Oktober 2024 (-333 nT), "
            "visualisasi 300 DPI, serta integrasi dokumentasi dan laporan akhir."
        ),
        "artefak": "src/evaluation.py, src/plotting.py, scripts/run_pipeline.py, notebook master, Proposal & PDF",
    },
]

REFERENSI_TERVERIFIKASI = [
    (
        "Gonzalez, W. D., Joselyn, J. A., Kamide, Y., Kroehl, H. W., Rostoker, G., Tsurutani, B. T., "
        "& Vasyliunas, V. M. (1994). What is a geomagnetic storm? Journal of Geophysical Research: "
        "Space Physics, 99(A4), 5771–5792. https://doi.org/10.1029/93JA02867"
    ),
    (
        "King, J. H., & Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of "
        "hourly Wind and ACE plasma and magnetic field data. Journal of Geophysical Research: Space "
        "Physics, 110(A2), A02104. https://doi.org/10.1029/2004JA010649"
    ),
    (
        "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32. "
        "https://doi.org/10.1023/A:1010933404324"
    ),
    (
        "Xu, S. B., Huang, S. Y., Yuan, Z. G., Deng, X. H., & Jiang, K. (2020). Prediction of the "
        "Dst Index with Bagging Ensemble-learning Algorithm. The Astrophysical Journal Supplement "
        "Series, 248(1), 14. https://doi.org/10.3847/1538-4365/ab880e"
    ),
    (
        "Ye, Y., Liu, J., Hao, Y., Feng, X., & Cui, J. (2025). Robust Forecasting and Physical "
        "Interpretability of Geomagnetic Storms Using XGBoost and SHAP. The Astrophysical Journal "
        "Supplement Series, 281(2), 41. https://doi.org/10.3847/1538-4365/ae0b6b"
    ),
]


def muat_tabel() -> Dict[str, pd.DataFrame]:
    """Muat tabel CSV empiris terverifikasi dari direktori artifacts/tables/."""
    daftar_nama = [
        "cleaning_audit",
        "eda_summary",
        "eda_kp_vs_dst",
        "eda_cross_correlation",
        "multicollinearity_vif",
        "rf_tuning_validation",
        "metrics_global_val",
        "metrics_global_test",
        "metrics_storm_only_test",
        "metrics_stratified_test",
        "bootstrap_ci_test",
        "case_studies_summary",
        "ablation_autoregressive_dst",
        "compute_efficiency",
        "rf_feature_importance",
        "linear_coefficients",
        "test_storm_events",
    ]
    tables = {}
    for name in daftar_nama:
        path = DIREKTORI_TABEL / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing required empirical table: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def format_id(val: float, decimals: int = 2) -> str:
    """Format bilangan pecahan memakai pemisah desimal koma (gaya Indonesia)."""
    return f"{val:.{decimals}f}".replace(".", ",")


def format_int_id(val: int) -> str:
    """Format bilangan bulat memakai pemisah ribuan titik (gaya Indonesia)."""
    return f"{int(val):,}".replace(",", ".")


# ---------------------------------------------------------------------------
# Helper gaya XML / python-docx
# ---------------------------------------------------------------------------

def atur_arsir_sel(cell, hex_isi: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:shd"):
            tcPr.remove(child)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{hex_isi}"/>')
    tcPr.append(shd)


def atur_margin_sel(cell, top: int = 70, bottom: int = 70, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcMar"):
            tcPr.remove(child)
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def atur_batas_tabel(table, color: str = "BFBFBF", sz: str = "4", none: bool = False) -> None:
    tblPr = table._tbl.tblPr
    for child in list(tblPr):
        if child.tag == qn("w:tblBorders"):
            tblPr.remove(child)
    if none:
        xml = (
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    else:
        xml = (
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            "</w:tblBorders>"
        )
    tblPr.append(parse_xml(xml))


def atur_baris_tak_terpotong(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def atur_baris_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def atur_lebar_sel_dxa(cell, lebar_dxa: int) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcW"):
            tcPr.remove(child)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(lebar_dxa))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)


def tambah_run_format(
    p,
    text: str,
    bold: bool = False,
    italic: bool = False,
    ukuran_pt: float = 11.0,
    nama_font: str = "Calibri",
    warna_rgb: RGBColor | None = None,
):
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.name = nama_font
    r.font.size = Pt(ukuran_pt)
    if warna_rgb is not None:
        r.font.color.rgb = warna_rgb
    return r


def tambah_paragraf_body(
    container,
    text: str = "",
    *,
    bold: bool = False,
    italic: bool = False,
    ukuran_pt: float = 11.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 2.0,
    space_after: float = 5.0,
    line_spacing: float = 1.15,
    nama_font: str = "Calibri",
    warna_rgb: RGBColor | None = None,
):
    p = container.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if text:
        tambah_run_format(p, text, bold=bold, italic=italic, ukuran_pt=ukuran_pt, nama_font=nama_font, warna_rgb=warna_rgb)
    return p


def tambah_paragraf_bullet(
    container,
    teks_tebal_awal: str,
    teks_lanjutan: str,
    ukuran_pt: float = 10.5,
    indentasi_kiri_in: float = 0.28,
):
    p = container.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Inches(indentasi_kiri_in)
    pf.first_line_indent = Inches(-0.15)
    pf.space_before = Pt(1.5)
    pf.space_after = Pt(3.5)
    pf.line_spacing = 1.15
    tambah_run_format(p, "•  ", bold=True, ukuran_pt=ukuran_pt)
    if teks_tebal_awal:
        tambah_run_format(p, teks_tebal_awal, bold=True, ukuran_pt=ukuran_pt)
    if teks_lanjutan:
        tambah_run_format(p, teks_lanjutan, bold=False, ukuran_pt=ukuran_pt)
    return p


def tambah_kotak_subbagian(cell, title: str, instruksi: str, lebar_dxa: int = 9100) -> None:
    """Buat header subbagian gaya UNESA (tabel 2x1) dan kotak instruksi di dalam sel bagian."""
    tbl = cell.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    atur_batas_tabel(tbl, color="A6A6A6", sz="4")

    # Baris 0: header hijau
    r0 = tbl.rows[0]
    atur_baris_tak_terpotong(r0)
    c0 = r0.cells[0]
    atur_lebar_sel_dxa(c0, lebar_dxa)
    atur_arsir_sel(c0, "C5E0B3")
    atur_margin_sel(c0, top=70, bottom=70, left=110, right=110)
    p0 = c0.paragraphs[0]
    p0.paragraph_format.keep_with_next = True
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    tambah_run_format(p0, title, bold=True, ukuran_pt=12.0, warna_rgb=RGBColor(0x1F, 0x38, 0x1C))

    # Baris 1: prompt instruksi
    r1 = tbl.rows[1]
    atur_baris_tak_terpotong(r1)
    c1 = r1.cells[0]
    atur_lebar_sel_dxa(c1, lebar_dxa)
    atur_arsir_sel(c1, "F5F9F2")
    atur_margin_sel(c1, top=60, bottom=60, left=110, right=110)
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    p1.paragraph_format.line_spacing = 1.12
    tambah_run_format(p1, instruksi, italic=True, ukuran_pt=9.5, warna_rgb=RGBColor(0x40, 0x40, 0x40))


def tambah_tabel_data(
    container,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    lebar_kolom_dxa: Sequence[int],
    perataan_kolom: Sequence[int] | None = None,
    ukuran_font_pt: float = 9.0,
    isi_header: str = "1F4E78",
) -> None:
    """Tambahkan keterangan tabel dan tabel ringkas dengan header berulang serta baris tak terpotong."""
    p_cap = tambah_paragraf_body(
        container,
        caption,
        bold=True,
        ukuran_pt=10.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=6.0,
        space_after=3.0,
    )
    p_cap.paragraph_format.keep_with_next = True

    tbl = container.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    atur_batas_tabel(tbl, color="BFBFBF", sz="4")

    # Baris header
    baris_header = tbl.rows[0]
    atur_baris_tak_terpotong(baris_header)
    atur_baris_header(baris_header)
    for ci, h_text in enumerate(headers):
        cell = baris_header.cells[ci]
        atur_lebar_sel_dxa(cell, lebar_kolom_dxa[ci])
        atur_arsir_sel(cell, isi_header)
        atur_margin_sel(cell, top=60, bottom=60, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        tambah_run_format(p, h_text, bold=True, ukuran_pt=ukuran_font_pt, warna_rgb=RGBColor(0xFF, 0xFF, 0xFF))

    # Baris data
    for ri, nilai_baris in enumerate(rows):
        row = tbl.rows[ri + 1]
        atur_baris_tak_terpotong(row)
        bg = "FFFFFF" if ri % 2 == 0 else "F4F7FA"
        for ci, val in enumerate(nilai_baris):
            cell = row.cells[ci]
            atur_lebar_sel_dxa(cell, lebar_kolom_dxa[ci])
            atur_arsir_sel(cell, bg)
            atur_margin_sel(cell, top=50, bottom=50, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = perataan_kolom[ci] if perataan_kolom else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            tambah_run_format(p, str(val), bold=False, ukuran_pt=ukuran_font_pt)

    # Spasi kecil setelah tabel
    tambah_paragraf_body(container, "", ukuran_pt=4.0, space_before=0.0, space_after=2.0)


def tambah_persamaan_omml(container, xml_dalam_omath: str, nomor_persamaan: str, lebar_total_dxa: int = 9000) -> None:
    """Sisipkan tabel 1x2 tanpa garis berisi persamaan OMML Word di tengah dan nomor persamaan di kanan."""
    tbl = container.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    atur_batas_tabel(tbl, none=True)
    row = tbl.rows[0]
    atur_baris_tak_terpotong(row)

    c_eq = row.cells[0]
    c_num = row.cells[1]
    atur_lebar_sel_dxa(c_eq, lebar_total_dxa - 900)
    atur_lebar_sel_dxa(c_num, 900)
    atur_margin_sel(c_eq, top=40, bottom=40, left=40, right=40)
    atur_margin_sel(c_num, top=40, bottom=40, left=40, right=40)
    c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_eq = c_eq.paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(2)
    p_eq.paragraph_format.space_after = Pt(2)
    omath = parse_xml(f'<m:oMath {nsdecls("m")}>{xml_dalam_omath}</m:oMath>')
    p_eq._p.append(omath)

    p_num = c_num.paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(2)
    p_num.paragraph_format.space_after = Pt(2)
    tambah_run_format(p_num, nomor_persamaan, ukuran_pt=10.5)


def tambah_blok_gambar(container, path_gambar: Path, lebar_in: float, caption: str) -> None:
    """Sematkan diagram PNG di tengah dengan keterangan tepat di bawahnya."""
    if not path_gambar.exists():
        raise FileNotFoundError(f"Missing diagram image: {path_gambar}")
    p_img = container.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(path_gambar), width=Inches(lebar_in))

    p_cap = tambah_paragraf_body(
        container,
        caption,
        bold=True,
        italic=False,
        ukuran_pt=9.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=1.0,
        space_after=6.0,
    )
    return p_cap


def ganti_run_paragraf(p, text: str, bold: bool | None = None, ukuran_pt: float | None = None, nama_font: str | None = None) -> None:
    """Ganti seluruh teks run pada paragraf lama tanpa mengubah gaya atau perataan paragraf."""
    rPr_pertama = None
    if p.runs:
        rPr_el = p.runs[0]._r.find(qn("w:rPr"))
        if rPr_el is not None:
            rPr_pertama = copy.deepcopy(rPr_el)
    for r in list(p.runs):
        p._p.remove(r._r)
    run = p.add_run(text)
    if rPr_pertama is not None:
        run._r.insert(0, rPr_pertama)
    if bold is not None:
        run.bold = bold
    if ukuran_pt is not None:
        run.font.size = Pt(ukuran_pt)
    if nama_font is not None:
        run.font.name = nama_font


def sisipkan_paragraf_setelah(par_acuan, text: str = "", *, bold: bool = False, ukuran_pt: float = 11.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    """Sisipkan paragraf baru tepat setelah paragraf acuan di badan dokumen."""
    elemen_par_baru = OxmlElement("w:p")
    par_acuan._p.addnext(elemen_par_baru)
    par_baru = docx.text.paragraph.Paragraph(elemen_par_baru, par_acuan._parent)
    par_baru.alignment = align
    pf = par_baru.paragraph_format
    pf.space_before = Pt(2)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.15
    if text:
        tambah_run_format(par_baru, text, bold=bold, ukuran_pt=ukuran_pt)
    return par_baru


def hapus_paragraf_placeholder_setelah_instruksi(cell) -> None:
    """Hapus paragraf titik-titik ('…') dan placeholder di dalam sel bagian R1C0 tanpa mengubah P0."""
    for p in list(cell.paragraphs)[1:]:
        p._element.getparent().remove(p._element)


# ---------------------------------------------------------------------------
# Bangun DOCX Proposal dari Template Resmi
# ---------------------------------------------------------------------------

def bangun_docx_proposal(data_tabel: Dict[str, pd.DataFrame]) -> None:
    KELUARAN_PROPOSAL_DOCX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TEMPLAT_PROPOSAL, KELUARAN_PROPOSAL_DOCX)
    doc = docx.Document(str(KELUARAN_PROPOSAL_DOCX))

    # Capture template paragraph handles BEFORE any insert_paragraph_after() calls
    p_mk = doc.paragraphs[2]
    p_cover_judul = doc.paragraphs[6]
    p_dosen = doc.paragraphs[19]
    p_sec_a = doc.paragraphs[35]
    p_ringkasan = doc.paragraphs[40]
    p_ref_proto = doc.paragraphs[45]
    p_lamp = doc.paragraphs[47]
    p_ai = doc.paragraphs[49]

    assert "Nama Penulis" in p_ref_proto.text, f"Unexpected p_ref_proto: {p_ref_proto.text!r}"
    assert "…" in p_lamp.text, f"Unexpected p_lamp: {p_lamp.text!r}"
    assert "…" in p_ai.text, f"Unexpected p_ai: {p_ai.text!r}"

    # 1. Cover Page
    ganti_run_paragraf(p_mk, MATA_KULIAH)
    ganti_run_paragraf(p_cover_judul, JUDUL_PROYEK, bold=True, ukuran_pt=14.0, nama_font="Georgia")

    tabel_sampul = doc.tables[0]
    for idx, anggota in enumerate(ANGGOTA_TIM):
        atur_lebar_sel_dxa(tabel_sampul.rows[idx].cells[0], 3600)
        atur_lebar_sel_dxa(tabel_sampul.rows[idx].cells[1], 1800)
        p_name = tabel_sampul.rows[idx].cells[0].paragraphs[0]
        p_nim = tabel_sampul.rows[idx].cells[1].paragraphs[0]
        ganti_run_paragraf(p_name, anggota["nama"])
        ganti_run_paragraf(p_nim, anggota["nim"])

    ganti_run_paragraf(p_dosen, DOSEN_PENGAMPU)

    # Trim excess blank spacer lines on cover so "Universitas Negeri Surabaya" fits cleanly on Page 1
    for p_blank in list(doc.paragraphs[10:13]) + list(doc.paragraphs[24:28]):
        if not p_blank.text.strip():
            p_blank._element.getparent().remove(p_blank._element)

    # Table 1 = PETUNJUK PENGISIAN -> keep 100% untouched!

    # 2. Section A: JUDUL PROJECT (p_sec_a after Table 2)
    ganti_run_paragraf(p_sec_a, JUDUL_PROYEK, bold=True, ukuran_pt=11.5)
    p_sec_a.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # 3. Section B: IDENTITAS TIM DAN PEMBAGIAN TUGAS (Table 4)
    tabel_tim = doc.tables[4]
    for idx, anggota in enumerate(ANGGOTA_TIM, start=1):
        row = tabel_tim.rows[idx]
        atur_baris_tak_terpotong(row)
        ganti_run_paragraf(row.cells[0].paragraphs[0], anggota["no"], ukuran_pt=10.0)
        ganti_run_paragraf(row.cells[1].paragraphs[0], anggota["nama"], ukuran_pt=10.0)
        ganti_run_paragraf(row.cells[2].paragraphs[0], anggota["nim"], ukuran_pt=10.0)
        ganti_run_paragraf(row.cells[3].paragraphs[0], anggota["tugas"], ukuran_pt=9.5)
        row.cells[3].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # 4. Section C: RINGKASAN (p_ringkasan after Table 5)
    ganti_run_paragraf(
        p_ringkasan,
        "Badai geomagnetik terjadi ketika aliran angin surya dan medan magnet antarplanet membawa "
        "energi besar ke lingkungan magnetosfer Bumi sehingga dapat mengganggu satelit, sistem navigasi "
        "GPS, dan jaringan listrik darat. Proyek ini bertujuan meramalkan indeks Disturbance Storm-Time "
        "(Dst) secara kontinu dalam satuan nanotesla (nT) untuk jangka pendek 1 hingga 6 jam ke depan "
        "(t+1 s.d. t+6 jam). Sumber data utama berasal dari arsip resmi NASA SPDF OMNI2 beresolusi per jam "
        "selama 11 tahun (2015-2025) sebanyak 96.432 baris observasi. Kami memilih target kontinu indeks "
        "Dst dibandingkan indeks Kp karena audit empiris membuktikan indeks Kp hanya memiliki 28 nilai "
        "diskret dan 100,00% konstan di dalam tiap blok 3 jam, sedangkan Dst berubah tiap jam dengan 286 "
        "nilai unik (-406 hingga +71 nT) dan hanya 2,68% konstan per blok 3 jam.",
        ukuran_pt=10.5,
    )
    p_ringkasan.paragraph_format.line_spacing = 1.15
    p_ringk1 = sisipkan_paragraf_setelah(
        p_ringkasan,
        "Untuk mencegah kebocoran data masa depan (anti-leakage), data dipisahkan secara kronologis "
        "terlebih dahulu menjadi Train (2015-2021; 60.844 baris bersih), Validation (2022-2023; 17.227 "
        "baris bersih), dan Test (2024-2025; 17.317 baris bersih) sebelum dilakukan interpolasi celah "
        "pendek maksimal 6 jam, rekayasa 53 fitur kausal dan time-lag (t-1 s.d. t-12 jam), serta "
        "penskalaan StandardScaler. Tiga model dibandingkan memakai strategi direct multi-horizon (enam "
        "model terpisah untuk h = 1..6 jam): Persistence Baseline, Linear Regression, dan Random Forest "
        "Regressor yang disetel pada Validation Set. Pengujian di Test Set puncak Siklus Matahari ke-25 "
        "menunjukkan Linear Regression meraih kesalahan terendah secara global (RMSE 4,38 nT di h=1 dan "
        "14,33 nT di h=6) maupun khusus episode badai (RMSE 9,23 nT di h=1 dan 33,85 nT di h=6), karena "
        "mampu mengekstrapolasi badai ekstrem 2024 (-406 nT dan -333 nT). Sebaliknya, Random Forest "
        "unggul pada badai menengah (-100 < Dst <= -50 nT untuk h=2..6), tetapi tersaturasi di rentang "
        "latih (-234 nT) sehingga gagal memprediksi kedalaman badai ekstrem.",
        ukuran_pt=10.5,
    )
    p_ringk1.paragraph_format.space_after = Pt(6)

    # 5. Section D: PENDAHULUAN (Table 6 R1C0)
    c_pend = doc.tables[6].rows[1].cells[0]
    hapus_paragraf_placeholder_setelah_instruksi(c_pend)
    tambah_paragraf_body(c_pend, "", ukuran_pt=3.0, space_before=0.0, space_after=2.0)

    tambah_kotak_subbagian(
        c_pend,
        "D.1. Latar Belakang",
        "Jelaskan konteks permasalahan yang dikaji, kondisi atau fenomena yang melatarbelakanginya, "
        "serta alasan pemanfaatan pendekatan Sains Data untuk membantu memahami atau menyelesaikan "
        "permasalahan tersebut.",
    )
    tambah_paragraf_body(
        c_pend,
        "Badai geomagnetik adalah gangguan besar pada medan magnet Bumi yang dipicu oleh tumbukan "
        "angin surya berkecepatan tinggi dan medan magnet antarplanet (IMF) yang mengarah ke selatan "
        "[1]. Ketika rekoneksi magnetik berlangsung kuat, partikel berenergi tinggi mengalir masuk ke "
        "arus cincin (ring current) magnetosfer dan melemahkan komponen horizontal medan magnet Bumi di "
        "wilayah ekuator [1]. Gangguan ini berdampak langsung pada infrastruktur modern, seperti "
        "peningkatan hambatan atmosfer pada satelit orbit rendah, kesalahan sinyal navigasi GPS, serta "
        "arus induksi geomagnetik yang berisiko merusak transformator listrik tegangan tinggi [1, 5]. "
        "Oleh karena itu, sistem peringatan dini berbasis data untuk memprediksi intensitas badai "
        "beberapa jam sebelum puncak gangguan menjadi kebutuhan penting dalam mitigasi cuaca antariksa.",
        ukuran_pt=10.5,
    )
    tambah_paragraf_body(
        c_pend,
        "Dalam pemodelan cuaca antariksa berbasis data observasi NASA SPDF OMNI2 [2], pemilihan target "
        "prediksi sangat menentukan kualitas sistem peringatan dini. Indeks planetar Kp kerap dipakai, "
        "namun audit data kami periode 2015-2025 menunjukkan Kp*10 hanya mempunyai 28 nilai diskret dan "
        "bernilai tetap (100,00% konstan) di setiap blok waktu 3 jam karena sifat pencatatannya. "
        "Sebaliknya, indeks Disturbance Storm-Time (Dst) berubah setiap jam dengan 286 nilai unik "
        "(-406 hingga +71 nT) dan hanya 2,68% konstan dalam blok 3 jam. Selain itu, penyederhanaan "
        "Dst menjadi kelas diskret berisiko menghilangkan informasi seberapa dalam badai berlangsung, "
        "misalnya menyamakan badai -105 nT dan badai super ekstrem -406 nT. Karena itu, proyek ini "
        "memfokuskan pendekatan Sains Data pada regresi deret waktu kontinu indeks Dst untuk horizon "
        "1 hingga 6 jam ke depan (t+1 s.d. t+6 jam) menggunakan fitur tunda waktu (time-lag) angin surya.",
        ukuran_pt=10.5,
    )
    tambah_paragraf_body(
        c_pend,
        "Tantangan ilmiah utama muncul pada periode uji 2024-2025 yang bertepatan dengan puncak Siklus "
        "Matahari ke-25. Pada periode latih 2015-2021, nilai Dst terdalam hanya mencapai -234 nT, "
        "sedangkan pada periode uji tercatat 33 jam badai ekstrem di bawah -234 nT, termasuk badai G5 "
        "Mei 2024 (-406 nT) dan badai G4 Oktober 2024 (-333 nT). Perbedaan rentang ekstrem ini "
        "membuka pengujian nyata antara model linear (Linear Regression) yang mampu melakukan "
        "ekstrapolasi di luar batas data latih melawan model non-linear berbasis pohon (Random Forest "
        "Regressor) [3, 4] yang unggul menangkap pola non-linear namun terbatas pada rentang nilai "
        "daun data latih, serta diukur terhadap acuan dasar Persistence Baseline.",
        ukuran_pt=10.5,
    )

    tambah_kotak_subbagian(
        c_pend,
        "D.2. Rumusan Masalah",
        "Rumuskan pertanyaan atau permasalahan utama yang akan dijawab melalui project. Rumusan "
        "masalah harus spesifik, dapat dianalisis, dan sesuai dengan data yang tersedia.",
    )
    tambah_paragraf_body(
        c_pend,
        "Berdasarkan latar belakang di atas, rumusan masalah pada proyek ini disusun sebagai berikut:",
        ukuran_pt=10.5,
    )
    tambah_paragraf_bullet(
        c_pend,
        "R1 (Degradasi Multi-Horizon 1-6 Jam): ",
        "Bagaimana perbandingan tingkat kesalahan (MAE, RMSE, dan R2) antara Persistence Baseline, "
        "Linear Regression, dan Random Forest Regressor pada horizon prediksi t+1 hingga t+6 jam, "
        "baik secara keseluruhan (Global) maupun khusus pada periode badai (Storm-Only)?",
    )
    tambah_paragraf_bullet(
        c_pend,
        "R2 (Non-Linearitas vs Ekstrapolasi Ekstrem): ",
        "Bagaimana performa kedua model saat dievaluasi per tingkat keparahan badai (strata Gonzalez), "
        "khususnya keunggulan Random Forest pada badai menengah dibandingkan kemampuan ekstrapolasi "
        "Linear Regression saat menghadapi peristiwa ekstrem Test Set di bawah -234 nT?",
    )
    tambah_paragraf_bullet(
        c_pend,
        "R3 (Ketergantungan Histori Dst vs Angin Surya Murni): ",
        "Seberapa besar penurunan performa prediksi pada horizon 3 dan 6 jam apabila seluruh fitur "
        "riwayat Dst (autoregresif) dihapus dan model hanya mengandalkan fitur angin surya murni?",
    )
    tambah_paragraf_bullet(
        c_pend,
        "R4 (Interpretabilitas Fisika & Efisiensi Komputasi): ",
        "Apakah fitur angin surya paling berpengaruh menurut koefisien Linear Regression serta nilai "
        "kepentingan fitur Random Forest konsisten dengan teori fisika magnetosfer, dan bagaimana "
        "perbandingan waktu latih serta kecepatan inferensi antarmodel?",
    )

    tambah_kotak_subbagian(
        c_pend,
        "D.3. Tujuan",
        "Tuliskan tujuan yang ingin dicapai. Setiap tujuan harus berkaitan langsung dengan rumusan "
        "masalah dan dapat ditinjau berdasarkan hasil project.",
    )
    tambah_paragraf_body(
        c_pend,
        "Sejalan dengan rumusan masalah R1 hingga R4, tujuan pelaksanaan proyek ini adalah:",
        ukuran_pt=10.5,
    )
    tambah_paragraf_bullet(
        c_pend,
        "1. Membangun Pipeline Bebas Kebocoran Waktu: ",
        "Menyiapkan dataset bersih NASA OMNI2 (2015-2025) dengan pemisahan kronologis murni, "
        "rekayasa 53 fitur kausal dan lag (t-1 s.d. t-12 jam), serta membandingkan Persistence "
        "Baseline, Linear Regression, dan Random Forest Regressor pada horizon t+1 hingga t+6 jam.",
    )
    tambah_paragraf_bullet(
        c_pend,
        "2. Menguji Ketangguhan di Badai Menengah dan Ekstrem: ",
        "Mengukur akurasi berstrata serta signifikansi statistik memakai Block Bootstrap 95% CI pada "
        "Test Set 2024-2025, termasuk studi kasus badai Mei 2024 (-406 nT) dan Oktober 2024 (-333 nT) "
        "untuk membuktikan batas ekstrapolasi tiap model.",
    )
    tambah_paragraf_bullet(
        c_pend,
        "3. Mengukur Kontribusi Angin Surya Murni (Uji Ablasi): ",
        "Menjalankan eksperimen ablasi pada horizon 3 dan 6 jam dengan menghapus 8 fitur histori Dst "
        "agar terlihat kontribusi nyata parameter angin surya sebagai pendorong eksternal badai.",
    )
    tambah_paragraf_bullet(
        c_pend,
        "4. Memvalidasi Konsistensi Fisika dan Biaya Komputasi: ",
        "Memeriksa kesesuaian peringkat fitur terpenting (MDI, permutation importance, dan koefisien "
        "terstandardisasi) dengan teori rekoneksi magnetosfer serta mencatat waktu latih dan inferensi.",
    )

    # 6. Section E: LANDASAN TEORI DAN STUDI LITERATUR (Table 7 R1C0)
    c_teori = doc.tables[7].rows[1].cells[0]
    hapus_paragraf_placeholder_setelah_instruksi(c_teori)
    tambah_paragraf_body(c_teori, "", ukuran_pt=3.0, space_before=0.0, space_after=2.0)

    tambah_kotak_subbagian(
        c_teori,
        "E.1. Studi Literatur dan Penelitian Terdahulu",
        "Uraikan beberapa sumber ilmiah yang relevan. Jelaskan hubungan sumber tersebut dengan "
        "project serta posisi pendekatan yang digunakan dibandingkan dengan pendekatan terdahulu.",
    )
    tambah_paragraf_body(
        c_teori,
        "Landasan fisika mengenai mekanisme badai geomagnetik telah dirumuskan secara klasik oleh "
        "Gonzalez dkk. [1], yang mendefinisikan badai geomagnetik sebagai penurunan signifikan indeks "
        "Dst akibat penguatan arus cincin yang dipicu oleh komponen selatan medan magnet antarplanet "
        "(Bz negatif) dan medan listrik konveksi (Ey = -Vsw * Bz). Penelitian tersebut juga "
        "menyediakan ambang batas rujukan intensitas badai (Quiet > -30 nT, Weak -50 s.d. -30 nT, "
        "Moderate -100 s.d. -50 nT, dan Intense <= -100 nT) yang dalam proyek ini digunakan sebagai "
        "strata evaluasi performa agar ketepatan prediksi saat badai tidak tertutup oleh kondisi tenang.",
        ukuran_pt=10.5,
    )
    tambah_paragraf_body(
        c_teori,
        "Dari sisi penyediaan data observasi, King dan Papitashvili [2] memvalidasi konsistensi "
        "pengukuran wahana antariksa Wind dan ACE di titik Lagrange L1 yang menjadi tulang punggung "
        "dataset NASA OMNI2 beresolusi per jam. Data L1 tersebut telah digeser waktunya ke bow shock "
        "Bumi sehingga cocok dijadikan variabel prediktor kausal bagi respons magnetosfer beberapa jam "
        "berikutnya. Pada sisi metode pembelajaran mesin, Breiman [3] memperkenalkan algoritma Random "
        "Forest yang menggabungkan banyak pohon keputusan teracak melalui teknik bagging sehingga "
        "mampu menangkap hubungan non-linear kompleks sekaligus menyediakan ukuran kepentingan fitur "
        "(Mean Decrease in Impurity / MDI dan permutasi). Penerapan bagging ensemble pada prediksi "
        "indeks Dst telah dibuktikan oleh Xu dkk. [4] yang menunjukkan bahwa gabungan pohon keputusan "
        "dapat memodelkan variasi Dst secara stabil pada data historis OMNI2.",
        ukuran_pt=10.5,
    )
    tambah_paragraf_body(
        c_teori,
        "Lebih mutakhir, Ye dkk. [5] menekankan pentingnya dua praktik evaluasi ketat pada peramalan "
        "Dst berbasis data angin surya: pemisahan evaluasi khusus jendela badai (Storm-Only, yaitu "
        "interval +-24 jam di sekitar puncak Dst <= -75 nT) agar skor tidak bias oleh dominasi jam "
        "tenang, serta penelaahan interpretabilitas fisika atas fitur masukan. Bertolak dari temuan "
        "[1-5], posisi proyek ini adalah membandingkan secara langsung dan seimbang model linear "
        "sederhana (Linear Regression) terhadap model ansambel pohon non-linear (Random Forest "
        "Regressor) serta acuan Persistence Baseline pada strategi direct multi-horizon 1-6 jam, "
        "dengan fokus khusus menguji batas kemampuan ekstrapolasi saat menghadapi badai puncak Siklus "
        "Matahari ke-25 (2024-2025) yang melampaui nilai terdalam data latih 2015-2021.",
        ukuran_pt=10.5,
    )

    tambah_kotak_subbagian(
        c_teori,
        "E.2. Konsep dan Teori Pendukung",
        "Jelaskan konsep, teori, formulasi matematis, dan prinsip kerja metode atau algoritma yang "
        "relevan dengan permasalahan project.",
    )
    tambah_paragraf_body(
        c_teori,
        "1. Fitur Lag dan Dinamika Fisika Angin Surya: Dalam analisis deret waktu, fitur lag "
        "(tunda waktu) berarti menyertakan nilai pengukuran masa lalu (misalnya 1, 2, 3, 6, dan 12 "
        "jam sebelumnya) sebagai masukan prediksi pada waktu sekarang t. Langkah ini penting karena "
        "energi angin surya dari titik L1 membutuhkan waktu 1-2 jam untuk memicu penguatan arus "
        "cincin di magnetosfer Bumi [1, 2]. Selain nilai tunda, dibentuk pula fitur fisika seperti "
        "komponen selatan terpotong Bs = max(0, -Bz), laju kopling Vbs = Vsw * Bs / 1000, serta "
        "akumulasi energi injeksi 6 jam terakhir untuk meringkas durasi paparan badai.",
        ukuran_pt=10.5,
    )
    tambah_paragraf_body(
        c_teori,
        "2. Strategi Direct Multi-Horizon Forecasting: Untuk meramalkan nilai Dst pada 1 hingga 6 "
        "jam ke depan, strategi direct multi-horizon melatih enam model terpisah secara langsung: "
        "model h=1 memprediksi Dst(t+1), model h=2 memprediksi Dst(t+2), hingga model h=6 memprediksi "
        "Dst(t+6) hanya dari fitur yang tersedia pada waktu <= t. Berbeda dengan metode rekursif "
        "(memakai hasil prediksi t+1 untuk menebak t+2), pendekatan langsung mencegah penumpukan galat "
        "prediksi lintas jam.",
        ukuran_pt=10.5,
    )
    tambah_paragraf_body(
        c_teori,
        "3. Tiga Model Pembanding yang Dikunci: (a) Persistence Baseline adalah acuan paling sederhana "
        "yang menganggap nilai Dst pada jam ke depan sama persis dengan nilai Dst saat ini; model "
        "pembelajaran mesin wajib mengalahkan acuan ini agar terbukti bermanfaat. (b) Linear "
        "Regression memodelkan hubungan aditif tertimbang dari seluruh fitur terstandardisasi; karena "
        "bentuknya garis lurus berdimensi tinggi, nilainya dapat terus turun melewati angka minimum "
        "data latih (ekstrapolasi). (c) Random Forest Regressor [3, 4] membangun 200 pohon keputusan "
        "pada sampel acak dan fitur acak lalu merata-ratakan prediksinya; model ini sangat fleksibel "
        "menangkap pola non-linear di dalam rentang data latih, namun karena prediksi setiap pohon "
        "adalah rata-rata target pada simpul daun latih, nilainya tidak pernah bisa melampaui nilai "
        "paling ekstrem yang pernah muncul pada data latih.",
        ukuran_pt=10.5,
    )
    tambah_paragraf_body(
        c_teori,
        "4. Multikolinearitas (VIF) dan Block Bootstrap 95% CI: Karena fitur lag bertetangga saling "
        "berkorelasi tinggi, Variance Inflation Factor (VIF = 1 / (1 - R^2_j)) dihitung untuk "
        "mengukur tingkat tumpang tindih informasi antarfitur masukan pada Linear Regression. Untuk "
        "menguji keandalan statistik pada data deret waktu yang memiliki autokorelasi antarjam, "
        "digunakan 24-hour Block Bootstrap (mengambil ulang blok 24 jam secara acak sebanyak 1.000 "
        "kali) guna menghasilkan interval kepercayaan 95% (95% CI) pada Test Set.",
        ukuran_pt=10.5,
    )

    # 7. Section F: DATA DAN METODOLOGI (Table 8 R1C0)
    c_met = doc.tables[8].rows[1].cells[0]
    hapus_paragraf_placeholder_setelah_instruksi(c_met)
    tambah_paragraf_body(c_met, "", ukuran_pt=3.0, space_before=0.0, space_after=2.0)

    tambah_kotak_subbagian(
        c_met,
        "F.1. Sumber dan Deskripsi Data",
        "Jelaskan asal data, cara memperoleh data, periode pengamatan (jika ada), jumlah observasi, "
        "jumlah variabel atau fitur, serta karakteristik penting lainnya. Cantumkan tautan atau "
        "informasi sumber data apabila tersedia. Perhatikan izin penggunaan dan privasi data.",
    )
    tambah_paragraf_body(
        c_met,
        "Dataset utama diambil langsung dari repositori publik NASA Goddard Space Flight Center "
        "(SPDF) OMNI2 Hourly (https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/) tanpa data "
        "pribadi atau sensitif. Sebelas berkas tahunan (omni2_2015.dat s.d. omni2_2025.dat) dan "
        "spesifikasi format resmi (omni2.text) diunduh secara otomatis melalui skrip "
        "scripts/fetch_and_parse_omni2.py dan diekspor menjadi dataset interim 96.432 baris per jam "
        "(1 Januari 2015 pukul 00:00 UTC hingga 31 Desember 2025 pukul 23:00 UTC, 0 duplikat waktu) "
        "dengan 22 kolom terpilih dari 55 kolom mentah. Sesuai dokumentasi WDC for Geomagnetism "
        "Kyoto (diakses 6 Desember 2026), rekaman indeks dst tahun 2015-2020 berstatus Final Dst, "
        "sedangkan tahun 2021-2025 berstatus Provisional Dst (telah disaring secara visual tetapi "
        "masih dapat mengalami koreksi garis dasar minor saat difinalisasi).",
        ukuran_pt=10.5,
    )

    # Table 2: OMNI2 Variable Groups
    tambah_tabel_data(
        c_met,
        "Tabel 2. Ringkasan variabel terpilih NASA OMNI2 (2015-2025) yang digunakan dalam pemodelan",
        ["Kelompok", "Variabel (snake_case)", "Satuan", "Kode Fill", "Fill Total (%)"],
        [
            ["Waktu & Indeks", "timestamp_utc, year, doy, hour", "UTC / jam", "None", "0,00%"],
            [
                "IMF Inti & Pendukung",
                "b_scalar, bx_gse_gsm, by_gsm, bz_gsm",
                "nT",
                "999.9",
                "0,37% - 0,39%",
            ],
            [
                "Plasma Angin Surya",
                "vsw, proton_density, proton_temp, pdyn, ey, plasma_beta, alfven_mach",
                "km/s, cm^-3, K, nPa, mV/m",
                "9999., 999.9, 9999999., 99.99, 999.99",
                "0,74% - 1,01%",
            ],
            [
                "Geomagnetik & Target",
                "dst (target kontinu), ae (pendukung), kp_10 (hanya pembanding EDA)",
                "nT / Kp*10",
                "99999, 9999, 99",
                "0,00% (100% terisi)",
            ],
        ],
        lebar_kolom_dxa=[1650, 3450, 1450, 1450, 1100],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        ukuran_font_pt=8.5,
    )

    # Table 3: Dst vs Kp empirical justification
    tabel_kp = data_tabel["eda_kp_vs_dst"]
    baris_kp = []
    peta_label = {"train": "Train (2015-2021)", "val": "Val (2022-2023)", "test": "Test (2024-2025)", "all": "Total (2015-2025)"}
    for _, r in tabel_kp.iterrows():
        baris_kp.append(
            [
                peta_label[r["split"]],
                format_int_id(r["n_hours"]),
                format_int_id(r["dst_unique_values"]),
                f"{format_id(r['dst_3h_block_constancy_pct'])}%",
                format_int_id(r["kp10_unique_values"]),
                f"{format_id(r['kp10_3h_block_constancy_pct'])}%",
                format_id(r["pearson_r_dst_vs_kp10"], 4),
            ]
        )
    tambah_tabel_data(
        c_met,
        "Tabel 3. Perbandingan empiris resolusi waktu indeks Dst terhadap Kp*10 (dari eda_kp_vs_dst.csv)",
        ["Split", "Jam Mentah", "Unik Dst", "Konstan 3j Dst", "Unik Kp*10", "Konstan 3j Kp*10", "Korelasi r"],
        baris_kp,
        lebar_kolom_dxa=[1800, 1100, 950, 1300, 1050, 1450, 1450],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        ukuran_font_pt=8.5,
    )

    tambah_kotak_subbagian(
        c_met,
        "F.2. Eksplorasi dan Persiapan Data",
        "Jelaskan proses pemeriksaan kualitas data, eksplorasi awal, penanganan data hilang atau "
        "duplikat, penanganan outlier (jika diperlukan), transformasi, pengkodean, normalisasi, atau "
        "tahapan preprocessing lainnya. Jelaskan alasan setiap proses yang dilakukan.",
    )
    tambah_paragraf_body(
        c_met,
        "Untuk menjaga disiplin anti-kebocoran waktu (anti-leakage), langkah persiapan data "
        "dijalankan dengan urutan ketat: (1) seluruh kode cacat sensor resmi NASA diubah menjadi NaN; "
        "(2) kolom biner missing_flag dibuat sebelum interpolasi untuk menandai jam saat minimal satu "
        "dari 12 sensor angin surya/IMF/plasma/AE mengalami cacat ukur; (3) data dipisahkan secara "
        "kronologis terlebih dahulu menjadi Train (2015-2021), Validation (2022-2023), dan Test "
        "(2024-2025); (4) di dalam masing-masing split secara terpisah, celah pendek paling lama 6 "
        "jam berurutan diisi dengan interpolasi linear internal agar tidak memutus deret waktu, "
        "sedangkan celah yang lebih panjang dibiarkan NaN lalu dibuang setelah pembentukan fitur lag "
        "dan target; (5) StandardScaler di-fit hanya pada Train lalu diterapkan ke Validation dan Test. "
        "Outlier fisis seperti badai ekstrem tidak dihapus karena justru merupakan peristiwa target yang "
        "harus diprediksi.",
        ukuran_pt=10.5,
    )

    # Table 4: Cleaning audit & splits
    tabel_bersih = data_tabel["cleaning_audit"].set_index("split")
    tabel_eda = data_tabel["eda_summary"].set_index("split")
    baris_t4 = []
    for sp, lbl in [("train", "Train (2015-2021)"), ("val", "Validation (2022-2023)"), ("test", "Test (2024-2025)")]:
        cr = tabel_bersih.loc[sp]
        er = tabel_eda.loc[sp]
        baris_t4.append(
            [
                lbl,
                format_int_id(cr["initial_hours"]),
                format_int_id(cr["cells_interpolated"]),
                format_int_id(cr["final_complete_rows"]),
                f"{format_id(cr['retention_pct'])}%",
                f"{format_id(er['dst_min'], 0)} s.d. +{format_id(er['dst_max'], 0)}",
                format_int_id(er["extreme_hours_lt_neg234"]),
            ]
        )
    tambah_tabel_data(
        c_met,
        "Tabel 4. Audit pembersihan data dan statistik indeks Dst per partisi kronologis (cleaning_audit.csv)",
        ["Partisi", "Jam Awal", "Sel Diinterpolasi", "Baris Bersih", "Retensi", "Rentang Dst (nT)", "Jam < -234 nT"],
        baris_t4,
        lebar_kolom_dxa=[1800, 1000, 1250, 1150, 850, 1750, 1300],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        ukuran_font_pt=8.5,
    )

    tambah_paragraf_body(
        c_met,
        "Rekayasa fitur menghasilkan tepat 53 fitur kausal (hanya memakai observasi waktu <= t) yang "
        "terdiri atas: 5 fitur inti angin surya (bz_gsm, vsw, ey, pdyn, b_scalar), 8 fitur pendukung "
        "OMNI2 (bx_gse_gsm, by_gsm, proton_density, proton_temp, plasma_beta, alfven_mach, ae, dst), "
        "1 penanda missing_flag, 9 fitur turunan fisika kausal (bs, vbs, bz_trend_6h, delta_dst_1h, "
        "delta_dst_3h, rolling_min_bz_6h, rolling_mean_vsw_6h, accum_energy_6h, bs_duration_6h), "
        "serta 30 fitur time-lag (t-1, t-2, t-3, t-6, dan t-12 jam) pada 6 variabel kunci (bz_gsm, "
        "vsw, ey, pdyn, b_scalar, dst). Eksplorasi korelasi tunda pada Train (eda_cross_correlation.csv) "
        "menunjukkan korelasi puncak terjadi pada lag 1 jam untuk ae (r = -0,6270) dan lag 2 jam "
        "untuk vbs (r = -0,5368), vsw (r = -0,5322), bs (r = -0,4746), ey (r = -0,4167), serta bz_gsm "
        "(r = +0,4045), yang sesuai dengan jeda perambatan energi L1 menuju arus cincin. Diagnosis "
        "multikolinearitas (multicollinearity_vif.csv) mendeteksi 8 fitur dengan VIF tak hingga akibat "
        "hubungan aljabar eksak antarturunan lag serta 36 fitur ber-VIF > 10 (misal ey dan bz_gsm "
        "berkorelasi r = -0,977), sehingga bobot koefisien individual pada model linear ditafsirkan "
        "secara hati-hati dan dilengkapi uji ablasi tanpa fitur histori Dst (45 fitur).",
        ukuran_pt=10.5,
    )

    tambah_kotak_subbagian(
        c_met,
        "F.3. Metode Analisis",
        "Jelaskan bagaimana metode atau algoritma diterapkan dalam project, meliputi tahapan "
        "implementasi, konfigurasi, parameter yang digunakan, serta prosedur eksperimen yang dilakukan.",
    )
    tambah_paragraf_body(
        c_met,
        "Peramalan kontinu indeks Dst dilakukan dengan strategi direct multi-horizon untuk enam "
        "horizon h = 1, 2, 3, 4, 5, 6 jam ke depan. Seluruh tiga model dilatih dan dievaluasi pada "
        "himpunan baris yang 100% identik di setiap split (60.844 Train, 17.227 Validation, dan 17.317 "
        "Test). Formulasi ketiga model disajikan pada Persamaan (1) hingga Persamaan (3), dan alur "
        "arsitekturnya diilustrasikan pada Gambar 1:",
        ukuran_pt=10.5,
    )

    # Eq (1): Persistence Baseline: \hat{y}(t+h) = D_{st}(t)
    xml_eq1 = (
        '<m:acc><m:accPr><m:chr m:val="^"/></m:accPr><m:e><m:r><m:t>y</m:t></m:r></m:e></m:acc>'
        '<m:r><m:t>(t+h)=</m:t></m:r>'
        '<m:sSub><m:e><m:r><m:t>D</m:t></m:r></m:e><m:sub><m:r><m:t>st</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>(t)</m:t></m:r>'
    )
    tambah_persamaan_omml(c_met, xml_eq1, "(1)")

    # Eq (2): Linear Regression: \hat{y}_h(x) = \beta_{0,h} + \sum_{k=1}^{53} \beta_{k,h} z_k
    xml_eq2 = (
        '<m:sSub><m:e><m:acc><m:accPr><m:chr m:val="^"/></m:accPr><m:e><m:r><m:t>y</m:t></m:r></m:e></m:acc></m:e>'
        '<m:sub><m:r><m:t>h</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>(x)=</m:t></m:r>'
        '<m:sSub><m:e><m:r><m:t>β</m:t></m:r></m:e><m:sub><m:r><m:t>0,h</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>+</m:t></m:r>'
        '<m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr>'
        '<m:sub><m:r><m:t>k=1</m:t></m:r></m:sub><m:sup><m:r><m:t>53</m:t></m:r></m:sup>'
        '<m:e><m:sSub><m:e><m:r><m:t>β</m:t></m:r></m:e><m:sub><m:r><m:t>k,h</m:t></m:r></m:sub></m:sSub>'
        '<m:sSub><m:e><m:r><m:t>z</m:t></m:r></m:e><m:sub><m:r><m:t>k</m:t></m:r></m:sub></m:sSub></m:e></m:nary>'
    )
    tambah_persamaan_omml(c_met, xml_eq2, "(2)")

    # Eq (3): Random Forest Regressor: \hat{y}_h(x) = \frac{1}{B} \sum_{b=1}^{B} T_{b,h}(x)
    xml_eq3 = (
        '<m:sSub><m:e><m:acc><m:accPr><m:chr m:val="^"/></m:accPr><m:e><m:r><m:t>y</m:t></m:r></m:e></m:acc></m:e>'
        '<m:sub><m:r><m:t>h</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>(x)=</m:t></m:r>'
        '<m:f><m:fPr><m:type m:val="bar"/></m:fPr><m:num><m:r><m:t>1</m:t></m:r></m:num><m:den><m:r><m:t>B</m:t></m:r></m:den></m:f>'
        '<m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr>'
        '<m:sub><m:r><m:t>b=1</m:t></m:r></m:sub><m:sup><m:r><m:t>B</m:t></m:r></m:sup>'
        '<m:e><m:sSub><m:e><m:r><m:t>T</m:t></m:r></m:e><m:sub><m:r><m:t>b,h</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>(x)</m:t></m:r></m:e></m:nary>'
    )
    tambah_persamaan_omml(c_met, xml_eq3, "(3)")

    tambah_blok_gambar(
        c_met,
        PATH_GAMBAR1,
        lebar_in=5.85,
        caption="Gambar 1. Arsitektur Direct Multi-Horizon Forecasting Indeks Dst (1-6 Jam)",
    )

    tambah_paragraf_body(
        c_met,
        "Penyetelan hiperparameter Random Forest Regressor dilakukan secara sistematis pada Validation "
        "Set (2022-2023) tanpa menyentuh Test Set menggunakan grid 16 kombinasi (max_depth in [12, 18, "
        "24, None], min_samples_leaf in [3, 8], max_features in ['sqrt', 0.35]) dengan 50 pohon dan "
        "max_samples = 0,5 pada horizon perwakilan h = 1, 3, 6. Konfigurasi terbaik tiap kelompok "
        "horizon kemudian dilatih ulang penuh (n_estimators = 200, random_state = 42, tanpa subsampling) "
        "pada seluruh Train Set seperti dirangkum pada Tabel 5.",
        ukuran_pt=10.5,
    )

    # Table 5: RF tuning configs
    tabel_tuning = data_tabel["rf_tuning_validation"]
    sel = tabel_tuning[tabel_tuning["is_selected"] == True].set_index("horizon")
    baris_t5 = [
        [
            "h = 1, 2 (disaring di h=1)",
            "None (penuh)",
            "3",
            "0,35",
            "200",
            format_id(sel.loc[1, "val_mae"]),
            format_id(sel.loc[1, "val_rmse"]),
            format_id(sel.loc[1, "val_r2"], 4),
        ],
        [
            "h = 3, 4 (disaring di h=3)",
            "None (penuh)",
            "8",
            "0,35",
            "200",
            format_id(sel.loc[3, "val_mae"]),
            format_id(sel.loc[3, "val_rmse"]),
            format_id(sel.loc[3, "val_r2"], 4),
        ],
        [
            "h = 5, 6 (disaring di h=6)",
            "24",
            "8",
            "0,35",
            "200",
            format_id(sel.loc[6, "val_mae"]),
            format_id(sel.loc[6, "val_rmse"]),
            format_id(sel.loc[6, "val_r2"], 4),
        ],
    ]
    tambah_tabel_data(
        c_met,
        "Tabel 5. Konfigurasi hiperparameter terpilih Random Forest Regressor hasil tuning di Validation Set",
        ["Kelompok Horizon", "max_depth", "min_leaf", "max_feat", "n_est Final", "Val MAE (screen)", "Val RMSE (screen)", "Val R2 (screen)"],
        baris_t5,
        lebar_kolom_dxa=[1900, 1050, 800, 850, 950, 1150, 1200, 1200],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        ukuran_font_pt=8.5,
    )

    # Table 6: Global & Storm-Only Test Results + Bootstrap 95% CI (h=1,3,6)
    tabel_bootstrap = data_tabel["bootstrap_ci_test"]
    peta_bootstrap = {
        (r["scope"], int(r["horizon"]), r["model"], r["metric"]): r
        for _, r in tabel_bootstrap.iterrows()
    }
    baris_t6 = []
    for h in [1, 3, 6]:
        for mdl in ["Persistence Baseline", "Linear Regression", "Random Forest Regressor"]:
            global_mae = peta_bootstrap[("Global", h, mdl, "mae")]
            global_rmse = peta_bootstrap[("Global", h, mdl, "rmse")]
            global_r2 = peta_bootstrap[("Global", h, mdl, "r2")]
            storm_rmse = peta_bootstrap[("Storm-Only", h, mdl, "rmse")]
            storm_r2 = peta_bootstrap[("Storm-Only", h, mdl, "r2")]
            baris_t6.append(
                [
                    f"t+{h}",
                    mdl.replace(" Regressor", ""),
                    format_id(global_mae["point_estimate"]),
                    f"{format_id(global_rmse['point_estimate'])} [{format_id(global_rmse['ci95_low'])}; {format_id(global_rmse['ci95_high'])}]",
                    format_id(global_r2["point_estimate"], 3),
                    f"{format_id(storm_rmse['point_estimate'])} [{format_id(storm_rmse['ci95_low'])}; {format_id(storm_rmse['ci95_high'])}]",
                    format_id(storm_r2["point_estimate"], 3),
                ]
            )
    tambah_tabel_data(
        c_met,
        "Tabel 6. Perbandingan performa Global (n=17.317) dan Storm-Only (25 episode) pada Test Set 2024-2025 beserta 24h Block Bootstrap 95% CI",
        ["Horizon", "Model", "Global MAE", "Global RMSE [95% CI]", "Global R2", "Storm-Only RMSE [95% CI]", "Storm R2"],
        baris_t6,
        lebar_kolom_dxa=[700, 1750, 900, 2100, 800, 2050, 800],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        ukuran_font_pt=8.2,
    )

    # Table 7: Stratified Gonzalez + Extreme (< -234 nT) showing RF non-linearity vs LR extrapolation
    tabel_strata = data_tabel["metrics_stratified_test"]
    peta_strata = {(int(r["horizon"]), r["stratum"], r["model"]): r for _, r in tabel_strata.iterrows()}
    baris_t7 = []
    for h, st in [
        (3, "Moderate (-100 to -50 nT]"),
        (6, "Moderate (-100 to -50 nT]"),
        (1, "Extreme (< -234 nT)"),
        (3, "Extreme (< -234 nT)"),
        (6, "Extreme (< -234 nT)"),
    ]:
        for mdl in ["Persistence Baseline", "Linear Regression", "Random Forest Regressor"]:
            r = peta_strata[(h, st, mdl)]
            status_pendek = "Moderate (-100,-50]" if "Moderate" in st else "Extreme (< -234 nT)"
            baris_t7.append(
                [
                    f"t+{h}",
                    status_pendek,
                    mdl.replace(" Regressor", ""),
                    format_int_id(r["n"]),
                    format_id(r["rmse"]),
                    f"{'+' if r['bias'] > 0 else ''}{format_id(r['bias'])}",
                    format_id(r["min_pred"]),
                ]
            )
    tambah_tabel_data(
        c_met,
        "Tabel 7. Evaluasi berstrata pada Test Set: keunggulan non-linear Random Forest di badai Moderate vs saturasi pada rezim Extreme (< -234 nT)",
        ["Hor.", "Strata Uji", "Model", "n", "RMSE (nT)", "Bias (nT)", "Prediksi Min (nT)"],
        baris_t7,
        lebar_kolom_dxa=[650, 1850, 1800, 650, 1250, 1250, 1650],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        ukuran_font_pt=8.2,
    )

    tambah_paragraf_body(
        c_met,
        "Tabel 6 dan Tabel 7 memperlihatkan temuan ilmiah utama proyek ini. Pada kondisi badai "
        "menengah Moderate (-100 < Dst <= -50 nT, n=947) yang berada di dalam rentang data latih, "
        "Random Forest Regressor mengungguli Linear Regression pada h = 2..6 jam (misal h=3 RMSE "
        "15,03 vs 15,52 nT dan h=6 RMSE 22,27 vs 23,69 nT). Namun pada 33 jam rezim Extreme "
        "(Dst < -234 nT), prediksi Random Forest tertahan pada rentang daun latih (min_pred hanya "
        "-194,69 nT di h=1 dan -171,20 nT di h=6) sehingga menghasilkan RMSE ekstrem 133,24-191,24 nT "
        "dan bias +124,56 s.d. +178,41 nT. Sebaliknya, Linear Regression mengekstrapolasi nilai "
        "hingga -442,00 nT (h=1) dan -451,56 nT (h=3), memotong RMSE ekstrem menjadi 33,17 nT (h=1) "
        "dan unggul di kedua studi kasus badai 2024 (Mei G5 -406 nT: h=1 RMSE LR 17,32 vs RF 58,00 "
        "nT; Oktober G4 -333 nT: h=1 RMSE LR 12,40 vs RF 32,89 nT). Selain itu, uji ablasi tanpa "
        "8 fitur histori Dst menaikkan RMSE Test LR h=3 dari 9,81 ke 16,75 nT (R2 0,869 ke 0,617) "
        "dan h=6 dari 14,33 ke 18,41 nT (R2 0,719 ke 0,537), menegaskan peran histori Dst di "
        "jangka sangat pendek sekaligus kekuatan sinyal angin surya murni pada horizon 6 jam. Dari "
        "sisi efisiensi, Linear Regression dilatih hanya 0,20-0,22 detik per horizon (inferensi "
        "0,13-0,18 ms per 1.000 sampel) dibanding Random Forest sebesar 39,45-53,85 detik (inferensi "
        "13,73-23,00 ms).",
        ukuran_pt=10.5,
    )

    tambah_kotak_subbagian(
        c_met,
        "F.4. Evaluasi",
        "Jelaskan bagaimana keberhasilan metode atau hasil analisis dinilai. Sebutkan metrik "
        "evaluasi, prosedur pengujian, skenario pembanding, atau kriteria keberhasilan yang digunakan "
        "beserta alasan pemilihannya.",
    )
    tambah_paragraf_body(
        c_met,
        "Keberhasilan model diukur memakai metrik regresi standar pada Persamaan (4), yaitu Mean "
        "Absolute Error (MAE) untuk rata-rata galat absolut dalam nT, Root Mean Squared Error (RMSE) "
        "yang memberi penalti lebih besar pada kesalahan saat badai ekstrem, serta koefisien "
        "determinasi (R2) untuk proporsi variansi Dst yang berhasil dijelaskan model:",
        ukuran_pt=10.5,
    )

    # Eq (4): MAE, RMSE, R2
    xml_eq4 = (
        '<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t>MAE</m:t></m:r><m:r><m:t>=</m:t></m:r>'
        '<m:f><m:fPr><m:type m:val="bar"/></m:fPr><m:num><m:r><m:t>1</m:t></m:r></m:num><m:den><m:r><m:t>N</m:t></m:r></m:den></m:f>'
        '<m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr><m:sub><m:r><m:t>i=1</m:t></m:r></m:sub><m:sup><m:r><m:t>N</m:t></m:r></m:sup>'
        '<m:e><m:d><m:dPr><m:begChr m:val="|"/><m:endChr m:val="|"/></m:dPr><m:e>'
        '<m:sSub><m:e><m:r><m:t>y</m:t></m:r></m:e><m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>-</m:t></m:r>'
        '<m:sSub><m:e><m:acc><m:accPr><m:chr m:val="^"/></m:accPr><m:e><m:r><m:t>y</m:t></m:r></m:e></m:acc></m:e><m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
        '</m:e></m:d></m:e></m:nary>'
        '<m:r><m:t>,   </m:t></m:r>'
        '<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t>RMSE</m:t></m:r><m:r><m:t>=</m:t></m:r>'
        '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>'
        '<m:f><m:fPr><m:type m:val="bar"/></m:fPr><m:num><m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr><m:sub><m:r><m:t>i=1</m:t></m:r></m:sub><m:sup><m:r><m:t>N</m:t></m:r></m:sup>'
        '<m:e><m:sSup><m:e><m:d><m:e>'
        '<m:sSub><m:e><m:r><m:t>y</m:t></m:r></m:e><m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>-</m:t></m:r>'
        '<m:sSub><m:e><m:acc><m:accPr><m:chr m:val="^"/></m:accPr><m:e><m:r><m:t>y</m:t></m:r></m:e></m:acc></m:e><m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
        '</m:e></m:d></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup></m:e></m:nary></m:num>'
        '<m:den><m:r><m:t>N</m:t></m:r></m:den></m:f></m:e></m:rad>'
    )
    tambah_persamaan_omml(c_met, xml_eq4, "(4)")

    tambah_paragraf_body(
        c_met,
        "Kriteria evaluasi disusun dalam lima lapis pengujian di Test Set (2024-2025): (1) evaluasi "
        "Global pada seluruh 17.317 jam; (2) evaluasi Storm-Only mengikuti protokol Ye dkk. [5] "
        "pada 25 episode badai tergabung (puncak Dst <= -75 nT diperluas +-24 jam, n = 1.851 s.d. "
        "1.856 jam); (3) evaluasi berstrata menurut ambang Gonzalez dkk. [1] ditambah rezim Extreme "
        "(Dst < -234 nT) untuk memantau bias dan batas ekstrapolasi; (4) 24-hour Block Bootstrap "
        "95% CI (1.000 resampel, seed = 42) agar estimasi ketidakpastian tetap sah terhadap "
        "autokorelasi deret waktu; serta (5) studi kasus operasional Badai G5 Mei 2024 (-406 nT) "
        "dan Badai G4 Oktober 2024 (-333 nT) bersama audit interpretabilitas fitur (koefisien "
        "terstandardisasi LR, MDI, dan permutation importance RF pada Validation Set) yang memvalidasi "
        "dominasi histori Dst bersama pendorong fisika pdyn, bs, ey, dan vbs.",
        ukuran_pt=10.5,
    )

    tambah_kotak_subbagian(
        c_met,
        "F.5. Diagram Alir Project",
        "Sertakan diagram alir yang menggambarkan tahapan project dari identifikasi masalah hingga "
        "evaluasi dan interpretasi hasil. Berikan keterangan yang cukup agar setiap tahapan dapat "
        "dipahami.",
    )
    tambah_paragraf_body(
        c_met,
        "Rangkaian pelaksanaan proyek dari akuisisi data mentah NASA SPDF OMNI2 hingga evaluasi dan "
        "interpretabilitas badai ekstrem 2024 dirangkum pada Gambar 2. Tahapan dibagi secara berurutan "
        "mulai dari audit integritas 96.432 baris, pembersihan dan pembuatan missing_flag, split "
        "kronologis anti-leakage (2015-2021, 2022-2023, 2024-2025), rekayasa 53 fitur lag dan fisika, "
        "penskalaan StandardScaler dan EDA Dst vs Kp, pemodelan direct multi-horizon (Persistence "
        "Baseline, Linear Regression, dan Random Forest Regressor), evaluasi menyeluruh dengan Block "
        "Bootstrap 95% CI, hingga studi kasus badai 2024 dan pelaporan akhir.",
        ukuran_pt=10.5,
    )
    tambah_blok_gambar(
        c_met,
        PATH_GAMBAR2,
        lebar_in=4.85,
        caption="Gambar 2. Diagram Alir Pelaksanaan Project",
    )

    # 8. Section G: DAFTAR PUSTAKA (p_ref_proto after Table 9)
    ganti_run_paragraf(p_ref_proto, REFERENSI_TERVERIFIKASI[0], ukuran_pt=10.5)
    p_ref_proto.paragraph_format.space_before = Pt(3)
    p_ref_proto.paragraph_format.space_after = Pt(3)
    p_ref_proto.paragraph_format.line_spacing = 1.15

    sblm_p = p_ref_proto
    for ref_text in REFERENSI_TERVERIFIKASI[1:]:
        new_el = copy.deepcopy(p_ref_proto._p)
        sblm_p._p.addnext(new_el)
        par_baru = docx.text.paragraph.Paragraph(new_el, p_ref_proto._parent)
        ganti_run_paragraf(par_baru, ref_text, ukuran_pt=10.5)
        sblm_p = par_baru

    # 9. Section H: LAMPIRAN (p_lamp after Table 10)
    ganti_run_paragraf(p_lamp,
        f"Seluruh kode sumber, skrip reproduksi, kamus data, tabel evaluasi, grafik 300 DPI, dan "
        f"diagram proyek tersedia pada repositori GitHub resmi berikut: {URL_GITHUB}",
        ukuran_pt=10.5,
    )
    daftar_lampiran = [
        "1. scripts/fetch_and_parse_omni2.py dan data/kamus_data.txt: Skrip akuisisi idempoten data NASA SPDF OMNI2 (2015-2025, 96.432 baris x 22 kolom) beserta kamus spesifikasi fisik, status Final/Provisional Dst, dan 53 fitur kausal.",
        "2. src/{config,data_prep,models,evaluation,plotting}.py dan scripts/run_pipeline.py: Paket Python modular bebas kebocoran waktu untuk pembersihan, rekayasa fitur, pelatihan 3 model direct multi-horizon (h=1..6), evaluasi Global/Storm-Only/Berstrata, Block Bootstrap 95% CI, uji ablasi, dan pembuatan 8 grafik.",
        "3. notebooks/01_master_dst_forecasting_pipeline.ipynb: Notebook eksperimen utama yang telah dieksekusi penuh tanpa galat (7 sel kode) serta menyimpan luaran di artifacts/tables/ (18 CSV), artifacts/figures/ (8 PNG), dan artifacts/models/.",
        "4. docs/diagrams/ dan docs/Pembagian_Tugas_Project_Akhir_KA.{docx,pdf}: Sumber XML Draw.io dan ekspor PNG untuk Gambar 1 dan Gambar 2 serta dokumen pembagian tugas 3 jalur paralel (Jalur A, B, C).",
    ]
    sblm_l = p_lamp
    for entri in daftar_lampiran:
        sblm_l = sisipkan_paragraf_setelah(sblm_l, entri, ukuran_pt=10.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        sblm_l.paragraph_format.left_indent = Inches(0.2)
        sblm_l.paragraph_format.space_before = Pt(2)
        sblm_l.paragraph_format.space_after = Pt(3)

    # 10. Section I: PERNYATAAN PEMANFAATAN AI (p_ai after Table 11)
    ganti_run_paragraf(p_ai,
        "Dalam pelaksanaan project akhir ini, tim beranggotakan tiga mahasiswa semester 3 Program "
        "Studi S1 Sains Data FMIPA Universitas Negeri Surabaya memanfaatkan asisten AI (Antigravity) "
        "secara terbatas dan bertanggung jawab sebagai alat bantu teknis sekunder. Pemanfaatan AI "
        "mencakup perapian kode Python (refactoring fungsi data_prep, plotting, dan skrip otomasi "
        "dokumen python-docx), pemeriksaan konsistensi sintaks serta perbaikan bug, dan penyuntingan "
        "tata bahasa Indonesia agar ringkas dan mudah dipahami.",
        ukuran_pt=10.5,
    )
    p_ai2 = sisipkan_paragraf_setelah(
        p_ai,
        "Seluruh keputusan ilmiah dan metodologis utama tetap dirancang, diverifikasi, dan "
        "dipertanggungjawabkan langsung oleh tim, meliputi pemilihan indeks kontinu Dst atas Kp, "
        "aturan pemisahan kronologis anti-leakage (2015-2021, 2022-2023, 2024-2025), penguncian "
        "tiga model pembanding (Persistence Baseline, Linear Regression, dan Random Forest Regressor), "
        "protokol evaluasi Storm-Only dan rezim ekstrem (< -234 nT), penafsiran hasil uji ablasi "
        "serta pemeriksaan silang seluruh angka pada dokumen terhadap tabel keluaran aktual.",
        ukuran_pt=10.5,
    )
    p_ai2.paragraph_format.space_after = Pt(4)

    doc.save(str(KELUARAN_PROPOSAL_DOCX))
    print(f"Saved Proposal DOCX: {KELUARAN_PROPOSAL_DOCX}")


# ---------------------------------------------------------------------------
# Build Pembagian Tugas DOCX (3 Parallel Tracks)
# ---------------------------------------------------------------------------

def bangun_docx_pembagian_tugas(data_tabel: Dict[str, pd.DataFrame]) -> None:
    KELUARAN_TUGAS_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc = docx.Document()

    # Page setup: Letter with 0.85 in margins
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)
    sec.top_margin = Inches(0.8)
    sec.bottom_margin = Inches(0.8)

    # Header banner
    p_title = tambah_paragraf_body(
        doc,
        "PEMBAGIAN TUGAS PROJECT AKHIR KECERDASAN ARTIFISIAL",
        bold=True,
        ukuran_pt=14.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0.0,
        space_after=2.0,
        warna_rgb=RGBColor(0x1F, 0x4E, 0x78),
    )
    p_title.paragraph_format.keep_with_next = True
    tambah_paragraf_body(
        doc,
        JUDUL_PROYEK,
        bold=True,
        italic=False,
        ukuran_pt=11.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0.0,
        space_after=3.0,
    )
    tambah_paragraf_body(
        doc,
        f"Mata Kuliah: {MATA_KULIAH} ({SEMESTER}) | {INSTITUSI} | Dosen Pengampu: {DOSEN_PENGAMPU}",
        ukuran_pt=9.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0.0,
        space_after=8.0,
        warna_rgb=RGBColor(0x45, 0x45, 0x45),
    )

    # Section 1
    tambah_paragraf_body(
        doc,
        "1. Ringkasan Struktur Kerja Tim (3 Jalur Paralel)",
        bold=True,
        ukuran_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=3.0,
        warna_rgb=RGBColor(0x1F, 0x4E, 0x78),
    )
    tambah_paragraf_body(
        doc,
        "Pengerjaan project akhir ini dibagi ke dalam 3 jalur fungsional paralel dengan beban teknis, "
        "eksperimen, dan porsi penulisan laporan yang seimbang. Pembagian berbasis kontrak serah terima "
        "(handoff contract) memastikan seluruh komponen data, model direct multi-horizon (Persistence "
        "Baseline, Linear Regression, dan Random Forest Regressor pada h = 1..6 jam), serta evaluasi "
        "komprehensif bebas kebocoran waktu terintegrasi secara bersih.",
        ukuran_pt=10.5,
    )

    baris_t1 = [
        [m["jalur"], m["fokus"], m["nama"], m["nim"], m["artefak"]]
        for m in ANGGOTA_TIM
    ]
    tambah_tabel_data(
        doc,
        "Tabel 1. Matriks Penetapan Penanggung Jawab Jalur Kerja",
        ["Jalur", "Fokus Peran", "Penanggung Jawab", "NIM", "Target Artefak Utama"],
        baris_t1,
        lebar_kolom_dxa=[850, 2350, 1750, 1250, 3550],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        ukuran_font_pt=8.8,
    )

    # Section 2: Detailed per track
    tambah_paragraf_body(
        doc,
        "2. Rincian Tugas, Tanggung Jawab, dan Kontrak Antarmuka per Jalur",
        bold=True,
        ukuran_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=3.0,
        warna_rgb=RGBColor(0x1F, 0x4E, 0x78),
    )

    # Jalur A
    tambah_paragraf_body(
        doc,
        f"2.1 {ANGGOTA_TIM[0]['jalur']}: Data Engineering, Rekayasa 53 Fitur, Split Anti-Leakage, EDA & VIF",
        bold=True,
        ukuran_pt=11.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=2.0,
    )
    tambah_paragraf_body(
        doc,
        f"{ANGGOTA_TIM[0]['nama']} (NIM {ANGGOTA_TIM[0]['nim']}) bertanggung jawab menyiapkan "
        "fondasi data deret waktu bebas kebocoran waktu, memverifikasi keunggulan resolusi indeks Dst "
        "dibanding Kp, serta menyerahkan paket matriks fitur bersih ke Jalur B dan Jalur C:",
        ukuran_pt=10.0,
    )
    tambah_paragraf_bullet(doc, "Akuisisi & Audit Data Mentah: ", "Memvalidasi 96.432 baris x 22 kolom data NASA SPDF OMNI2 (2015-2025, 0 duplikat), serta mendokumentasikan status Final Dst (2015-2020) dan Provisional Dst (2021-2025).")
    tambah_paragraf_bullet(doc, "Pembersihan & Split Kronologis Anti-Leakage: ", "Mengonversi fill values NASA ke NaN, membangun missing_flag sebelum interpolasi, memisahkan Train (2015-2021), Val (2022-2023), dan Test (2024-2025) terlebih dahulu, lalu melakukan interpolasi linear internal maksimal 6 jam dan fit StandardScaler hanya pada Train (60.844 baris bersih Train, 17.227 Val, 17.317 Test).")
    tambah_paragraf_bullet(doc, "Rekayasa 53 Fitur Kausal & 6 Target: ", "Menyusun 5 fitur inti, 8 pendukung, missing_flag, 9 fitur fisika (bs, vbs, bz_trend_6h, delta_dst_1h/3h, rolling_min_bz_6h, rolling_mean_vsw_6h, accum_energy_6h, bs_duration_6h), 30 lag (1,2,3,6,12h), himpunan ablasi 45 fitur tanpa histori Dst, dan 6 target dst_t+1..dst_t+6.")
    tambah_paragraf_bullet(doc, "EDA, Korelasi Tunda & Diagnosis VIF: ", "Menghitung perbandingan konstansi 3-jam Dst (2,68%) vs Kp*10 (100,00%), korelasi tunda Train, dan VIF multikolinearitas (multicollinearity_vif.csv), serta memperbarui data/kamus_data.txt.")

    # Jalur B
    p_jb = tambah_paragraf_body(
        doc,
        f"2.2 {ANGGOTA_TIM[1]['jalur']}: Pemodelan Direct Multi-Horizon (Persistence, Linear Regression, & RF Tuning)",
        bold=True,
        ukuran_pt=11.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=2.0,
    )
    p_jb.paragraph_format.keep_with_next = True
    tambah_paragraf_body(
        doc,
        f"{ANGGOTA_TIM[1]['nama']} (NIM {ANGGOTA_TIM[1]['nim']}) bertanggung jawab mengimplementasikan "
        "dan menyetel ketiga model terkunci untuk horizon t+1 hingga t+6 jam di src/models.py:",
        ukuran_pt=10.0,
    )
    tambah_paragraf_bullet(doc, "Persistence Baseline & Linear Regression: ", "Menerapkan acuan Persistence (Dst(t+h) = Dst(t)) dan melatih 6 model Linear Regression terstandardisasi pada Train (2015-2021), lalu mengekspor bobot koefisien terstandardisasi ke linear_coefficients.csv.")
    tambah_paragraf_bullet(doc, "Tuning Sistematis Random Forest Regressor: ", "Menjalankan grid search 16 kombinasi di Validation Set (2022-2023) untuk horizon perwakilan h = 1, 3, 6 tanpa menyentuh Test Set, lalu melatih ulang model final dengan n_estimators = 200 (random_state = 42).")
    tambah_paragraf_bullet(doc, "Interpretabilitas & Uji Ablasi: ", "Menghitung MDI (h=1..6) dan permutation importance di Validation Set (h=1,3,6), serta melatih model ablasi tanpa histori Dst (45 fitur) pada h = 3 dan h = 6 (ablation_autoregressive_dst.csv).")
    tambah_paragraf_bullet(doc, "Audit Efisiensi Komputasi: ", "Mencatat waktu latih dan median latensi inferensi per 1.000 sampel pada compute_efficiency.csv serta menyimpan model di artifacts/models/.")

    # Jalur C
    p_jc = tambah_paragraf_body(
        doc,
        f"2.3 {ANGGOTA_TIM[2]['jalur']}: Evaluasi Komprehensif Test Set, Bootstrap 95% CI, Studi Kasus 2024 & Integrasi",
        bold=True,
        ukuran_pt=11.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=2.0,
    )
    p_jc.paragraph_format.keep_with_next = True
    tambah_paragraf_body(
        doc,
        f"{ANGGOTA_TIM[2]['nama']} (NIM {ANGGOTA_TIM[2]['nim']}) bertanggung jawab mengorkestrasi "
        "pengujian independen pada Test Set (2024-2025), visualisasi, serta integrasi akhir:",
        ukuran_pt=10.0,
    )
    tambah_paragraf_bullet(doc, "Evaluasi Global & Storm-Only: ", "Menghitung MAE, RMSE, MSE, R2, dan Bias pada seluruh 17.317 jam Test serta 25 episode badai tergabung (puncak <= -75 nT +-24 jam) mengikuti protokol Ye dkk. (2025).")
    tambah_paragraf_bullet(doc, "Evaluasi Berstrata & Block Bootstrap 95% CI: ", "Menguji performa lintas strata Gonzalez (Quiet, Weak, Moderate, Intense) dan rezim Extreme (< -234 nT, n=33 jam) untuk membuktikan saturasi daun RF vs ekstrapolasi LR, dilengkapi 24h Block Bootstrap 95% CI (1.000 resampel).")
    tambah_paragraf_bullet(doc, "Studi Kasus Badai Ekstrem 2024 & Grafik 300 DPI: ", "Menganalisis Badai G5 Mei 2024 (-406 nT) dan Badai G4 Oktober 2024 (-333 nT), serta menghasilkan 8 grafik fig01..fig08 di artifacts/figures/ dan mengeksekusi Master Notebook.")
    tambah_paragraf_bullet(doc, "Integrasi Dokumentasi & Diagram: ", "Menyelaraskan seluruh angka hasil pada Proposal, konteks proyek, README, Gambar 1 (arsitektur), Gambar 2 (diagram alir), dan berkas PDF final.")

    # Section 3: Schedule & Handoff Contracts
    tambah_paragraf_body(
        doc,
        "3. Jadwal Milestone dan Kontrak Serah Terima (Minggu 14-16)",
        bold=True,
        ukuran_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=3.0,
        warna_rgb=RGBColor(0x1F, 0x4E, 0x78),
    )
    baris_t2 = [
        [
            "Minggu 14 (Tahap Ide & Proposal)",
            "Audit OMNI2 2015-2025, skema 53 fitur lag & fisika, split anti-leakage.",
            "Rancangan strategi direct multi-horizon h=1..6 & grid tuning RF.",
            "Desain evaluasi Storm-Only, strata Extreme, & Block Bootstrap CI.",
            "Proposal Resmi (.docx/.pdf), Diagram Gambar 1 & 2, Kamus Data.",
        ],
        [
            "Minggu 14-15 Awal (Handoff Data)",
            "Implementasi src/data_prep.py, ekspor tabel EDA/cleaning & VIF.",
            "Penerimaan objek PreparedData, uji unit Persistence & Linear Regression.",
            "Penyiapan skrip metrik evaluasi & deteksi 25 episode badai Test.",
            "Kontrak PreparedData (53 fitur, 0 NaN, 60.844/17.227/17.317 baris).",
        ],
        [
            "Minggu 15 (Progres Eksperimen)",
            "Finalisasi analisis korelasi tunda & penyiapan subset ablasi 45 fitur.",
            "Eksekusi tuning RF di Val (16 grid) & refit 200 pohon + uji ablasi.",
            "Eksekusi evaluasi Global/Storm-Only, Bootstrap CI, & 8 grafik 300 DPI.",
            "artifacts/tables/ (18 CSV), artifacts/figures/ (8 PNG), Notebook tereksekusi.",
        ],
        [
            "Minggu 16 (Hasil Akhir)",
            "Validasi konsistensi angka data & tabel VIF terhadap laporan.",
            "Validasi angka koefisien LR, RF importance, & waktu komputasi.",
            "Studi kasus badai Mei/Okt 2024, integrasi naskah & ekspor PDF final.",
            "Laporan Akhir & Slide Presentasi.",
        ],
    ]
    tambah_tabel_data(
        doc,
        "Tabel 2. Linimasa Milestone dan Kontrak Serah Terima Antarjalur",
        ["Tahapan / Waktu", "Fokus Jalur A", "Fokus Jalur B", "Fokus Jalur C", "Luaran Bersama"],
        baris_t2,
        lebar_kolom_dxa=[1650, 1950, 2000, 2050, 2100],
        perataan_kolom=[WD_ALIGN_PARAGRAPH.LEFT] * 5,
        ukuran_font_pt=8.3,
    )

    # Section 4: Theory Readiness Checklist
    tambah_paragraf_body(
        doc,
        "4. Daftar Periksa Kesiapan Teori Tim (Sesi Tanya Jawab)",
        bold=True,
        ukuran_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=3.0,
        warna_rgb=RGBColor(0x1F, 0x4E, 0x78),
    )
    baris_t3 = [
        ["1", "Fisika Indeks Dst vs Kp", "Mengapa Dst (286 nilai unik, 2,68% konstan 3j) lebih informatif dibanding Kp (28 nilai, 100% konstan 3j).", "[  ] Siap"],
        ["2", "Split Kronologis Anti-Leakage", "Risiko look-ahead bias pada random split; split dulu sebelum interpolasi <=6 jam, lag, dan StandardScaler.", "[  ] Siap"],
        ["3", "Direct Multi-Horizon (h=1..6)", "Keunggulan melatih 6 model terpisah untuk mencegah penumpukan galat dibanding peramalan rekursif.", "[  ] Siap"],
        ["4", "Linear Regression vs Random Forest", "Mengapa RF unggul di badai Moderate tetapi gagal ekstrapolasi di rezim Extreme (< -234 nT) akibat batas daun.", "[  ] Siap"],
        ["5", "Multikolinearitas (VIF) & Ablasi", "Penyebab VIF tinggi antar-lag/turunan dan makna penurunan R2 saat 8 fitur histori Dst dihapus.", "[  ] Siap"],
        ["6", "Evaluasi Storm-Only & Bootstrap CI", "Definisi 25 episode badai (<= -75 nT +-24 jam) dan alasan memakai 24h Block Bootstrap 95% CI.", "[  ] Siap"],
    ]
    tambah_tabel_data(
        doc,
        "Tabel 3. Daftar Kompetensi Inti yang Wajib Dikuasai Seluruh Anggota Tim",
        ["No.", "Topik Kompetensi", "Inti Konsep yang Wajib Dikuasai", "Status"],
        baris_t3,
        lebar_kolom_dxa=[600, 2400, 5650, 1100],
        perataan_kolom=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        ukuran_font_pt=8.5,
    )

    # Section 5: Definition of Done
    tambah_paragraf_body(
        doc,
        "5. Kriteria Selesai (Definition of Done)",
        bold=True,
        ukuran_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4.0,
        space_after=3.0,
        warna_rgb=RGBColor(0x1F, 0x4E, 0x78),
    )
    tambah_paragraf_bullet(doc, "Reproduktibilitas Penuh: ", "Skrip scripts/run_pipeline.py dan Master Notebook berjalan tuntas dari awal hingga akhir tanpa galat dengan random_state = 42.")
    tambah_paragraf_bullet(doc, "Nol Kebocoran & Kepatuhan Ruang Lingkup: ", "Hanya 3 model terkunci (Persistence Baseline, Linear Regression, Random Forest Regressor); parameter skala dan tuning tidak menyentuh Test Set 2024-2025.")
    tambah_paragraf_bullet(doc, "Sinkronisasi Angka 100%: ", "Seluruh angka pada Proposal, README, dan konteks proyek cocok tepat dengan berkas CSV di artifacts/tables/.")
    tambah_paragraf_bullet(doc, "Kesiapan Pengumpulan: ", f"Repositori GitHub ({URL_GITHUB}), berkas Word & PDF, serta slide presentasi diunggah sesuai tenggat perkuliahan.")

    doc.save(str(KELUARAN_TUGAS_DOCX))
    print(f"Saved Pembagian Tugas DOCX: {KELUARAN_TUGAS_DOCX}")


# ---------------------------------------------------------------------------
# PDF Export via Microsoft Word COM (WINWORD.EXE)
# ---------------------------------------------------------------------------

def ekspor_pdf_via_word(path_docx: Path, path_pdf: Path) -> None:
    """Export a .docx file to .pdf via Microsoft Word COM inside try...finally."""
    selisih_abs_masuk = str(path_docx.resolve())
    selisih_abs_keluar = str(path_pdf.resolve())
    path_pdf.parent.mkdir(parents=True, exist_ok=True)

    skrip_ps = f"""
$ErrorActionPreference = 'Stop'
$word = $null
$doc = $null
try {{
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open("{selisih_abs_masuk}", $false, $true)
    $doc.ExportAsFixedFormat("{selisih_abs_keluar}", 17)
    Write-Output "EXPORTED:{selisih_abs_keluar}"
}} finally {{
    if ($doc -ne $null) {{ $doc.Close($false) }}
    if ($word -ne $null) {{ $word.Quit() }}
}}
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", skrip_ps],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not path_pdf.exists():
        raise RuntimeError(
            f"Word COM PDF export failed for {path_docx.name} (rc={res.returncode}):\n"
            f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
    print(f"Exported PDF ({path_pdf.stat().st_size:,} bytes): {path_pdf}")


def utama() -> None:
    data_tabel = muat_tabel()
    bangun_docx_proposal(data_tabel)
    bangun_docx_pembagian_tugas(data_tabel)
    ekspor_pdf_via_word(KELUARAN_PROPOSAL_DOCX, KELUARAN_PROPOSAL_PDF)
    ekspor_pdf_via_word(KELUARAN_TUGAS_DOCX, KELUARAN_TUGAS_PDF)
    print("All documents and PDFs built successfully.")


if __name__ == "__main__":
    utama()
