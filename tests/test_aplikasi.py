# -*- coding: utf-8 -*-
"""Uji asap aplikasi Streamlit: setiap halaman dijalankan lewat AppTest dan tidak boleh memunculkan galat.

Dijalankan bersama uji lainnya (pytest -q); memerlukan streamlit, yang sudah ada di requirements.txt.
AppTest.from_function menyalin sumber satu fungsi tingkat-atas ke berkas sementara, jadi tiap halaman
memerlukan fungsi pembukanya sendiri (bukan penutupan/partial).
"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))          # agar 'import app' berhasil (krl_ds sudah di jalur impor lewat conftest)
BATAS = 240                            # detik; halaman simulasi/dasbor menjalankan puluhan replikasi


def skrip_beranda():
    import app
    app.halaman_beranda()


def skrip_data():
    import app
    app.halaman_data()


def skrip_evaluasi():
    import app
    app.halaman_evaluasi()


def skrip_ramalan():
    import app
    app.halaman_ramalan()


def skrip_simulasi():
    import app
    app.halaman_simulasi()


def skrip_dasbor():
    import app
    app.halaman_dasbor()


def skrip_metode():
    import app
    app.halaman_metode()


def jalankan(skrip):
    at = AppTest.from_function(skrip, default_timeout=BATAS)
    at.run(timeout=BATAS)
    return at


@pytest.mark.parametrize("skrip", [skrip_beranda, skrip_data, skrip_evaluasi, skrip_ramalan, skrip_simulasi,
                                   skrip_dasbor, skrip_metode])
def test_halaman_tanpa_galat(skrip):
    at = jalankan(skrip)
    assert not at.exception, str(at.exception)


def test_halaman_data_memuat_kolom_bulan():
    at = jalankan(skrip_data)
    assert at.dataframe, "tabel data hasil pra-pemrosesan tidak ditampilkan"
    assert at.dataframe[0].value.columns[0] == "bulan"


def test_halaman_metode_menampilkan_diagram():
    at = jalankan(skrip_metode)
    assert len(at.image) >= 3     # flowchart, DFD level 0, DFD level 1, flowchart simulasi


def test_halaman_simulasi_setelah_tombol_dijalankan():
    at = jalankan(skrip_simulasi)
    tombol = [b for b in at.button if "Jalankan simulasi" in b.label]
    assert len(tombol) == 1, [b.label for b in at.button]
    at = tombol[0].click().run(timeout=BATAS)
    assert not at.exception, str(at.exception)
    label = [m.label for m in at.metric]
    assert len(at.metric) >= 7, label                     # kartu parameter, hasil kepadatan, dan waktu tunggu
    assert "Penumpang tertinggal" in label and "P95 waktu tunggu" in label, label


def test_halaman_dasbor_memberikan_rekomendasi():
    at = jalankan(skrip_dasbor)
    assert any("200 replikasi" in el.value and "53,80%" in el.value for el in at.text_area)
    import app
    args = [32296833.333333243, 30, 1., 5., 10, 142, .6, .85, 200, 2026]
    assert len(app.hasil_pjj(*args)[0]) == 800
    for i in range(len(args)):
        ubah = args.copy()
        ubah[i] += 1
        assert app.hasil_pjj(*ubah) is None
    assert not at.exception, str(at.exception)
    assert len(at.metric) >= 4, [m.label for m in at.metric]
    assert any("Kombinasi" in m.value for m in at.metric), [m.value for m in at.metric]


def test_tanpa_model_menampilkan_petunjuk():
    at = jalankan(skrip_evaluasi)
    at.multiselect[0].set_value([]).run()
    assert not at.exception and at.info[0].value == "Pilih minimal satu model."


@pytest.mark.parametrize("bulan", [1, 12])
def test_batas_horizon_ramalan(bulan):
    at = jalankan(skrip_ramalan)
    at.slider[0].set_value(bulan).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == bulan
    assert at.metric[0].value == "32,30 juta"
