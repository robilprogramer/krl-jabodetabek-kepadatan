# -*- coding: utf-8 -*-
"""Uji otomatis bagian inti (jalankan: pytest -q)."""
import numpy as np

from krl_ds import dataio, evaluation as ev, forecasting as fc, scenarios as sc
from krl_ds.simulation import ParameterKoridor, simulasi, total_naik_puncak


def test_praolah_lengkap_dan_urut():
    df, lap = dataio.praolah(dataio.muat_mentah())
    assert len(df) == 46
    assert lap["bulan_hilang"] == 0 and lap["nilai_kosong"] == 0 and lap["bulan_ganda"] == 0
    assert df.index.is_monotonic_increasing
    assert df["jumlah_penumpang"].min() > 20e6


def test_praolah_menjaga_nama_kolom_bulan():
    """Nama indeks harus tetap 'bulan' setelah reindex: halaman Data dan unduhan CSV memakai kolom itu."""
    mentah = dataio.muat_mentah()
    df, _ = dataio.praolah(mentah)
    assert df.index.name == "bulan" and df.reset_index().columns[0] == "bulan"
    # dengan satu bulan hilang (diisi interpolasi) nama indeks juga tetap
    df2, lap2 = dataio.praolah(mentah.drop(index=5))
    assert lap2["bulan_hilang"] == 1 and len(df2) == len(mentah) and df2.index.name == "bulan"


def test_replikasi_hasil_awal_kelompok():
    """Hasil awal kelompok: MAE Naive 1,34 juta dan Seasonal Naive 3,11 juta pada uji bergulir 2024."""
    y = dataio.deret(dataio.praolah(dataio.muat_mentah())[0])[:24]
    hasil = ev.evaluasi_semua(y, [fc.Naive(), fc.SeasonalNaive()], latih_awal=12)
    t = ev.ringkas(hasil).set_index("model")
    assert abs(t.loc["Naive", "MAE"] - 1.343) < 0.01
    assert abs(t.loc["Seasonal Naive", "MAE"] - 3.105) < 0.01


def test_semua_model_menghasilkan_ramalan_terbatas():
    y = dataio.deret(dataio.praolah(dataio.muat_mentah())[0])
    for m in fc.daftar_model():
        r = m.fit(y).ramal(6)
        assert len(r) == 6 and np.all(np.isfinite(r))


def test_uji_bergulir_hanya_menggunakan_data_masa_lalu():
    y = dataio.deret(dataio.praolah(dataio.muat_mentah())[0])
    hasil = ev.uji_bergulir(y, fc.Naive(), latih_awal=12)
    # ramalan naif satu langkah = nilai bulan sebelumnya
    assert np.allclose(hasil["prediksi"], y[hasil["indeks_target"] - 1])


def test_simulasi_deterministik_dengan_benih_sama():
    p = ParameterKoridor(volume_bulanan=32e6, benih=7)
    a, b = simulasi(p), simulasi(p)
    assert a["penumpang_menit_sesak"] == b["penumpang_menit_sesak"]
    assert a["total_penumpang"] == b["total_penumpang"] > 0
    assert a["terlayani"] + a["belum_terlayani"] == a["total_penumpang"]


def test_kombinasi_memperbaiki_kepadatan_tanpa_memperburuk_tunggu():
    p = ParameterKoridor(volume_bulanan=32e6)
    _, ring, _ = sc.jalankan_skenario(p, kepatuhan=0.6, replikasi=8)
    t = ring.set_index("skenario")
    awal = t.loc["Kondisi awal"]
    gab = t.loc["Kombinasi"]
    assert gab["penumpang_menit_sesak"] < awal["penumpang_menit_sesak"]
    assert gab["p95_tunggu"] <= awal["p95_tunggu"]
    assert gab["orang_tertinggal"] <= awal["orang_tertinggal"]
    assert sc.rekomendasi(ring) is not None


def test_evaluasi_22_bulan_dan_performa_terhadap_naive():
    y = dataio.deret(dataio.praolah(dataio.muat_mentah())[0])
    hasil = ev.evaluasi_semua(y, fc.daftar_model(), latih_awal=24)
    t = ev.ringkas(hasil)
    assert len(t) == 8 and (t["jumlah_uji"] == 22).all()
    assert ev.pilih_model(t) == "Regresi Tren-Musiman"
    assert np.isclose(t.loc[0, "MAE"], 0.898545, atol=1e-6)
    assert np.isclose(t.loc[0, "RMSE"], 1.141347, atol=1e-6)
    assert np.isclose(t.loc[0, "MAPE"], 3.082856, atol=1e-6)
    assert t.loc[0, "MAE"] < t.set_index("model").loc["Naive", "MAE"]


def test_kondisi_tanpa_sesak_tidak_memberi_rekomendasi_palsu():
    import pandas as pd
    ring = pd.DataFrame({"skenario": list(sc.SKENARIO), "penumpang_menit_sesak": [0, 0, 1, 0],
                         "p95_tunggu": [4, 3, 3, 2], "orang_tertinggal": 0,
                         "lf_gerbong_maks": 0.5, "ketidakmerataan": 0.1})
    assert sc.rekomendasi(ring) is None
    perubahan = sc.selisih_terhadap_awal(ring)
    assert perubahan["penumpang_menit_sesak"].isna().all()
    assert perubahan["orang_tertinggal"].isna().all()
    assert perubahan.loc[3, "p95_tunggu"] == -50
