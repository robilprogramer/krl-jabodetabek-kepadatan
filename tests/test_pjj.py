"""Pemeriksaan ilmiah untuk revisi laporan PJJ."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from krl_ds import dataio, evaluation as ev, forecasting as fc, scenarios as sc
from krl_ds.simulation import ParameterKoridor, simulasi, total_naik_puncak


def test_data_sesuai_kedua_salinan_bps():
    raw = dataio.muat_mentah()
    lebar = pd.read_csv(dataio.BERKAS_MENTAH.with_name("bps_jumlah_penumpang_kereta_api_2023_2026_lebar.csv"))
    nilai = lebar.loc[lebar.kategori == "Jabodetabek"].sort_values("tahun").iloc[:, 2:14]
    assert nilai.shape == (4, 12)
    assert nilai.iloc[-1, -2:].isna().all()  # Nov–Des 2026 belum ada pada arsip.
    assert list(raw.bulan) == list(pd.period_range("2023-01", periods=46, freq="M").astype(str))
    np.testing.assert_array_equal(nilai.to_numpy().ravel()[:46], raw.jumlah_ribu)
    np.testing.assert_array_equal(raw.jumlah_ribu * 1000, raw.jumlah_penumpang)


def test_interpolasi_tidak_masuk_pemodelan():
    for opsi in [False, True]:
        df, _ = dataio.praolah(dataio.muat_mentah().drop(index=8), interpolasi=opsi)
        with pytest.raises(ValueError):
            dataio.deret(df)


def test_rata_rata_terpusat_pada_tren_linier():
    x = dataio.muat_mentah()
    x["jumlah_ribu"] = 100 + np.arange(len(x))
    _, lap = dataio.praolah(x)
    np.testing.assert_allclose(list(lap["indeks_musiman"].values()), 1.0)


def test_holt_winters_dua_musim_dan_tren_sebelumnya():
    with pytest.raises(ValueError):
        fc.HoltWinters().fit(np.arange(23.))
    # Untuk dua musim masing-masing dua bulan, L0=11, B0=2, S0=-1.
    # Inovasi awal 10 - (11+2-1) = -2, sehingga S baru = -1 - 0.3*2.
    pas, _ = fc._ses(np.array([10., 12., 14., 16.]), 0.5, 0.2, 0.3, 1., 2, 1)
    # L1=12, B1=1.8. L2=12.4, B2=1.52. Prediksi ketiga=12.4+1.52-1.6.
    np.testing.assert_allclose(pas[:3], [12., 14.8, 12.32])


def test_horizon_menggunakan_galat_sendiri():
    y = np.arange(1., 47.)
    tabel, _ = ev.ramal_akhir(y, fc.Naive(), 12)
    assert tabel.n_galat.tolist() == list(range(22, 10, -1))
    np.testing.assert_allclose(tabel.atas_95 - tabel.ramalan, np.arange(1, 13))


def test_enam_bulan_akhir_tidak_mempengaruhi_pilihan():
    y = dataio.deret(dataio.praolah(dataio.muat_mentah())[0])
    def hitung(y):
        return ev.validasi_waktu(ev.evaluasi_semua(y, [fc.Naive(), fc.RegresiTrenMusiman()], 24), 40)
    val, uji = hitung(y)
    y = y.copy()
    y[40:] *= 3
    val2, uji2 = hitung(y)
    pd.testing.assert_frame_equal(val, val2)
    assert (val.jumlah_uji == 16).all() and (uji.jumlah_uji == 6).all()
    assert not uji.MAE.equals(uji2.MAE)


def test_terminal_hanya_melayani_penumpang_turun():
    p = ParameterKoridor(32e6)
    assert p.stasiun.index("Citayam") < p.stasiun.index("Depok")
    assert np.isclose(sum(p.bobot_naik[:-1]), 1)
    hasil = simulasi(p)
    assert all(n == beban == 0 for _, i, n, beban in hasil["antrean"] if i == len(p.stasiun)-1)
    with pytest.raises(ValueError, match="terminal"):
        simulasi(replace(p, bobot_naik=(0.2, 0.2, 0.2, 0.1, 0.2, 0.1)))


def test_kapasitas_dan_permintaan_berpasangan():
    p = ParameterKoridor(32296833, hari_dalam_bulan=30)
    assert round(total_naik_puncak(p)) == 37469
    hasil = [simulasi(sc.parameter_skenario(p, nama, 0.6)) for nama in sc.SKENARIO]
    assert len({h["total_penumpang"] for h in hasil}) == 1
    assert all(h["terlayani"] == h["total_penumpang"] and h["lf_gerbong_maks"] <= 1 for h in hasil)
