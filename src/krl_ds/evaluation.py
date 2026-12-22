# -*- coding: utf-8 -*-
"""Evaluasi performa model dengan uji bergulir (rolling origin) dan pembuatan ramalan akhir."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import forecasting as fc

JUTA = 1_000_000.0


def metrik(aktual, prediksi) -> dict:
    """MAE, RMSE, MAPE (aktual dan prediksi dalam satuan yang sama)."""
    aktual = np.asarray(aktual, dtype=float)
    prediksi = np.asarray(prediksi, dtype=float)
    galat = aktual - prediksi
    n = len(aktual)
    mae = float(np.mean(np.abs(galat)))
    rmse = float(np.sqrt(np.mean(galat ** 2)))
    mape = float(np.mean(np.abs(galat / aktual)) * 100) if n and np.all(aktual != 0) else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "n": int(n)}


def uji_bergulir(y, model, latih_awal: int, langkah: int = 1) -> pd.DataFrame:
    """Uji bergulir: pada setiap titik asal, model dilatih pada data sampai asal lalu meramal
    ``langkah`` bulan berikutnya. Contoh latih bertambah satu bulan setiap kali (jendela berkembang)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if not np.isfinite(y).all() or latih_awal < 1 or langkah < 1:
        raise ValueError("Periksa data dan panjang pelatihan atau horizon.")
    baris = []
    for asal in range(latih_awal - 1, n - 1):
        try:
            m = model.fit(y[: asal + 1])
            r = m.ramal(langkah)
        except ValueError:
            if ((isinstance(model, fc.HoltWinters) and asal+1 < 24)
                    or (isinstance(model, fc.RegresiTrenMusiman) and asal+1 < 14)
                    or (isinstance(model, fc.SeasonalNaive) and asal+1 < model.m)
                    or (isinstance(model, fc.RataRataBergerak) and asal+1 < model.k)):
                continue
            raise
        for k in range(langkah):
            if asal + 1 + k < n:
                baris.append({"model": model.nama, "asal": asal, "langkah": k + 1,
                              "indeks_target": asal + 1 + k, "aktual": y[asal + 1 + k],
                              "prediksi": float(r[k])})
    return pd.DataFrame(baris)


def evaluasi_semua(y, models, latih_awal: int, langkah: int = 1) -> pd.DataFrame:
    """Uji bergulir untuk semua model; hasil digabung dalam satu tabel panjang."""
    bagian = []
    for m in models:
        hasil = uji_bergulir(y, m, latih_awal, langkah)
        if not hasil.empty:
            bagian.append(hasil)
    if not bagian:
        raise ValueError("Tidak ada model yang dapat diuji dengan panjang data latih awal ini.")
    return pd.concat(bagian, ignore_index=True)


def ringkas(hasil: pd.DataFrame, hanya_bersama: bool = True) -> pd.DataFrame:
    """Tabel ringkasan: satu baris per model, galat dalam juta perjalanan.

    ``hanya_bersama`` = True membandingkan model hanya pada bulan uji yang diuji untuk semua model
    (adil), karena model dengan kebutuhan data latih lebih panjang punya bulan uji lebih sedikit.
    """
    if hanya_bersama and not hasil.empty:
        # Bandingkan pasangan asal dan horizon yang identik.
        jumlah = hasil.groupby(["asal", "langkah"])["model"].transform("nunique")
        hasil = hasil[jumlah == hasil["model"].nunique()]
        if hasil.empty:
            raise ValueError("Tidak ada pasangan asal dan horizon yang sama.")
    baris = []
    for nama, bagian in hasil.groupby("model", sort=False):
        mk = metrik(bagian["aktual"], bagian["prediksi"])
        baris.append({"model": nama, "MAE": mk["MAE"] / JUTA, "RMSE": mk["RMSE"] / JUTA,
                      "MAPE": mk["MAPE"], "jumlah_uji": mk["n"]})
    tabel = pd.DataFrame(baris).sort_values("MAE").reset_index(drop=True)
    tabel.insert(0, "peringkat", np.arange(1, len(tabel) + 1))
    return tabel


def pilih_model(tabel_ringkas: pd.DataFrame) -> str:
    """Model dengan MAE terkecil (peringkat 1)."""
    return str(tabel_ringkas.loc[0, "model"])


def ramal_akhir(y, model, h: int, galat_bergulir=None, tingkat=(80, 95), *, latih_awal=24):
    """Kuantil galat aktual dikurangi ramalan, dihitung terpisah untuk tiap horizon.

    Vektor galat yang diberikan pemanggil hanya berlaku untuk langkah pertama.
    Sampel kecil dan bertumpang tindih, sehingga cakupan nominal tidak dijamin.
    """
    y = np.asarray(y, dtype=float)
    riwayat = uji_bergulir(y, model, latih_awal, h)
    model.fit(y)
    titik = np.asarray(model.ramal(h), dtype=float)
    baris = []
    for k, nilai in enumerate(titik, 1):
        if k == 1 and galat_bergulir is not None:
            galat = np.asarray(galat_bergulir, dtype=float)
        elif not riwayat.empty:
            sub = riwayat[riwayat.langkah == k]
            galat = (sub.aktual - sub.prediksi).to_numpy()
        else:
            galat = np.array([])
        row = {"langkah": k, "ramalan": nilai, "n_galat": len(galat)}
        for p in tingkat:
            lo = (1 - p / 100) / 2
            q = np.quantile(galat, [lo, 1-lo]) if len(galat) >= 5 else [np.nan, np.nan]
            row[f"bawah_{p}"], row[f"atas_{p}"] = nilai + np.asarray(q)
        baris.append(row)
    return pd.DataFrame(baris), model


def validasi_waktu(hasil, awal_uji):
    """Pilih dengan data sebelum awal_uji, bekukan nama dan ukur pada periode akhir."""
    satu = hasil[hasil.langkah == 1]
    valid = ringkas(satu[satu.indeks_target < awal_uji])
    nama = pilih_model(valid)
    akhir = satu[satu.indeks_target >= awal_uji]
    uji = ringkas(akhir[akhir.model.isin([nama, "Naive"])])
    uji["terpilih"] = uji.model == nama
    return valid, uji
