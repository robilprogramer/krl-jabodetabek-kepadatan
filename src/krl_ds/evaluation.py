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
    baris = []
    for asal in range(latih_awal - 1, n - 1):
        try:
            m = model.fit(y[: asal + 1])
            r = m.ramal(langkah)
        except ValueError:
            continue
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
        per_model = hasil.groupby("model")["indeks_target"].apply(set)
        bersama = set.intersection(*per_model.tolist())
        hasil = hasil[hasil["indeks_target"].isin(bersama)]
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


def ramal_akhir(y, model, h: int, galat_bergulir: np.ndarray | None = None, tingkat=(80, 95)):
    """Ramalan h bulan ke depan dengan interval dari kuantil galat uji bergulir.

    ``galat_bergulir`` adalah selisih aktual - prediksi pada uji bergulir; bila tidak tersedia,
    interval dihitung dari simpangan baku galat pasangan satu langkah di dalam contoh.
    """
    y = np.asarray(y, dtype=float)
    model.fit(y)
    titik = np.asarray(model.ramal(h), dtype=float)
    if galat_bergulir is not None and len(galat_bergulir) >= 5:
        galat = np.asarray(galat_bergulir, dtype=float)
    elif hasattr(model, "pasangan"):
        galat = y - np.asarray(model.pasangan, dtype=float)
    else:
        galat = y[1:] - y[:-1]            # pembanding sederhana: galat cara naif di dalam contoh
    hasil = pd.DataFrame({"langkah": np.arange(1, h + 1), "ramalan": titik})
    for p in tingkat:
        bawah = np.quantile(galat, (100 - p) / 2 / 100)
        atas = np.quantile(galat, 1 - (100 - p) / 2 / 100)
        faktor = np.sqrt(np.arange(1, h + 1))
        hasil[f"bawah_{p}"] = titik + bawah * faktor
        hasil[f"atas_{p}"] = titik + atas * faktor
    return hasil, model
