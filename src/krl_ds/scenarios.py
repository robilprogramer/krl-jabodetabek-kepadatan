# -*- coding: utf-8 -*-
"""Empat skenario mitigasi kepadatan dan pelariannya dengan bilangan acak bersama.

Bilangan acak bersama (common random numbers): setiap replikasi memakai benih yang sama untuk
semua skenario, sehingga aliran penumpang dan gangguan headway identik dan perbedaan antar-
skenario hanya berasal dari strategi yang diuji.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .simulation import ParameterKoridor, simulasi

SKENARIO = {
    "Kondisi awal": {},
    "Panduan posisi gerbong": {"kepatuhan_panduan": "kepatuhan"},
    "Pemerataan headway": {"cv_headway": 0.05},
    "Kombinasi": {"cv_headway": 0.05, "kepatuhan_panduan": "kepatuhan"},
}
METRIK = ["penumpang_menit_sesak", "p95_tunggu", "rata_tunggu", "orang_tertinggal",
          "pct_tertinggal", "lf_gerbong_maks", "ketidakmerataan"]


def parameter_skenario(p: ParameterKoridor, nama: str, kepatuhan: float) -> ParameterKoridor:
    ubah = {k: (kepatuhan if v == "kepatuhan" else v) for k, v in SKENARIO[nama].items()}
    return replace(p, **ubah)


def jalankan_skenario(p: ParameterKoridor, kepatuhan: float = 0.6, replikasi: int = 40,
                      benih_dasar: int = 2026, nama_skenario=None, simpan_detail: str | None = None):
    """Jalankan semua skenario untuk ``replikasi`` replikasi.

    Mengembalikan ``(hasil_panjang, ringkasan, detail)``. ``detail`` berisi keluaran lengkap satu
    replikasi (benih pertama) untuk skenario pada ``simpan_detail`` (bila diisi).
    """
    daftar = list(SKENARIO) if nama_skenario is None else list(nama_skenario)
    baris, detail = [], None
    for r in range(replikasi):
        benih = benih_dasar + r
        for nama in daftar:
            hasil = simulasi(replace(parameter_skenario(p, nama, kepatuhan), benih=benih))
            if hasil["belum_terlayani"]:
                raise RuntimeError("Antrean belum habis. Hasil terpotong tidak boleh dipakai untuk rekomendasi.")
            baris.append({"skenario": nama, "replikasi": r, **{m: hasil[m] for m in METRIK},
                          "terlayani": hasil["terlayani"], "total_penumpang": hasil["total_penumpang"]})
            if simpan_detail == nama and r == 0:
                detail = hasil
    panjang = pd.DataFrame(baris)
    ringkasan_ = ringkas(panjang)
    return panjang, ringkasan_, detail


def ringkas(panjang: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata dan selang kepercayaan 95% setiap metrik per skenario (urut sesuai daftar SKENARIO)."""
    baris = []
    for nama in SKENARIO:
        bagian = panjang[panjang["skenario"] == nama]
        if bagian.empty:
            continue
        n = len(bagian)
        baris_ = {"skenario": nama, "replikasi": n}
        for m in METRIK:
            nilai = bagian[m].to_numpy(dtype=float)
            se = nilai.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
            baris_[m] = nilai.mean()
            baris_[m + "_ci"] = 1.96 * se
        baris.append(baris_)
    return pd.DataFrame(baris)


def selisih_terhadap_awal(ringkasan_: pd.DataFrame) -> pd.DataFrame:
    """Perubahan relatif tiap skenario dibanding 'Kondisi awal' (persen)."""
    dasar = ringkasan_.set_index("skenario").loc["Kondisi awal"]
    hasil = ringkasan_[["skenario"]].copy()
    for m in ("penumpang_menit_sesak", "p95_tunggu", "orang_tertinggal", "lf_gerbong_maks", "ketidakmerataan"):
        # Persentase terhadap nol tidak terdefinisi. Jangan kirim inf ke grafik.
        hasil[m] = 100.0 * (ringkasan_[m] / dasar[m] - 1.0) if dasar[m] else np.nan
    return hasil


def rekomendasi(ringkasan_: pd.DataFrame) -> pd.Series | None:
    """Skenario dengan penumpang-menit sesak terkecil yang TIDAK memperburuk P95 waktu tunggu
    dan jumlah penumpang tertinggal dibanding kondisi awal (sesuai pertanyaan penelitian)."""
    tabel = ringkasan_.set_index("skenario")
    dasar = tabel.loc["Kondisi awal"]
    kandidat = tabel.drop(index="Kondisi awal")
    layak = kandidat[
        (kandidat["penumpang_menit_sesak"] < dasar["penumpang_menit_sesak"])
        & (kandidat["p95_tunggu"] <= dasar["p95_tunggu"])
        & (kandidat["orang_tertinggal"] <= dasar["orang_tertinggal"])
    ]
    if layak.empty:
        return None
    return layak.sort_values("penumpang_menit_sesak").iloc[0]
