# -*- coding: utf-8 -*-
"""Tahap pengumpulan data dan pra-pemrosesan deret penumpang KRL Jabodetabek (BPS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BERKAS_MENTAH = Path(__file__).resolve().parents[2] / "data" / "raw" / "bps_penumpang_krl_jabodetabek_bulanan.csv"
KOLOM_WAJIB = {"bulan", "jumlah_ribu", "jumlah_penumpang"}
MUSIM = 12  # periode musiman bulanan


def muat_mentah(berkas: Path | str = BERKAS_MENTAH) -> pd.DataFrame:
    """Tahap 1 - pengumpulan data: membaca berkas mentah dan memeriksa skemanya."""
    df = pd.read_csv(berkas)
    kurang = KOLOM_WAJIB - set(df.columns)
    if kurang:
        raise ValueError(f"Kolom wajib tidak ditemukan pada berkas mentah: {sorted(kurang)}")
    if df.empty:
        raise ValueError("Berkas mentah kosong.")
    return df


def praolah(mentah: pd.DataFrame, interpolasi: bool = True, perbaiki_pencilan: bool = False):
    """Tahap 2 - pra-pemrosesan.

    Langkah: (a) penguraian tanggal, (b) pengurutan dan penghapusan bulan ganda,
    (c) pemeriksaan kelengkapan bulan, (d) penanganan nilai kosong,
    (e) penandaan pencilan, (f) pembentukan fitur turunan.
    Mengembalikan ``(data_bersih, laporan)``.
    """
    df = mentah.copy()
    df["bulan"] = pd.PeriodIndex(df["bulan"].astype(str), freq="M").to_timestamp()  # (a)
    df = df.sort_values("bulan").reset_index(drop=True)
    bulan_ganda = int(df["bulan"].duplicated().sum())                               # (b)
    df = df.drop_duplicates("bulan", keep="last").set_index("bulan")

    df["jumlah_penumpang"] = pd.to_numeric(df["jumlah_ribu"], errors="coerce") * 1000  # satuan orang
    indeks_lengkap = pd.date_range(df.index.min(), df.index.max(), freq="MS")          # (c)
    df = df.reindex(indeks_lengkap)
    df.index.name = "bulan"   # reindex menghapus nama indeks; kolom 'bulan' dipakai saat reset_index()
    bulan_hilang = int(df["jumlah_penumpang"].isna().sum())
    if bulan_hilang and not interpolasi:
        df = df.dropna(subset=["jumlah_penumpang"])
    elif bulan_hilang:                                                                # (d)
        df["jumlah_penumpang"] = df["jumlah_penumpang"].interpolate(method="time").ffill().bfill()

    y = df["jumlah_penumpang"]
    selisih = y.diff()                                                                # (e)
    z = (selisih - selisih.mean()) / selisih.std(ddof=1)
    pencilan = (z.abs() > 3) & selisih.notna()
    if perbaiki_pencilan and pencilan.any():
        batas = selisih.std(ddof=1) * 3
        dibetulkan = y.shift(1) + selisih.clip(-batas, batas)
        y = y.where(~pencilan, dibetulan)
    df["jumlah_penumpang"] = y
    df["pencilan"] = pencilan.values

    # (f) fitur turunan untuk pemodelan dan analisis
    df["t"] = np.arange(len(df))
    df["tahun"] = df.index.year
    df["bulan_ke"] = df.index.month
    df["lag_1"] = y.shift(1)
    df["lag_12"] = y.shift(MUSIM)
    df["ma_3"] = y.shift(1).rolling(3).mean()
    df["ma_12"] = y.shift(1).rolling(MUSIM).mean()
    df["pertumbuhan_persen"] = y.pct_change(1) * 100
    df["yoy_persen"] = y.pct_change(MUSIM) * 100

    ma12 = y.rolling(MUSIM).mean()                     # rata-rata bergerak 12 bulan terpusat
    pusat = (ma12.shift(-5) + ma12.shift(-6)) / 2
    rasio = (y / pusat).dropna()
    indeks = rasio.groupby(rasio.index.month).mean()
    indeks = indeks / indeks.mean()
    df["indeks_musiman"] = df.index.month.map(indeks).astype(float)

    laporan = {
        "jumlah_baris": int(len(df)),
        "bulan_awal": df.index.min().strftime("%b %Y"),
        "bulan_akhir": df.index.max().strftime("%b %Y"),
        "bulan_ganda": bulan_ganda,
        "bulan_hilang": bulan_hilang,
        "nilai_kosong": int(y.isna().sum()),
        "pencilan": int(pencilan.sum()),
        "bulan_pencilan": [d.strftime("%b %Y") for d in df.index[pencilan.values]],
        "rata_rata": float(y.mean()),
        "minimum": float(y.min()),
        "maksimum": float(y.max()),
        "indeks_musiman": {int(k): float(v) for k, v in indeks.items()},
    }
    return df, laporan


def deret(df: pd.DataFrame) -> np.ndarray:
    """Deret volume bulanan sebagai larik numpy (urut waktu)."""
    if not df.index.equals(pd.date_range(df.index.min(), df.index.max(), freq="MS")):
        raise ValueError("Pemodelan membutuhkan bulan berurutan tanpa celah.")
    if df["jumlah_ribu"].isna().any() or not np.isfinite(pd.to_numeric(df["jumlah_ribu"], errors="coerce")).all():
        raise ValueError("Interpolasi untuk eksplorasi saja. Lengkapi bulan aktual sebelum evaluasi.")
    return df["jumlah_penumpang"].to_numpy(dtype=float)
