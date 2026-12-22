# -*- coding: utf-8 -*-
"""Simulasi kepadatan KRL dengan diskret-event sederhana pada satu koridor satu arah.

Cara kerja singkat:
  1. Volume bulanan (BPS atau hasil ramalan) diubah menjadi jumlah naik per stasiun per interval
     15 menit pada jendela puncak pagi melalui faktor-faktor asumsi yang dinyatakan terbuka
     (faktor hari kerja, pangsa puncak, pangsa koridor, pangsa arah).
  2. Penumpang tiba menurut proses Poisson tak seragam dan memilih posisi gerbong sesuai kebiasaan
     (terkonsentrasi di ujung kereta). Dengan panduan posisi, sebagian penumpang (kepatuhan q)
     memilih gerbong dengan sisa kapasitas terbesar.
  3. Kereta berangkat dari stasiun hulu dengan headway yang bervariasi (CV tinggi = tidak merata).
     Muatan gerbong dikurangi oleh penumpang turun di tiap stasiun, lalu penumpang antre naik
     FIFO sebanyak kapasitas. Penumpang yang tidak kebagian tempat tertinggal dan menunggu kereta
     berikutnya. Waktu berhenti (dwell) bergantung jumlah yang naik dan muatan gerbong tertinggi.
  4. Keluaran: penumpang-menit sesak, P95 dan rata-rata waktu tunggu, penumpang tertinggal,
     load factor gerbong maksimum, dan ketidakmerataan muatan antargerbong.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import log, nan, sqrt

import numpy as np

PROFIL_PUNCAK = (0.035, 0.045, 0.06, 0.08, 0.10, 0.12, 0.12, 0.11, 0.10, 0.09, 0.08, 0.06)


@dataclass(frozen=True)
class ParameterKoridor:
    """Parameter simulasi. Nilai selain ``volume_bulanan`` dan ``hari_dalam_bulan`` adalah asumsi."""
    volume_bulanan: float                     # penumpang per bulan (orang)
    hari_dalam_bulan: int = 31
    faktor_hari_kerja: float = 1.13            # volume hari kerja dibanding rata-rata harian
    puncak_pagi_share: float = 0.28            # pangsa perjalanan pada pukul 06.00-09.00
    koridor_share: float = 0.20                # pangsa koridor terhadap seluruh KRL Jabodetabek
    arah_share: float = 0.55                   # pangsa arah menuju pusat kota pada puncak pagi
    multak_sql: float = 1.0                    # pengali permintaan (1.0 = kondisi dasar)
    stasiun: tuple = ("Bogor", "Bojonggede", "Citayam", "Depok", "Pasar Minggu", "Manggarai")
    bobot_naik: tuple = (22/90, 12/90, 16/90, 26/90, 14/90, 0.0)  # normalisasi 5 zona asal
    laju_turun: tuple = (0.0, 0.0, 0.03, 0.02, 0.05, 1.0)      # pangsa turun dari muatan kereta
    waktu_tempuh_menit: tuple = (10, 10, 9, 10, 10)            # antar-stasiun teragregasi
    profil_puncak: tuple = PROFIL_PUNCAK                         # sebaran kedatangan per 15 menit
    headway_menit: float = 5.0
    cv_headway: float = 0.30                   # variasasi headway aktual (0 = sangat teratur)
    jumlah_gerbong: int = 10
    kapasitas_gerbong: int = 142               # penumpang per gerbong (duduk + berdiri)
    kepatuhan_panduan: float = 0.0             # q: pangsa penumpang yang mengikuti panduan posisi
    ambang_sesak: float = 0.85                 # gerbong dianggap sesak bila muatan > ambang x kapasitas
    dwell_dasar_detik: float = 30.0
    jeda_aman_detik: float = 60.0
    benih: int = 1


def bobot_posisi(n_gerbong: int, ketajaman: float = 1.0) -> np.ndarray:
    """Kebiasaan posisi: gerbong ujung (dekat tangga/escalator) lebih dipilih daripada gerbong tengah."""
    if n_gerbong == 1:
        return np.ones(1)
    posisi = np.arange(n_gerbong, dtype=float)
    pusat = (n_gerbong - 1) / 2
    w = 1 + ketajaman * ((posisi - pusat) / pusat) ** 2
    return w / w.sum()


def total_naik_puncak(p: ParameterKoridor) -> float:
    """Perkiraan jumlah penumpang yang naik pada koridor ini selama tiga jam puncak."""
    return (p.volume_bulanan / p.hari_dalam_bulan * p.faktor_hari_kerja * p.puncak_pagi_share
            * p.koridor_share * p.arah_share * p.multak_sql)


def _stream_penumpang(p: ParameterKoridor, rng):
    """Bangkitkan waktu tiba, gerbong pilihan, dan bilang acak panduan untuk setiap stasiun."""
    n_st, n_iv = len(p.stasiun), len(p.profil_puncak)
    rencana = np.outer(np.array(p.bobot_naik), np.array(p.profil_puncak)) * total_naik_puncak(p)
    hitung = rng.poisson(rencana)
    pos = bobot_posisi(p.jumlah_gerbong)
    tiba, pilihan, acak = [], [], []
    for s in range(n_st):
        potongan = [i * 15.0 + rng.random(hitung[s, i]) * 15.0 for i in range(n_iv) if hitung[s, i]]
        w = np.sort(np.concatenate(potongan)) if potongan else np.zeros(0)
        tiba.append(w)
        pilihan.append(rng.choice(p.jumlah_gerbong, size=len(w), p=pos).astype(np.int64) if len(w) else w.astype(np.int64))
        acak.append(rng.random(len(w)))
    return tiba, pilihan, acak


def _jadwal_kereta(p: ParameterKoridor, rng, durasi: float):
    """Waktu berangkat kereta dari stasiun hulu; headway lognormal dengan rata-rata H dan CV tertentu."""
    sigma = sqrt(log(1 + p.cv_headway ** 2)) if p.cv_headway > 0 else 0.0
    z = rng.standard_normal(600)
    celah = p.headway_menit * np.exp(sigma * z - sigma ** 2 / 2) if sigma > 0 else np.full(600, p.headway_menit)
    berangkat = np.cumsum(celah)
    berangkat -= berangkat[0] + sum(p.waktu_tempuh_menit) + 2 * p.headway_menit   # mulai sebelum jendela
    return berangkat[berangkat <= durasi + 4 * p.headway_menit + 1e-9]


def simulasi(p: ParameterKoridor) -> dict:
    """Jalankan satu replikasi simulasi dan kembalikan metrik kepadatan serta data untuk grafik."""
    rng = np.random.default_rng(p.benih)
    n_st, n_g, C = len(p.stasiun), p.jumlah_gerbong, p.kapasitas_gerbong
    if (n_st < 2 or len(p.waktu_tempuh_menit) != n_st - 1
            or len(p.bobot_naik) != n_st or len(p.laju_turun) != n_st):
        raise ValueError("Panjang parameter stasiun atau segmen tidak sesuai.")
    if p.bobot_naik[-1] != 0 or p.laju_turun[-1] != 1:
        raise ValueError("Di terminal akhir semua penumpang turun dan tidak ada yang naik.")
    for bobot in (p.bobot_naik, p.profil_puncak):
        if min(bobot) < 0 or not np.isclose(sum(bobot), 1.0):
            raise ValueError("Bobot permintaan harus nonnegatif dan berjumlah satu.")
    if not 0 <= p.kepatuhan_panduan <= 1 or min(C, n_g, p.headway_menit, p.hari_dalam_bulan) <= 0:
        raise ValueError("Parameter kapasitas, layanan atau kepatuhan tidak valid.")
    ambang = p.ambang_sesak * C
    q = p.kepatuhan_panduan
    durasi = len(p.profil_puncak) * 15.0
    tiba, pilihan, acak = _stream_penumpang(p, rng)
    jadwal = [float(x) for x in _jadwal_kereta(p, rng, durasi)]
    # daftar Python lebih cepat daripada larik numpy untuk loop per penumpang
    tiba = [w.tolist() for w in tiba]
    pilihan = [w.astype(int).tolist() for w in pilihan]
    acak = [w.tolist() for w in acak]
    naik = [bytearray(len(w)) for w in tiba]                # 1 = sudah naik
    pernah = [bytearray(len(w)) for w in tiba]              # 1 = pernah tertinggal
    tunggu = [[nan] * len(w) for w in tiba]
    penunjuk = [0] * n_st
    berangkat_terakhir = [-1e9] * n_st

    sesak_pm, lf_maks, jumlah_delta, jumlah_delta_n = 0.0, 0.0, 0.0, 0
    kejadian_tertinggal = 0
    beban_segmen = [[] for _ in range(n_st - 1)]
    antrean = []           # (menit, stasiun, jumlah antrean, beban kereta sebelum naik)
    total_penumpang = int(sum(len(w) for w in tiba))

    kereta_ke, tambahan, jadwal_tambahan = 0, 0, durasi + 4 * p.headway_menit
    while True:
        if kereta_ke < len(jadwal):
            t0 = jadwal[kereta_ke]
        else:                                  # kereta tambahan bila masih ada penumpang tertinggal
            if all(penunjuk[s] >= len(tiba[s]) for s in range(n_st)) or tambahan >= 30:
                break
            tambahan += 1
            jadwal_tambahan += p.headway_menit
            t0 = jadwal_tambahan
        kereta_ke += 1
        muat = [0] * n_g
        t_kereta = t0
        for s in range(n_st):
            t_kereta = max(t_kereta, berangkat_terakhir[s] + p.jeda_aman_detik / 60.0)
            for j in range(n_g):                               # penumpang turun
                if muat[j]:
                    muat[j] -= int(rng.binomial(muat[j], p.laju_turun[s]))
            tb, nk, tg, pn = tiba[s], naik[s], tunggu[s], pernah[s]
            lo = penunjuk[s]
            akhir = lo
            while akhir < len(tb) and tb[akhir] <= t_kereta:
                akhir += 1
            antre = 0
            for idx in range(lo, akhir):
                if not nk[idx]:
                    antre += 1
            antrean.append((t_kereta, s, antre, sum(muat)))
            sisa = [C - m for m in muat]
            naik_berangkat = 0
            for idx in range(lo, akhir):
                if nk[idx]:
                    continue
                if acak[s][idx] < q:                           # mengikuti panduan posisi
                    j = max(range(n_g), key=sisa.__getitem__)
                    if sisa[j] <= 0:                           # kereta sudah penuh
                        kejadian_tertinggal += 1
                        pn[idx] = 1
                        continue
                else:                                          # kebiasaan posisi
                    j = pilihan[s][idx]
                    if sisa[j] <= 0:                           # coba gerbong tetangga terdekat
                        j = next((jj for jj in (j - 1, j + 1, j - 2, j + 2) if 0 <= jj < n_g and sisa[jj] > 0), -1)
                        if j < 0:
                            kejadian_tertinggal += 1
                            pn[idx] = 1
                            continue
                muat[j] += 1
                sisa[j] -= 1
                nk[idx] = 1
                tg[idx] = t_kereta - tb[idx]
                naik_berangkat += 1
            while penunjuk[s] < len(tb) and nk[penunjuk[s]]:
                penunjuk[s] += 1
            beban = sum(muat)
            lf = 0.0
            if beban:
                lf = max(muat) / C
                lf_maks = max(lf_maks, lf)
                pj = np.array(muat, dtype=float) / beban
                jumlah_delta += float(np.sqrt(np.sum((pj - 1.0 / n_g) ** 2)))
                jumlah_delta_n += 1
            if s < n_st - 1:
                sesak_pm += sum(m for m in muat if m > ambang) * p.waktu_tempuh_menit[s]
                beban_segmen[s].append(beban)
            dwell = p.dwell_dasar_detik + 0.02 * naik_berangkat + 20.0 * max(0.0, lf - 0.9)
            t_kereta += dwell / 60.0
            berangkat_terakhir[s] = t_kereta
            if s < n_st - 1:
                t_kereta += p.waktu_tempuh_menit[s]

    semua_tunggu = np.array([x for baris in tunggu for x in baris if x == x], dtype=float)
    orang_tertinggal = int(sum(sum(b) for b in pernah))
    return {
        "total_penumpang": total_penumpang,
        "terlayani": int(len(semua_tunggu)),
        "belum_terlayani": int(total_penumpang - len(semua_tunggu)),
        "kejadian_tertinggal": int(kejadian_tertinggal),
        "orang_tertinggal": orang_tertinggal,
        "pct_tertinggal": float(100.0 * orang_tertinggal / total_penumpang) if total_penumpang else nan,
        "p95_tunggu": float(np.percentile(semua_tunggu, 95)) if len(semua_tunggu) else nan,
        "rata_tunggu": float(semua_tunggu.mean()) if len(semua_tunggu) else nan,
        "penumpang_menit_sesak": float(sesak_pm),
        "lf_gerbong_maks": float(lf_maks),
        "ketidakmerataan": float(jumlah_delta / jumlah_delta_n) if jumlah_delta_n else nan,
        "beban_segmen_rata": [float(np.mean(b)) if len(b) else 0.0 for b in beban_segmen],
        "beban_segmen_maks": [float(np.max(b)) if len(b) else 0.0 for b in beban_segmen],
        "jumlah_kereta": int(kereta_ke),
        "tunggu": semua_tunggu.astype(np.float32),
        "antrean": antrean,
    }
