# -*- coding: utf-8 -*-
"""Pemodelan peramalan volume bulanan. Setiap model punya antarmuka sama: ``fit(y)`` lalu ``ramal(h)``.

Model sengaja dibuat tanpa pustaka statistik agar alurnya transparan dan mudah diperiksa:
  - Naive                 : ramalan = nilai terakhir
  - SeasonalNaive         : ramalan = nilai bulan yang sama setahun lalu
  - Drift                 : nilai terakhir + tren rata-rata
  - RataRataBergerak(k)   : rata-rata k nilai terakhir
  - HoltDamped            : exponential smoothing tren teredam (alpha, beta, phi dicari dengan grid)
  - HoltWinters           : exponential smoothing aditif tren + musiman (alpha, beta, gamma dicari grid)
  - RegresiTrenMusiman    : kuadrat terkecil pada waktu + variabel semu bulan
"""
from __future__ import annotations

import numpy as np

MUSIM = 12


class ModelPeramal:
    nama: str = "Model"
    ringkas: str = ""

    def fit(self, y: np.ndarray) -> "ModelPeramal":
        raise NotImplementedError

    def ramal(self, h: int) -> np.ndarray:
        raise NotImplementedError

    def ramal_satu_langkah(self, y: np.ndarray) -> np.ndarray:
        """Nilai pasangan satu langkah ke depan di dalam contoh (untuk pemilihan parameter)."""
        raise NotImplementedError


class Naive(ModelPeramal):
    nama = "Naive"
    ringkas = "nilai terakhir"

    def fit(self, y):
        self.akhir = float(y[-1])
        return self

    def ramal(self, h):
        return np.full(h, self.akhir)


class SeasonalNaive(ModelPeramal):
    nama = "Seasonal Naive"
    ringkas = "bulan sama setahun lalu"

    def __init__(self, m: int = MUSIM):
        self.m = m

    def fit(self, y):
        if len(y) < self.m:
            raise ValueError("Seasonal Naive perlu minimal 12 bulan data latih.")
        self.y = np.asarray(y, dtype=float)
        return self

    def ramal(self, h):
        n = len(self.y)
        return np.array([self.y[n + k - self.m * ((k // self.m) + 1)] for k in range(h)])


class Drift(ModelPeramal):
    nama = "Drift"
    ringkas = "nilai terakhir + tren rata-rata"

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        self.akhir = float(y[-1])
        self.kemiringan = float((y[-1] - y[0]) / (len(y) - 1)) if len(y) > 1 else 0.0
        return self

    def ramal(self, h):
        return self.akhir + self.kemiringan * np.arange(1, h + 1)


class RataRataBergerak(ModelPeramal):
    def __init__(self, k: int = 3):
        self.k = k
        self.nama = f"Rata-rata Bergerak {k}"
        self.ringkas = f"rata-rata {k} bulan terakhir"

    def fit(self, y):
        if len(y) < self.k:
            raise ValueError("Data belum memenuhi jendela rata-rata.")
        self.nilai = float(np.mean(y[-self.k:]))
        return self

    def ramal(self, h):
        return np.full(h, self.nilai)


def _ses(y, alpha, beta, gamma, phi, m, h):
    """Keluarga exponential smoothing: level + tren (teredam) + musiman aditif.

    beta = 0 berarti tanpa tren; gamma = 0 berarti tanpa musiman. Mengembalikan
    ``(pasangan, ramalan)`` dengan ``pasangan[i]`` = ramalan satu langkah untuk y[i].
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    pakai_tren = beta > 0
    pakai_musim = gamma > 0 and m > 0 and n >= 2 * m
    if pakai_musim:
        level = float(y[:m].mean())
        musim = (y[:m] - level).astype(float).copy()
    else:
        level = float(y[0])
        musim = np.zeros(max(m, 1))
    tren = 0.0
    if pakai_tren:
        if pakai_musim:
            tren = float((y[m:2 * m].mean() - y[:m].mean()) / m)
        elif n >= 3:
            tren = float(np.polyfit(np.arange(n), y, 1)[0])   # kemiringan kuadrat terkecil
    pasangan = np.empty(n)
    for i in range(n):
        pos = i % len(musim)
        pasangan[i] = level + phi * tren + (musim[pos] if pakai_musim else 0.0)
        s_lama = musim[pos] if pakai_musim else 0.0
        level_baru = alpha * (y[i] - s_lama) + (1 - alpha) * (level + phi * tren)
        tren = beta * (level_baru - level) + (1 - beta) * phi * tren if pakai_tren else 0.0
        if pakai_musim:
            # Gunakan level dan tren sebelum pembaruan, yaitu pasangan[i] - s_lama.
            musim[pos] = gamma * (y[i] - pasangan[i] + s_lama) + (1 - gamma) * s_lama
        level = level_baru
    ramalan = np.empty(h)
    for k in range(1, h + 1):
        dorongan_tren = sum(phi ** j for j in range(1, k + 1)) * tren
        ramalan[k - 1] = level + dorongan_tren + (musim[(n + k - 1) % len(musim)] if pakai_musim else 0.0)
    return pasangan, ramalan


def _cari_grid(y, grid, m, h):
    """Pilih kombinasi parameter dengan jumlah kuadrat galat satu langkah terkecil."""
    terbaik, parameter = np.inf, None
    for kombinasi in grid:
        pasangan, _ = _ses(y, *kombinasi[:2], kombinasi[2] if len(kombinasi) > 2 else 0.0,
                          kombinasi[3] if len(kombinasi) > 3 else 1.0, m, 1)
        galat = float(np.mean((pasangan - y) ** 2))
        if galat < terbaik:
            terbaik, parameter = galat, kombinasi
    return parameter


class HoltDamped(ModelPeramal):
    nama = "Holt Damped"
    ringkas = "smoothing tren teredam"

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        grid = [(a, b, 0.0, p) for a in np.arange(0.1, 1.0, 0.1) for b in (0.02, 0.05, 0.1, 0.2, 0.3)
                for p in (0.8, 0.9, 0.98)]
        self.alpha, self.beta, _, self.phi = _cari_grid(y, grid, 0, 1)
        self.pasangan, _ = _ses(y, self.alpha, self.beta, 0.0, self.phi, 0, 1)
        self.y = y
        return self

    def ramal(self, h):
        return _ses(self.y, self.alpha, self.beta, 0.0, self.phi, 0, h)[1]

    def detail(self):
        return f"alpha={self.alpha:.1f}, beta={self.beta:.2f}, phi={self.phi}"


class HoltWinters(ModelPeramal):
    nama = "Holt-Winters Aditif"
    ringkas = "smoothing tren + musiman"

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        if len(y) < 2 * MUSIM:
            raise ValueError("Holt-Winters memerlukan dua musim penuh.")
        grid = [(a, b, g) for a in np.arange(0.1, 1.0, 0.1) for b in (0.02, 0.05, 0.1, 0.2)
                for g in (0.05, 0.1, 0.2, 0.3)]
        self.alpha, self.beta, self.gamma = _cari_grid(y, grid, MUSIM, 1)
        self.pasangan, _ = _ses(y, self.alpha, self.beta, self.gamma, 1.0, MUSIM, 1)
        self.y = y
        return self

    def ramal(self, h):
        return _ses(self.y, self.alpha, self.beta, self.gamma, 1.0, MUSIM, h)[1]

    def detail(self):
        return f"alpha={self.alpha:.1f}, beta={self.beta:.2f}, gamma={self.gamma:.2f}"


class RegresiTrenMusiman(ModelPeramal):
    nama = "Regresi Tren-Musiman"
    ringkas = "kuadrat terkecil: waktu + semu bulan"

    @staticmethod
    def _rancangan(t, bulan):
        n = len(t)
        X = [np.ones(n), np.asarray(t, dtype=float)]
        for b in range(2, MUSIM + 1):
            X.append((np.asarray(bulan) == b).astype(float))
        return np.column_stack(X)

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        n = len(y)
        if n < MUSIM + 2:
            raise ValueError("Regresi tren-musiman perlu minimal 14 bulan data latih.")
        self.bulan = np.arange(n) % MUSIM + 1
        self.b, *_ = np.linalg.lstsq(self._rancangan(np.arange(n), self.bulan), y, rcond=None)
        self.n = n
        return self

    def ramal(self, h):
        t = np.arange(self.n, self.n + h)
        bulan = t % MUSIM + 1
        return self._rancangan(t, bulan) @ self.b

    def detail(self):
        return f"{len(self.b)} koefisien"


def daftar_model() -> list[ModelPeramal]:
    """Delapan model pembanding yang dipakai aplikasi (contoh baru setiap panggilan)."""
    return [Naive(), SeasonalNaive(), Drift(), RataRataBergerak(3), RataRataBergerak(12),
            HoltDamped(), HoltWinters(), RegresiTrenMusiman()]


def buat_model(nama: str) -> ModelPeramal:
    for m in daftar_model():
        if m.nama == nama:
            return m
    raise KeyError(f"Model tidak dikenal: {nama}")
