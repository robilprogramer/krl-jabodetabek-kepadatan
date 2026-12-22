# -*- coding: utf-8 -*-
"""Jalankan seluruh eksperimen penelitian dan simpan hasilnya.

Keluaran (folder ``results/``):
  - tabel CSV: data bersih, hasil uji bergulir, ramalan, hasil simulasi per replikasi dan ringkasannya
  - ``ringkasan_hasil.json``: angka-angka utama yang dikutip di laporan/artikel
  - ``gambar/*.png`` (300 dpi): grafik hasil untuk laporan/artikel

Pemakaian (dari folder repositori):
    python scripts/jalankan_eksperimen.py [--replikasi 200] [--benih 2026] [--kepatuhan 0.6]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from krl_ds import dataio, evaluation as ev, forecasting as fc, scenarios as sc  # noqa: E402
from krl_ds.simulation import ParameterKoridor, simulasi, total_naik_puncak  # noqa: E402

HASIL = AKAR / "results"
GAMBAR = HASIL / "gambar"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
PALET = {"Kondisi awal": "#626775", "Panduan posisi gerbong": "#1F77B4",
         "Pemerataan headway": "#2E7D32", "Kombinasi": "#48276E"}
UNG, ABU, BIRU, HIJAU, MERAH = "#48276E", "#626775", "#1F77B4", "#2E7D32", "#B3261E"
LATIH_AWAL_DIPERLUAS, LATIH_AWAL_REPLIKASI, HORIZON = 24, 12, 6


# ------------------------------------------------------------------------- statistik
def uji_beda_berpasangan(awal: np.ndarray, skenario: np.ndarray) -> dict:
    """Bootstrap persentil atas selisih berpasangan per benih, bukan atas penumpang."""
    a, b = np.asarray(awal, float), np.asarray(skenario, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2 or not np.isfinite([a, b]).all():
        raise ValueError("Butuh setidaknya dua pasangan hasil yang lengkap.")
    d = b - a
    rng = np.random.default_rng(2026)
    rerata = np.concatenate([rng.choice(d, (250, len(d))).mean(axis=1) for _ in range(40)])
    lo, hi = np.quantile(rerata, [0.025, 0.975])
    return {"replikasi":len(d), "selisih_rata":float(d.mean()), "ci95_bawah":float(lo),
            "ci95_atas":float(hi), "metode":"bootstrap persentil 10000 pasangan replikasi, seed 2026",
            "fraksi_replikasi_lebih_baik":float((d < 0).mean())}


# ------------------------------------------------------------------------- grafik
def buat_grafik(df, ramalan, tabel, prediksi, panjang, ring, detail_awal, detail_komb, p: ParameterKoridor, indeks_target,
                indeks_musiman):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "figure.autolayout": False})
    ribu = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
    simpan = lambda fig, nama: (fig.savefig(GAMBAR / nama, dpi=300), plt.close(fig))  # noqa: E731

    # 1. volume bulanan + ramalan
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    juta = df["jumlah_penumpang"] / 1e6
    ax.plot(df.index, juta, color=UNG, lw=1.8, marker="o", ms=3, label="Aktual (BPS)")
    ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-01"), color="#000000", alpha=0.05, lw=0)
    ax.text(pd.Timestamp("2025-02-01"), 21.0, "bulan uji\n(22 bulan)", fontsize=7.5, color="#444444", va="bottom")
    x_r = list(pd.to_datetime(ramalan["bulan"]))
    ax.fill_between(x_r, ramalan["bawah_95"] / 1e6, ramalan["atas_95"] / 1e6, color=BIRU, alpha=0.15, lw=0, label="Rentang empiris 95%")
    ax.plot([df.index[-1]] + x_r, [float(juta.iloc[-1])] + list(ramalan["ramalan"] / 1e6), color=BIRU, lw=1.8, ls="--",
            marker="o", ms=3, label="Ramalan (regresi tren-musiman)")
    ax.set_ylabel("Juta penumpang per bulan")
    ax.set_ylim(19.5, 35.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.legend(loc="upper left", frameon=False, ncol=1)
    ax.grid(axis="x", visible=False)
    simpan(fig, "fig1_volume_dan_ramalan.png")

    # 2. MAE model
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    t = tabel.iloc[::-1]
    warna = [UNG if r == 1 else "#AEB4C2" for r in t["peringkat"]]
    bar = ax.barh(t["model"], t["MAE"], color=warna)
    for b, v, m in zip(bar, t["MAE"], t["MAPE"]):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}  (MAPE {m:.2f}%)", va="center", fontsize=8)
    ax.set_xlabel("MAE uji bergulir (juta perjalanan; 22 bulan uji)")
    ax.set_xlim(0, t["MAE"].max() * 1.38)
    ax.grid(axis="y", visible=False)
    simpan(fig, "fig2_mae_model.png")

    # 3. aktual vs ramalan satu langkah pada bulan uji
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    uji = prediksi[prediksi["model"] == tabel.loc[0, "model"]].sort_values("indeks_target")
    x = [indeks_target[i] for i in uji["indeks_target"]]
    ax.plot(x, uji["aktual"] / 1e6, color="#222222", lw=1.9, marker="o", ms=3.5, label="Aktual")
    gaya_garis = {tabel.loc[0, "model"]: (UNG, "-"), "Holt-Winters Aditif": (BIRU, "--"), "Naive": (ABU, "--"),
                  "Seasonal Naive": (HIJAU, ":")}
    for nama, (c, ls) in gaya_garis.items():
        b = prediksi[prediksi["model"] == nama].sort_values("indeks_target")
        if b.empty:
            continue
        ax.plot([indeks_target[i] for i in b["indeks_target"]], b["prediksi"] / 1e6, color=c, ls=ls, lw=1.4, label=nama)
    ax.set_ylabel("Juta penumpang")
    ax.set_ylim(26.5, 35)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.5)
    ax.grid(axis="x", visible=False)
    simpan(fig, "fig3_aktual_vs_ramalan.png")

    # 4. metrik per skenario
    metrik = [("penumpang_menit_sesak", "Penumpang-menit sesak", 1000.0, "ribu"),
              ("p95_tunggu", "P95 waktu tunggu (menit)", 1.0, ""), ("orang_tertinggal", "Penumpang tertinggal (orang)", 1.0, ""),
              ("ketidakmerataan", "Ketidakmerataan muatan (delta)", 1.0, "")]
    nama_pendek = ["Kondisi\nawal", "Panduan\nposisi", "Headway\nrata", "Kombinasi"]
    fig, sumbu = plt.subplots(2, 2, figsize=(6.3, 4.6))
    for ax, (k, judul, skala, satuan) in zip(sumbu.ravel(), metrik):
        nilai = ring[k] / skala
        ax.bar(range(len(ring)), nilai, yerr=ring[k + "_ci"] / skala, capsize=3, color=[PALET[s] for s in ring["skenario"]],
               error_kw=dict(ecolor="#333333", lw=1))
        for i, v in enumerate(nilai):
            ax.text(i, v + ring[k + "_ci"].iloc[i] / skala, f"{v:,.1f}".replace(",", ".") if v >= 10 else f"{v:.2f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(ring)))
        ax.set_xticklabels(nama_pendek, fontsize=7.5)
        ax.set_title(judul + (f" ({satuan})" if satuan else ""))
        ax.set_ylim(0, nilai.max() * 1.25)
        for i, v in enumerate(nilai):
            ax.text(i, v + ring[k + "_ci"].iloc[i] / skala, f"{v:,.1f}".replace(",", ".") if v >= 10 else f"{v:.2f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(h_pad=3.0)
    simpan(fig, "fig4_metrik_skenario.png")

    # 5. muatan kereta per segmen (kondisi awal vs kombinasi, satu replikasi) - batang mendatar
    st = list(p.stasiun)
    segmen = [f"{st[i]} → {st[i + 1]}" for i in range(len(st) - 1)]
    kapasitas = p.jumlah_gerbong * p.kapasitas_gerbong
    fig, sumbu = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    pos = np.arange(len(segmen))[::-1]
    for ax, d, judul in zip(sumbu, (detail_awal, detail_komb), ("Kondisi awal", "Kombinasi")):
        ax.barh(pos + 0.2, d["beban_segmen_rata"], height=0.4, color=BIRU, label="Rata-rata kereta")
        ax.barh(pos - 0.2, d["beban_segmen_maks"], height=0.4, color=UNG, label="Kereta tersibuk")
        ax.axvline(kapasitas, color=MERAH, ls="--", lw=1, label="Kapasitas kereta")
        ax.set_yticks(pos)
        ax.set_yticklabels(segmen, fontsize=7.5)
        ax.set_title(judul)
        ax.set_xlim(0, kapasitas * 1.12)
        ax.grid(axis="y", visible=False)
    sumbu[0].set_xlabel("Penumpang di dalam kereta")
    sumbu[1].set_xlabel("Penumpang di dalam kereta")
    h, l = sumbu[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.0)
    simpan(fig, "fig5_muatan_segmen.png")

    # 6. sebaran waktu tunggu
    fig, sumbu = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=False)
    for ax, d, judul in zip(sumbu, (detail_awal, detail_komb), ("Kondisi awal", "Kombinasi")):
        ax.hist(d["tunggu"], bins=np.arange(0, 31, 1), color=BIRU, edgecolor="white", lw=0.4)
        ax.axvline(d["p95_tunggu"], color=MERAH, lw=1.2)
        ax.text(d["p95_tunggu"] + 0.4, ax.get_ylim()[1] * 0.92, f"P95 = {d['p95_tunggu']:.1f} menit".replace(".", ","),
                fontsize=7.5, color=MERAH)
        ax.set_title(judul)
        ax.set_xlabel("Waktu tunggu (menit)")
        ax.set_xlim(0, 16)
        ax.grid(axis="x", visible=False)
    sumbu[0].set_ylabel("Jumlah penumpang")
    fig.tight_layout(w_pad=1.0)
    simpan(fig, "fig6_sebaran_tunggu.png")

    # 7. eksplorasi: pertumbuhan tahunan dan indeks musiman
    fig, sumbu = plt.subplots(1, 2, figsize=(6.3, 2.4))
    d = df.dropna(subset=["yoy_persen"])
    sumbu[0].bar(d.index, d["yoy_persen"], width=22, color=[HIJAU if v >= 0 else MERAH for v in d["yoy_persen"]])
    sumbu[0].axhline(0, color="#333333", lw=0.8)
    sumbu[0].set_title("Pertumbuhan tahun-ke-tahun (%)")
    sumbu[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    sumbu[0].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    sumbu[0].tick_params(axis="x", labelsize=7)
    nilai = [indeks_musiman.get(i + 1, np.nan) for i in range(12)]
    warna = [MERAH if v > 1.04 else (BIRU if v < 0.96 else "#AEB4C2") for v in nilai]
    sumbu[1].bar(range(12), nilai, color=warna)
    sumbu[1].axhline(1.0, color="#333333", ls=":", lw=0.9)
    sumbu[1].set_xticks(range(12))
    sumbu[1].set_xticklabels(BULAN, fontsize=7)
    sumbu[1].set_ylim(0.9, 1.1)
    sumbu[1].set_title("Indeks musiman (1,000 = rata-rata)")
    for a in sumbu:
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.0)
    simpan(fig, "fig7_pertumbuhan_dan_musiman.png")


# ------------------------------------------------------------------------- utama
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replikasi", type=int, default=200)
    ap.add_argument("--benih", type=int, default=2026)
    ap.add_argument("--kepatuhan", type=float, default=0.6)
    ap.add_argument("--tanpa-grafik", action="store_true")
    arg = ap.parse_args()
    if arg.replikasi < 2:
        ap.error("Evaluasi berpasangan membutuhkan minimal dua replikasi.")
    HASIL.mkdir(exist_ok=True)
    GAMBAR.mkdir(exist_ok=True)
    mulai = time.time()
    ringkasan = {"dibuat": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}

    # ---- data
    df, lap = dataio.praolah(dataio.muat_mentah())
    y = dataio.deret(df)
    indeks_target = list(df.index)
    df.reset_index().to_csv(HASIL / "data_bulanan_bersih.csv", index=False)
    label_bulan = lambda t: f"{BULAN[t.month - 1]} {t.year}"  # noqa: E731
    jan_okt = df[df.index.month <= 10]
    ringkasan["data"] = {
        "sumber": "BPS, tabel Jumlah Penumpang Kereta Api (ribu orang), baris Jabodetabek",
        "bulan_awal": lap["bulan_awal"], "bulan_akhir": lap["bulan_akhir"], "jumlah_bulan": int(len(df)),
        "bulan_hilang": lap["bulan_hilang"], "nilai_kosong": lap["nilai_kosong"], "pencilan": lap["pencilan"],
        "minimum_juta": float(y.min() / 1e6), "bulan_minimum": label_bulan(df["jumlah_penumpang"].idxmin()),
        "maksimum_juta": float(y.max() / 1e6), "bulan_maksimum": label_bulan(df["jumlah_penumpang"].idxmax()),
        "rata_rata_juta": float(y.mean() / 1e6), "terakhir_juta": float(y[-1] / 1e6),
        "pertumbuhan_2023_2024_persen": float(100 * (df.loc["2024", "jumlah_penumpang"].sum() / df.loc["2023", "jumlah_penumpang"].sum() - 1)),
        "pertumbuhan_2024_2025_persen": float(100 * (df.loc["2025", "jumlah_penumpang"].sum() / df.loc["2024", "jumlah_penumpang"].sum() - 1)),
        "pertumbuhan_jan_okt_2026_persen": float(100 * (jan_okt.loc["2026", "jumlah_penumpang"].sum() / jan_okt.loc["2025", "jumlah_penumpang"].sum() - 1)),
        "yoy_terakhir_persen": float(df["yoy_persen"].iloc[-1]),
        "total_2023_juta": float(df.loc["2023", "jumlah_penumpang"].sum() / 1e6),
        "total_2024_juta": float(df.loc["2024", "jumlah_penumpang"].sum() / 1e6),
        "total_2025_juta": float(df.loc["2025", "jumlah_penumpang"].sum() / 1e6),
        "total_2026_jan_okt_juta": float(df.loc["2026", "jumlah_penumpang"].sum() / 1e6),
        "total_jan_okt_2025_juta": float(jan_okt.loc["2025", "jumlah_penumpang"].sum() / 1e6),
        "indeks_musiman": {BULAN[k - 1]: float(v) for k, v in lap["indeks_musiman"].items()},
    }

    # ---- evaluasi uji bergulir
    model = fc.daftar_model()
    hasil = ev.evaluasi_semua(y, model, latih_awal=LATIH_AWAL_DIPERLUAS)
    tabel = ev.ringkas(hasil)
    tabel.to_csv(HASIL / "evaluasi_uji_bergulir_diperluas.csv", index=False)
    hasil_repl = ev.evaluasi_semua(y[:24], model[:6], latih_awal=LATIH_AWAL_REPLIKASI)
    tabel_repl = ev.ringkas(hasil_repl)
    tabel_repl.to_csv(HASIL / "evaluasi_replikasi_2024.csv", index=False)
    # pembanding asli kelompok (dua model, 12 bulan uji) - angka yang dilaporkan sebelum evaluasi diperluas
    tabel_repl_dua = ev.ringkas(ev.evaluasi_semua(y[:24], [fc.Naive(), fc.SeasonalNaive()], latih_awal=LATIH_AWAL_REPLIKASI))
    tabel_repl_dua.to_csv(HASIL / "evaluasi_replikasi_2024_naive_vs_musiman.csv", index=False)
    pred = hasil.copy()
    pred["bulan"] = [indeks_target[i] for i in pred["indeks_target"]]
    pred.to_csv(HASIL / "prediksi_uji_bergulir.csv", index=False)
    terbaik = ev.pilih_model(tabel)
    ringkasan["evaluasi_diperluas"] = {"latih_awal": LATIH_AWAL_DIPERLUAS, "bulan_uji": int(tabel["jumlah_uji"].iloc[0]),
                                        "periode_uji": f"{BULAN[indeks_target[int(hasil['indeks_target'].min())].month - 1]} "
                                                       f"{indeks_target[int(hasil['indeks_target'].min())].year} - "
                                                       f"{BULAN[indeks_target[int(hasil['indeks_target'].max())].month - 1]} "
                                                       f"{indeks_target[int(hasil['indeks_target'].max())].year}",
                                        "tabel": json.loads(tabel.to_json(orient="records"))}
    ringkasan["evaluasi_replikasi_2024"] = {"latih_awal": LATIH_AWAL_REPLIKASI, "bulan_uji": int(tabel_repl["jumlah_uji"].iloc[0]),
                                            "tabel": json.loads(tabel_repl.to_json(orient="records")),
                                            "dua_model_awal": json.loads(tabel_repl_dua.to_json(orient="records"))}

    # Pisahkan enam bulan terakhir untuk audit retrospektif atas pemilihan model.
    seleksi, akhir = ev.validasi_waktu(hasil, awal_uji=len(y)-6)
    seleksi.to_csv(HASIL / "seleksi_16_bulan.csv", index=False)
    akhir.to_csv(HASIL / "uji_akhir_6_bulan.csv", index=False)
    ringkasan["uji_akhir"] = json.loads(akhir.to_json(orient="records"))

    # ---- ramalan
    bagian = hasil[(hasil["model"] == terbaik) & (hasil["langkah"] == 1)]
    galat = (bagian["aktual"] - bagian["prediksi"]).to_numpy()
    ramalan, _ = ev.ramal_akhir(y, fc.buat_model(terbaik), HORIZON, galat)
    ramalan.insert(0, "bulan", pd.date_range(df.index[-1] + pd.offsets.MonthBegin(1), periods=HORIZON, freq="MS"))
    ramalan.to_csv(HASIL / "ramalan_6_bulan.csv", index=False)
    r1 = ramalan.iloc[0]
    ringkasan["ramalan"] = {"model": terbaik, "horizon": HORIZON,
                            "bulan_pertama": f"{BULAN[r1['bulan'].month - 1]} {r1['bulan'].year}",
                            "nilai_juta": float(r1["ramalan"] / 1e6), "bawah_95_juta": float(r1["bawah_95"] / 1e6),
                            "atas_95_juta": float(r1["atas_95"] / 1e6), "bawah_80_juta": float(r1["bawah_80"] / 1e6),
                            "atas_80_juta": float(r1["atas_80"] / 1e6),
                            "perubahan_dari_bulan_terakhir_persen": float(100 * (r1["ramalan"] / y[-1] - 1)),
                            "lebar_selang_95_persen_dari_ramalan": float(100 * (r1["atas_95"] - r1["bawah_95"]) / r1["ramalan"]),
                            "tabel": [{"bulan": f"{BULAN[r['bulan'].month - 1]} {r['bulan'].year}", "ramalan_juta": float(r["ramalan"] / 1e6),
                                       "bawah_95_juta": float(r["bawah_95"] / 1e6), "atas_95_juta": float(r["atas_95"] / 1e6)}
                                      for _, r in ramalan.iterrows()]}

    # ---- simulasi
    volume = float(r1["ramalan"])
    hari = int(r1["bulan"].days_in_month)
    p = ParameterKoridor(volume_bulanan=volume, hari_dalam_bulan=hari)
    panjang, ring, _ = sc.jalankan_skenario(p, kepatuhan=arg.kepatuhan, replikasi=arg.replikasi, benih_dasar=arg.benih)
    if panjang.groupby("replikasi")["total_penumpang"].nunique().max() != 1:
        raise RuntimeError("Permintaan harus sama di setiap pasangan skenario.")
    panjang.to_csv(HASIL / "simulasi_per_replikasi.csv", index=False)
    ring.to_csv(HASIL / "simulasi_ringkasan.csv", index=False)
    perubahan = sc.selisih_terhadap_awal(ring)
    perubahan.to_csv(HASIL / "simulasi_perubahan_persen.csv", index=False)
    # satu replikasi "representatif" (penumpang-menit sesak kondisi awal paling dekat dengan rata-rata) untuk grafik
    awal_panjang = panjang[panjang["skenario"] == "Kondisi awal"].set_index("replikasi")["penumpang_menit_sesak"]
    benih_wakil = int(arg.benih + int((awal_panjang - awal_panjang.mean()).abs().idxmin()))
    detail = {nama: simulasi(replace(sc.parameter_skenario(p, nama, arg.kepatuhan), benih=benih_wakil))
              for nama in ("Kondisi awal", "Kombinasi")}
    dasar = ring.set_index("skenario").loc["Kondisi awal"]
    rec = sc.rekomendasi(ring)
    tabel_r = ring.set_index("skenario")
    uji = {nama: {m: uji_beda_berpasangan(panjang[panjang["skenario"] == "Kondisi awal"][m].to_numpy(),
                                          panjang[panjang["skenario"] == nama][m].to_numpy())
                  for m in ("penumpang_menit_sesak", "p95_tunggu", "orang_tertinggal", "ketidakmerataan")}
           for nama in list(sc.SKENARIO)[1:]}
    ringkasan["simulasi"] = {
        "parameter": {"stasiun": list(p.stasiun), "bobot_naik": list(p.bobot_naik), "laju_turun": list(p.laju_turun), "volume_bulanan": volume, "hari_dalam_bulan": hari, "headway_menit": p.headway_menit,
                      "cv_headway_awal": p.cv_headway, "cv_headway_rata": 0.05, "jumlah_gerbong": p.jumlah_gerbong,
                      "kapasitas_gerbong": p.kapasitas_gerbong, "kepatuhan_panduan": arg.kepatuhan,
                      "ambang_sesak": p.ambang_sesak, "replikasi": arg.replikasi, "benih_dasar": arg.benih,
                      "penumpang_naik_puncak": float(total_naik_puncak(p)), "durasi_jendela_menit": 180,
                      "jumlah_kereta_puncak": int(180 / p.headway_menit)},
        "ringkasan": json.loads(ring.to_json(orient="records")),
        "perubahan_persen": json.loads(perubahan.to_json(orient="records")),
        "uji_beda_berpasangan": uji,
        "rekomendasi": None if rec is None else rec.name,
        "benih_replikasi_wakil": benih_wakil,
        "satu_replikasi": {nama: {"total_penumpang": int(d["total_penumpang"]), "jumlah_kereta": int(d["jumlah_kereta"]),
                                  "p95_tunggu": float(d["p95_tunggu"]), "orang_tertinggal": int(d["orang_tertinggal"]),
                                  "pct_tertinggal": float(d["pct_tertinggal"]), "penumpang_menit_sesak": float(d["penumpang_menit_sesak"]),
                                  "lf_gerbong_maks": float(d["lf_gerbong_maks"]), "beban_segmen_rata": [float(v) for v in d["beban_segmen_rata"]],
                                  "beban_segmen_maks": [float(v) for v in d["beban_segmen_maks"]], "stasiun": list(p.stasiun),
                                  "terlayani": int(d["terlayani"])}
                           for nama, d in detail.items()},
    }
    if rec is not None:
        ringkasan["simulasi"]["rekomendasi"] = {
            "skenario": rec.name,
            "penurunan_sesak_persen": float(100 * (1 - rec["penumpang_menit_sesak"] / dasar["penumpang_menit_sesak"])),
            "penurunan_p95_persen": float(100 * (1 - rec["p95_tunggu"] / dasar["p95_tunggu"])),
            "penurunan_tertinggal_persen": float(100 * (1 - rec["orang_tertinggal"] / dasar["orang_tertinggal"])) if dasar["orang_tertinggal"] else None}

    ringkasan["waktu_detik"] = round(time.time() - mulai, 1)
    (HASIL / "ringkasan_hasil.json").write_text(json.dumps(ringkasan, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    if not arg.tanpa_grafik:
        buat_grafik(df, ramalan, tabel, hasil, panjang, ring, detail["Kondisi awal"], detail["Kombinasi"], p, indeks_target,
                    lap["indeks_musiman"])

    # ---- cetak ringkas
    print(f"Data: {len(df)} bulan, {lap['bulan_awal']} - {lap['bulan_akhir']}")
    print("\nEvaluasi uji bergulir diperluas (juta perjalanan):")
    print(tabel.to_string(index=False))
    print("\nReplikasi 2024:")
    print(tabel_repl.to_string(index=False))
    print(f"\nRamalan {ringkasan['ramalan']['bulan_pertama']}: {r1['ramalan'] / 1e6:.3f} juta "
          f"(95%: {r1['bawah_95'] / 1e6:.3f} - {r1['atas_95'] / 1e6:.3f})")
    print("\nSimulasi:")
    print(ring[["skenario", "penumpang_menit_sesak", "p95_tunggu", "orang_tertinggal", "lf_gerbong_maks", "ketidakmerataan"]].to_string(index=False))
    print("\nPerubahan terhadap kondisi awal (%):")
    print(perubahan.to_string(index=False))
    print(f"\nRekomendasi: {ringkasan['simulasi']['rekomendasi']}")
    print(f"Selesai dalam {ringkasan['waktu_detik']} detik -> {HASIL}")


if __name__ == "__main__":
    main()
