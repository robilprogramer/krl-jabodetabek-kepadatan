# -*- coding: utf-8 -*-
"""Aplikasi Streamlit: Prediksi Volume dan Simulasi Strategi Mitigasi Kepadatan KRL Jabodetabek.

Jalankan dari folder ini:  streamlit run app.py
"""
from __future__ import annotations

import sys
import hashlib
from dataclasses import replace
from pathlib import Path

AKAR = Path(__file__).resolve().parent
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.krl_ds import dataio, evaluation as ev, forecasting as fc, plots, scenarios as sc  # noqa: E402
from src.krl_ds.simulation import ParameterKoridor, simulasi, total_naik_puncak  # noqa: E402

GAMBAR = AKAR / "docs" / "gambar"
KONFIG = {"displayModeBar": False, "locale": "id"}      # locale "id": nama bulan Indonesia pada sumbu waktu
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
SEMUA_MODEL = tuple(m.nama for m in fc.daftar_model())
JENIS_EVALUASI = {
    "Evaluasi diperluas: latih awal 24 bulan, uji 22 bulan (2025-2026)": 24,
    "Replikasi hasil awal: data 2023-2024, latih awal 12 bulan, uji 12 bulan (2024)": 12,
}
DIPERLUAS = next(iter(JENIS_EVALUASI))
METRIK_UTAMA = ["penumpang_menit_sesak", "p95_tunggu", "orang_tertinggal", "ketidakmerataan", "lf_gerbong_maks"]

ASUMSI = [  # (parameter, nilai bawaan, keterangan) - seluruhnya asumsi, bukan data terukur
    ("faktor_hari_kerja", "1,13", "Volume hari kerja dibanding rata-rata harian (akhir pekan sekitar 60% dari hari kerja)."),
    ("puncak_pagi_share", "0,28", "Pangsa perjalanan yang jatuh pada pukul 06.00-09.00."),
    ("koridor_share", "0,20", "Pangsa koridor Bogor-Manggarai terhadap seluruh perjalanan KRL Jabodetabek."),
    ("arah_share", "0,55", "Pangsa arah menuju pusat kota pada puncak pagi."),
    ("profil_puncak", "lonceng", "Sebaran kedatangan per 15 menit dalam tiga jam puncak (puncak 12% per interval)."),
    ("waktu_tempuh_menit", "10, 10, 9, 10, 10", "Waktu tempuh antar-zona stasiun teragregasi (menit)."),
    ("bobot_naik", "22/90, 12/90, 16/90, 26/90, 14/90, 0", "Urutan zona Bogor, Bojonggede, Citayam, Depok, Pasar Minggu, Manggarai. Terminal akhir hanya melayani penumpang turun."),
    ("laju_turun", "0 0 0,03 0,02 0,05 1,0", "Pangsa penumpang turun dari muatan kereta di tiap stasiun."),
    ("kapasitas_gerbong", "142", "Kapasitas duduk + berdiri per gerbong (10 gerbong = 1.420, mengikuti Erlangga dkk., 2020)."),
    ("dwell_dasar_detik", "30", "Waktu berhenti dasar kereta (Han dkk., 2025), ditambah 0,02 detik per penumpang naik."),
    ("jeda_aman_detik", "60", "Jarak minimal keberangkatan kereta berikutnya di stasiun yang sama."),
    ("kebiasaan_posisi", "ujung 2,0x", "Gerbong ujung lebih dipilih daripada gerbong tengah (bobot 1 + jarak² ke tengah; Rüger dkk., 2026: hingga 3,5x di pintu tertentu)."),
]


# ----------------------------------------------------------------------------- fungsi bersimpan (cache)
@st.cache_data(show_spinner=False)
def muat_data(interpolasi: bool = True, perbaiki_pencilan: bool = False):
    """Hanya bulan lengkap yang boleh masuk dalam seri evaluasi."""
    return dataio.praolah(dataio.muat_mentah(), interpolasi=interpolasi, perbaiki_pencilan=perbaiki_pencilan)


@st.cache_data(show_spinner=False)
def evaluasi_model(jenis: str, model: tuple[str]):
    """Evaluasi per bulan dengan parameter yang diestimasi pada data latih."""
    df, _ = muat_data()
    y = dataio.deret(df)
    awal = JENIS_EVALUASI[jenis]
    if awal == 12:                      # replikasi hasil awal: hanya data 2023-2024
        y = y[:24]
    hasil = ev.evaluasi_semua(y, [fc.buat_model(m) for m in model], latih_awal=awal)
    return hasil, ev.ringkas(hasil)


@st.cache_data(show_spinner=False)
def ramalan_model(jenis: str, model: str, horizon: int):
    """Interval empiris berdasarkan galat pada masing-masing horizon."""
    df, _ = muat_data()
    y = dataio.deret(df)
    hasil, _ = evaluasi_model(jenis, SEMUA_MODEL)
    bagian = hasil[(hasil["model"] == model) & (hasil["langkah"] == 1)]
    galat = (bagian["aktual"] - bagian["prediksi"]).to_numpy()
    ramalan, _ = ev.ramal_akhir(y, fc.buat_model(model), horizon, galat)
    ramalan["bulan"] = pd.date_range(df.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    return ramalan


@st.cache_data(show_spinner=False)
def jalankan_simulasi(volume: float, hari: int, multak: float, headway: float, gerbong: int,
                      kapasitas: int, kepatuhan: float, ambang: float, replikasi: int, benih: int = 2026):
    """Simulasikan lima zona asal dan terminal akhir khusus turun."""
    p = ParameterKoridor(volume_bulanan=volume, hari_dalam_bulan=hari, multak_sql=multak,
                         headway_menit=headway, jumlah_gerbong=gerbong, kapasitas_gerbong=kapasitas,
                         ambang_sesak=ambang)
    return sc.jalankan_skenario(p, kepatuhan=kepatuhan, replikasi=replikasi, benih_dasar=benih,
                                simpan_detail="Kondisi awal")


def angka(x, desimal=2):
    """Format angka gaya Indonesia (koma desimal, titik ribuan)."""
    return f"{x:,.{desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def bulan_label(i):
    return BULAN[i % 12]


def bulan_tahun(t):
    """Nama bulan Indonesia, mis. 'November 2026'."""
    return f"{BULAN[t.month - 1]} {t.year}"


def kartu(label, nilai, keterangan=None, delta=None):
    """Kartu angka dengan keterangan kecil di bawahnya (dipakai sebagai kolom: with kolom: kartu(...))."""
    if delta:
        st.metric(label, nilai, delta=delta, delta_color="off")
    else:
        st.metric(label, nilai)
    if keterangan and not delta:
        st.caption(keterangan)


def tabel_ringkas_simulasi(ring, ringkas_saja=False):
    """Tabel metrik per skenario; ``ringkas_saja`` membuang kolom yang tidak muat di kolom sempit (dasbor)."""
    t = pd.DataFrame({
        "Skenario": ring["skenario"],
        "Penumpang-menit sesak": ring["penumpang_menit_sesak"].map(lambda v: f"{angka(v / 1000, 1)} ribu"),
        "P95 tunggu (menit)": ring["p95_tunggu"].map(lambda v: angka(v, 1)),
        "Rata-rata tunggu (menit)": ring["rata_tunggu"].map(lambda v: angka(v, 2)),
        "Tertinggal (orang)": ring["orang_tertinggal"].map(lambda v: f"{angka(v, 0)}"),
        "Tertinggal (%)": ring["pct_tertinggal"].map(lambda v: angka(v, 2)),
        "LF gerbong maks": ring["lf_gerbong_maks"].map(lambda v: f"{angka(100 * v, 1)}%"),
        "Ketidakmerataan": ring["ketidakmerataan"].map(lambda v: angka(v, 3)),
    })
    if ringkas_saja:
        t = t[["Skenario", "Penumpang-menit sesak", "P95 tunggu (menit)", "Tertinggal (%)", "LF gerbong maks"]]
        t.columns = ["Skenario", "Sesak", "P95 (mnt)", "Tertinggal", "LF maks"]
    return t


def parameter_input(kunci: str, volume_bawaan: float, hari_bawaan: int, kepatuhan_bawaan: float = 60.0,
                    multak_bawaan: float = 1.0, replikasi_bawaan: int = 40):
    """Formulir parameter simulasi; mengembalikan (parameter, tombol_ditekan)."""
    with st.form(f"form_{kunci}"):
        a, b, c, d = st.columns(4)
        multak = a.slider("Pengali permintaan", 0.8, 1.4, multak_bawaan, 0.05,
                          help="1,00 = volume bulanan apa adanya. Dipakai untuk menguji permintaan lebih tinggi atau rendah.")
        headway = b.slider("Rata-rata headway (menit)", 3.0, 10.0, 5.0, 0.5)
        gerbong = c.selectbox("Jumlah gerbong", [8, 10, 12], index=1)
        kapasitas = d.slider("Kapasitas per gerbong", 100, 170, 142, 1)
        e, f, g, h = st.columns(4)
        kepatuhan = e.slider("Kepatuhan panduan posisi (%)", 0, 100, int(kepatuhan_bawaan), 5,
                             help="Pangsa penumpang yang mengikuti panduan posisi gerbong pada skenario panduan.")
        ambang = f.slider("Ambang sesak (dari kapasitas)", 0.60, 1.00, 0.85, 0.05)
        replikasi = g.select_slider("Jumlah replikasi", options=[10, 20, 40, 60, 100, 200], value=replikasi_bawaan)
        benih = h.number_input("Benih acak", 0, 99999, 2026, 1)
        st.caption("Parameter lain memakai asumsi bawaan (lihat halaman Metode & Asumsi). "
                   "Headway kondisi awal tidak merata (CV 30%); skenario pemerataan headway membuatnya CV 5%.")
        kirim = st.form_submit_button("🚀 Jalankan simulasi", type="primary")
    p = ParameterKoridor(volume_bulanan=volume_bawaan, hari_dalam_bulan=hari_bawaan, multak_sql=multak,
                         headway_menit=headway, jumlah_gerbong=gerbong, kapasitas_gerbong=kapasitas, ambang_sesak=ambang)
    return p, kepatuhan / 100.0, replikasi, int(benih), kirim


def tampilkan_detail(p: ParameterKoridor, nama: str, kepatuhan: float, benih: int):
    d = simulasi(replace(sc.parameter_skenario(p, nama, kepatuhan), benih=benih))
    kapasitas = p.jumlah_gerbong * p.kapasitas_gerbong
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kartu("Penumpang dalam 3 jam puncak", f"{d['total_penumpang']:,}".replace(",", "."), "satu replikasi")
    with k2:
        kartu("Kereta", d["jumlah_kereta"], f"kapasitas {kapasitas:,}/kereta".replace(",", "."))
    with k3:
        kartu("P95 waktu tunggu", f"{angka(d['p95_tunggu'], 1)} menit")
    with k4:
        kartu("Penumpang tertinggal", f"{angka(d['pct_tertinggal'], 2)}%", f"{d['orang_tertinggal']:,} orang".replace(",", "."))
    st.plotly_chart(plots.profil_beban(list(p.stasiun), d["beban_segmen_rata"], d["beban_segmen_maks"], kapasitas),
                    width="stretch", config=KONFIG)
    a, b = st.columns([3, 2])
    a.plotly_chart(plots.antrean_waktu(d["antrean"], list(p.stasiun)), width="stretch", config=KONFIG)
    b.plotly_chart(plots.histogram_tunggu(d["tunggu"], d["p95_tunggu"]), width="stretch", config=KONFIG)


# ----------------------------------------------------------------------------- halaman
def halaman_beranda():
    df, lap = muat_data()
    y = dataio.deret(df)
    st.title("🚆 Prediksi Volume dan Simulasi Kepadatan KRL Jabodetabek")
    st.caption("Aplikasi Data Science end-to-end · Kelompok 3 · Mata Kuliah Data Science (DS-3) · Universitas AMIKOM Yogyakarta")
    _, tabel = evaluasi_model(DIPERLUAS, SEMUA_MODEL)
    terbaik = ev.pilih_model(tabel)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kartu("Data bulanan", f"{lap['jumlah_baris']} bulan", f"{bulan_tahun(df.index[0])} – {bulan_tahun(df.index[-1])}")
    with k2:
        kartu("Volume terakhir", f"{angka(y[-1] / 1e6, 2)} juta", bulan_tahun(df.index[-1]))
    with k3:
        kartu("Pertumbuhan tahunan", f"{df['yoy_persen'].iloc[-1]:+.1f}%".replace(".", ","), "dibanding bulan sama tahun lalu")
    with k4:
        kartu("Model terpilih", terbaik, f"MAE {angka(tabel.loc[0, 'MAE'], 3)} juta (uji bergulir)")

    st.subheader("Alur Data Science dalam aplikasi")
    langkah = [("1", "🧾", "Pengumpulan data", "Tabel BPS: Jumlah Penumpang Kereta Api, baris Jabodetabek."),
               ("2", "🧹", "Pra-pemrosesan", "Kelengkapan bulan, nilai kosong, pencilan, fitur turunan."),
               ("3", "📈", "Pemodelan", "Delapan model peramal volume bulanan."),
               ("4", "✅", "Evaluasi", "Uji bergulir: MAE, RMSE, MAPE; model terbaik dipilih otomatis."),
               ("5", "🚆", "Simulasi", "Empat skenario mitigasi kepadatan pada puncak pagi."),
               ("6", "🧭", "Dasbor", "Rekomendasi strategi yang tidak memperburuk waktu tunggu.")]
    kolom = st.columns(6)
    for kol, (no, ikon, judul, isi) in zip(kolom, langkah):
        with kol:
            st.markdown(f"**{no}. {ikon} {judul}**")
            st.caption(isi)

    a, b = st.columns([3, 2])
    a.plotly_chart(plots.garis_volume(df), width="stretch", config=KONFIG)
    with b:
        st.markdown("**Tentang aplikasi**")
        st.write("KRL Commuter Line Jabodetabek menghadapi kepadatan yang tidak merata: sebagian gerbong penuh "
                 "sementara yang lain masih longgar, headway yang tidak teratur memperpanjang antrean, dan sebagian "
                 "penumpang harus menunggu kereta berikutnya. Aplikasi ini meramalkan volume penumpang bulanan dari "
                 "data resmi BPS lalu menguji strategi mitigasi lewat simulasi, sehingga pengelola operasi dapat "
                 "membandingkan dampaknya sebelum diterapkan.")
        st.write("Mulai dari halaman **1 · Data & Pra-pemrosesan** dan ikuti urutannya sampai **5 · Dasbor Keputusan**.")
        if (GAMBAR / "dfd_level_0.png").exists():
            st.markdown("**Konteks sistem (DFD level 0)**")
            st.image(str(GAMBAR / "dfd_level_0.png"), width="stretch")


def halaman_data():
    st.title("1 · Data & Pra-pemrosesan")
    a, b = st.columns([1, 4])
    interpolasi = a.toggle("Interpolasi bulan hilang", value=True)
    st.caption("Opsi pengolahan di halaman ini hanya untuk eksplorasi. Evaluasi dan ramalan menggunakan bulan aktual lengkap.")
    perbaiki = b.toggle("Perbaiki pencilan (batasi lompatan bulanan pada 3 simpangan baku)", value=False)
    df, lap = muat_data(interpolasi, perbaiki)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kartu("Baris data", lap["jumlah_baris"], f"{bulan_tahun(df.index[0])} – {bulan_tahun(df.index[-1])}")
    with k2:
        kartu("Bulan hilang / ganda", f"{lap['bulan_hilang']} / {lap['bulan_ganda']}", "pemeriksaan kelengkapan")
    with k3:
        kartu("Nilai kosong", lap["nilai_kosong"], "setelah penanganan")
    with k4:
        kartu("Pencilan", lap["pencilan"], "nilai-z selisih bulanan > 3")
    st.plotly_chart(plots.garis_volume(df), width="stretch", config=KONFIG)
    a, b = st.columns(2)
    a.plotly_chart(plots.batang_pertumbuhan(df), width="stretch", config=KONFIG)
    b.plotly_chart(plots.batang_musiman(lap["indeks_musiman"], BULAN), width="stretch", config=KONFIG)
    st.subheader("Data hasil pra-pemrosesan")
    tampil = df.reset_index().copy()
    for k in ("pertumbuhan_persen", "yoy_persen"):
        tampil[k] = tampil[k].round(2)
    tampil["indeks_musiman"] = tampil["indeks_musiman"].round(3)
    tampil["bulan"] = [bulan_tahun(t) for t in tampil["bulan"]]
    st.dataframe(tampil, width="stretch", hide_index=True)
    st.caption(f"Rata-rata {angka(lap['rata_rata'] / 1e6, 2)} juta · minimum {angka(lap['minimum'] / 1e6, 2)} juta · "
               f"maksimum {angka(lap['maksimum'] / 1e6, 2)} juta penumpang per bulan. Sumber: BPS, tabel Jumlah Penumpang Kereta Api.")
    st.download_button("⬇️ Unduh data bersih (CSV)", df.reset_index().to_csv(index=False).encode(), "krl_jabodetabek_bersih.csv", "text/csv")


def halaman_evaluasi():
    st.title("2 · Pemodelan & Evaluasi")
    jenis = st.radio("Periode evaluasi", list(JENIS_EVALUASI), horizontal=True,
                     help="Uji bergulir (rolling origin): model dilatih ulang setiap bulan pada data yang tersedia, lalu meramal bulan berikutnya.")
    tersedia = SEMUA_MODEL
    if JENIS_EVALUASI[jenis] == 12:
        tersedia = tuple(m for m in SEMUA_MODEL if m not in ("Holt-Winters Aditif", "Regresi Tren-Musiman"))
        st.caption("Uji 2024 hanya mencakup model yang dapat dilatih dari 12 bulan pertama.")
    pilihan = st.multiselect("Model yang dibandingkan", tersedia, default=list(tersedia))
    if len(pilihan) < 1:
        st.info("Pilih minimal satu model."); return
    with st.spinner("Menjalankan uji bergulir..."):
        hasil, tabel = evaluasi_model(jenis, tuple(pilihan))
    st.success(f"MAE terendah pada {tabel.loc[0, 'jumlah_uji']} bulan uji bersama · **{ev.pilih_model(tabel)}** "
               f"({angka(tabel.loc[0, 'MAE'], 3)} juta perjalanan).")
    a, b = st.columns([2, 3])
    a.plotly_chart(plots.batang_mae(tabel), width="stretch", config=KONFIG)
    with b:
        t = tabel.copy()
        for k in ("MAE", "RMSE"):
            t[k] = t[k].map(lambda v: angka(v, 3))
        t["MAPE"] = t["MAPE"].map(lambda v: angka(v, 2))
        t = t.rename(columns={"peringkat": "Peringkat", "model": "Model", "jumlah_uji": "Bulan uji"})
        st.dataframe(t, width="stretch", hide_index=True)
        st.caption("Peringkat dihitung pada bulan uji yang sama untuk semua model agar adil. "
                   "MAE = rata-rata galat mutlak; MAPE = galat persentase rata-rata.")
    if jenis == DIPERLUAS and len(pilihan) == len(SEMUA_MODEL):
        _, uji = ev.validasi_waktu(hasil, 40)
        with st.expander("Pemeriksaan tambahan pada Mei–Oktober 2026"):
            st.write("Pilih model dengan MAE Januari 2025–April 2026 terendah. Bekukan jenis model, lalu latih ulang tiap bulan menggunakan data yang tersedia sebelum target. Pemisahan ini retrospektif.")
            st.dataframe(uji.rename(columns={"MAE":"MAE (juta)", "RMSE":"RMSE (juta)", "MAPE":"MAPE (%)"}), hide_index=True)
    indeks_bulan = list(muat_data()[0].index)      # label bulan untuk indeks target
    st.plotly_chart(plots.aktual_vs_prediksi(hasil, indeks_bulan, pilihan), width="stretch", config=KONFIG)
    with st.expander("Parameter model hasil pelatihan pada seluruh data"):
        df, _ = muat_data()
        y = dataio.deret(df)
        if JENIS_EVALUASI[jenis] == 12:
            y = y[:24]
        baris = []
        for nama in pilihan:
            m = fc.buat_model(nama).fit(y)
            baris.append({"Model": nama, "Cara kerja": m.ringkas, "Parameter": m.detail() if hasattr(m, "detail") else "-"})
        st.dataframe(pd.DataFrame(baris), width="stretch", hide_index=True)


def halaman_ramalan():
    st.title("3 · Peramalan Volume Bulanan")
    _, tabel = evaluasi_model(DIPERLUAS, SEMUA_MODEL)
    terbaik = ev.pilih_model(tabel)
    a, b = st.columns([3, 2])
    model = a.selectbox("Model", SEMUA_MODEL, index=SEMUA_MODEL.index(terbaik))
    horizon = b.slider("Horizon ramalan (bulan)", 1, 12, 6)
    ram = ramalan_model(DIPERLUAS, model, horizon)
    df, _ = muat_data()
    atas = ram["atas_95"].iloc[0] / 1e6
    st.plotly_chart(plots.garis_volume(df, ram, label_ramalan=f"Ramalan {model} (garis putus)"),
                    width="stretch", config=KONFIG)
    k1, k2, k3 = st.columns(3)
    naik = 100 * (ram['ramalan'].iloc[0] / dataio.deret(df)[-1] - 1)
    with k1:
        kartu(f"Ramalan {bulan_tahun(ram['bulan'].iloc[0])}", f"{angka(ram['ramalan'].iloc[0] / 1e6, 2)} juta",
              "dibanding bulan terakhir", delta=f"{naik:+.1f}%".replace(".", ",") if abs(naik) >= 0.05 else "0,0%")
    with k2:
        st.metric("Kuantil empiris 2,5%", f"{angka(ram['bawah_95'].iloc[0] / 1e6, 2)} juta")
    with k3:
        st.metric("Kuantil empiris 97,5%", f"{angka(atas, 2)} juta")
    t = pd.DataFrame({"Bulan": [bulan_tahun(t) for t in ram["bulan"]], "Jumlah galat": ram["n_galat"], "Ramalan": ram["ramalan"].map(lambda v: angka(v, 0)),
                      "Bawah 80%": ram["bawah_80"].map(lambda v: angka(v, 0)), "Atas 80%": ram["atas_80"].map(lambda v: angka(v, 0)),
                      "Bawah 95%": ram["bawah_95"].map(lambda v: angka(v, 0)), "Atas 95%": ram["atas_95"].map(lambda v: angka(v, 0))})
    st.dataframe(t, width="stretch", hide_index=True)
    st.caption("Rentang empiris 80% dan 95% menggunakan kuantil galat historis sesuai horizon. Sampel terbatas dan saling tumpang tindih, sehingga cakupan pada masa depan belum terjamin.")
    st.download_button("⬇️ Unduh ramalan (CSV)", ram.to_csv(index=False).encode(), "ramalan_volume_krl.csv", "text/csv")
    st.info(f"Dasbor Keputusan selalu memakai ramalan bulan pertama dari model terbaik ({terbaik}). "
            "Pilihan model di halaman ini digunakan untuk membandingkan ramalan.")


def halaman_simulasi():
    st.title("4 · Simulasi Strategi Mitigasi Kepadatan")
    df, _ = muat_data()
    y = dataio.deret(df)
    p, kepatuhan, replikasi, benih, kirim = parameter_input("simulasi", float(y[-1]), df.index[-1].days_in_month)
    if kirim:
        st.session_state["sim"] = dict(volume=float(y[-1]), hari=df.index[-1].days_in_month,
                                       multak=p.multak_sql, headway=p.headway_menit, gerbong=p.jumlah_gerbong,
                                       kapasitas=p.kapasitas_gerbong, kepatuhan=kepatuhan, ambang=p.ambang_sesak,
                                       replikasi=replikasi, benih=benih)
    if "sim" not in st.session_state:
        st.info("Atur parameter lalu tekan **Jalankan simulasi**.")
        return
    s = st.session_state["sim"]
    with st.spinner(f"Menjalankan 4 skenario × {s['replikasi']} replikasi..."):
        panjang, ring, _ = jalankan_simulasi(**s)
    p = ParameterKoridor(volume_bulanan=s["volume"], hari_dalam_bulan=s["hari"], multak_sql=s["multak"],
                         headway_menit=s["headway"], jumlah_gerbong=s["gerbong"], kapasitas_gerbong=s["kapasitas"],
                         ambang_sesak=s["ambang"])
    kapasitas = p.jumlah_gerbong * p.kapasitas_gerbong
    n_kereta = int(180 / p.headway_menit)
    k1, k2, k3 = st.columns(3)
    with k1:
        kartu("Penumpang naik di 3 jam puncak", f"{total_naik_puncak(p):,.0f}".replace(",", "."), f"volume bulanan {angka(p.volume_bulanan / 1e6, 2)} juta")
    with k2:
        kartu("Kapasitas tersedia (3 jam)", f"{n_kereta * kapasitas:,}".replace(",", "."),
              f"~{n_kereta} kereta x {kapasitas:,}".replace(",", "."))
    with k3:
        kartu("Kepatuhan panduan", f"{angka(100 * s['kepatuhan'], 0)}%", f"{s['replikasi']} replikasi, benih {s['benih']}")
    st.dataframe(tabel_ringkas_simulasi(ring), width="stretch", hide_index=True)
    a, b, c = st.columns(3)
    a.plotly_chart(plots.pembanding_skenario(ring, "penumpang_menit_sesak", "Penumpang-menit sesak"), width="stretch", config=KONFIG)
    b.plotly_chart(plots.pembanding_skenario(ring, "p95_tunggu", "P95 waktu tunggu"), width="stretch", config=KONFIG)
    c.plotly_chart(plots.pembanding_skenario(ring, "orang_tertinggal", "Penumpang tertinggal"), width="stretch", config=KONFIG)
    grafik_perubahan(ring)
    rec = sc.rekomendasi(ring)
    if rec is not None:
        dasar = ring.set_index("skenario").loc["Kondisi awal"]
        st.success(f"Rekomendasi: **{rec.name}** - penumpang-menit sesak turun {angka(100 * (1 - rec['penumpang_menit_sesak'] / dasar['penumpang_menit_sesak']), 2)}% "
                   f"tanpa memperburuk P95 waktu tunggu ({angka(rec['p95_tunggu'], 1)} menit) dan penumpang tertinggal.")
    else:
        st.warning("Tidak ada skenario yang mengurangi kepadatan tanpa menambah P95 waktu tunggu atau jumlah penumpang tertinggal.")
    st.subheader("Rincian satu replikasi")
    nama = st.selectbox("Skenario", list(sc.SKENARIO))
    tampilkan_detail(p, nama, s["kepatuhan"], s["benih"])


def grafik_perubahan(ring):
    perubahan = sc.selisih_terhadap_awal(ring)
    st.plotly_chart(plots.persentase_perubahan(perubahan, METRIK_UTAMA[:4]), width="stretch", config=KONFIG)
    if perubahan[METRIK_UTAMA[:4]].isna().any().any():
        st.caption("Persentase perubahan tidak ditampilkan untuk metrik yang bernilai nol pada kondisi awal.")


def hasil_pjj(volume, hari, multak, headway, gerbong, kapasitas, kepatuhan, ambang, replikasi, benih):
    """Gunakan arsip November 2026 hanya jika seluruh parameter dan isi CSV cocok."""
    if (hari, multak, headway, gerbong, kapasitas, kepatuhan, ambang, replikasi, benih) != (
            30, 1.0, 5.0, 10, 142, 0.6, 0.85, 200, 2026):
        return None
    berkas = AKAR / "results" / "simulasi_per_replikasi.csv"
    if not np.isclose(volume, 32296833.333333243, rtol=0, atol=1e-5) or not berkas.is_file():
        return None
    data = berkas.read_text(encoding="utf-8")
    if hashlib.sha256(data.encode()).hexdigest() != "5e06581fad3749a3fd1f42bc431c4550b73559ea228c26e8460692623c2174cf":
        return None
    panjang = pd.read_csv(berkas)
    return panjang, sc.ringkas(panjang)


def halaman_dasbor():
    st.title("5 · Dasbor Keputusan")
    _, tabel = evaluasi_model(DIPERLUAS, SEMUA_MODEL)
    terbaik = ev.pilih_model(tabel)
    ram = ramalan_model(DIPERLUAS, terbaik, 1)
    target = ram["bulan"].iloc[0]
    volume = float(ram["ramalan"].iloc[0])
    hari = target.days_in_month
    st.subheader(f"Bulan target: {bulan_tahun(target)}")
    p, kepatuhan, replikasi, benih, kirim = parameter_input("dasbor", volume, hari, replikasi_bawaan=200)
    if kirim or "dasbor" not in st.session_state:
        st.session_state["dasbor"] = dict(volume=volume, hari=hari, multak=p.multak_sql, headway=p.headway_menit,
                                          gerbong=p.jumlah_gerbong, kapasitas=p.kapasitas_gerbong, kepatuhan=kepatuhan,
                                          ambang=p.ambang_sesak, replikasi=replikasi, benih=benih)
    s = st.session_state["dasbor"]
    arsip = hasil_pjj(**s)
    if arsip is not None:
        panjang, ring = arsip
        st.caption("Eksperimen PJJ · 200 replikasi per skenario dari arsip penelitian. Ubah parameter dan jalankan untuk menghitung skenario baru.")
    else:
        with st.spinner("Menghitung..."):
            panjang, ring, _ = jalankan_simulasi(**s)
    dasar = ring.set_index("skenario").loc["Kondisi awal"]
    rec = sc.rekomendasi(ring)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kartu("Volume ramalan", f"{angka(volume / 1e6, 2)} juta", f"model {terbaik}")
    with k2:
        kartu("Permintaan puncak (3 jam)", f"{total_naik_puncak(ParameterKoridor(volume_bulanan=s['volume'], hari_dalam_bulan=hari, multak_sql=s['multak'])):,.0f}".replace(",", "."), "perkiraan penumpang naik")
    with k3:
        kartu("P95 tunggu kondisi awal", f"{angka(dasar['p95_tunggu'], 1)} menit", f"{angka(dasar['pct_tertinggal'], 2)}% tertinggal")
    with k4:
        if rec is not None:
            kartu("Skenario terpilih", rec.name,
                  delta=f"-{angka(100 * (1 - rec['penumpang_menit_sesak'] / dasar['penumpang_menit_sesak']), 2)}% sesak")
        else:
            kartu("Skenario terpilih", "belum ada", "ubah parameter")
    a, b = st.columns([3, 2])
    a.plotly_chart(plots.pembanding_skenario(ring, "penumpang_menit_sesak", "Penumpang-menit sesak per skenario"), width="stretch", config=KONFIG)
    with b:
        st.markdown("**Pembanding metrik**")
        st.dataframe(tabel_ringkas_simulasi(ring, ringkas_saja=True), width="stretch", hide_index=True)
    grafik_perubahan(ring)
    st.subheader("Ringkasan keputusan")
    if rec is not None:
        ringkas = (f"Bulan target {bulan_tahun(target)}: volume ramalan {angka(volume / 1e6, 2)} juta perjalanan (model {terbaik}). "
                   f"Dengan pengali permintaan {angka(s['multak'], 2)}, headway rata-rata {angka(s['headway'], 1)} menit, "
                   f"{s['gerbong']} gerbong, dan kepatuhan panduan {angka(100 * s['kepatuhan'], 0)}%, simulasi {s['replikasi']} replikasi memberi hasil: "
                   f"kondisi awal {angka(dasar['penumpang_menit_sesak'] / 1000, 1)} ribu penumpang-menit sesak, P95 tunggu {angka(dasar['p95_tunggu'], 1)} menit, "
                   f"{angka(dasar['orang_tertinggal'], 0)} penumpang tertinggal. Skenario {rec.name} menurunkan penumpang-menit sesak "
                   f"{angka(100 * (1 - rec['penumpang_menit_sesak'] / dasar['penumpang_menit_sesak']), 2)}% menjadi {angka(rec['penumpang_menit_sesak'] / 1000, 1)} ribu "
                   f"dengan P95 tunggu {angka(rec['p95_tunggu'], 1)} menit dan {angka(rec['orang_tertinggal'], 0)} penumpang tertinggal.")
        st.text_area("Teks ringkasan (dapat disalin)", ringkas, height=150)
    else:
        st.warning("Tidak ada skenario yang mengurangi kepadatan tanpa menambah P95 waktu tunggu atau jumlah penumpang tertinggal.")
    st.download_button("⬇️ Unduh hasil simulasi (CSV)", panjang.to_csv(index=False).encode(), "hasil_simulasi_skenario.csv", "text/csv")

    if arsip is not None and (AKAR / "results/sensitivitas_permintaan.csv").exists():
        st.subheader("Uji sensitivitas permintaan")
        st.write("Eksperimen terpisah ini memakai 40 pasangan per tingkat permintaan. "
                 "Semakin tinggi permintaan, semakin kecil persentase penurunan sesak pada skenario kombinasi.")
        sens = pd.read_csv(AKAR / "results/sensitivitas_permintaan.csv")
        for kolom, baris in zip(st.columns(len(sens)), sens.itertuples()):
            kolom.metric(f"Permintaan {baris.pengali:.0%}", f"{angka(baris.turun_persen)}% penurunan")
        st.caption("Hasil simulasi bergantung pada asumsi. Dampak operasional perlu diuji di lapangan.")


def halaman_metode():
    st.title("Metode & Asumsi")
    st.subheader("Diagram alur penelitian (flowchart)")
    if (GAMBAR / "flowchart_alur.png").exists():
        st.image(str(GAMBAR / "flowchart_alur.png"), width="stretch")
    st.subheader("Arsitektur aliran data: DFD level 0 (diagram konteks)")
    if (GAMBAR / "dfd_level_0.png").exists():
        st.image(str(GAMBAR / "dfd_level_0.png"), width="stretch")
    st.subheader("DFD level 1 (rincian proses)")
    if (GAMBAR / "dfd_level_1.png").exists():
        st.image(str(GAMBAR / "dfd_level_1.png"), width="stretch")
    st.subheader("Algoritme simulasi (flowchart)")
    if (GAMBAR / "flowchart_simulasi.png").exists():
        st.image(str(GAMBAR / "flowchart_simulasi.png"), width="stretch")
    st.subheader("Asumsi simulasi")
    st.dataframe(pd.DataFrame(ASUMSI, columns=["Parameter", "Nilai bawaan", "Keterangan"]), width="stretch", hide_index=True)
    st.caption("Asumsi di atas bukan data terukur; semuanya dapat diubah oleh pengguna lewat formulir simulasi atau kode. "
               "Data yang terukur hanya volume bulanan (BPS).")
    st.subheader("Rujukan utama")
    for r in ("Erlangga, Istiantara, & Nugroho (2020). Analisis load factor perjalanan KRL Commuter Line berdasarkan titik jenuh lintas. "
              "Jurnal Perkeretaapian Indonesia, 4(2), 80-86. https://doi.org/10.37367/jpi.v4i2.99",
              "Peftitsi, Jenelius, & Cats (2022). Modeling the effect of real-time crowding information on passenger distribution in trains. "
              "Transportation Research Part A, 166, 354-368. https://doi.org/10.1016/j.tra.2022.10.011",
              "Mu, Wang, Li, & Xiong (2023). Dynamic modeling for metro passenger flows on congested transfer routes. Mathematics, 11(6), 1427. "
              "https://doi.org/10.3390/math11061427",
              "Han, Xue, Yuan, Yang, & Wu (2025). Integrated optimization of train stopping plans and timetabling based on dynamic demand. "
              "Digital Transportation and Safety, 4(1), 42-49. https://doi.org/10.48130/dts-0025-0001",
              "Rüger, Eigner, Delac, & Schnitzer (2026). Empirical evidence on platform passenger distribution and dwell-time impacts. "
              "Urban Science, 10(10), 543. https://doi.org/10.3390/urbansci10100543",
              "Tashman (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. International Journal of Forecasting, 16(4), 437-450.",
              "Ho, Venessa, & Sopha (2025). Redesigning passenger distribution system of KRL Commuter Line. "
              "Journal of Applied Engineering and Technological Science, 7(1), 84-100. https://doi.org/10.37385/jaets.v7i1.6954"):
        st.markdown(f"- {r}")


# ----------------------------------------------------------------------------- navigasi
def utama():
    st.set_page_config(page_title="Prediksi & Simulasi Kepadatan KRL Jabodetabek", page_icon="🚆", layout="wide")
    st.markdown("""<style>
    .block-container {padding-top: 3.75rem;}
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {white-space:normal !important;overflow-wrap:anywhere;font-size:clamp(1.1rem,1.4vw,1.6rem) !important;line-height:1.3;}
    [data-testid="stMain"] h1 {font-size:clamp(1.7rem,2.1vw,2.3rem);}
    [data-testid="stMetric"] {background:#F6F3F9;border:1px solid #E3DAEE;border-radius:10px;padding:12px 14px;}
    [data-testid="stMetricLabel"] p {color:#48276E;font-weight:600;}
    </style>""", unsafe_allow_html=True)
    pg = st.navigation([
        st.Page(halaman_beranda, title="Beranda", icon="🏠", default=True),
        st.Page(halaman_data, title="1 · Data & Pra-pemrosesan", icon="🧹"),
        st.Page(halaman_evaluasi, title="2 · Pemodelan & Evaluasi", icon="📈"),
        st.Page(halaman_ramalan, title="3 · Peramalan", icon="🔮"),
        st.Page(halaman_simulasi, title="4 · Simulasi Kepadatan", icon="🚆"),
        st.Page(halaman_dasbor, title="5 · Dasbor Keputusan", icon="🧭"),
        st.Page(halaman_metode, title="Metode & Asumsi", icon="📚"),
    ], position="sidebar")
    with st.sidebar:
        st.caption("Data: BPS, Jumlah Penumpang Kereta Api (baris Jabodetabek), 2023-2026. "
                   "Volume ramalan dan hasil simulasi bersifat perkiraan dengan asumsi yang dinyatakan terbuka.")
    pg.run()


# streamlit run app.py menjalankan berkas ini sebagai __main__; modul juga aman diimpor oleh uji otomatis
if __name__ == "__main__":
    utama()
