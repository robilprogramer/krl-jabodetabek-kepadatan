# -*- coding: utf-8 -*-
"""Grafik Plotly untuk aplikasi. Setiap fungsi mengembalikan objek ``go.Figure`` siap tampil."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

UNG = "#48276E"          # ungu Amikom
ABU = "#626775"
BIRU = "#1F77B4"
HIJAU = "#2E7D32"
MERAH = "#B3261E"
AMBER = "#9C5700"
PALET_SKENARIO = {"Kondisi awal": ABU, "Panduan posisi gerbong": BIRU,
                  "Pemerataan headway": HIJAU, "Kombinasi": UNG}
LABEL_METRIK = {
    "penumpang_menit_sesak": "Penumpang-menit sesak",
    "p95_tunggu": "P95 waktu tunggu (menit)",
    "rata_tunggu": "Rata-rata waktu tunggu (menit)",
    "orang_tertinggal": "Penumpang tertinggal (orang)",
    "pct_tertinggal": "Penumpang tertinggal (%)",
    "lf_gerbong_maks": "Load factor gerbong maksimum",
    "ketidakmerataan": "Ketidakmerataan muatan (delta)",
}


def _rapikan(fig, tinggi=380, legenda=True, judul=None):
    if judul:      # judul di atas, legenda dipindah ke bawah agar tidak bertumpuk
        legenda_dict = dict(orientation="h", yanchor="top", y=-0.2, x=0) if legenda else None
        margin = dict(l=70, r=20, t=44, b=64)
    else:
        legenda_dict = dict(orientation="h", yanchor="bottom", y=1.02, x=0) if legenda else None
        margin = dict(l=70, r=20, t=24, b=30)
    fig.update_layout(template="plotly_white", height=tinggi, margin=margin,
                      title=dict(text=judul, x=0, xanchor="left", font=dict(size=15, color="#22343C")) if judul else None,
                      font=dict(family="Arial", size=13, color="#22343C"),
                      legend=legenda_dict, hovermode="x unified")
    return fig


def garis_volume(df: pd.DataFrame, ramalan: pd.DataFrame | None = None, label_ramalan=None) -> go.Figure:
    """Volume bulanan aktual (dan ramalan dengan selang, bila ada) dalam juta perjalanan."""
    fig = go.Figure()
    y = df["jumlah_penumpang"] / 1e6
    fig.add_trace(go.Scatter(x=df.index, y=y, mode="lines+markers", name="Aktual (BPS)",
                             line=dict(color=UNG, width=3), marker=dict(size=7)))
    pencilan = df[df["pencilan"]]
    if not pencilan.empty:
        fig.add_trace(go.Scatter(x=pencilan.index, y=pencilan["jumlah_penumpang"] / 1e6, mode="markers",
                                 name="Pencilan", marker=dict(size=13, color=MERAH, symbol="x", line=dict(width=2))))
    if ramalan is not None and not ramalan.empty:
        x = list(pd.to_datetime(ramalan["bulan"]))
        atas = list(ramalan.filter(like="atas_").iloc[:, -1] / 1e6)
        bawah = list(ramalan.filter(like="bawah_").iloc[:, -1] / 1e6)
        fig.add_trace(go.Scatter(x=[df.index[-1]] + x, y=[float(y.iloc[-1])] + list(ramalan["ramalan"] / 1e6),
                                 mode="lines+markers", name=label_ramalan or "Ramalan",
                                 line=dict(color=BIRU, width=3, dash="dash"), marker=dict(size=7)))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=atas + bawah[::-1], mode="lines",
                                 fill="toself", fillcolor="rgba(31,119,180,0.15)", line=dict(width=0),
                                 name="Selang ketidakpastian", hoverinfo="skip"))
    fig.update_yaxes(title="Juta penumpang per bulan")
    fig.update_xaxes(title=None)
    return _rapikan(fig, 420)


def batang_musiman(indeks: dict, bulan: list[str]) -> go.Figure:
    fig = go.Figure(go.Bar(x=bulan, y=[indeks.get(i + 1, np.nan) for i in range(12)],
                           marker_color=[MERAH if indeks.get(i + 1, 1) > 1.04 else (BIRU if indeks.get(i + 1, 1) < 0.96 else ABU)
                                         for i in range(12)], text=[f"{indeks.get(i + 1, float('nan')):.3f}" for i in range(12)],
                           textposition="outside"))
    fig.add_hline(y=1.0, line_color=ABU, line_dash="dot")
    fig.update_yaxes(title="Indeks (1,000 = rata-rata)", range=[0.85, 1.12])
    return _rapikan(fig, 340, legenda=False, judul="Indeks musiman bulanan (rasio terhadap rata-rata bergerak 12 bulan)")


def batang_pertumbuhan(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["yoy_persen"])
    fig = go.Figure(go.Bar(x=d.index, y=d["yoy_persen"], marker_color=[HIJAU if v >= 0 else MERAH for v in d["yoy_persen"]]))
    fig.update_yaxes(title="Pertumbuhan tahun-ke-tahun (%)")
    return _rapikan(fig, 320, legenda=False, judul="Pertumbuhan dibanding bulan yang sama tahun sebelumnya")


def batang_mae(tabel: pd.DataFrame) -> go.Figure:
    t = tabel.iloc[::-1]
    fig = go.Figure(go.Bar(x=t["MAE"], y=t["model"], orientation="h",
                           marker_color=[UNG if p == 1 else ABU for p in t["peringkat"]],
                           text=[f"{v:.3f}".replace(".", ",") for v in t["MAE"]], textposition="outside"))
    fig.update_xaxes(title="MAE (juta perjalanan)", range=[0, 1.25 * t["MAE"].max()])
    return _rapikan(fig, max(300, 40 * len(tabel)), legenda=False, judul="Galat uji bergulir: makin kecil makin baik")


def aktual_vs_prediksi(hasil: pd.DataFrame, indeks_bulan, model_pilihan: list[str]) -> go.Figure:
    fig = go.Figure()
    akt = hasil[hasil["model"] == hasil["model"].iloc[0]].sort_values("indeks_target")
    x = [indeks_bulan[i] for i in akt["indeks_target"]]
    fig.add_trace(go.Scatter(x=x, y=akt["aktual"] / 1e6, mode="lines+markers", name="Aktual",
                             line=dict(color="#22343C", width=3), marker=dict(size=8)))
    warna = [BIRU, HIJAU, AMBER, MERAH, "#7B1FA2", "#00838F", "#C2185B", "#5D4037"]
    for k, m in enumerate(model_pilihan):
        bagian = hasil[hasil["model"] == m].sort_values("indeks_target")
        if bagian.empty:
            continue
        fig.add_trace(go.Scatter(x=[indeks_bulan[i] for i in bagian["indeks_target"]], y=bagian["prediksi"] / 1e6,
                                 mode="lines", name=m, line=dict(width=2, dash="dash", color=warna[k % len(warna)])))
    fig.update_yaxes(title="Juta penumpang")
    return _rapikan(fig, 430, judul="Aktual vs ramalan satu langkah pada bulan uji")


def _fmt(v, desimal=1):
    """Angka gaya Indonesia di atas batang: 261681.0 -> '261,7 ribu', 22.1 -> '22,1'."""
    teks = f"{v / 1000 if abs(v) >= 10000 else v:,.{desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return teks + (" ribu" if abs(v) >= 10000 else "")


def pembanding_skenario(ringkasan: pd.DataFrame, metrik: str, judul: str | None = None) -> go.Figure:
    r = ringkasan
    # nilai ditulis di dalam batang bila batangnya tinggi (agar tidak bertumpuk dengan garis interval)
    dalam = [v >= 0.3 * float(r[metrik].max()) for v in r[metrik]]
    fig = go.Figure(go.Bar(x=r["skenario"], y=r[metrik], marker_color=[PALET_SKENARIO.get(s, ABU) for s in r["skenario"]],
                           text=[_fmt(v) for v in r[metrik]], textposition=["inside" if d else "outside" for d in dalam],
                           insidetextfont=dict(color="white"), outsidetextfont=dict(color="#22343C"), cliponaxis=False,
                           error_y=dict(type="data", array=list(r[metrik + "_ci"]), color="#22343C", thickness=1.5, width=4)))
    fig.update_xaxes(tickmode="array", tickvals=list(r["skenario"]), ticktext=[str(s).replace(" ", "<br>") for s in r["skenario"]])
    fig.update_yaxes(title=LABEL_METRIK.get(metrik, metrik))
    return _rapikan(fig, 380, legenda=False, judul=judul)


def profil_beban(stasiun: list[str], rata: list[float], maks: list[float], kapasitas: float) -> go.Figure:
    segmen = [f"{stasiun[i]} →<br>{stasiun[i + 1]}" for i in range(len(stasiun) - 1)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=segmen, y=rata, name="Rata-rata kereta", marker_color=BIRU))
    fig.add_trace(go.Bar(x=segmen, y=maks, name="Kereta tersibuk", marker_color=UNG))
    fig.add_hline(y=kapasitas, line_color=MERAH, line_dash="dash", annotation_text="Kapasitas kereta", annotation_position="top left")
    fig.update_yaxes(title="Penumpang di dalam kereta")
    fig.update_xaxes(tickangle=0, tickfont=dict(size=11))
    return _rapikan(fig, 400, judul="Muatan kereta di setiap segmen (seluruh kereta dalam simulasi)")


def antrean_waktu(antrean: list[tuple], stasiun: list[str], akhir: float = 180.0) -> go.Figure:
    a = pd.DataFrame(antrean, columns=["menit", "stasiun", "antrean", "beban"])
    a = a[(a["menit"] >= 0) & (a["menit"] <= akhir)]
    fig = go.Figure()
    warna = [UNG, BIRU, HIJAU, AMBER, MERAH, "#00838F", "#5D4037", "#7B1FA2"]
    for s in sorted(a["stasiun"].unique()):
        bagian = a[a["stasiun"] == s]
        fig.add_trace(go.Scatter(x=bagian["menit"], y=bagian["antrean"], mode="lines+markers", name=stasiun[int(s)],
                                 line=dict(width=2, color=warna[int(s) % len(warna)]), marker=dict(size=5)))
    ticks = list(range(0, int(akhir) + 1, 30))
    fig.update_xaxes(tickvals=ticks, ticktext=[f"{6 + t // 60:02d}.{t % 60:02d}" for t in ticks], title="Waktu (jendela puncak 06.00-09.00)")
    fig.update_yaxes(title="Penumpang menunggu saat kereta tiba")
    return _rapikan(fig, 400, judul="Antrean di peron ketika kereta tiba (satu replikasi)")


def histogram_tunggu(tunggu: np.ndarray, p95: float) -> go.Figure:
    fig = go.Figure(go.Histogram(x=tunggu, xbins=dict(start=0, end=max(30, float(np.ceil(p95)) + 5), size=1),
                                 marker_color=BIRU))
    fig.add_vline(x=p95, line_color=MERAH, annotation_text=f"P95 = {p95:.1f} menit", annotation_position="top right")
    fig.update_xaxes(title="Waktu tunggu (menit)")
    fig.update_yaxes(title="Jumlah penumpang")
    return _rapikan(fig, 340, legenda=False, judul="Sebaran waktu tunggu penumpang (satu replikasi)")


def persentase_perubahan(selisih: pd.DataFrame, metrik: list[str]) -> go.Figure:
    fig = go.Figure()
    warna = [ABU, BIRU, HIJAU, UNG]
    for k, m in enumerate(metrik):
        fig.add_trace(go.Bar(x=selisih["skenario"], y=selisih[m], name=LABEL_METRIK.get(m, m),
                             marker_color=warna[k % len(warna)], text=[f"{v:+.1f}%" if np.isfinite(v) else "" for v in selisih[m]], textposition="outside"))
    fig.add_hline(y=0, line_color="#22343C")
    fig.update_yaxes(title="Perubahan dibanding kondisi awal (%)")
    return _rapikan(fig, 400, judul="Perubahan metrik terhadap kondisi awal (negatif = membaik)")
