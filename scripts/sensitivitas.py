"""Cek sensitivitas berpasangan terhadap skala permintaan. Jalankan setelah eksperimen utama."""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from krl_ds.scenarios import jalankan_skenario
from krl_ds.simulation import ParameterKoridor

def main():
    hasil = ROOT / "results"
    data = pd.read_csv(hasil / "ramalan_6_bulan.csv").iloc[0]
    baris = []
    for skala in (0.90, 1., 1.10):
        p = ParameterKoridor(float(data.ramalan), hari_dalam_bulan=pd.Timestamp(data.bulan).days_in_month,
                             multak_sql=skala)
        panjang, ring, _ = jalankan_skenario(p, kepatuhan=.60, replikasi=40, benih_dasar=2026,
                                              nama_skenario=["Kondisi awal", "Kombinasi"])
        awal, gab = ring.iloc[0], ring.iloc[1]
        baris.append(dict(pengali=skala, n=40, awal=awal.penumpang_menit_sesak, kombinasi=gab.penumpang_menit_sesak,
                          turun_persen=100*(1-gab.penumpang_menit_sesak/awal.penumpang_menit_sesak),
                          p95_awal=awal.p95_tunggu, p95_gab=gab.p95_tunggu,
                          tertinggal_awal=awal.orang_tertinggal, tertinggal_gab=gab.orang_tertinggal))
    df = pd.DataFrame(baris)
    df.to_csv(hasil / "sensitivitas_permintaan.csv", index=False)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
