# Prediksi volume dan simulasi kepadatan KRL Jabodetabek

Aplikasi Streamlit Kelompok 3 · Data Science DS-3 · Universitas AMIKOM Yogyakarta.

Aplikasi membandingkan delapan model peramalan volume bulanan dan empat strategi pengelolaan kepadatan di koridor Bogor–Manggarai. Sumber volume bulanan tersedia di [catatan data BPS](data/raw/SUMBER_DATA.md). Jumlah penumpang per gerbong, kedatangan saat jam sibuk dan waktu tunggu merupakan keluaran simulasi berdasarkan asumsi yang dijelaskan di aplikasi.

## Laporan dan presentasi Kelompok 3

| Materi | Berkas |
| --- | --- |
| Laporan proyek, evaluasi delapan model dan hasil pengujian | [PDF](docs/kelompok-3/Laporan-KRL.pdf) atau [Word](docs/kelompok-3/Laporan-KRL.docx) |
| Presentasi 11 slide dengan catatan pembicara | [PowerPoint](docs/kelompok-3/Presentasi-KRL.pptx) |
| Naskah per slide dengan pembagian untuk empat pembicara | [PDF](docs/kelompok-3/Naskah-Presentasi-KRL.pdf) atau [Word](docs/kelompok-3/Naskah-Presentasi-KRL.docx) |

[Buka aplikasi Streamlit](https://krl-jabodetabek-kelompok3.streamlit.app/) atau [tonton video demonstrasi](https://drive.google.com/file/d/1Weo16fW4DYamUaeINvCO7aky5yi0gsUS/view).

## Menjalankan aplikasi

Gunakan Python 3.12 dari direktori utama repositori.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Untuk Streamlit Community Cloud, pilih cabang `main`, berkas `app.py` dan Python 3.12. Aplikasi tidak membutuhkan kunci API.

## Mencoba fitur

1. Periksa kelengkapan 46 bulan data pada halaman Data & Pra-pemrosesan, lalu unduh CSV.
2. Pilih periode evaluasi dan model. Periode diperluas menggunakan 24 bulan pertama sebagai data latih awal. Model dilatih ulang untuk memprediksi satu bulan berikutnya selama 22 bulan.
3. Ubah horizon peramalan antara 1 dan 12 bulan. Unduh nilai prediksi dan intervalnya.
4. Pada Simulasi Kepadatan, ubah kepatuhan terhadap panduan posisi gerbong, lalu jalankan empat skenario berbasis volume bulan terakhir.
5. Pada Dasbor Keputusan, gunakan 200 replikasi, benih 2026 dan kepatuhan 60% untuk mengulangi eksperimen dengan ramalan bulan pertama dari model terbaik. Rekomendasi harus mengurangi penumpang-menit sesak tanpa menambah P95 waktu tunggu atau jumlah penumpang tertinggal.

## Pengujian

```sh
python -m pip install pytest
python -m pytest -q
```

Uji bergulir Januari 2025 hingga Oktober 2026 menghasilkan MAE 0,899 juta perjalanan, RMSE 1,141 juta perjalanan dan MAPE 3,08% untuk Regresi Tren-Musiman. Hasil ini mengukur ramalan satu bulan ke depan. Dampak strategi operasi masih perlu divalidasi dengan pengamatan lapangan.
