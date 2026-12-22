# Prediksi volume dan simulasi kepadatan KRL Jabodetabek

Aplikasi Streamlit Kelompok 3 · Data Science DS-3 · Universitas AMIKOM Yogyakarta.

Aplikasi membandingkan delapan model peramalan volume bulanan dan empat strategi pengelolaan kepadatan di koridor Bogor–Manggarai. Sumber volume bulanan tersedia di [catatan data BPS](data/raw/SUMBER_DATA.md). Jumlah penumpang per gerbong, kedatangan saat jam sibuk dan waktu tunggu merupakan keluaran simulasi berdasarkan asumsi yang dijelaskan di aplikasi.

## Hasil penelitian

Regresi Tren-Musiman memberi galat terkecil di antara delapan model. Kami menguji ramalan **satu bulan ke depan** dengan memperbarui data latih setiap bulan.

| Periode penilaian | MAE (juta perjalanan) | MAPE | Cara membaca |
| --- | ---: | ---: | --- |
| Januari 2025–Oktober 2026 | 0,899 | 3,08% | Perbandingan delapan model pada 22 bulan yang sama |
| Mei–Oktober 2026 | 1,179 | 3,87% | Pemeriksaan retrospektif setelah memilih jenis model pada 16 bulan pertama |

Kedua periode bertumpang tindih. Pada enam bulan terakhir, model Naive menghasilkan MAE 1,605 juta dan MAPE 5,21%. Lihat [hasil per model](results/evaluasi_uji_bergulir_diperluas.csv), [seleksi 16 bulan](results/seleksi_16_bulan.csv) dan [uji enam bulan](results/uji_akhir_6_bulan.csv).

Ramalan November 2026 sebesar **32,30 juta perjalanan** menghasilkan perkiraan 37.469 penumpang naik pada satu pagi hari kerja berdasarkan asumsi koridor. Penumpang naik di lima zona dan seluruh penumpang yang tersisa turun di Manggarai.

![Perbandingan paparan sesak untuk empat skenario](results/gambar/pjj_sesak.png)

Pada 200 replikasi berpasangan, gabungan panduan posisi gerbong dan pengaturan selang antarkereta menurunkan paparan sesak dari 351.749 menjadi 162.519 penumpang-menit (**53,80%**). Rata-rata persentil ke-95 waktu tunggu turun dari 9,30 menjadi 4,79 menit. Dalam [uji terpisah](results/sensitivitas_permintaan.csv) dengan 40 pasangan tiap tingkat, penurunan mencapai 53,66% pada permintaan dasar dan 31,89% saat permintaan naik 10%. Hasil ini bergantung pada asumsi simulasi dan perlu diuji di lapangan.

## Laporan dan presentasi Kelompok 3

| Materi | Berkas |
| --- | --- |
| Laporan proyek sesuai template PJJ, versi publik | [PDF](docs/kelompok-3/Laporan-KRL.pdf) atau [Word](docs/kelompok-3/Laporan-KRL.docx) |
| Presentasi 11 slide dengan catatan pembicara | [PowerPoint](docs/kelompok-3/Presentasi-KRL.pptx) |
| Naskah per slide dengan pembagian untuk empat pembicara | [PDF](docs/kelompok-3/Naskah-Presentasi-KRL.pdf) atau [Word](docs/kelompok-3/Naskah-Presentasi-KRL.docx) |
| Video demonstrasi dengan narasi bahasa Indonesia, 2 menit 1 detik | [Google Drive](https://drive.google.com/file/d/1Weo16fW4DYamUaeINvCO7aky5yi0gsUS/view) atau [MP4](docs/kelompok-3/Demo-KRL.mp4) |

Riza menjelaskan masalah dan alur (slide 1–3), Robil menjelaskan model dan algoritma (4–6), Figo menjelaskan simulasi (7–8), lalu Hendrik menyampaikan hasil dan rekomendasi (9–11).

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
5. Dasbor Keputusan merangkum [800 baris hasil eksperimen](results/simulasi_per_replikasi.csv) pada pengaturan awal. Ubah satu parameter dan tekan **Jalankan simulasi** untuk menghitung skenario baru. Rekomendasi hanya diberikan bila paparan sesak turun tanpa menambah P95 waktu tunggu atau jumlah penumpang tertinggal.

## Mengulang penelitian

Petunjuk lengkap ada di [panduan reproduksi](REVISI_PJJ.md). Pengujian lokal meliputi [31 kasus](results/uji_fungsional.csv), yaitu 14 pengujian antarmuka serta 17 pengujian fungsi inti dan metode. Seluruhnya lulus.

```sh
python -m pip install -r requirements-pjj.txt
python -m pytest tests -q
python scripts/jalankan_eksperimen.py --replikasi 200 --benih 2026 --kepatuhan 0.6
python scripts/sensitivitas.py
python scripts/grafik_pjj.py
```

Lihat [ringkasan simulasi](results/simulasi_ringkasan.csv), [prediksi per bulan](results/prediksi_uji_bergulir.csv) dan [interval bootstrap perubahan paparan](results/ringkasan_hasil.json).
