# KRL Jabodetabek, revisi PJJ
Ekstrak ZIP dan jalankan dari direktori yang memuat app.py. Pakai Python 3.12 dalam lingkungan virtual.
```
python -m pip install -r requirements-pjj.txt
python -m pytest tests -q
python scripts/jalankan_eksperimen.py --replikasi 200 --benih 2026 --kepatuhan 0.6
python scripts/sensitivitas.py
python scripts/grafik_pjj.py
python -m streamlit run app.py
```
Dasbor Keputusan merangkum 800 baris arsip simulasi untuk pengaturan utama. Setiap perubahan parameter memicu perhitungan baru setelah tombol Jalankan simulasi ditekan. Tabel 2 menggunakan 200 replikasi, benih 2026, permintaan 1,00, ambang 0,85, selang 5 menit, 10 gerbong, kapasitas 142 dan kepatuhan 60%. Tab Simulasi Kepadatan memakai bulan historis terakhir.

## Jejak analisis
- data/raw memuat dua format arsip BPS. Tidak diperlukan akses jaringan saat perhitungan.
- results/uji_fungsional.csv mencatat hasil 31 pengujian saat revisi. Perintah pytest menjalankan ulang uji secara terpisah.
- Tabel 1 dan Gambar 2 memakai evaluasi_uji_bergulir_diperluas.csv dan prediksi_uji_bergulir.csv. Pemilihan retrospektif terpisah memakai seleksi_16_bulan.csv serta uji_akhir_6_bulan.csv.
- Tabel 2 dan Gambar 3 memakai simulasi_ringkasan.csv. Setiap skor berpasangan dapat diperiksa dari simulasi_per_replikasi.csv. Interval bootstrap tercatat pada ringkasan_hasil.json.
- Tabel 3 memakai sensitivitas_permintaan.csv untuk 40 pasangan tiap tingkat. Gunakan 200 pasangan untuk reproduksi utama.
- Simulasi memakai lima zona asal dan terminal khusus turun. Koefisien, pangsa perjalanan dan jadwal sintetis perlu diuji dengan data lapangan. Pada pengaturan utama, penumpang-menit sesak berkurang 53,80%.
- Arsip ini hanya memuat materi reproduksi revisi PJJ. Sumber artikel dan materi presentasi versi awal tidak disertakan.
