# Sumber Data

| Hal | Keterangan |
| --- | --- |
| Judul tabel | Jumlah Penumpang Kereta Api (Ribu Orang) |
| Penerbit | Badan Pusat Statistik (BPS), subjek Statistik Transportasi |
| Tautan | https://www.bps.go.id/id/statistics-table/2/NzIjMg==/jumlah-penumpang-kereta-api.html |
| Deret yang dipakai | baris **Jabodetabek** (KRL Commuter Jabodetabek) |
| Satuan | ribu orang (penumpang yang berangkat, dihitung per bulan) |
| Sumber asli menurut BPS | PT Kereta Api Indonesia, PT KAI Commuter Jabodetabek, dan Dinas Perhubungan Provinsi DKI Jakarta |
| Tabel terakhir diperbarui | 1 Desember 2026 |
| Tanggal diambil | 15 Desember 2026 (dibaca langsung dari halaman tabel BPS) |
| Cakupan berkas | Januari 2023 sampai Oktober 2026 (46 bulan). November dan Desember 2026 belum terbit. |

## Berkas

- `bps_penumpang_krl_jabodetabek_bulanan.csv`: deret bulanan baris Jabodetabek, format panjang
  (`bulan` = YYYY-MM, `jumlah_ribu`, `jumlah_penumpang`).
- `bps_jumlah_penumpang_kereta_api_2023_2026_lebar.csv`: potongan tabel BPS untuk baris
  Jabodetabek, Non Jabodetabek (Jawa), dan Total (format lebar, seperti di halaman BPS).

## Catatan pemakaian

- Angka BPS adalah volume penumpang bulanan seluruh Jabodetabek (agregat). Tabel ini **tidak**
  memuat muatan per gerbong, arus per 15 menit, maupun rincian per lintas. Kebutuhan simulasi
  yang tidak tersedia dari data diisi dengan asumsi yang dinyatakan terbuka di aplikasi
  (halaman "Metode & Asumsi").
- Pengambilan ulang data dapat dilakukan dengan membuka tautan di atas, memilih tahun pada
  tombol pilihan tahun, lalu menyalin baris "Jabodetabek".
