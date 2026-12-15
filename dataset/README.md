# MotoValue AI — Dataset Sepeda Motor Bekas

Dataset ini disiapkan untuk mendukung penelitian **estimasi harga sepeda motor bekas menggunakan Random Forest Regression**.

## Ringkasan
- Jumlah baris kandidat: 499
- Merek: Honda dan Yamaha
- Model: BeAT, Scoopy, Vario 125, Vario 160, Aerox, Mio M3, dan NMAX
- Target prediksi: `harga_rp`
- Format: CSV (UTF-8)

## Komposisi model
| Merek | Model | Jumlah |
|---|---|---:|
| Honda | BeAT | 104 |
| Honda | Scoopy | 101 |
| Honda | Vario 125 | 72 |
| Honda | Vario 160 | 45 |
| Yamaha | Aerox | 75 |
| Yamaha | Mio M3 | 39 |
| Yamaha | NMAX | 63 |

## Struktur kolom
- `merek`, `model`: identitas motor
- `tahun`: tahun kendaraan
- `cc`: kapasitas mesin dalam cc
- `kilometer`: nilai gabungan yang dipakai sebagai kandidat fitur; nilai bisa asli atau estimasi
- `kilometer_asli`: kilometer yang tercantum pada data sumber; kosong jika tidak tersedia
- `kilometer_estimasi`: estimasi kasar untuk baris tanpa kilometer asli
- `status_kilometer`: penanda asal nilai kilometer
- `transmisi`: jenis transmisi
- `harga_rp`: harga kandidat dalam rupiah (target)
- `lokasi`: lokasi umum yang tercantum pada hasil sumber
- `tanggal_pencatatan`: tanggal pencatatan
- `status_verifikasi`: status verifikasi sumber/harga
- `batch_asal`: kelompok pencatatan

## Peringatan kualitas data
Dataset ini adalah **kumpulan kandidat**, bukan 499 transaksi penjualan terverifikasi.
- Hanya 35 baris memiliki kilometer asli; 464 nilai kilometer merupakan estimasi kasar.
- Banyak sumber awal berupa halaman pencarian/kategori, bukan tautan iklan individual.
- Harga tunai, kondisi kendaraan, dan rincian iklan belum semuanya diverifikasi.
- Baris dengan kombinasi merek, model, tahun, dan harga yang sama perlu ditinjau; kombinasi sama tidak otomatis berarti iklan yang sama.
- Jangan menyebut hasil model sebagai akurasi pasar tanpa validasi pada data iklan/transaksi yang terverifikasi.

## Rekomendasi penggunaan penelitian
1. Audit dan verifikasi harga serta sumber setiap baris.
2. Bandingkan model Random Forest tanpa fitur kilometer dengan model yang menggunakan kilometer estimasi.
3. Pisahkan data train/test sebelum fitting preprocessing atau imputasi yang dipelajari dari data.
4. Laporkan MAE, RMSE, dan R² pada data uji.
5. Dokumentasikan bahwa kilometer estimasi merupakan data sintetis/hasil estimasi, bukan observasi.

## Lisensi dan penggunaan
Lisensi belum ditetapkan. Sebelum repositori dibuat publik, pastikan penggunaan ulang data dan metadata sesuai ketentuan platform sumber. Jangan menambahkan nama, nomor telepon, akun, atau informasi pribadi penjual. Jika belum memiliki izin yang diperlukan, gunakan repositori privat atau publikasikan versi agregat/yang sudah dianonimkan.

## Sitasi
Jika menggunakan dataset ini, cantumkan:
> MotoValue AI. (2026). MotoValue Used Motorcycle Candidate Dataset (Version 1.0). GitHub repository.

Ganti URL repositori dan tanggal versi setelah publikasi.
