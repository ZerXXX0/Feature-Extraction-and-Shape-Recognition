# Demo Streamlit — Tahap 1 & Tahap 2

Aplikasi Streamlit terpadu untuk mendemokan kedua tahap proyek secara langsung tanpa menduplikasi kode algoritma ataupun dataset. Aplikasi ini mengimpor modul langsung dari `../tahap1/` dan `../tahap2/` secara terisolasi.

## Fitur Demo

- **Tahap 1 (Bentuk Geometri 2D):** pilih citra dataset uji, unggah gambar biner, atau **gambar sendiri** langsung di kanvas interaktif (mode *Isi Otomatis*, *Kuas*, *Poligon*, *Penghapus*, *Undo*, *Bersihkan*), atur ambang biner (`threshold`), lihat citra asli → biner → hasil deteksi, tabel fitur, dan aturan klasifikasi.
- **Tahap 2 (Objek Dunia Nyata):** pilih foto `testing` (13 foto, termasuk 3 foto multi-objek), `kalibrasi` (15 foto), atau unggah foto sendiri; atur parameter pipeline secara langsung (`FAKTOR_AMBANG_KROMA`, `AMBANG_KROMA_MIN`, kernel morfologi, luas minimum); toggle perbandingan dengan metode lama (`max-BGR + Otsu + RETR_CCOMP`); visualisasi 8 tahapan pipeline; tabel fitur utama + momen Hu/warna HSV; serta tombol evaluasi seluruh dataset testing.

- **Panduan (Cara Kerja Program):** penjelasan langkah demi langkah untuk yang belum pernah belajar pengolahan citra, dalam 10 tab: alur besar, piksel, blur Gaussian, tebakan meja kosong (median), warna Lab, morfologi, kontur dan sudut, fitur bentuk (extent, kebulatan, soliditas, rasio aspek), warna HSV, dan aturan klasifikasi. Semua gambar dan angka dihitung langsung dari kode `tahap1/` dan `tahap2/`; ada slider (ukuran blur, jendela median, kernel morfologi, ε sudut), pemilih foto contoh di sidebar, tabel "mengapa objek ini dikenali atau tidak" per kelas, dan tombol percobaan yang menjalankan 13 foto uji dengan satu parameter diubah.

## Instalasi

```bash
cd demo
pip install -r requirements.txt
```

## Cara Menjalankan

```bash
cd demo
streamlit run app.py
```

Atau dari folder root proyek:

```bash
streamlit run demo/app.py
```
