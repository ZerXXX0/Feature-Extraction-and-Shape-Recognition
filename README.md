# Tugas 1 — Ekstraksi Fitur Geometri dan Pengenalan Pola (Shape Recognition)

Program deteksi, klasifikasi, dan penghitungan bentuk geometri dasar 2D (`lingkaran`, `segitiga`, `kotak`, `bintang`, `segilima`) dari citra biner menggunakan pendekatan pengolahan citra klasik (ekstraksi kontur dan deskriptor geometri, tanpa Machine Learning / Deep Learning).

## Instalasi

```bash
pip install -r requirements.txt
```

## Cara Menjalankan

Deteksi satu citra dengan format output standar pada terminal:

```bash
python shape_recognition.py dataset/test1_dasar.png
```

Contoh keluaran:

```text
Hasil Deteksi Bentuk: lingkaran=1; segitiga=3; kotak=2; bintang=1; segilima=0
```

Menjalankan pada seluruh folder dataset, menampilkan detail fitur tiap objek (`-v`), dan menyimpan gambar overlay berlabel (`-o`):

```bash
python shape_recognition.py dataset -o output_preview -v
```

Menjalankan pengujian otomatis terhadap ground truth dataset:

```bash
python test_shape_recognition.py
```

## Antarmuka Interaktif (Streamlit)

Jalankan aplikasi web interaktif untuk menggambar bentuk langsung di kanvas atau mengunggah gambar uji:

```bash
streamlit run app.py
```

