# Tugas 1 — Ekstraksi Fitur Geometri dan Pengenalan Pola (Shape Recognition)

Program untuk mendeteksi, mengklasifikasikan, dan menghitung bentuk geometri 2D (`lingkaran`, `segitiga`, `kotak`, `bintang`, `segilima`) dari citra biner. Program memakai pengolahan citra klasik, yaitu analisis kontur dan fitur geometri, tanpa Machine Learning atau Deep Learning.

## Struktur Program

| File | Langkah | Fungsi |
|---|---|---|
| `pra_proses.py` | 1. Pra-pemrosesan | `baca_citra`, `ubah_ke_biner` |
| `fitur.py` | 2. Ekstraksi fitur | `cari_kontur`, `hitung_fitur` |
| `klasifikasi.py` | 3. Klasifikasi | `tentukan_bentuk` |
| `visualisasi.py` | 4. Overlay label | `gambar_label` |
| `main.py` | Program utama | `deteksi_bentuk`, `hitung_jumlah`, `format_hasil` |
| `buat_dataset.py` | Membuat dataset uji | `gambar_1_dasar` … `gambar_6_kasus_sulit`, `simpan_dataset` |
| `uji.py` | Pengujian terhadap kunci jawaban | `bandingkan` |

## Instalasi

```bash
pip install -r requirements.txt
```

## Cara Menjalankan

Deteksi satu citra:

```bash
python main.py dataset/test1_dasar.png
```

Contoh keluaran:

```text
Hasil Deteksi Bentuk: lingkaran=1; segitiga=3; kotak=2; bintang=1; segilima=0
```

Deteksi semua citra di folder, simpan gambar overlay (`-o`), dan tampilkan tabel fitur tiap objek (`-v`):

```bash
python main.py dataset -o output_preview -v
```

Membuat ulang dataset uji beserta `ground_truth.json`:

```bash
python buat_dataset.py
```

Menguji hasil deteksi terhadap kunci jawaban:

```bash
python uji.py
```

## Aplikasi Presentasi (Streamlit)

Menampilkan tiap langkah (citra asli, citra biner, hasil deteksi, tabel fitur) untuk gambar dataset atau gambar unggahan:

```bash
streamlit run app.py
```
