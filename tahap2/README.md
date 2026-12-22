# Tahap 2 — Deteksi Objek Dunia Nyata (Real-World Object Detection)

Program untuk mendeteksi, mengklasifikasikan, dan menghitung objek nyata dari foto kamera. Klasifikasi memakai aturan (rule-based) dari fitur morfologi dan geometri, tanpa Machine Learning atau Deep Learning.

## Struktur Program

| File | Langkah | Fungsi |
|---|---|---|
| `pra_proses.py` | 1. Pra-pemrosesan & segmentasi | `baca_citra`, `perkecil_citra`, `haluskan`, `perkirakan_latar`, `hapus_latar`, `gabung_selisih_visual`, `ubah_ke_biner` |
| `morfologi.py` | 2. Operasi morfologi biner | `opening`, `closing` |
| `fitur.py` | 3. Ekstraksi fitur | `cari_kontur`, `cari_lubang`, `hitung_eksentrisitas`, `hitung_momen_hu`, `hitung_momen_warna`, `hitung_fitur` |
| `klasifikasi.py` | 4. Klasifikasi | `tentukan_objek` |
| `visualisasi.py` | Label hasil & gambar tiap tahap | `gambar_label`, `simpan_tahapan` |
| `main.py` | Program utama | `proses_citra`, `deteksi_objek`, `hitung_jumlah`, `format_hasil` |
| `kalibrasi.py` | Profil fitur tiap kelas | `kumpulkan_fitur_kelas`, `cetak_profil` |
| `uji.py` | Pengujian terhadap kunci jawaban | `periksa_gambar`, `tambah_rekap_kelas`, `cetak_rekap_kelas` |

## Fitur yang Dihitung

| Kelompok | Fitur |
|---|---|
| Geometri | jumlah sudut, rasio aspek, extent, kebulatan (circularity), soliditas, eksentrisitas |
| Topologi | jumlah lubang, bilangan Euler |
| Momen bentuk | Hu Moments 1–7 (skala log) |
| Momen warna (HSV) | rata-rata, simpangan baku, dan kemiringan (skewness) untuk hue, saturasi, kecerahan |

## Struktur Dataset

```text
dataset/
├── kalibrasi/
│   ├── <nama_kelas_1>/   (3 foto, masing-masing 1 objek)
│   ├── ...
│   └── <nama_kelas_5>/
└── testing/
    ├── <foto uji>.jpg    (2 foto per kelas, boleh berisi beberapa objek)
    └── ground_truth.json
```

Folder `testing` saat ini berisi 10 foto satu objek (`<kelas>_test_<n>.jpg`) dan 3 foto multi-objek (`multi_test_1.jpg` sampai `multi_test_3.jpg`). Setiap foto multi-objek berisi penggaris, kotak lead refill, dan pensil, dengan kunci `{"ruler": 1, "lead_refill": 1, "pencil": 1}`.

Hasil `python uji.py` pada 13 foto: 15 dari 19 objek benar (78,9%). Foto satu objek 10/10 benar. Pada foto multi-objek, penggaris tidak terdeteksi di ketiganya (objek besar, miring, atau terpotong tepi foto) dan pensil gagal di `multi_test_1`.

Isi `ground_truth.json` adalah jumlah objek tiap kelas di setiap foto uji:

```json
{
  "uji_1.jpg": {"nama_kelas_1": 2, "nama_kelas_3": 1}
}
```

## Instalasi

Semua perintah dijalankan dari dalam folder `tahap2`:

```bash
cd tahap2
pip install -r requirements.txt
```

## Cara Menjalankan

Menampilkan profil fitur tiap kelas dari foto kalibrasi:

```bash
python kalibrasi.py
```

Deteksi satu foto:

```bash
python main.py dataset/testing/uji_1.jpg
```

Deteksi semua foto, simpan gambar hasil (`-o`), simpan gambar setiap tahap (`-t`), dan tampilkan tabel fitur (`-v`):

```bash
python main.py dataset/testing -o output -t tahapan -v
```

Menguji hasil deteksi terhadap kunci jawaban:

```bash
python uji.py
```
