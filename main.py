# =============================================================================
# main.py - PROGRAM UTAMA
# Menjalankan semua langkah (pra-proses -> fitur -> klasifikasi) pada satu gambar
# atau satu folder gambar, lalu mencetak jumlah tiap bentuk dengan format standar:
#     Hasil Deteksi Bentuk: lingkaran=1; segitiga=3; kotak=2; bintang=1; segilima=0
#
# Cara pakai:
#     python main.py dataset/test1_dasar.png          # satu gambar
#     python main.py dataset                          # semua gambar di folder
#     python main.py dataset -o output_preview -v     # simpan overlay + tampilkan tabel fitur
# =============================================================================

import argparse
import os

import cv2

from fitur import cari_kontur, hitung_fitur
from klasifikasi import KELAS_BENTUK, tentukan_bentuk
from pra_proses import baca_citra, ubah_ke_biner
from visualisasi import gambar_label

# Ekstensi file yang dianggap gambar saat input berupa folder.
EKSTENSI_CITRA = (".png", ".jpg", ".jpeg", ".bmp")


# Menjalankan seluruh langkah deteksi pada satu gambar.
# Mengembalikan citra asli dan daftar objek; setiap objek berisi kontur, fitur, dan bentuk.
def deteksi_bentuk(path):
    citra, abu = baca_citra(path)              # Langkah 1a: baca citra
    biner = ubah_ke_biner(abu)                 # Langkah 1b: citra biner
    daftar_kontur = cari_kontur(biner)         # Langkah 2a: cari kontur objek

    daftar_objek = []
    for kontur in daftar_kontur:
        fitur = hitung_fitur(kontur)           # Langkah 2b: hitung fitur bentuk
        bentuk = tentukan_bentuk(fitur)        # Langkah 3: klasifikasi
        daftar_objek.append({"kontur": kontur, "fitur": fitur, "bentuk": bentuk})
    return citra, daftar_objek


# Menghitung banyaknya objek untuk setiap kelas bentuk.
# Objek "tidak_dikenali" tidak ikut dihitung karena bukan salah satu dari 5 kelas.
def hitung_jumlah(daftar_objek):
    jumlah = {}
    for kelas in KELAS_BENTUK:                 # mulai dari 0 untuk setiap kelas
        jumlah[kelas] = 0
    for objek in daftar_objek:
        if objek["bentuk"] in jumlah:
            jumlah[objek["bentuk"]] += 1
    return jumlah


# Membuat satu baris keluaran sesuai format standar soal,
# contoh: "Hasil Deteksi Bentuk: lingkaran=1; segitiga=3; kotak=2; bintang=1; segilima=0".
def format_hasil(jumlah):
    bagian = []
    for kelas in KELAS_BENTUK:
        bagian.append(f"{kelas}={jumlah[kelas]}")
    return "Hasil Deteksi Bentuk: " + "; ".join(bagian)


# Mencetak tabel fitur tiap objek (opsi -v).
# Dipakai untuk kalibrasi ambang di klasifikasi.py dan sebagai bahan tabel laporan.
def cetak_fitur(daftar_objek):
    print(f"  {'no':>2}  {'bentuk':<14} {'luas':>7} {'sudut':>5} {'rasio':>5} {'bulat':>5} {'solid':>5}")
    for nomor, objek in enumerate(daftar_objek, start=1):
        f = objek["fitur"]
        print(f"  {nomor:>2}  {objek['bentuk']:<14} {f['luas']:>7.0f} {f['jumlah_sudut']:>5} "
              f"{f['rasio_aspek']:>5.2f} {f['kebulatan']:>5.2f} {f['soliditas']:>5.2f}")


# Menentukan daftar file yang diproses.
# Jika path adalah folder, kembalikan semua file gambar di dalamnya (urut abjad);
# jika path adalah file, kembalikan file itu saja.
def daftar_file_citra(path):
    if not os.path.isdir(path):
        return [path]
    daftar = []
    for nama in sorted(os.listdir(path)):
        if nama.lower().endswith(EKSTENSI_CITRA):
            daftar.append(os.path.join(path, nama))
    return daftar


# Titik masuk program: membaca argumen terminal, memproses setiap gambar,
# mencetak hasil, dan (jika diminta) mencetak tabel fitur serta menyimpan overlay.
def main():
    parser = argparse.ArgumentParser(description="Deteksi bentuk geometri 2D dari citra biner.")
    parser.add_argument("input", help="file gambar (.png/.jpg/.bmp) atau folder berisi gambar")
    parser.add_argument("-o", "--output", help="folder untuk menyimpan gambar overlay hasil deteksi")
    parser.add_argument("-v", "--verbose", action="store_true", help="tampilkan tabel fitur tiap objek")
    args = parser.parse_args()

    daftar_file = daftar_file_citra(args.input)
    if args.output:
        os.makedirs(args.output, exist_ok=True)         # buat folder output jika belum ada

    for path in daftar_file:
        citra, daftar_objek = deteksi_bentuk(path)
        jumlah = hitung_jumlah(daftar_objek)

        if len(daftar_file) > 1:                        # tampilkan nama file jika memproses banyak gambar
            print(f"[{os.path.basename(path)}]")
        print(format_hasil(jumlah))

        if args.verbose:
            cetak_fitur(daftar_objek)

        if args.output:                                 # simpan overlay sebagai <nama>_hasil.png
            nama_file = os.path.splitext(os.path.basename(path))[0] + "_hasil.png"
            cv2.imwrite(os.path.join(args.output, nama_file), gambar_label(citra, daftar_objek))


if __name__ == "__main__":
    main()
