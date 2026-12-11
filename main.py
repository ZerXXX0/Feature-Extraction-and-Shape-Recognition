import argparse
import os

import cv2

from fitur import cari_kontur, hitung_fitur
from klasifikasi import KELAS_BENTUK, tentukan_bentuk
from pra_proses import baca_citra, ubah_ke_biner
from visualisasi import gambar_label

EKSTENSI_CITRA = (".png", ".jpg", ".jpeg", ".bmp")


def deteksi_bentuk(path):
    citra, abu = baca_citra(path)
    biner = ubah_ke_biner(abu)
    daftar_kontur = cari_kontur(biner)

    daftar_objek = []
    for kontur in daftar_kontur:
        fitur = hitung_fitur(kontur)
        bentuk = tentukan_bentuk(fitur)
        daftar_objek.append({"kontur": kontur, "fitur": fitur, "bentuk": bentuk})
    return citra, daftar_objek


def hitung_jumlah(daftar_objek):
    jumlah = {}
    for kelas in KELAS_BENTUK:
        jumlah[kelas] = 0
    for objek in daftar_objek:
        if objek["bentuk"] in jumlah:
            jumlah[objek["bentuk"]] += 1
    return jumlah


def format_hasil(jumlah):
    bagian = []
    for kelas in KELAS_BENTUK:
        bagian.append(f"{kelas}={jumlah[kelas]}")
    return "Hasil Deteksi Bentuk: " + "; ".join(bagian)


def cetak_fitur(daftar_objek):
    print(f"  {'no':>2}  {'bentuk':<14} {'luas':>7} {'sudut':>5} {'rasio':>5} {'bulat':>5} {'solid':>5}")
    for nomor, objek in enumerate(daftar_objek, start=1):
        f = objek["fitur"]
        print(f"  {nomor:>2}  {objek['bentuk']:<14} {f['luas']:>7.0f} {f['jumlah_sudut']:>5} "
              f"{f['rasio_aspek']:>5.2f} {f['kebulatan']:>5.2f} {f['soliditas']:>5.2f}")


def daftar_file_citra(path):
    if not os.path.isdir(path):
        return [path]
    daftar = []
    for nama in sorted(os.listdir(path)):
        if nama.lower().endswith(EKSTENSI_CITRA):
            daftar.append(os.path.join(path, nama))
    return daftar


def main():
    parser = argparse.ArgumentParser(description="Deteksi bentuk geometri 2D dari citra biner.")
    parser.add_argument("input", help="file gambar (.png/.jpg/.bmp) atau folder berisi gambar")
    parser.add_argument("-o", "--output", help="folder untuk menyimpan gambar overlay hasil deteksi")
    parser.add_argument("-v", "--verbose", action="store_true", help="tampilkan tabel fitur tiap objek")
    args = parser.parse_args()

    daftar_file = daftar_file_citra(args.input)
    if args.output:
        os.makedirs(args.output, exist_ok=True)

    for path in daftar_file:
        citra, daftar_objek = deteksi_bentuk(path)
        jumlah = hitung_jumlah(daftar_objek)

        if len(daftar_file) > 1:
            print(f"[{os.path.basename(path)}]")
        print(format_hasil(jumlah))

        if args.verbose:
            cetak_fitur(daftar_objek)

        if args.output:
            nama_file = os.path.splitext(os.path.basename(path))[0] + "_hasil.png"
            cv2.imwrite(os.path.join(args.output, nama_file), gambar_label(citra, daftar_objek))


if __name__ == "__main__":
    main()
