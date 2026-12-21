import argparse
import os

import cv2

from fitur import cari_kontur, hitung_fitur
from klasifikasi import KELAS_OBJEK, tentukan_objek
from morfologi import closing, opening
from pra_proses import (
    baca_citra,
    gabung_selisih_visual,
    hapus_latar,
    haluskan,
    perkecil_citra,
    perkirakan_latar,
    ubah_ke_biner,
)
from visualisasi import gambar_label, simpan_tahapan

EKSTENSI_CITRA = (".png", ".jpg", ".jpeg")


def proses_citra(path):
    citra = perkecil_citra(baca_citra(path))
    citra_halus = haluskan(citra)
    latar = perkirakan_latar(citra_halus)
    selisih_cahaya, selisih_kroma = hapus_latar(citra_halus, latar)
    selisih_visual = gabung_selisih_visual(selisih_cahaya, selisih_kroma)
    biner = ubah_ke_biner(selisih_cahaya, selisih_kroma)
    setelah_opening = opening(biner)
    setelah_closing = closing(setelah_opening)

    tahapan = {
        "1_asli": citra,
        "2_halus": citra_halus,
        "3_latar": latar,
        "4_selisih": selisih_visual,
        "5_biner": biner,
        "6_opening": setelah_opening,
        "7_closing": setelah_closing,
    }
    return citra, setelah_closing, tahapan


def deteksi_objek(path):
    citra, biner_bersih, tahapan = proses_citra(path)

    daftar_objek = []
    for kontur, lubang in cari_kontur(biner_bersih):
        fitur = hitung_fitur(citra, kontur, lubang)
        kelas = tentukan_objek(fitur)
        daftar_objek.append({"kontur": kontur, "fitur": fitur, "kelas": kelas})

    tahapan["8_hasil"] = gambar_label(citra, daftar_objek)
    return citra, daftar_objek, tahapan


def hitung_jumlah(daftar_objek):
    jumlah = {}
    for kelas in KELAS_OBJEK:
        jumlah[kelas] = 0
    for objek in daftar_objek:
        if objek["kelas"] in jumlah:
            jumlah[objek["kelas"]] += 1
    return jumlah


def format_hasil(jumlah):
    bagian = []
    for kelas in KELAS_OBJEK:
        bagian.append(f"{kelas}={jumlah[kelas]}")
    return "Hasil Deteksi Objek: " + "; ".join(bagian)


def cetak_fitur(daftar_objek):
    print(f"  {'no':>2}  {'kelas':<14} {'luas':>7} {'sudut':>5} {'rasio':>5} {'extent':>6} {'bulat':>5} "
          f"{'solid':>5} {'eksen':>5} {'lubang':>6} {'hu_1':>5} {'hue':>5} {'sat':>5} {'val':>5}")
    for nomor, objek in enumerate(daftar_objek, start=1):
        f = objek["fitur"]
        print(f"  {nomor:>2}  {objek['kelas']:<14} {f['luas']:>7.0f} {f['jumlah_sudut']:>5} {f['rasio_aspek']:>5.2f} "
              f"{f['extent']:>6.2f} {f['kebulatan']:>5.2f} {f['soliditas']:>5.2f} {f['eksentrisitas']:>5.2f} "
              f"{f['jumlah_lubang']:>6} {f['hu_1']:>5.2f} {f['hue_rata']:>5.0f} {f['saturasi_rata']:>5.0f} "
              f"{f['kecerahan_rata']:>5.0f}")


def daftar_file_citra(path):
    if not os.path.isdir(path):
        return [path]
    daftar = []
    for nama in sorted(os.listdir(path)):
        if nama.lower().endswith(EKSTENSI_CITRA):
            daftar.append(os.path.join(path, nama))
    return daftar


def main():
    parser = argparse.ArgumentParser(description="Deteksi objek dunia nyata dari foto.")
    parser.add_argument("input", help="file foto (.png/.jpg/.jpeg) atau folder berisi foto")
    parser.add_argument("-o", "--output", help="folder untuk menyimpan gambar hasil deteksi")
    parser.add_argument("-t", "--tahapan", help="folder untuk menyimpan gambar setiap tahap pemrosesan")
    parser.add_argument("-v", "--verbose", action="store_true", help="tampilkan tabel fitur tiap objek")
    args = parser.parse_args()

    daftar_file = daftar_file_citra(args.input)
    if args.output:
        os.makedirs(args.output, exist_ok=True)

    for path in daftar_file:
        _, daftar_objek, tahapan = deteksi_objek(path)
        jumlah = hitung_jumlah(daftar_objek)
        nama_file = os.path.splitext(os.path.basename(path))[0]

        if len(daftar_file) > 1:
            print(f"[{os.path.basename(path)}]")
        print(format_hasil(jumlah))

        if args.verbose:
            cetak_fitur(daftar_objek)

        if args.output:
            cv2.imwrite(os.path.join(args.output, nama_file + "_hasil.png"), tahapan["8_hasil"])

        if args.tahapan:
            simpan_tahapan(args.tahapan, nama_file, tahapan)


if __name__ == "__main__":
    main()
