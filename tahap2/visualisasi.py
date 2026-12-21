import os

import cv2

from klasifikasi import KELAS_OBJEK

DAFTAR_WARNA = [(255, 180, 0), (0, 210, 0), (0, 140, 255), (0, 225, 255), (235, 80, 220)]
WARNA_TIDAK_DIKENALI = (0, 0, 255)


def pilih_warna(nama_kelas):
    if nama_kelas in KELAS_OBJEK:
        return DAFTAR_WARNA[KELAS_OBJEK.index(nama_kelas)]
    return WARNA_TIDAK_DIKENALI


def gambar_label(citra, daftar_objek):
    hasil = citra.copy()
    for objek in daftar_objek:
        warna = pilih_warna(objek["kelas"])
        cv2.drawContours(hasil, [objek["kontur"]], -1, warna, 3)

        x, y, _, _ = cv2.boundingRect(objek["kontur"])
        posisi_teks = (x, max(y - 10, 20))
        cv2.putText(hasil, objek["kelas"], posisi_teks, cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna, 2, cv2.LINE_AA)
    return hasil


def simpan_tahapan(folder, nama_file, tahapan):
    os.makedirs(folder, exist_ok=True)
    for nama_tahap, gambar in tahapan.items():
        path = os.path.join(folder, f"{nama_file}_{nama_tahap}.png")
        cv2.imwrite(path, gambar)
