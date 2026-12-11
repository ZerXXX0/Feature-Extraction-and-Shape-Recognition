import math

import cv2

LUAS_MINIMUM = 50

EPSILON_SUDUT = 0.02


def cari_kontur(biner):
    semua_kontur, _ = cv2.findContours(biner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    daftar_kontur = []
    for kontur in semua_kontur:
        if cv2.contourArea(kontur) >= LUAS_MINIMUM:
            daftar_kontur.append(kontur)
    return daftar_kontur


def hitung_fitur(kontur):
    luas = cv2.contourArea(kontur)
    keliling = cv2.arcLength(kontur, True)

    poligon = cv2.approxPolyDP(kontur, EPSILON_SUDUT * keliling, True)
    jumlah_sudut = len(poligon)

    (_, _), (lebar, tinggi), _ = cv2.minAreaRect(kontur)
    rasio_aspek = max(lebar, tinggi) / min(lebar, tinggi)

    kebulatan = 4 * math.pi * luas / (keliling * keliling)

    selubung = cv2.convexHull(kontur)
    soliditas = luas / cv2.contourArea(selubung)

    return {
        "luas": luas,
        "keliling": keliling,
        "jumlah_sudut": jumlah_sudut,
        "rasio_aspek": rasio_aspek,
        "kebulatan": kebulatan,
        "soliditas": soliditas,
    }
