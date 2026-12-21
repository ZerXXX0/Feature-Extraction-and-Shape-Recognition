import math

import cv2
import numpy as np

LUAS_MINIMUM = 1000
LUAS_LUBANG_MINIMUM = 100
EPSILON_SUDUT = 0.02


def cari_kontur(biner):
    semua_kontur, hierarki = cv2.findContours(biner, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarki is None:
        return []

    daftar_kontur = []
    for nomor, kontur in enumerate(semua_kontur):
        nomor_induk = hierarki[0][nomor][3]
        if nomor_induk == -1 and cv2.contourArea(kontur) >= LUAS_MINIMUM:
            lubang = cari_lubang(semua_kontur, hierarki, nomor)
            daftar_kontur.append((kontur, lubang))
    return daftar_kontur


def cari_lubang(semua_kontur, hierarki, nomor_objek):
    lubang = []
    for nomor, kontur in enumerate(semua_kontur):
        nomor_induk = hierarki[0][nomor][3]
        if nomor_induk == nomor_objek and cv2.contourArea(kontur) >= LUAS_LUBANG_MINIMUM:
            lubang.append(kontur)
    return lubang


def buat_masker(ukuran, kontur, lubang):
    masker = np.zeros(ukuran, dtype=np.uint8)
    cv2.drawContours(masker, [kontur], -1, 255, -1)
    cv2.drawContours(masker, lubang, -1, 0, -1)
    return masker


def hitung_warna(citra, masker):
    hsv = cv2.cvtColor(citra, cv2.COLOR_BGR2HSV)
    hue, saturasi, kecerahan, _ = cv2.mean(hsv, mask=masker)
    return hue, saturasi, kecerahan


def hitung_fitur(citra, kontur, lubang):
    luas = cv2.contourArea(kontur)
    keliling = cv2.arcLength(kontur, True)

    poligon = cv2.approxPolyDP(kontur, EPSILON_SUDUT * keliling, True)
    jumlah_sudut = len(poligon)

    (_, _), (lebar, tinggi), _ = cv2.minAreaRect(kontur)
    sisi_pendek = min(lebar, tinggi)
    luas_kotak = lebar * tinggi
    rasio_aspek = max(lebar, tinggi) / sisi_pendek if sisi_pendek > 0 else 0.0
    extent = luas / luas_kotak if luas_kotak > 0 else 0.0

    kebulatan = 4 * math.pi * luas / (keliling * keliling) if keliling > 0 else 0.0

    selubung = cv2.convexHull(kontur)
    luas_selubung = cv2.contourArea(selubung)
    soliditas = luas / luas_selubung if luas_selubung > 0 else 0.0

    masker = buat_masker(citra.shape[:2], kontur, lubang)
    hue, saturasi, kecerahan = hitung_warna(citra, masker)

    return {
        "luas": luas,
        "keliling": keliling,
        "jumlah_sudut": jumlah_sudut,
        "rasio_aspek": rasio_aspek,
        "extent": extent,
        "kebulatan": kebulatan,
        "soliditas": soliditas,
        "jumlah_lubang": len(lubang),
        "hue": hue,
        "saturasi": saturasi,
        "kecerahan": kecerahan,
    }
