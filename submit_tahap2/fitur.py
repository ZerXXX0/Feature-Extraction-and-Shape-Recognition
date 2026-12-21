import math

import cv2
import numpy as np

LUAS_MINIMUM = 1000
LUAS_LUBANG_MINIMUM = 100
EPSILON_SUDUT = 0.02
NAMA_KANAL = ["hue", "saturasi", "kecerahan"]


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


def hitung_eksentrisitas(kontur):
    if len(kontur) < 5:
        return 0.0
    (_, _), (sumbu_1, sumbu_2), _ = cv2.fitEllipse(kontur)
    sumbu_panjang = max(sumbu_1, sumbu_2)
    sumbu_pendek = min(sumbu_1, sumbu_2)
    if sumbu_panjang <= 0:
        return 0.0
    rasio = sumbu_pendek / sumbu_panjang
    return math.sqrt(max(0.0, 1 - rasio ** 2))


def hitung_momen_hu(kontur):
    momen_hu = cv2.HuMoments(cv2.moments(kontur)).flatten()
    hasil = []
    for nilai in momen_hu:
        if nilai == 0:
            hasil.append(0.0)
        else:
            hasil.append(-math.copysign(1, nilai) * math.log10(abs(nilai)))
    return hasil


def hitung_momen_warna(citra, masker):
    hsv = cv2.cvtColor(citra, cv2.COLOR_BGR2HSV)
    piksel_objek = hsv[masker > 0].astype(np.float64)

    momen = {}
    if len(piksel_objek) == 0:
        for nama in NAMA_KANAL:
            momen[nama + "_rata"] = 0.0
            momen[nama + "_simpangan"] = 0.0
            momen[nama + "_kemiringan"] = 0.0
        return momen

    for nomor_kanal, nama in enumerate(NAMA_KANAL):
        nilai = piksel_objek[:, nomor_kanal]
        rata_rata = nilai.mean()
        simpangan = nilai.std()
        if simpangan > 0:
            kemiringan = (((nilai - rata_rata) / simpangan) ** 3).mean()
        else:
            kemiringan = 0.0
        momen[nama + "_rata"] = rata_rata
        momen[nama + "_simpangan"] = simpangan
        momen[nama + "_kemiringan"] = kemiringan
    return momen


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

    eksentrisitas = hitung_eksentrisitas(kontur)

    jumlah_lubang = len(lubang)
    bilangan_euler = 1 - jumlah_lubang

    fitur = {
        "luas": luas,
        "keliling": keliling,
        "jumlah_sudut": jumlah_sudut,
        "rasio_aspek": rasio_aspek,
        "extent": extent,
        "kebulatan": kebulatan,
        "soliditas": soliditas,
        "eksentrisitas": eksentrisitas,
        "jumlah_lubang": jumlah_lubang,
        "bilangan_euler": bilangan_euler,
    }

    for nomor, nilai in enumerate(hitung_momen_hu(kontur), start=1):
        fitur[f"hu_{nomor}"] = nilai

    masker = buat_masker(citra.shape[:2], kontur, lubang)
    fitur.update(hitung_momen_warna(citra, masker))
    return fitur
