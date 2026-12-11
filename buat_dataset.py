import json
import math
import os

import cv2
import numpy as np

FOLDER_DATASET = "dataset"
PUTIH = 255


def titik_poligon(pusat, jari_jari, jumlah_sisi, sudut_awal=-90):
    cx, cy = pusat
    titik = []
    for i in range(jumlah_sisi):
        sudut = math.radians(sudut_awal + i * 360 / jumlah_sisi)
        titik.append([round(cx + jari_jari * math.cos(sudut)), round(cy + jari_jari * math.sin(sudut))])
    return np.array(titik, dtype=np.int32)


def titik_bintang(pusat, jari_luar, jari_dalam, sudut_awal=-90):
    cx, cy = pusat
    titik = []
    for i in range(10):
        jari = jari_luar if i % 2 == 0 else jari_dalam
        sudut = math.radians(sudut_awal + i * 36)
        titik.append([round(cx + jari * math.cos(sudut)), round(cy + jari * math.sin(sudut))])
    return np.array(titik, dtype=np.int32)


def titik_persegi_panjang(pusat, lebar, tinggi, sudut=0):
    titik = cv2.boxPoints((pusat, (lebar, tinggi), sudut))
    return np.round(titik).astype(np.int32)


def titik_segitiga(pusat, geseran, sudut=0):
    cx, cy = pusat
    rad = math.radians(sudut)
    titik = []
    for dx, dy in geseran:
        x = cx + dx * math.cos(rad) - dy * math.sin(rad)
        y = cy + dx * math.sin(rad) + dy * math.cos(rad)
        titik.append([round(x), round(y)])
    return np.array(titik, dtype=np.int32)


def catat_objek(kunci, bentuk, x, y):
    kunci.append({"bentuk": bentuk, "x": int(x), "y": int(y)})


def gambar_poligon(kanvas, kunci, bentuk, titik):
    cv2.fillPoly(kanvas, [titik], PUTIH)
    x = round(float(np.mean(titik[:, 0])))
    y = round(float(np.mean(titik[:, 1])))
    catat_objek(kunci, bentuk, x, y)


def gambar_lingkaran(kanvas, kunci, pusat, jari_jari):
    cv2.circle(kanvas, pusat, jari_jari, PUTIH, -1)
    catat_objek(kunci, "lingkaran", pusat[0], pusat[1])


def gambar_persegi_tumpul(kanvas, kunci, pusat, sisi, jari_sudut):
    cx, cy = pusat
    x0, y0 = cx - sisi // 2, cy - sisi // 2
    x1, y1 = x0 + sisi, y0 + sisi
    cv2.rectangle(kanvas, (x0 + jari_sudut, y0), (x1 - jari_sudut, y1), PUTIH, -1)
    cv2.rectangle(kanvas, (x0, y0 + jari_sudut), (x1, y1 - jari_sudut), PUTIH, -1)
    for px, py in [(x0 + jari_sudut, y0 + jari_sudut), (x1 - jari_sudut, y0 + jari_sudut),
                   (x0 + jari_sudut, y1 - jari_sudut), (x1 - jari_sudut, y1 - jari_sudut)]:
        cv2.circle(kanvas, (px, py), jari_sudut, PUTIH, -1)
    catat_objek(kunci, "kotak", cx, cy)


def kanvas_hitam(lebar, tinggi):
    return np.zeros((tinggi, lebar), dtype=np.uint8)


def gambar_1_dasar():
    k = kanvas_hitam(1000, 640)
    kunci = []
    gambar_lingkaran(k, kunci, (150, 165), 68)
    gambar_poligon(k, kunci, "segitiga", titik_poligon((450, 175), 75, 3))
    gambar_poligon(k, kunci, "segitiga", titik_segitiga((790, 170), [(0, -75), (-45, 65), (45, 65)], 12))
    gambar_poligon(k, kunci, "segitiga", titik_segitiga((155, 460), [(-70, 50), (-15, -70), (75, 40)]))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((410, 460), 110, 110))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((640, 460), 155, 88))
    gambar_poligon(k, kunci, "bintang", titik_bintang((875, 460), 68, 28))
    return "test1_dasar.png", k, kunci


def gambar_2_rotasi_skala():
    k = kanvas_hitam(1000, 680)
    kunci = []
    gambar_lingkaran(k, kunci, (120, 130), 32)
    gambar_lingkaran(k, kunci, (830, 520), 82)
    gambar_poligon(k, kunci, "segitiga", titik_poligon((330, 140), 55, 3, sudut_awal=25))
    gambar_poligon(k, kunci, "segitiga", titik_segitiga((610, 145), [(-90, 45), (10, -75), (85, 55)], -20))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((850, 145), 95, 95, 35))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((155, 390), 145, 70, -28))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((415, 390), 75, 75, 15))
    gambar_poligon(k, kunci, "segilima", titik_poligon((650, 385), 68, 5, sudut_awal=-72))
    gambar_poligon(k, kunci, "segilima", titik_poligon((165, 565), 42, 5, sudut_awal=-15))
    gambar_poligon(k, kunci, "bintang", titik_bintang((480, 560), 65, 26, sudut_awal=-55))
    return "test2_rotasi_skala.png", k, kunci


def gambar_3_kombinasi():
    k = kanvas_hitam(1000, 640)
    kunci = []
    gambar_lingkaran(k, kunci, (125, 140), 58)
    gambar_lingkaran(k, kunci, (520, 480), 46)
    gambar_poligon(k, kunci, "segitiga", titik_poligon((330, 145), 64, 3))
    gambar_poligon(k, kunci, "segitiga", titik_segitiga((730, 485), [(0, -60), (-70, 50), (50, 55)], 10))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((540, 145), 110, 110))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((150, 480), 150, 80, 18))
    gambar_poligon(k, kunci, "bintang", titik_bintang((750, 150), 68, 27))
    gambar_poligon(k, kunci, "bintang", titik_bintang((335, 480), 52, 22, sudut_awal=-72))
    gambar_poligon(k, kunci, "segilima", titik_poligon((900, 155), 55, 5))
    gambar_poligon(k, kunci, "segilima", titik_poligon((900, 480), 62, 5, sudut_awal=-54))
    return "test3_kombinasi.bmp", k, kunci


def gambar_4_kompresi_jpg():
    k = kanvas_hitam(1020, 660)
    kunci = []
    gambar_lingkaran(k, kunci, (130, 135), 55)
    gambar_lingkaran(k, kunci, (510, 135), 38)
    gambar_lingkaran(k, kunci, (870, 495), 65)
    gambar_poligon(k, kunci, "segitiga", titik_poligon((320, 145), 60, 3))
    gambar_poligon(k, kunci, "segitiga", titik_segitiga((695, 145), [(-60, 50), (0, -65), (65, 50)], -12))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((880, 145), 115, 78, 22))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((145, 485), 105, 105, 45))
    gambar_poligon(k, kunci, "bintang", titik_bintang((360, 485), 66, 26))
    gambar_poligon(k, kunci, "bintang", titik_bintang((545, 485), 48, 20, sudut_awal=-60))
    gambar_poligon(k, kunci, "segilima", titik_poligon((710, 485), 58, 5))
    return "test4_kompresi_jpg.jpg", k, kunci


def gambar_5_segilima_bintang():
    k = kanvas_hitam(1000, 660)
    kunci = []
    gambar_poligon(k, kunci, "segilima", titik_poligon((145, 150), 64, 5))
    gambar_poligon(k, kunci, "segilima", titik_poligon((375, 150), 48, 5, sudut_awal=-36))
    gambar_poligon(k, kunci, "segilima", titik_poligon((605, 150), 72, 5, sudut_awal=18))
    gambar_lingkaran(k, kunci, (845, 150), 60)
    gambar_poligon(k, kunci, "bintang", titik_bintang((150, 470), 70, 28))
    gambar_poligon(k, kunci, "bintang", titik_bintang((375, 470), 58, 26, sudut_awal=-72))
    gambar_poligon(k, kunci, "bintang", titik_bintang((595, 470), 65, 20, sudut_awal=-50))
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((785, 470), 100, 140, -10))
    gambar_poligon(k, kunci, "segitiga", titik_poligon((920, 480), 52, 3))
    return "test5_segilima_bintang.png", k, kunci


def gambar_6_kasus_sulit():
    k = kanvas_hitam(880, 400)
    kunci = []
    gambar_poligon(k, kunci, "segitiga", titik_poligon((130, 200), 60, 3))
    gambar_persegi_tumpul(k, kunci, (340, 200), 130, 24)
    gambar_lingkaran(k, kunci, (530, 200), 5)
    gambar_poligon(k, kunci, "segitiga", titik_poligon((645, 200), 5, 3))
    gambar_poligon(k, kunci, "bintang", titik_bintang((765, 200), 9, 4))
    return "test6_edge_cases.png", k, kunci


def simpan_dataset(folder=FOLDER_DATASET):
    os.makedirs(folder, exist_ok=True)
    kunci_semua = {}
    for buat_gambar in [gambar_1_dasar, gambar_2_rotasi_skala, gambar_3_kombinasi,
                        gambar_4_kompresi_jpg, gambar_5_segilima_bintang, gambar_6_kasus_sulit]:
        nama, kanvas, kunci = buat_gambar()
        if nama.endswith(".jpg"):
            cv2.imwrite(os.path.join(folder, nama), kanvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
        else:
            cv2.imwrite(os.path.join(folder, nama), kanvas)
        kunci_semua[nama] = kunci
        print(f"Dibuat {nama}: {len(kunci)} objek")

    with open(os.path.join(folder, "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(kunci_semua, f, indent=2)


if __name__ == "__main__":
    simpan_dataset()
