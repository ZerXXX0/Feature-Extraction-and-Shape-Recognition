# =============================================================================
# buat_dataset.py - PEMBUAT DATASET UJI MANDIRI
# Menggambar 6 citra biner (latar hitam 0, objek putih 255) berisi kombinasi
# bentuk dengan variasi ukuran, posisi, rotasi, dan format (.png/.bmp/.jpg),
# lalu menyimpan kunci jawabannya ke dataset/ground_truth.json (dipakai uji.py).
#
# Kunci jawaban mencatat SETIAP objek: bentuknya dan satu titik (x, y) di dalam
# objek, sehingga uji.py bisa memeriksa objek satu per satu.
#
# Cara pakai:
#     python buat_dataset.py
# =============================================================================

import json
import math
import os

import cv2
import numpy as np

FOLDER_DATASET = "dataset"     # folder tujuan gambar dan ground_truth.json
PUTIH = 255                    # nilai piksel objek


# ---------- Fungsi bantu: menghitung titik sudut tiap bentuk ----------

# Titik sudut poligon beraturan (segitiga sama sisi, segilima, ...).
# Titik-titik diletakkan pada lingkaran berjari-jari `jari_jari` dengan jarak sudut sama;
# sudut_awal = -90 berarti titik pertama tepat di atas pusat.
def titik_poligon(pusat, jari_jari, jumlah_sisi, sudut_awal=-90):
    cx, cy = pusat
    titik = []
    for i in range(jumlah_sisi):
        sudut = math.radians(sudut_awal + i * 360 / jumlah_sisi)    # contoh segilima: tiap 72 derajat
        titik.append([round(cx + jari_jari * math.cos(sudut)), round(cy + jari_jari * math.sin(sudut))])
    return np.array(titik, dtype=np.int32)


# Titik sudut bintang 5: bergantian antara ujung (jari_luar) dan lekukan (jari_dalam).
def titik_bintang(pusat, jari_luar, jari_dalam, sudut_awal=-90):
    cx, cy = pusat
    titik = []
    for i in range(10):                                 # 5 ujung + 5 lekukan = 10 titik
        jari = jari_luar if i % 2 == 0 else jari_dalam  # genap = ujung, ganjil = lekukan
        sudut = math.radians(sudut_awal + i * 36)       # 360 / 10 titik = 36 derajat
        titik.append([round(cx + jari * math.cos(sudut)), round(cy + jari * math.sin(sudut))])
    return np.array(titik, dtype=np.int32)


# Titik sudut persegi / persegi panjang yang diputar sebesar `sudut` derajat.
def titik_persegi_panjang(pusat, lebar, tinggi, sudut=0):
    titik = cv2.boxPoints((pusat, (lebar, tinggi), sudut))     # 4 titik sudut (bilangan desimal)
    return np.round(titik).astype(np.int32)                    # dibulatkan ke koordinat piksel


# Titik sudut segitiga bebas dari 3 geseran (dx, dy) terhadap pusat, lalu diputar `sudut` derajat.
def titik_segitiga(pusat, geseran, sudut=0):
    cx, cy = pusat
    rad = math.radians(sudut)
    titik = []
    for dx, dy in geseran:
        # rumus rotasi titik (dx, dy) sebesar `sudut`, lalu digeser ke pusat
        x = cx + dx * math.cos(rad) - dy * math.sin(rad)
        y = cy + dx * math.sin(rad) + dy * math.cos(rad)
        titik.append([round(x), round(y)])
    return np.array(titik, dtype=np.int32)


# ---------- Fungsi bantu: menggambar objek sekaligus mencatat kunci jawabannya ----------

# Mencatat satu objek ke kunci jawaban: bentuknya dan satu titik (x, y) di dalam objek.
def catat_objek(kunci, bentuk, x, y):
    kunci.append({"bentuk": bentuk, "x": int(x), "y": int(y)})


# Menggambar poligon putih (segitiga, kotak, segilima, bintang) lalu mencatatnya.
# Titik yang dicatat = rata-rata semua titik sudut; untuk bentuk-bentuk di dataset ini
# titik tersebut selalu berada di dalam objek.
def gambar_poligon(kanvas, kunci, bentuk, titik):
    cv2.fillPoly(kanvas, [titik], PUTIH)
    x = round(float(np.mean(titik[:, 0])))              # rata-rata koordinat x titik sudut
    y = round(float(np.mean(titik[:, 1])))              # rata-rata koordinat y titik sudut
    catat_objek(kunci, bentuk, x, y)


# Menggambar lingkaran putih lalu mencatatnya (titik yang dicatat = pusat lingkaran).
def gambar_lingkaran(kanvas, kunci, pusat, jari_jari):
    cv2.circle(kanvas, pusat, jari_jari, PUTIH, -1)     # -1 = diisi penuh, bukan hanya garis
    catat_objek(kunci, "lingkaran", pusat[0], pusat[1])


# Menggambar persegi yang keempat sudutnya dibulatkan (kasus sulit: sudut tumpul), lalu
# mencatatnya sebagai kotak. Caranya: 2 persegi panjang bersilang (bentuk "+")
# ditambah 4 lingkaran di tiap sudut.
def gambar_persegi_tumpul(kanvas, kunci, pusat, sisi, jari_sudut):
    cx, cy = pusat
    x0, y0 = cx - sisi // 2, cy - sisi // 2              # pojok kiri atas
    x1, y1 = x0 + sisi, y0 + sisi                        # pojok kanan bawah
    cv2.rectangle(kanvas, (x0 + jari_sudut, y0), (x1 - jari_sudut, y1), PUTIH, -1)   # batang tegak
    cv2.rectangle(kanvas, (x0, y0 + jari_sudut), (x1, y1 - jari_sudut), PUTIH, -1)   # batang mendatar
    for px, py in [(x0 + jari_sudut, y0 + jari_sudut), (x1 - jari_sudut, y0 + jari_sudut),
                   (x0 + jari_sudut, y1 - jari_sudut), (x1 - jari_sudut, y1 - jari_sudut)]:
        cv2.circle(kanvas, (px, py), jari_sudut, PUTIH, -1)
    catat_objek(kunci, "kotak", cx, cy)


# Membuat kanvas kosong berwarna hitam (semua piksel 0) berukuran lebar x tinggi.
def kanvas_hitam(lebar, tinggi):
    return np.zeros((tinggi, lebar), dtype=np.uint8)


# ---------- Satu fungsi untuk setiap gambar uji ----------
# Setiap fungsi mengembalikan (nama_file, kanvas, kunci_jawaban).
# Koordinat ditulis (x, y) dalam piksel; titik (0, 0) ada di pojok kiri atas.

# Contoh dari soal: 3 jenis segitiga, persegi & persegi panjang, 1 lingkaran, 1 bintang.
def gambar_1_dasar():
    k = kanvas_hitam(1000, 640)
    kunci = []
    gambar_lingkaran(k, kunci, (150, 165), 68)
    gambar_poligon(k, kunci, "segitiga", titik_poligon((450, 175), 75, 3))                                 # sama sisi
    gambar_poligon(k, kunci, "segitiga", titik_segitiga((790, 170), [(0, -75), (-45, 65), (45, 65)], 12))  # sama kaki
    gambar_poligon(k, kunci, "segitiga", titik_segitiga((155, 460), [(-70, 50), (-15, -70), (75, 40)]))    # sembarang
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((410, 460), 110, 110))                         # persegi
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((640, 460), 155, 88))                          # persegi panjang
    gambar_poligon(k, kunci, "bintang", titik_bintang((875, 460), 68, 28))
    return "test1_dasar.png", k, kunci


# Variasi ukuran (kecil-besar) dan rotasi miring.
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


# Format BMP, masing-masing kelas 2 objek.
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


# Format JPG kualitas 85: tepi objek menjadi abu-abu akibat kompresi.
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


# Variasi segilima dan bintang (tebal, runcing, diputar).
def gambar_5_segilima_bintang():
    k = kanvas_hitam(1000, 660)
    kunci = []
    gambar_poligon(k, kunci, "segilima", titik_poligon((145, 150), 64, 5))
    gambar_poligon(k, kunci, "segilima", titik_poligon((375, 150), 48, 5, sudut_awal=-36))
    gambar_poligon(k, kunci, "segilima", titik_poligon((605, 150), 72, 5, sudut_awal=18))
    gambar_lingkaran(k, kunci, (845, 150), 60)
    gambar_poligon(k, kunci, "bintang", titik_bintang((150, 470), 70, 28))
    gambar_poligon(k, kunci, "bintang", titik_bintang((375, 470), 58, 26, sudut_awal=-72))   # bintang tebal
    gambar_poligon(k, kunci, "bintang", titik_bintang((595, 470), 65, 20, sudut_awal=-50))   # bintang runcing
    gambar_poligon(k, kunci, "kotak", titik_persegi_panjang((785, 470), 100, 140, -10))
    gambar_poligon(k, kunci, "segitiga", titik_poligon((920, 480), 52, 3))
    return "test5_segilima_bintang.png", k, kunci


# Kasus sulit untuk analisis kegagalan: sudut tumpul dan objek sangat kecil.
def gambar_6_kasus_sulit():
    k = kanvas_hitam(880, 400)
    kunci = []
    gambar_poligon(k, kunci, "segitiga", titik_poligon((130, 200), 60, 3))   # segitiga normal sebagai pembanding
    gambar_persegi_tumpul(k, kunci, (340, 200), 130, 24)                    # kotak bersudut tumpul
    gambar_lingkaran(k, kunci, (530, 200), 5)                               # lingkaran sangat kecil (r = 5 px)
    gambar_poligon(k, kunci, "segitiga", titik_poligon((645, 200), 5, 3))    # segitiga sangat kecil (r = 5 px)
    gambar_poligon(k, kunci, "bintang", titik_bintang((765, 200), 9, 4))     # bintang sangat kecil
    return "test6_edge_cases.png", k, kunci


# Membuat semua gambar uji lalu menyimpan gambar dan ground_truth.json ke folder.
# Isi ground_truth.json: {nama_file: [{"bentuk": ..., "x": ..., "y": ...}, ...]}.
def simpan_dataset(folder=FOLDER_DATASET):
    os.makedirs(folder, exist_ok=True)
    kunci_semua = {}
    for buat_gambar in [gambar_1_dasar, gambar_2_rotasi_skala, gambar_3_kombinasi,
                        gambar_4_kompresi_jpg, gambar_5_segilima_bintang, gambar_6_kasus_sulit]:
        nama, kanvas, kunci = buat_gambar()
        if nama.endswith(".jpg"):                       # JPG disimpan dengan kualitas 85 agar ada artefak kompresi
            cv2.imwrite(os.path.join(folder, nama), kanvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
        else:
            cv2.imwrite(os.path.join(folder, nama), kanvas)
        kunci_semua[nama] = kunci
        print(f"Dibuat {nama}: {len(kunci)} objek")

    with open(os.path.join(folder, "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(kunci_semua, f, indent=2)


if __name__ == "__main__":
    simpan_dataset()
