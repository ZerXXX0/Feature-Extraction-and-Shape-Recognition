# =============================================================================
# fitur.py - LANGKAH 2: EKSTRAKSI FITUR
# Mencari kontur (garis tepi) setiap objek pada citra biner, lalu menghitung
# fitur bentuknya: luas, keliling, jumlah sudut, rasio aspek, kebulatan, soliditas.
# Fitur inilah yang dipakai langkah 3 (klasifikasi.py) untuk menentukan bentuk.
# =============================================================================

import math

import cv2

# Kontur yang luasnya di bawah nilai ini (dalam piksel) dianggap derau, bukan objek.
LUAS_MINIMUM = 50

# Toleransi penyederhanaan kontur (Douglas-Peucker) = 2% dari keliling.
# Makin besar nilainya, makin sedikit titik sudut yang tersisa.
EPSILON_SUDUT = 0.02


# Mencari kontur terluar setiap objek putih, lalu membuang kontur yang terlalu kecil.
# Mengembalikan daftar kontur; 1 kontur = 1 objek.
def cari_kontur(biner):
    # RETR_EXTERNAL  : hanya ambil kontur paling luar (lubang di dalam objek diabaikan)
    # CHAIN_APPROX_NONE : simpan semua titik tepi apa adanya
    semua_kontur, _ = cv2.findContours(biner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    daftar_kontur = []
    for kontur in semua_kontur:
        if cv2.contourArea(kontur) >= LUAS_MINIMUM:    # buang bintik kecil (derau)
            daftar_kontur.append(kontur)
    return daftar_kontur


# Menghitung fitur bentuk dari satu kontur.
# Mengembalikan dict berisi 6 fitur yang nanti dibaca oleh tentukan_bentuk().
def hitung_fitur(kontur):
    # Luas daerah yang dibatasi garis kontur (satuan piksel^2). Nilainya sedikit lebih kecil
    # dari jumlah piksel objek, karena garis kontur melewati pusat piksel-piksel tepi.
    luas = cv2.contourArea(kontur)
    keliling = cv2.arcLength(kontur, True)              # panjang garis tepi (True = kontur tertutup)

    # Jumlah titik sudut: kontur yang berliku disederhanakan menjadi poligon
    # (algoritma Douglas-Peucker), lalu titik poligonnya dihitung.
    # Contoh: segitiga -> 3 titik, kotak -> 4 titik, lingkaran -> banyak titik (~8).
    poligon = cv2.approxPolyDP(kontur, EPSILON_SUDUT * keliling, True)
    jumlah_sudut = len(poligon)

    # Rasio aspek = sisi panjang / sisi pendek dari kotak pembatas terkecil.
    # minAreaRect boleh miring, sehingga hasilnya tidak berubah walaupun objek diputar.
    (_, _), (lebar, tinggi), _ = cv2.minAreaRect(kontur)
    rasio_aspek = max(lebar, tinggi) / min(lebar, tinggi)

    # Kebulatan = 4*pi*luas / keliling^2.
    # Lingkaran sempurna = 1, makin bersudut/lonjong makin kecil.
    kebulatan = 4 * math.pi * luas / (keliling * keliling)

    # Soliditas = luas objek / luas convex hull (selubung cembung, seperti karet gelang
    # yang dililitkan ke objek). Bentuk cembung (segitiga, kotak, lingkaran) mendekati 1,
    # bintang jauh lebih kecil karena ada lekukan di antara ujung-ujungnya.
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
