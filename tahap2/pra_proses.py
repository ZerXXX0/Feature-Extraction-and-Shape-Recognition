import cv2

UKURAN_MAKSIMUM = 1000
UKURAN_BLUR = 5
SKALA_LATAR = 10
UKURAN_MEDIAN_LATAR = 51


def baca_citra(path):
    citra = cv2.imread(path)
    if citra is None:
        raise ValueError(f"Gagal membaca citra: {path}")
    return citra


def perkecil_citra(citra):
    tinggi, lebar = citra.shape[:2]
    sisi_terpanjang = max(tinggi, lebar)
    if sisi_terpanjang <= UKURAN_MAKSIMUM:
        return citra
    skala = UKURAN_MAKSIMUM / sisi_terpanjang
    ukuran_baru = (round(lebar * skala), round(tinggi * skala))
    return cv2.resize(citra, ukuran_baru, interpolation=cv2.INTER_AREA)


def haluskan(citra):
    return cv2.GaussianBlur(citra, (UKURAN_BLUR, UKURAN_BLUR), 0)


def perkirakan_latar(citra_halus):
    tinggi, lebar = citra_halus.shape[:2]
    ukuran_kecil = (lebar // SKALA_LATAR, tinggi // SKALA_LATAR)
    kecil = cv2.resize(citra_halus, ukuran_kecil, interpolation=cv2.INTER_AREA)
    latar_kecil = cv2.medianBlur(kecil, UKURAN_MEDIAN_LATAR)
    return cv2.resize(latar_kecil, (lebar, tinggi), interpolation=cv2.INTER_LINEAR)


def hapus_latar(citra_halus, latar):
    selisih_warna = cv2.absdiff(citra_halus, latar)
    biru, hijau, merah = cv2.split(selisih_warna)
    return cv2.max(cv2.max(biru, hijau), merah)


def ubah_ke_biner(selisih):
    _, biner = cv2.threshold(selisih, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return biner
