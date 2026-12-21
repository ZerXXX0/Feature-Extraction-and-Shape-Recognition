import cv2
import numpy as np

UKURAN_MAKSIMUM = 1000
UKURAN_BLUR = 5
SKALA_LATAR = 10
UKURAN_MEDIAN_LATAR = 51
FAKTOR_AMBANG_KROMA = 5.0
AMBANG_KROMA_MIN = 7.0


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
    ukuran_kecil = (max(1, lebar // SKALA_LATAR), max(1, tinggi // SKALA_LATAR))
    kecil = cv2.resize(citra_halus, ukuran_kecil, interpolation=cv2.INTER_AREA)
    latar_kecil = cv2.medianBlur(kecil, UKURAN_MEDIAN_LATAR)
    return cv2.resize(latar_kecil, (lebar, tinggi), interpolation=cv2.INTER_LINEAR)


def hapus_latar(citra_halus, latar):
    lab = cv2.cvtColor(citra_halus, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_latar = cv2.cvtColor(latar, cv2.COLOR_BGR2LAB).astype(np.float32)
    selisih_cahaya = np.abs(lab[:, :, 0] - lab_latar[:, :, 0])
    selisih_kroma = np.linalg.norm(lab[:, :, 1:] - lab_latar[:, :, 1:], axis=2)
    return selisih_cahaya, selisih_kroma


def gabung_selisih_visual(selisih_cahaya, selisih_kroma):
    return np.clip(np.maximum(selisih_cahaya, selisih_kroma * 4.0), 0, 255).astype(np.uint8)


def ubah_ke_biner(selisih_cahaya, selisih_kroma):
    cahaya_u8 = np.clip(selisih_cahaya, 0, 255).astype(np.uint8)
    _, biner_cahaya = cv2.threshold(cahaya_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    median_kroma = float(np.median(selisih_kroma))
    mad_kroma = max(float(np.median(np.abs(selisih_kroma - median_kroma))), 0.5)
    ambang_kroma = max(median_kroma + FAKTOR_AMBANG_KROMA * 1.4826 * mad_kroma, AMBANG_KROMA_MIN)
    biner_kroma = (selisih_kroma > ambang_kroma).astype(np.uint8) * 255

    return cv2.bitwise_or(biner_cahaya, biner_kroma)
