import cv2

AMBANG_BINER = 127


def baca_citra(path):
    citra = cv2.imread(path)
    if citra is None:
        raise ValueError(f"Gagal membaca citra: {path}")
    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    return citra, abu


def ubah_ke_biner(abu):
    _, biner = cv2.threshold(abu, AMBANG_BINER, 255, cv2.THRESH_BINARY)
    return biner
