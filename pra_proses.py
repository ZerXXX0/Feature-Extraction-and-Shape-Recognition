# =============================================================================
# pra_proses.py - LANGKAH 1: PRA-PEMROSESAN
# Membaca file gambar (.png/.jpg/.bmp) lalu mengubahnya menjadi citra biner
# (objek putih = 255, latar hitam = 0) agar kontur objek bisa dicari di langkah 2.
# =============================================================================

import cv2

# Piksel dengan nilai di atas ambang ini dianggap objek (putih), sisanya latar (hitam).
AMBANG_BINER = 127


# Membaca file gambar dari path.
# Mengembalikan 2 citra: citra warna (BGR) untuk digambari overlay nanti,
# dan citra grayscale (1 kanal) untuk diproses.
def baca_citra(path):
    citra = cv2.imread(path)                            # baca file sebagai citra warna BGR
    if citra is None:                                   # None = file tidak ada / format tidak didukung
        raise ValueError(f"Gagal membaca citra: {path}")
    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)       # 3 kanal (B, G, R) -> 1 kanal keabuan
    return citra, abu


# Thresholding: mengubah citra grayscale menjadi citra biner.
# Walaupun input sudah hitam-putih, file .jpg punya piksel abu-abu di tepi objek
# akibat kompresi, jadi tetap perlu di-threshold agar nilainya hanya 0 atau 255.
def ubah_ke_biner(abu):
    # piksel > 127 menjadi 255 (objek), piksel <= 127 menjadi 0 (latar)
    _, biner = cv2.threshold(abu, AMBANG_BINER, 255, cv2.THRESH_BINARY)
    return biner
