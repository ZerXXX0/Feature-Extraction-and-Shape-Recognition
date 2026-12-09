# =============================================================================
# visualisasi.py - LANGKAH 4: VISUALISASI (OVERLAY)
# Menggambar kontur berwarna dan nama bentuk di atas setiap objek, supaya hasil
# deteksi bisa dilihat langsung. Hanya dipakai main.py jika opsi -o diberikan;
# file ini tidak ikut menentukan bentuk.
# =============================================================================

import cv2

# Warna garis dan teks tiap kelas, format BGR (urutan warna di OpenCV: Biru, Hijau, Merah).
WARNA_KELAS = {
    "lingkaran": (255, 180, 0),       # biru muda
    "segitiga": (0, 210, 0),          # hijau
    "kotak": (0, 140, 255),           # oranye
    "bintang": (0, 225, 255),         # kuning
    "segilima": (235, 80, 220),       # ungu
    "tidak_dikenali": (0, 0, 255),    # merah
}


# Membuat gambar overlay: salinan citra asli yang diberi kontur berwarna dan
# nama bentuk di atas setiap objek. Citra asli tidak diubah.
def gambar_label(citra, daftar_objek):
    hasil = citra.copy()                                        # salin agar citra asli tetap utuh
    for objek in daftar_objek:
        warna = WARNA_KELAS[objek["bentuk"]]
        cv2.drawContours(hasil, [objek["kontur"]], -1, warna, 2)   # garis tepi objek, tebal 2 px

        # Teks diletakkan 8 px di atas kotak pembatas objek;
        # max(..., 15) menjaga teks tidak keluar dari tepi atas gambar.
        x, y, _, _ = cv2.boundingRect(objek["kontur"])
        posisi_teks = (x, max(y - 8, 15))
        cv2.putText(hasil, objek["bentuk"], posisi_teks, cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2, cv2.LINE_AA)
    return hasil
