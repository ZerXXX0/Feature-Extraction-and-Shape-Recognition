import cv2

WARNA_KELAS = {
    "lingkaran": (255, 180, 0),
    "segitiga": (0, 210, 0),
    "kotak": (0, 140, 255),
    "bintang": (0, 225, 255),
    "segilima": (235, 80, 220),
    "tidak_dikenali": (0, 0, 255),
}


def gambar_label(citra, daftar_objek):
    hasil = citra.copy()
    for objek in daftar_objek:
        warna = WARNA_KELAS[objek["bentuk"]]
        cv2.drawContours(hasil, [objek["kontur"]], -1, warna, 2)

        x, y, _, _ = cv2.boundingRect(objek["kontur"])
        posisi_teks = (x, max(y - 8, 15))
        cv2.putText(hasil, objek["bentuk"], posisi_teks, cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2, cv2.LINE_AA)
    return hasil
