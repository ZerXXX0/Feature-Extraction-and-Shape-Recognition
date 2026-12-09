# =============================================================================
# uji.py - PENGUJIAN
# Menjalankan deteksi pada setiap gambar di dataset/, lalu memeriksa hasilnya
# objek demi objek terhadap kunci jawaban di dataset/ground_truth.json.
# Setiap objek di kunci punya satu titik (x, y); objek hasil deteksi yang konturnya
# memuat titik itu dianggap sebagai objek yang sama, lalu bentuknya dibandingkan.
# Mencetak [BENAR]/[SALAH] per gambar, daftar kesalahan, dan rekap akurasi.
#
# Cara pakai:
#     python uji.py
# =============================================================================

import json
import os

import cv2

from main import deteksi_bentuk

FOLDER_DATASET = "dataset"


# Membaca kunci jawaban dari ground_truth.json.
# Bentuk datanya: {nama_file: [{"bentuk": ..., "x": ..., "y": ...}, ...]}.
def baca_kunci(folder=FOLDER_DATASET):
    with open(os.path.join(folder, "ground_truth.json"), encoding="utf-8") as f:
        return json.load(f)


# Mencari objek hasil deteksi yang konturnya memuat titik (x, y).
# Mengembalikan nomor urut objek tersebut, atau None jika tidak ada (objek tidak terdeteksi).
def cari_objek_di_titik(daftar_objek, x, y):
    for nomor, objek in enumerate(daftar_objek):
        # pointPolygonTest >= 0 berarti titik berada di dalam kontur atau tepat di garisnya
        if cv2.pointPolygonTest(objek["kontur"], (float(x), float(y)), False) >= 0:
            return nomor
    return None


# Memeriksa satu gambar: setiap objek di kunci dicocokkan dengan objek hasil deteksi.
# Mengembalikan jumlah objek yang bentuknya benar dan daftar kesalahan (teks).
def periksa_gambar(daftar_objek, kunci):
    jumlah_benar = 0
    kesalahan = []
    nomor_terpakai = []                                 # objek deteksi yang sudah punya pasangan di kunci

    for item in kunci:
        posisi = f"({item['x']}, {item['y']})"
        nomor = cari_objek_di_titik(daftar_objek, item["x"], item["y"])
        if nomor is None:
            kesalahan.append(f"{item['bentuk']} di {posisi} tidak terdeteksi")
            continue

        nomor_terpakai.append(nomor)
        bentuk_terdeteksi = daftar_objek[nomor]["bentuk"]
        if bentuk_terdeteksi == item["bentuk"]:
            jumlah_benar += 1
        else:
            kesalahan.append(f"{item['bentuk']} di {posisi} terbaca {bentuk_terdeteksi}")

    # Objek hasil deteksi yang tidak cocok dengan kunci mana pun = deteksi berlebih (misalnya derau).
    for nomor, objek in enumerate(daftar_objek):
        if nomor not in nomor_terpakai:
            x, y, _, _ = cv2.boundingRect(objek["kontur"])
            kesalahan.append(f"objek berlebih di sekitar ({x}, {y}) terbaca {objek['bentuk']}")

    return jumlah_benar, kesalahan


# Menguji semua gambar yang ada di kunci jawaban, lalu mencetak rekap:
# berapa gambar yang seluruh objeknya benar, dan berapa persen objek yang bentuknya benar.
def main():
    kunci_semua = baca_kunci()
    total_benar = 0
    total_objek = 0
    jumlah_gambar_sesuai = 0

    for nama_file, kunci in kunci_semua.items():
        _, daftar_objek = deteksi_bentuk(os.path.join(FOLDER_DATASET, nama_file))
        jumlah_benar, kesalahan = periksa_gambar(daftar_objek, kunci)
        total_benar += jumlah_benar
        total_objek += len(kunci)

        status = "SALAH" if kesalahan else "BENAR"
        print(f"[{status}] {nama_file}: {jumlah_benar}/{len(kunci)} objek benar")
        for teks in kesalahan:
            print(f"        - {teks}")
        if not kesalahan:
            jumlah_gambar_sesuai += 1

    print()
    print(f"Gambar seluruhnya benar : {jumlah_gambar_sesuai}/{len(kunci_semua)}")
    print(f"Objek terdeteksi benar  : {total_benar}/{total_objek} ({100 * total_benar / total_objek:.1f}%)")


if __name__ == "__main__":
    main()
