import json
import os

from klasifikasi import KELAS_OBJEK
from main import deteksi_objek, hitung_jumlah

FOLDER_TESTING = os.path.join("dataset", "testing")


def baca_kunci(folder=FOLDER_TESTING):
    with open(os.path.join(folder, "ground_truth.json"), encoding="utf-8") as f:
        return json.load(f)


def periksa_gambar(jumlah_deteksi, kunci):
    jumlah_benar = 0
    kesalahan = []
    for kelas, seharusnya in kunci.items():
        terdeteksi = jumlah_deteksi.get(kelas, 0)
        jumlah_benar += min(seharusnya, terdeteksi)
        if seharusnya != terdeteksi:
            kesalahan.append(f"{kelas}: seharusnya {seharusnya}, terdeteksi {terdeteksi}")

    for kelas in KELAS_OBJEK:
        if kelas not in kunci and jumlah_deteksi[kelas] > 0:
            kesalahan.append(f"{kelas}: seharusnya 0, terdeteksi {jumlah_deteksi[kelas]}")
    return jumlah_benar, kesalahan


def tambah_rekap_kelas(rekap, jumlah_deteksi, kunci):
    for kelas, seharusnya in kunci.items():
        if kelas not in rekap:
            rekap[kelas] = {"benar": 0, "total": 0}
        rekap[kelas]["benar"] += min(seharusnya, jumlah_deteksi.get(kelas, 0))
        rekap[kelas]["total"] += seharusnya


def cetak_rekap_kelas(rekap):
    print("Rekap per kelas:")
    for kelas, nilai in rekap.items():
        persen = (100 * nilai["benar"] / nilai["total"]) if nilai["total"] > 0 else 0.0
        print(f"  {kelas:<16} {nilai['benar']}/{nilai['total']} ({persen:.1f}%)")


def main():
    kunci_semua = baca_kunci()
    rekap = {}
    total_benar = 0
    total_objek = 0
    jumlah_gambar_sesuai = 0

    for nama_file, kunci in kunci_semua.items():
        _, daftar_objek, _ = deteksi_objek(os.path.join(FOLDER_TESTING, nama_file))
        jumlah_deteksi = hitung_jumlah(daftar_objek)
        jumlah_benar, kesalahan = periksa_gambar(jumlah_deteksi, kunci)
        tambah_rekap_kelas(rekap, jumlah_deteksi, kunci)

        jumlah_objek = sum(kunci.values())
        total_benar += jumlah_benar
        total_objek += jumlah_objek

        status = "SALAH" if kesalahan else "BENAR"
        print(f"[{status}] {nama_file}: {jumlah_benar}/{jumlah_objek} objek benar")
        for teks in kesalahan:
            print(f"        - {teks}")
        if not kesalahan:
            jumlah_gambar_sesuai += 1

    print()
    cetak_rekap_kelas(rekap)
    print()
    print(f"Gambar seluruhnya benar : {jumlah_gambar_sesuai}/{len(kunci_semua)}")
    persentase = (100 * total_benar / total_objek) if total_objek > 0 else 0.0
    print(f"Objek terdeteksi benar  : {total_benar}/{total_objek} ({persentase:.1f}%)")


if __name__ == "__main__":
    main()
