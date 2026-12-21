import os

from main import daftar_file_citra, deteksi_objek

FOLDER_KALIBRASI = os.path.join("dataset", "kalibrasi")

FITUR_DICATAT = ["jumlah_sudut", "rasio_aspek", "extent", "kebulatan", "soliditas",
                 "jumlah_lubang", "hue", "saturasi", "kecerahan"]


def ambil_objek_terbesar(daftar_objek):
    terbesar = None
    for objek in daftar_objek:
        if terbesar is None or objek["fitur"]["luas"] > terbesar["fitur"]["luas"]:
            terbesar = objek
    return terbesar


def kumpulkan_fitur_kelas(folder_kelas):
    daftar_fitur = []
    for path in daftar_file_citra(folder_kelas):
        _, daftar_objek, _ = deteksi_objek(path)
        objek = ambil_objek_terbesar(daftar_objek)
        if objek is None:
            print(f"  [PERINGATAN] tidak ada objek di {os.path.basename(path)}")
            continue
        daftar_fitur.append((os.path.basename(path), objek["fitur"]))
    return daftar_fitur


def cetak_sampel(daftar_fitur):
    print(f"  {'file':<22}" + "".join(f"{nama[:9]:>10}" for nama in FITUR_DICATAT))
    for nama_file, fitur in daftar_fitur:
        print(f"  {nama_file[:22]:<22}" + "".join(f"{fitur[nama]:>10.2f}" for nama in FITUR_DICATAT))


def cetak_rentang(daftar_fitur):
    for nama in FITUR_DICATAT:
        nilai = [fitur[nama] for _, fitur in daftar_fitur]
        print(f"  {nama:<14} min={min(nilai):>8.2f}  maks={max(nilai):>8.2f}")


def main():
    for nama_kelas in sorted(os.listdir(FOLDER_KALIBRASI)):
        folder_kelas = os.path.join(FOLDER_KALIBRASI, nama_kelas)
        if not os.path.isdir(folder_kelas):
            continue

        print(f"=== {nama_kelas} ===")
        daftar_fitur = kumpulkan_fitur_kelas(folder_kelas)
        if not daftar_fitur:
            continue
        cetak_sampel(daftar_fitur)
        print("  rentang:")
        cetak_rentang(daftar_fitur)
        print()


if __name__ == "__main__":
    main()
