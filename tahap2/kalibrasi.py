import os

from main import daftar_file_citra, deteksi_objek

FOLDER_KALIBRASI = os.path.join("dataset", "kalibrasi")

FITUR_DICATAT = [
    "jumlah_sudut", "rasio_aspek", "extent", "kebulatan", "soliditas", "eksentrisitas",
    "jumlah_lubang", "bilangan_euler",
    "hu_1", "hu_2", "hu_3", "hu_4", "hu_5", "hu_6", "hu_7",
    "hue_rata", "hue_simpangan", "hue_kemiringan",
    "saturasi_rata", "saturasi_simpangan", "saturasi_kemiringan",
    "kecerahan_rata", "kecerahan_simpangan", "kecerahan_kemiringan",
]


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


def cetak_profil(daftar_fitur):
    judul = f"  {'fitur':<22}"
    for nama_file, _ in daftar_fitur:
        judul += f"{nama_file[:12]:>13}"
    print(judul + f"{'min':>10}{'maks':>10}{'rata-rata':>11}")

    for nama in FITUR_DICATAT:
        nilai = [fitur[nama] for _, fitur in daftar_fitur]
        baris = f"  {nama:<22}"
        for angka in nilai:
            baris += f"{angka:>13.2f}"
        print(baris + f"{min(nilai):>10.2f}{max(nilai):>10.2f}{sum(nilai) / len(nilai):>11.2f}")


def main():
    for nama_kelas in sorted(os.listdir(FOLDER_KALIBRASI)):
        folder_kelas = os.path.join(FOLDER_KALIBRASI, nama_kelas)
        if not os.path.isdir(folder_kelas):
            continue

        print(f"=== {nama_kelas} ===")
        daftar_fitur = kumpulkan_fitur_kelas(folder_kelas)
        if daftar_fitur:
            cetak_profil(daftar_fitur)
        print()


if __name__ == "__main__":
    main()
