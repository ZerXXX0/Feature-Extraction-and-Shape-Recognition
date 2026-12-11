KELAS_BENTUK = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]

SOLIDITAS_BINTANG = 0.80
KEBULATAN_LINGKARAN = 0.80
RASIO_ASPEK_LINGKARAN = 1.20


def tentukan_bentuk(fitur):
    if fitur["soliditas"] < SOLIDITAS_BINTANG:
        return "bintang"

    if fitur["jumlah_sudut"] == 3:
        return "segitiga"
    if fitur["jumlah_sudut"] == 4:
        return "kotak"
    if fitur["jumlah_sudut"] == 5:
        return "segilima"

    if fitur["kebulatan"] >= KEBULATAN_LINGKARAN and fitur["rasio_aspek"] <= RASIO_ASPEK_LINGKARAN:
        return "lingkaran"

    return "tidak_dikenali"
