# =============================================================================
# klasifikasi.py - LANGKAH 3: KLASIFIKASI
# Menentukan jenis bentuk (lingkaran, segitiga, kotak, bintang, segilima) dari
# fitur hasil langkah 2, memakai aturan if-else (rule-based, tanpa Machine Learning).
# =============================================================================

# Daftar kelas bentuk. Urutan ini juga dipakai untuk urutan keluaran di terminal.
KELAS_BENTUK = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]

# Ambang batas hasil kalibrasi pada dataset (lihat tabel fitur dari `python main.py dataset -v`):
# - soliditas bintang 0,38-0,56, bentuk cembung lain 0,97-1,00  -> ambang di tengah = 0,80
# - kebulatan lingkaran 0,88-0,90                               -> ambang 0,80
# - rasio aspek lingkaran 1,00 (lebar = tinggi)                  -> ambang 1,20
SOLIDITAS_BINTANG = 0.80
KEBULATAN_LINGKARAN = 0.80
RASIO_ASPEK_LINGKARAN = 1.20


# Menentukan nama bentuk dari dict fitur.
# Aturan diperiksa berurutan dari atas; aturan pertama yang terpenuhi langsung dipakai.
# Jika tidak ada aturan yang cocok, objek diberi label "tidak_dikenali".
def tentukan_bentuk(fitur):
    # Aturan 1 - Bintang: punya lekukan ke dalam, sehingga luasnya jauh lebih kecil
    # dari selubung cembungnya (soliditas rendah). Dicek paling awal karena bintang
    # juga punya banyak titik sudut (10) yang bisa tertukar dengan lingkaran.
    if fitur["soliditas"] < SOLIDITAS_BINTANG:
        return "bintang"

    # Aturan 2-4 - Bentuk cembung dibedakan dari jumlah titik sudutnya.
    if fitur["jumlah_sudut"] == 3:
        return "segitiga"
    if fitur["jumlah_sudut"] == 4:
        return "kotak"          # persegi dan persegi panjang sama-sama 4 sudut
    if fitur["jumlah_sudut"] == 5:
        return "segilima"

    # Aturan 5 - Lingkaran: tidak punya sudut tegas (titik sudutnya banyak),
    # bentuknya bulat (kebulatan tinggi), dan lebarnya sama dengan tingginya.
    if fitur["kebulatan"] >= KEBULATAN_LINGKARAN and fitur["rasio_aspek"] <= RASIO_ASPEK_LINGKARAN:
        return "lingkaran"

    return "tidak_dikenali"
