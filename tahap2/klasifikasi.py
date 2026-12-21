KELAS_OBJEK = ["eraser", "lead_refill", "marker", "pencil", "ruler"]


def tentukan_objek(fitur):
    rasio = fitur["rasio_aspek"]
    extent = fitur["extent"]
    bulat = fitur["kebulatan"]
    solid = fitur["soliditas"]
    hue = fitur["hue_rata"]
    sat = fitur["saturasi_rata"]
    val = fitur["kecerahan_rata"]

    if (1.1 <= rasio <= 3.0 and bulat >= 0.55 and solid >= 0.85
            and extent >= 0.70 and sat <= 50 and val >= 130):
        return "eraser"

    if (2.6 <= rasio <= 5.8 and solid >= 0.85 and extent >= 0.65
            and 115 <= hue <= 160 and sat >= 50 and val <= 130):
        return "lead_refill"

    if (5.8 <= rasio <= 10.0 and solid >= 0.80 and extent >= 0.65
            and 30 <= sat <= 100 and 100 <= val <= 200):
        return "marker"

    if (9.0 <= rasio <= 14.0 and solid >= 0.90 and extent >= 0.80
            and sat <= 35 and val >= 170):
        return "ruler"

    if (rasio >= 12.5 and bulat <= 0.22 and solid >= 0.85
            and extent >= 0.65 and 60 <= hue <= 115 and sat >= 85 and val <= 125):
        return "pencil"

    return "tidak_dikenali"
