"""Halaman panduan: menjelaskan cara kerja Tahap 1 dan Tahap 2 dengan visual interaktif.

Semua gambar dan angka di halaman ini dihitung ulang dari foto dan modul asli di
folder tahap1/ dan tahap2/, bukan gambar statis.
"""

import math
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

LEBAR_PREVIEW = 1000

# Urutan dan batas sama persis dengan tahap2/klasifikasi.py (dicek otomatis di tab "Aturan").
# Setiap syarat: (nama fitur, label, batas bawah, batas atas); None berarti tidak dibatasi.
ATURAN = [
    ("eraser", [
        ("rasio_aspek", "Rasio aspek", 1.1, 3.0),
        ("kebulatan", "Kebulatan", 0.55, None),
        ("soliditas", "Soliditas", 0.85, None),
        ("extent", "Extent", 0.70, None),
        ("saturasi_rata", "Saturasi (S)", None, 50),
        ("kecerahan_rata", "Kecerahan (V)", 130, None),
    ]),
    ("lead_refill", [
        ("rasio_aspek", "Rasio aspek", 2.6, 5.8),
        ("soliditas", "Soliditas", 0.85, None),
        ("extent", "Extent", 0.65, None),
        ("hue_rata", "Hue (H)", 115, 160),
        ("saturasi_rata", "Saturasi (S)", 50, None),
        ("kecerahan_rata", "Kecerahan (V)", None, 130),
    ]),
    ("marker", [
        ("rasio_aspek", "Rasio aspek", 5.8, 10.0),
        ("soliditas", "Soliditas", 0.80, None),
        ("extent", "Extent", 0.65, None),
        ("saturasi_rata", "Saturasi (S)", 30, 100),
        ("kecerahan_rata", "Kecerahan (V)", 100, 200),
    ]),
    ("ruler", [
        ("rasio_aspek", "Rasio aspek", 9.0, 14.0),
        ("soliditas", "Soliditas", 0.90, None),
        ("extent", "Extent", 0.80, None),
        ("saturasi_rata", "Saturasi (S)", None, 35),
        ("kecerahan_rata", "Kecerahan (V)", 170, None),
    ]),
    ("pencil", [
        ("rasio_aspek", "Rasio aspek", 12.5, None),
        ("kebulatan", "Kebulatan", None, 0.22),
        ("soliditas", "Soliditas", 0.85, None),
        ("extent", "Extent", 0.65, None),
        ("hue_rata", "Hue (H)", 60, 115),
        ("saturasi_rata", "Saturasi (S)", 85, None),
        ("kecerahan_rata", "Kecerahan (V)", None, 125),
    ]),
]

NAMA_TAHAPAN = [
    ("citra", "1. Asli", "Foto yang sudah diperkecil ke 1000 piksel."),
    ("halus", "2. Halus", "Gaussian blur 5×5 meredam bintik derau kamera."),
    ("latar", "3. Latar", "Tebakan meja kosong: objek hilang, tersisa warna dan gradasi cahaya meja."),
    ("selisih", "4. Selisih", "Seberapa beda foto dari meja kosong. Makin terang, makin mungkin objek."),
    ("biner", "5. Biner", "Putih = objek, hitam = latar (threshold cahaya Otsu OR threshold warna)."),
    ("opening", "6. Opening", "Bintik putih kecil dibuang."),
    ("closing", "7. Closing", "Lubang hitam kecil di dalam objek ditutup."),
    ("hasil", "8. Hasil", "Kontur, label kelas, dan hitungan akhir."),
]


# --------------------------------------------------------------------------- inti


@st.cache_data(max_entries=16, show_spinner=False)
def muat_foto(_m2, path):
    pra = _m2["pra_proses"]
    return pra.perkecil_citra(pra.baca_citra(path))


def proses(m2, citra, ukuran_median=51, kernel=5, ukuran_blur=5):
    """Pipeline Tahap 2 yang sama dengan tahap2/main.py, dengan tiga parameter yang bisa diubah."""
    pra = m2["pra_proses"]
    fit = m2["fitur"]
    kls = m2["klasifikasi"]
    vis = m2["visualisasi"]

    halus = cv2.GaussianBlur(citra, (ukuran_blur, ukuran_blur), 0) if ukuran_blur > 1 else citra.copy()
    tinggi, lebar = halus.shape[:2]
    kecil = cv2.resize(
        halus,
        (max(1, lebar // pra.SKALA_LATAR), max(1, tinggi // pra.SKALA_LATAR)),
        interpolation=cv2.INTER_AREA,
    )
    latar = cv2.resize(cv2.medianBlur(kecil, ukuran_median), (lebar, tinggi), interpolation=cv2.INTER_LINEAR)

    selisih_cahaya, selisih_kroma = pra.hapus_latar(halus, latar)
    cahaya_u8 = np.clip(selisih_cahaya, 0, 255).astype(np.uint8)
    ambang_otsu, biner_cahaya = cv2.threshold(cahaya_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    median_kroma = float(np.median(selisih_kroma))
    mad_kroma = max(float(np.median(np.abs(selisih_kroma - median_kroma))), 0.5)
    ambang_kroma = max(median_kroma + pra.FAKTOR_AMBANG_KROMA * 1.4826 * mad_kroma, pra.AMBANG_KROMA_MIN)
    biner_kroma = (selisih_kroma > ambang_kroma).astype(np.uint8) * 255
    biner = cv2.bitwise_or(biner_cahaya, biner_kroma)

    elemen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    setelah_opening = cv2.morphologyEx(biner, cv2.MORPH_OPEN, elemen)
    setelah_closing = cv2.morphologyEx(setelah_opening, cv2.MORPH_CLOSE, elemen)

    objek = []
    for kontur, lubang in fit.cari_kontur(setelah_closing):
        f = fit.hitung_fitur(citra, kontur, lubang)
        objek.append({"kelas": kls.tentukan_objek(f), "fitur": f, "kontur": kontur, "lubang": lubang})

    return {
        "citra": citra,
        "halus": halus,
        "latar": latar,
        "selisih": pra.gabung_selisih_visual(selisih_cahaya, selisih_kroma),
        "selisih_cahaya": selisih_cahaya,
        "selisih_kroma": selisih_kroma,
        "biner_cahaya": biner_cahaya,
        "biner_kroma": biner_kroma,
        "ambang_otsu": float(ambang_otsu),
        "ambang_kroma": float(ambang_kroma),
        "biner": biner,
        "opening": setelah_opening,
        "closing": setelah_closing,
        "objek": objek,
        "hasil": vis.gambar_label(citra, objek),
    }


@st.cache_data(max_entries=4, show_spinner=False)
def jalankan(_m2, path, ukuran_median=51, kernel=5, ukuran_blur=5):
    return proses(_m2, muat_foto(_m2, path), ukuran_median, kernel, ukuran_blur)


@st.cache_data(max_entries=32, show_spinner=False)
def evaluasi_variasi(_m2, folder_testing, parameter, nilai):
    """Jalankan seluruh foto uji dengan satu parameter diubah; kembalikan ringkasan kecil."""
    uji = _m2["uji"]
    mn = _m2["main"]
    benar_total = 0
    objek_total = 0
    gagal_satu_objek = []
    for nama, kunci in uji.baca_kunci(folder_testing).items():
        citra = muat_foto(_m2, os.path.join(folder_testing, nama))
        hasil = proses(_m2, citra, **{parameter: nilai})
        benar, salah = uji.periksa_gambar(mn.hitung_jumlah(hasil["objek"]), kunci)
        benar_total += benar
        objek_total += sum(kunci.values())
        if salah and not nama.startswith("multi"):
            gagal_satu_objek.append(nama)
    return {"benar": benar_total, "total": objek_total, "gagal": gagal_satu_objek}


def tabel_variasi(m2, folder_testing, parameter, daftar_nilai, judul_nilai, kunci_tombol):
    """Tombol yang menjalankan percobaan 'ubah satu parameter' pada seluruh foto uji."""
    if not st.button("Jalankan percobaan pada seluruh foto uji", key=kunci_tombol, icon=":material/play_arrow:"):
        st.caption("Percobaan ini memproses ulang 13 foto uji untuk tiap nilai, jadi butuh beberapa detik.")
        return
    baris = []
    kemajuan = st.progress(0.0, text="Memproses foto uji…")
    for nomor, nilai in enumerate(daftar_nilai, start=1):
        ringkas = evaluasi_variasi(m2, folder_testing, parameter, nilai)
        baris.append({
            judul_nilai: f"{nilai}×{nilai}" if parameter == "kernel" else nilai,
            "Objek benar (13 foto)": f"{ringkas['benar']}/{ringkas['total']}",
            "Foto satu objek yang gagal": len(ringkas["gagal"]),
            "Nama foto gagal": ", ".join(ringkas["gagal"]) or "-",
        })
        kemajuan.progress(nomor / len(daftar_nilai), text=f"Selesai {nomor}/{len(daftar_nilai)}")
    kemajuan.empty()
    st.dataframe(
        baris,
        hide_index=True,
        alt=f"Hasil percobaan mengubah {judul_nilai.lower()}: nilai kecil membuat foto satu objek gagal",
    )


# ---------------------------------------------------------------------- pembantu gambar


def tampil(img, keterangan, alt):
    """Tampilkan gambar BGR (3 kanal) atau abu-abu (2D)."""
    if img.ndim == 3:
        st.image(img, caption=keterangan, alt=alt, channels="BGR", width="stretch")
    else:
        st.image(img, caption=keterangan, alt=alt, width="stretch")


def perbesar(img, faktor):
    return cv2.resize(img, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_NEAREST)


def ke_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def potong(img, pusat_x, pusat_y, lebar, tinggi):
    tinggi_img, lebar_img = img.shape[:2]
    x0 = int(min(max(pusat_x - lebar // 2, 0), max(lebar_img - lebar, 0)))
    y0 = int(min(max(pusat_y - tinggi // 2, 0), max(tinggi_img - tinggi, 0)))
    return img[y0:y0 + tinggi, x0:x0 + lebar], x0, y0


def titik_tepi(objek, bentuk_citra):
    """Satu titik di tepi objek terbesar, dipakai sebagai posisi awal pada contoh zoom."""
    if objek:
        terbesar = max(objek, key=lambda o: o["fitur"]["luas"])
        x, y = terbesar["kontur"][0][0]
        return int(x), int(y)
    return bentuk_citra[1] // 2, bentuk_citra[0] // 2


def hitung_komponen_dan_lubang(biner):
    jumlah_label, _ = cv2.connectedComponents((biner > 0).astype(np.uint8))
    _, hierarki = cv2.findContours(biner, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    lubang = 0 if hierarki is None else int(np.sum(hierarki[0][:, 3] != -1))
    return jumlah_label - 1, lubang


def format_angka(nilai, desimal=2):
    return f"{nilai:.{desimal}f}"


# --------------------------------------------------------------------------- tab


def bagian_alur(m2, data):
    st.markdown(
        "Program ini menjawab satu pertanyaan: **ada berapa benda dari tiap kelas di foto ini?** "
        "Caranya mirip orang menyortir alat tulis: (1) cari bendanya, (2) ukur tiap benda, "
        "(3) cocokkan ukuran dengan daftar ciri tiap kelas. Tidak ada Machine Learning, hanya "
        "pengukuran dan aturan if-else."
    )
    st.mermaid_chart(
        "flowchart LR\n"
        "  A[Foto] --> B[Perkecil dan blur]\n"
        "  B --> C[Tebak meja kosong]\n"
        "  C --> D[Selisih foto dan meja]\n"
        "  D --> E[Hitam-putih]\n"
        "  E --> F[Bersihkan]\n"
        "  F --> G[Kontur tiap objek]\n"
        "  G --> H[Ukur fitur]\n"
        "  H --> I[Aturan if-else]\n"
        "  I --> J[Hitung per kelas]",
        alt="Alur program: foto diperkecil dan diburamkan, meja kosong ditebak, selisih diubah jadi hitam-putih, "
            "dibersihkan, tiap objek diukur dan dicocokkan dengan aturan lalu dihitung per kelas",
    )
    st.subheader("Contoh nyata pada foto pilihan")
    with st.grid(4, gap="small"):
        for kunci, judul, penjelasan in NAMA_TAHAPAN:
            with st.container(border=True):
                st.markdown(f"**{judul}**")
                tampil(data[kunci], None, f"Tahap {judul} pada foto contoh: {penjelasan}")
                st.caption(penjelasan)
    mn = m2["main"]
    st.code(mn.format_hasil(mn.hitung_jumlah(data["objek"])), language=None)
    st.caption("Tab di atas menjelaskan tiap langkah satu per satu, dan semuanya bisa diutak-atik.")


def bagian_piksel(data):
    st.markdown(
        "Foto bagi komputer hanyalah **tabel angka**. Tiap kotak kecil (piksel) menyimpan 3 angka dari 0 sampai 255: "
        "**B**iru, **H**ijau, **M**erah (OpenCV memakai urutan *BGR*). Hitam adalah `(0, 0, 0)` dan putih `(255, 255, 255)`. "
        "Foto ponsel 4096×3072 piksel berarti lebih dari 12 juta kotak, jadi program memperkecilnya ke 1000 piksel dulu."
    )
    citra = data["citra"]
    tinggi, lebar = citra.shape[:2]
    x_awal, y_awal = titik_tepi(data["objek"], citra.shape)
    nama = st.session_state.get("panduan_foto", "")
    kol_geser, kol_gambar = st.columns([1, 2], vertical_alignment="center")
    with kol_geser:
        x = st.slider("Posisi kiri-kanan (X)", 0, lebar - 8, min(x_awal, lebar - 8), key=f"px_x_{nama}")
        y = st.slider("Posisi atas-bawah (Y)", 0, tinggi - 8, min(y_awal, tinggi - 8), key=f"px_y_{nama}")
        b, g, r = (int(v) for v in citra[y + 4, x + 4])
        st.metric("Piksel di tengah kotak", f"B={b}  G={g}  R={r}", border=True)
    with kol_gambar:
        peta = citra.copy()
        cv2.rectangle(peta, (x - 6, y - 6), (x + 14, y + 14), (0, 0, 255), 3)
        tampil(peta, "Kotak merah menandai 8×8 piksel yang diperbesar di bawah", "Foto contoh dengan kotak merah di posisi yang dipilih")
    potongan = citra[y:y + 8, x:x + 8]
    kiri, kanan = st.columns(2)
    with kiri:
        tampil(perbesar(potongan, 30), "8×8 piksel diperbesar 30 kali", "Delapan kali delapan piksel yang diperbesar, terlihat sebagai kotak-kotak warna")
    with kanan:
        abu = cv2.cvtColor(potongan, cv2.COLOR_BGR2GRAY)
        st.markdown("**Kecerahan tiap kotak (0 = hitam, 255 = putih)**")
        st.dataframe(
            pd.DataFrame(abu),
            alt="Tabel 8 kali 8 berisi tingkat kecerahan tiap piksel, angka berubah tajam di tepi objek",
        )
    st.info("Geser kotak ke tepi sebuah objek: angka pada tabel berubah tajam di tepi. Perubahan tajam itulah yang dicari program.", icon=":material/lightbulb:")


def bagian_blur(m2, data):
    st.markdown(
        "**Kenapa diburamkan?** Kamera menambahkan bintik acak kecil (*derau*). Kalau program membandingkan piksel satu per satu, "
        "bintik itu terbaca sebagai tepi palsu. **Blur** mengganti tiap piksel dengan *rata-rata berbobot* tetangganya, "
        "sehingga bintik acak saling menghapus."
    )
    st.markdown(
        "Pada **Gaussian blur**, bobotnya berbentuk lonceng: piksel itu sendiri dan tetangga dekat berpengaruh besar, tetangga jauh kecil. "
        "Program memakai jendela 5×5."
    )
    ukuran = st.select_slider("Ukuran jendela blur", options=[1, 3, 5, 9, 15, 25], value=5, key="blur_ukuran", help="1 berarti tanpa blur. Program memakai 5.")
    kol_grafik, kol_info = st.columns([3, 2], vertical_alignment="center")
    bobot = cv2.getGaussianKernel(ukuran, 0).flatten()
    with kol_grafik:
        tabel = pd.DataFrame({"posisi": [f"{i - ukuran // 2:+d}" for i in range(ukuran)], "bobot": bobot})
        st.echarts_chart(
            {
                "dataset": {"source": tabel},
                "xAxis": {"type": "category", "name": "Jarak dari piksel tengah"},
                "yAxis": {"name": "Bobot", "max": 1},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "series": [{"type": "bar", "encode": {"x": "posisi", "y": "bobot"}}],
            },
            height=260,
            alt=f"Bobot Gaussian untuk jendela {ukuran}: piksel tengah paling berpengaruh, makin jauh makin kecil",
        )
    with kol_info:
        st.metric("Bobot piksel tengah", f"{bobot[ukuran // 2] * 100:.0f}%", border=True)
        st.latex(r"G(x)=\frac{1}{\sqrt{2\pi}\,\sigma}\,e^{-\frac{x^{2}}{2\sigma^{2}}}")
        st.caption("Jendela lebih besar berarti blur lebih kuat. Sigma dipilih otomatis oleh OpenCV dari ukuran jendela.")
    citra = data["citra"]
    x, y = titik_tepi(data["objek"], citra.shape)
    asli, _, _ = potong(citra, x, y, 120, 80)
    buram = cv2.GaussianBlur(citra, (ukuran, ukuran), 0) if ukuran > 1 else citra
    buram_potong, _, _ = potong(buram, x, y, 120, 80)
    kiri, kanan = st.columns(2)
    with kiri:
        tampil(perbesar(asli, 5), "Sebelum blur (diperbesar 5 kali)", "Potongan tepi objek sebelum diburamkan, bintik derau terlihat")
    with kanan:
        tampil(perbesar(buram_potong, 5), f"Sesudah blur {ukuran}×{ukuran}", f"Potongan yang sama sesudah blur {ukuran} kali {ukuran}, lebih halus")
    st.caption("Terlalu kuat juga merugikan: tepi objek ikut kabur dan objek kecil bisa hilang. Ukuran 5×5 adalah kompromi.")


def bagian_median(m2, folder_testing, path, data_awal):
    st.markdown(
        "Pertanyaan kuncinya: **piksel mana yang objek, piksel mana meja?** Satu batas kecerahan tetap (misal 'lebih gelap dari 100 = objek') "
        "gagal karena cahaya meja tidak rata. Jadi program menebak dulu **bagaimana foto ini kalau bendanya tidak ada**."
    )
    st.markdown(
        "Caranya: perkecil foto 10×, lalu ganti tiap piksel dengan **median** (nilai tengah) dari jendela di sekelilingnya, lalu perbesar lagi. "
        "Median tahan terhadap *pencilan*: objek kecil di dalam jendela kalah suara dari meja yang jauh lebih banyak."
    )
    with st.container(border=True):
        st.markdown("**Mainan: rata-rata vs median**")
        nilai = st.slider("Nilai satu piksel 'aneh' (misal bagian objek)", 0, 255, 200, key="median_aneh")
        deret = [10, 12, 11, nilai, 12]
        kiri, tengah, kanan = st.columns(3, vertical_alignment="center")
        kiri.markdown("Lima piksel dalam jendela: " + ", ".join(f"`{v}`" for v in deret))
        tengah.metric("Rata-rata", f"{np.mean(deret):.1f}", help="Ikut tertarik oleh nilai aneh.")
        kanan.metric("Median", f"{np.median(deret):.0f}", help="Hampir tidak berubah.")
    ukuran = st.select_slider(
        "Ukuran jendela median (pada foto yang sudah diperkecil 10×)",
        options=[5, 11, 25, 51, 71, 99],
        value=51,
        key="median_ukuran",
        help="Program memakai 51.",
    )
    data = jalankan(m2, path, ukuran_median=ukuran)
    kolom = st.columns(4)
    isi = [
        (data["citra"], "Foto", "Foto contoh"),
        (data["latar"], "Tebakan meja kosong", "Tebakan meja kosong dari median, objek menghilang jika jendela cukup besar"),
        (data["biner"], "Hasil hitam-putih", "Hasil pemisahan objek dari latar dengan jendela median yang dipilih"),
        (data["hasil"], "Hasil deteksi", "Hasil deteksi dengan jendela median yang dipilih"),
    ]
    for k, (img, ket, alt) in zip(kolom, isi):
        with k:
            tampil(img, ket, alt)
    st.code(m2["main"].format_hasil(m2["main"].hitung_jumlah(data["objek"])), language=None)
    st.caption("Jendela kecil: objek besar ikut 'tertebak' sebagai meja, lalu terhapus saat dikurangkan. Jendela besar sampai batas tertentu aman.")
    st.subheader("Percobaan pada seluruh foto uji")
    st.markdown("Berapa jendela yang cukup? Klik tombol untuk mencobanya pada ke-13 foto uji.")
    tabel_variasi(m2, folder_testing, "ukuran_median", [5, 11, 25, 51, 71, 99], "Jendela median", "tombol_median")


def gradien_lab(sumbu):
    lab = np.full((1, 256, 3), 128, np.uint8)
    lab[0, :, 0] = 170
    lab[0, :, 1 if sumbu == "a" else 2] = np.arange(256)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.resize(bgr, (768, 48), interpolation=cv2.INTER_NEAREST)


def bagian_lab(m2, data):
    st.markdown(
        "Warna RGB mencampur **terang-gelap** dan **warna** jadi satu, sehingga bayangan (yang hanya menggelapkan) ikut mengubah ketiga angka. "
        "Ruang warna **Lab** memisahkannya:"
    )
    with st.container(horizontal=True):
        st.metric("L", "terang-gelap", border=True)
        st.metric("a", "hijau ↔ merah", border=True)
        st.metric("b", "biru ↔ kuning", border=True)
    kiri, kanan = st.columns(2)
    with kiri:
        tampil(gradien_lab("a"), "Sumbu a: hijau di kiri, merah keunguan di kanan", "Gradasi warna sumbu a dari hijau ke merah")
    with kanan:
        tampil(gradien_lab("b"), "Sumbu b: biru di kiri, kuning di kanan", "Gradasi warna sumbu b dari biru ke kuning")
    lab = cv2.cvtColor(data["halus"], cv2.COLOR_BGR2LAB)
    kolom = st.columns(3)
    for k, indeks, nama, alt in zip(
        kolom, range(3), ["L (terang-gelap)", "a (hijau-merah)", "b (biru-kuning)"],
        ["Kanal L: hanya kecerahan", "Kanal a: kehijauan sampai kemerahan, diregangkan agar terlihat", "Kanal b: kebiruan sampai kekuningan, diregangkan agar terlihat"],
    ):
        saluran = lab[:, :, indeks]
        if indeks:
            saluran = cv2.normalize(saluran, None, 0, 255, cv2.NORM_MINMAX)
        with k:
            tampil(saluran, nama, alt)
    st.subheader("Selisih terhadap meja kosong, dua cara")
    st.markdown(
        "Program membandingkan foto dengan tebakan meja kosong **dua kali**: sekali lewat selisih kecerahan (ΔL), "
        "sekali lewat jarak warna pada bidang (a, b). Sebuah piksel dianggap objek kalau **lolos salah satu**."
    )
    st.latex(r"\Delta C=\sqrt{(a_{foto}-a_{latar})^{2}+(b_{foto}-b_{latar})^{2}}")
    kolom = st.columns(3)
    isi = [
        (data["biner_cahaya"], f"Lolos selisih kecerahan (Otsu, ambang {data['ambang_otsu']:.0f})", "Hasil threshold selisih kecerahan"),
        (data["biner_kroma"], f"Lolos selisih warna (ambang {data['ambang_kroma']:.1f})", "Hasil threshold selisih warna"),
        (data["biner"], "Gabungan (OR)", "Gabungan kedua hasil: piksel objek yang lolos salah satu"),
    ]
    for k, (img, ket, alt) in zip(kolom, isi):
        with k:
            tampil(img, ket, alt)
    st.info(
        "Coba foto marker_test_1.jpg atau marker_test_2.jpg: spidol berwarna krem hampir sama terangnya dengan kain merah muda, "
        "jadi kolom kiri kehilangan sebagian badannya, tetapi selisih warna di kolom tengah menangkapnya. Tanpa threshold warna, "
        "kedua spidol tidak dikenali (akurasi turun jadi 8/10).",
        icon=":material/lightbulb:",
    )


def gambar_mainan_morfologi(kernel):
    mask = np.zeros((72, 72), np.uint8)
    mask[20:52, 16:56] = 255
    mask[33:36, 33:36] = 0
    mask[28, 44] = 0
    for titik in [(5, 5), (8, 64), (64, 8)]:
        mask[titik] = 255
    mask[63:65, 63:65] = 255
    elemen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    buka = cv2.morphologyEx(mask, cv2.MORPH_OPEN, elemen)
    tutup = cv2.morphologyEx(buka, cv2.MORPH_CLOSE, elemen)
    return mask, buka, tutup


def bagian_morfologi(m2, folder_testing, path):
    st.markdown(
        "Hasil hitam-putih masih kotor: ada **bintik putih** dari tekstur kain dan **lubang hitam** di dalam objek akibat tulisan atau pantulan cahaya. "
        "Dua operasi menggeser sebuah 'cap' kecil (elemen berbentuk elips) di seluruh gambar:"
    )
    with st.container(horizontal=True):
        st.markdown(":material/remove_circle: **Opening** = erosi lalu dilasi. Membuang bintik putih yang lebih kecil dari cap.")
        st.markdown(":material/add_circle: **Closing** = dilasi lalu erosi. Menutup lubang hitam yang lebih kecil dari cap.")
    st.caption("Program menjalankan opening dulu, lalu closing, memakai elips 5×5.")
    kernel = st.select_slider("Ukuran cap (kernel)", options=[1, 3, 5, 9, 15, 21], value=5, key="morf_kernel", help="Program memakai 5. Nilai 1 berarti tidak berbuat apa-apa.")
    st.subheader("Contoh sederhana")
    mask, buka, tutup = gambar_mainan_morfologi(kernel)
    kolom = st.columns(3)
    for k, img, ket in zip(kolom, [mask, buka, tutup], ["Awal: ada 4 bintik dan 2 lubang", "Sesudah opening", "Sesudah closing"]):
        with k:
            tampil(perbesar(img, 5), ket, f"Gambar mainan: {ket}")
    st.caption("Geser cap ke 15 atau 21: bentuk ikut rusak (sudut membulat, lubang melebar, objek menyusut jadi bulatan). Itu sebabnya cap tidak boleh terlalu besar.")
    st.subheader("Pada foto sungguhan")
    data = jalankan(m2, path, kernel=kernel)
    komponen_awal, lubang_awal = hitung_komponen_dan_lubang(data["biner"])
    komponen_buka, lubang_buka = hitung_komponen_dan_lubang(data["opening"])
    komponen_tutup, lubang_tutup = hitung_komponen_dan_lubang(data["closing"])
    kolom = st.columns(3)
    isi = [
        (data["biner"], "Sebelum", komponen_awal, lubang_awal),
        (data["opening"], "Sesudah opening", komponen_buka, lubang_buka),
        (data["closing"], "Sesudah closing", komponen_tutup, lubang_tutup),
    ]
    for k, (img, ket, komponen, lubang) in zip(kolom, isi):
        with k:
            tampil(img, ket, f"Hasil hitam-putih foto contoh: {ket}")
            st.metric("Bintik/komponen putih", komponen, border=True)
            st.metric("Lubang hitam", lubang, border=True)
    st.code(m2["main"].format_hasil(m2["main"].hitung_jumlah(data["objek"])), language=None)
    st.subheader("Percobaan pada seluruh foto uji")
    st.markdown("Ukuran cap yang terlalu besar mengubah bentuk objek sampai aturan klasifikasi tidak cocok lagi.")
    tabel_variasi(m2, folder_testing, "kernel", [3, 5, 9, 15], "Kernel morfologi", "tombol_kernel")


def gambar_sudut(biner, kontur, poligon):
    """Potongan objek: titik kontur kecil berwarna merah dan sudut hasil penyederhanaan bernomor hijau."""
    x, y, w, h = cv2.boundingRect(kontur)
    margin = 12
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    x1, y1 = min(x + w + margin, biner.shape[1]), min(y + h + margin, biner.shape[0])
    skala = max(1, min(8, 560 // max(x1 - x0, y1 - y0)))
    lembar = perbesar(cv2.cvtColor(biner[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR), skala)
    lembar = (lembar * 0.45).astype(np.uint8)

    def ke_lembar(p):
        return int((p[0] - x0) * skala + skala // 2), int((p[1] - y0) * skala + skala // 2)

    for p in kontur:
        cv2.circle(lembar, ke_lembar(p[0]), 1, (80, 80, 255), -1)
    sudut = [ke_lembar(p[0]) for p in poligon]
    cv2.polylines(lembar, [np.array(sudut, np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA)
    for urutan, t in enumerate(sudut, start=1):
        cv2.circle(lembar, t, 9, (0, 220, 0), -1, cv2.LINE_AA)
        cv2.putText(lembar, str(urutan), (t[0] + 10, t[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return lembar


def bagian_kontur_sudut(m1, folder_tahap1):
    st.markdown(
        "Gambar hitam-putih tidak punya 'sudut', hanya piksel. Sudut didapat dua langkah:"
    )
    st.markdown(
        "1. **Kontur.** `findContours` menelusuri tepi putih dan mencatat tiap piksel tepi sebagai titik `(x, y)`. Hasilnya daftar panjang titik.\n"
        "2. **Penyederhanaan.** `approxPolyDP` (algoritma *Douglas–Peucker*) mencari titik yang benar-benar menyimpang dari garis lurus. "
        "Titik yang menyimpang lebih dari **ε** disimpan sebagai sudut, sisanya dibuang."
    )
    st.latex(r"\varepsilon = \text{faktor} \times \text{keliling objek}")
    pra = m1["pra_proses"]
    fit = m1["fitur"]
    kls = m1["klasifikasi"]
    mn = m1["main"]
    daftar = [os.path.basename(p) for p in mn.daftar_file_citra(folder_tahap1)]
    kol_pilih, kol_geser = st.columns(2)
    with kol_pilih:
        nama = st.selectbox("Gambar Tahap 1", daftar, index=0, key="sudut_gambar")
    with kol_geser:
        faktor = st.slider("Faktor ε", 0.002, 0.100, 0.020, 0.002, format="%.3f", key="sudut_faktor", help="Program memakai 0.020.")
    citra, abu = pra.baca_citra(os.path.join(folder_tahap1, nama))
    biner = pra.ubah_ke_biner(abu)
    daftar_kontur = fit.cari_kontur(biner)
    if not daftar_kontur:
        st.warning("Tidak ada objek pada gambar ini.")
        return
    ringkasan = []
    for nomor, kontur in enumerate(daftar_kontur, start=1):
        keliling = cv2.arcLength(kontur, True)
        poligon = cv2.approxPolyDP(kontur, faktor * keliling, True)
        bentuk = kls.tentukan_bentuk(fit.hitung_fitur(kontur))
        ringkasan.append({"No": nomor, "Bentuk (aturan Tahap 1)": bentuk, "Titik kontur": len(kontur), "Sudut": len(poligon)})
    nomor = st.selectbox(
        "Objek yang diperbesar",
        [r["No"] for r in ringkasan],
        format_func=lambda n: f"Objek {n}: {ringkasan[n - 1]['Bentuk (aturan Tahap 1)']}",
        key="sudut_objek",
    )
    kontur = daftar_kontur[nomor - 1]
    keliling = cv2.arcLength(kontur, True)
    poligon = cv2.approxPolyDP(kontur, faktor * keliling, True)
    lembar = gambar_sudut(biner, kontur, poligon)
    kiri, kanan = st.columns([3, 2], vertical_alignment="center")
    with kiri:
        tampil(
            lembar,
            "Titik merah kecil = semua titik kontur. Lingkaran hijau bernomor = sudut hasil penyederhanaan.",
            f"Objek {nomor}: {len(kontur)} titik kontur disederhanakan menjadi {len(poligon)} sudut pada ε {faktor * keliling:.1f} piksel",
        )
    with kanan:
        st.metric("Titik kontur", len(kontur), border=True)
        st.metric("ε dalam piksel", f"{faktor * keliling:.1f}", border=True)
        st.metric("Sudut terdeteksi", len(poligon), border=True)
    st.dataframe(ringkasan, hide_index=True, alt="Jumlah titik kontur dan sudut tiap objek pada nilai ε yang dipilih")
    st.info(
        "ε terlalu kecil: bintik piksel jadi sudut palsu (kotak bisa jadi 6 atau 8 sudut). ε terlalu besar: sudut asli hilang "
        "(segilima jadi kotak). Lingkaran tidak punya sudut sungguhan, jadi hasilnya banyak sudut kecil dan program mengenalinya lewat kebulatan, "
        "bukan jumlah sudut.",
        icon=":material/lightbulb:",
    )


@st.cache_data(show_spinner=False)
def bentuk_acuan(_m2):
    """Bentuk sederhana dengan nilai fitur yang diukur oleh kode Tahap 2 yang sama."""
    fit = _m2["fitur"]
    ukuran = 160

    def poligon(titik):
        m = np.zeros((ukuran, ukuran), np.uint8)
        cv2.fillPoly(m, [np.array(titik, np.int32)], 255)
        return m

    persegi = np.zeros((ukuran, ukuran), np.uint8)
    cv2.rectangle(persegi, (30, 55), (130, 105), 255, -1)
    miring = poligon(cv2.boxPoints(((80, 80), (100, 50), 35)))
    lingkaran = np.zeros((ukuran, ukuran), np.uint8)
    cv2.circle(lingkaran, (80, 80), 55, 255, -1)
    segitiga = poligon([(80, 20), (20, 135), (140, 135)])
    huruf_l = poligon([(40, 20), (75, 20), (75, 100), (130, 100), (130, 135), (40, 135)])
    bintang = poligon([
        (80 + (62 if i % 2 == 0 else 26) * math.sin(i * math.pi / 5), 80 - (62 if i % 2 == 0 else 26) * math.cos(i * math.pi / 5))
        for i in range(10)
    ])
    daftar = [
        ("Persegi panjang", persegi), ("Persegi panjang miring", miring), ("Lingkaran", lingkaran),
        ("Segitiga", segitiga), ("Huruf L", huruf_l), ("Bintang", bintang),
    ]
    hasil = []
    dummy = np.zeros((ukuran, ukuran, 3), np.uint8)
    for nama, mask in daftar:
        kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        f = fit.hitung_fitur(dummy, max(kontur, key=cv2.contourArea), [])
        hasil.append((nama, ke_bgr(mask), f))
    return hasil


def gambar_ukur(citra, objek):
    kontur = objek["kontur"]
    kotak = cv2.boxPoints(cv2.minAreaRect(kontur))
    semua = np.vstack([kontur.reshape(-1, 2).astype(np.float32), kotak.astype(np.float32)])
    pad = 150
    kanvas = cv2.copyMakeBorder(citra, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    margin = 25
    x0 = max(int(semua[:, 0].min()) + pad - margin, 0)
    y0 = max(int(semua[:, 1].min()) + pad - margin, 0)
    x1 = min(int(semua[:, 0].max()) + pad + margin, kanvas.shape[1])
    y1 = min(int(semua[:, 1].max()) + pad + margin, kanvas.shape[0])
    lembar = (kanvas[y0:y1, x0:x1] * 0.55).astype(np.uint8)
    geser = np.array([x0 - pad, y0 - pad], np.int32)
    selubung = cv2.convexHull(kontur).astype(np.int32) - geser
    kotak_lembar = kotak.astype(np.int32) - geser
    cv2.polylines(lembar, [selubung], True, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.polylines(lembar, [kotak_lembar], True, (0, 220, 0), 3, cv2.LINE_AA)
    cv2.polylines(lembar, [kontur.astype(np.int32) - geser], True, (0, 0, 255), 2, cv2.LINE_AA)
    return lembar


def pilih_objek(data, kunci):
    objek = data["objek"]
    if not objek:
        st.warning("Tidak ada objek yang terdeteksi pada foto ini.")
        return None
    nomor = st.selectbox(
        "Objek pada foto contoh",
        range(len(objek)),
        format_func=lambda i: f"Objek {i + 1}: {objek[i]['kelas']} (rasio aspek {objek[i]['fitur']['rasio_aspek']:.1f})",
        key=kunci,
    )
    return objek[nomor]


def bagian_fitur(m2, data):
    st.markdown(
        "Setelah objek dipisahkan, program **mengukurnya**. Ukuran yang paling penting adalah tiga perbandingan luas dan satu perbandingan sisi. "
        "Angkanya hampir tidak berubah ketika objek diputar atau difoto dari jarak berbeda."
    )
    with st.expander("Penjelasan singkat tiga kotak/garis di gambar", expanded=False):
        st.markdown(
            "- Garis **merah** = kontur objek.\n"
            "- Garis **hijau** = kotak terkecil yang membungkus objek, boleh miring (`minAreaRect`).\n"
            "- Garis **kuning** = karet gelang yang meregang di sekeliling objek (*convex hull*)."
        )
    objek = pilih_objek(data, "fitur_objek")
    if objek is None:
        return
    f = objek["fitur"]
    kontur = objek["kontur"]
    (_, _), (lebar, tinggi), _ = cv2.minAreaRect(kontur)
    luas_kotak = lebar * tinggi
    luas_hull = cv2.contourArea(cv2.convexHull(kontur))
    kiri, kanan = st.columns([3, 2], vertical_alignment="top")
    with kiri:
        tampil(
            gambar_ukur(data["citra"], objek), "Merah: kontur. Hijau: kotak miring terkecil. Kuning: convex hull.",
            f"Objek {objek['kelas']} dengan kontur, kotak miring terkecil, dan convex hull digambar di atasnya",
        )
    with kanan:
        st.markdown(f"**Luas objek** = {f['luas']:,.0f} piksel, **keliling** = {f['keliling']:,.0f} piksel")
        st.markdown("**Extent**: seberapa penuh objek mengisi kotak hijau")
        st.latex(rf"\frac{{{f['luas']:,.0f}}}{{{luas_kotak:,.0f}}} = {f['extent']:.2f}")
        st.markdown("**Soliditas**: seberapa penuh objek mengisi karet gelang kuning (cekungan menurunkannya)")
        st.latex(rf"\frac{{{f['luas']:,.0f}}}{{{luas_hull:,.0f}}} = {f['soliditas']:.2f}")
        st.markdown("**Kebulatan**: mendekati 1 untuk lingkaran (sekitar 0.9 pada gambar piksel), mendekati 0 untuk batang tipis")
        st.latex(rf"\frac{{4\pi\times{f['luas']:,.0f}}}{{{f['keliling']:,.0f}^{{2}}}} = {f['kebulatan']:.2f}")
        st.markdown("**Rasio aspek**: sisi panjang kotak hijau dibagi sisi pendeknya")
        st.latex(rf"\frac{{{max(lebar, tinggi):,.0f}}}{{{min(lebar, tinggi):,.0f}}} = {f['rasio_aspek']:.2f}")
    st.subheader("Bentuk acuan")
    st.markdown("Nilai fitur untuk bentuk yang mudah dibayangkan, diukur dengan kode yang sama. Perhatikan bahwa memutar persegi panjang hanya sedikit mengubah angkanya (extent 1.00 menjadi 0.98), karena ukuran dihitung dari piksel.")
    with st.grid(3, gap="small"):
        for nama, mask, fa in bentuk_acuan(m2):
            with st.container(border=True):
                tampil(mask, None, f"Bentuk acuan {nama}")
                st.markdown(f"**{nama}**")
                st.caption(
                    f"Extent {fa['extent']:.2f} · Kebulatan {fa['kebulatan']:.2f} · "
                    f"Soliditas {fa['soliditas']:.2f} · Rasio aspek {fa['rasio_aspek']:.2f}"
                )


def batang_hue():
    bar = np.zeros((1, 180, 3), np.uint8)
    bar[0, :, 0] = np.arange(180)
    bar[0, :, 1] = 255
    bar[0, :, 2] = 255
    bgr = cv2.cvtColor(bar, cv2.COLOR_HSV2BGR)
    bgr = cv2.resize(bgr, (900, 60), interpolation=cv2.INTER_NEAREST)
    kanvas = np.full((105, 900, 3), 255, np.uint8)
    kanvas[:60] = bgr
    for nilai, nama in [(0, "merah"), (30, "kuning"), (60, "hijau"), (90, "cyan"), (120, "biru"), (150, "ungu")]:
        x = nilai * 5
        cv2.line(kanvas, (x, 60), (x, 70), (0, 0, 0), 2)
        cv2.putText(kanvas, f"{nilai} {nama}", (min(x + 2, 790), 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return kanvas


def bagian_hsv(m2, data):
    st.markdown(
        "Untuk ciri **warna**, program memakai **HSV**, bukan RGB. HSV bukan warna lain: ia mendeskripsikan warna yang sama dengan tiga angka yang lebih mudah dipikirkan. "
        "Foto dibaca sebagai BGR, lalu dikonversi dengan `cv2.cvtColor(..., COLOR_BGR2HSV)`."
    )
    with st.container(horizontal=True):
        st.metric("H (Hue)", "jenis warna", help="Sudut pada roda warna, skala OpenCV 0–179.", border=True)
        st.metric("S (Saturasi)", "kepekatan", help="0 = abu-abu, 255 = warna murni.", border=True)
        st.metric("V (Value)", "kecerahan", help="0 = hitam, 255 = paling terang.", border=True)
    tampil(batang_hue(), "Skala hue OpenCV: 0 sampai 179", "Pita warna hue dari merah sampai ungu dengan angka 0 sampai 150")
    hsv = cv2.cvtColor(data["citra"], cv2.COLOR_BGR2HSV)
    hue_warna = hsv.copy()
    hue_warna[:, :, 1:] = 255
    kolom = st.columns(3)
    isi = [
        (cv2.cvtColor(hue_warna, cv2.COLOR_HSV2BGR), "H: jenis warna (diwarnai penuh)", "Kanal hue foto contoh dengan saturasi dan kecerahan dipenuhi"),
        (hsv[:, :, 1], "S: kepekatan (gelap = pucat)", "Kanal saturasi foto contoh"),
        (hsv[:, :, 2], "V: kecerahan", "Kanal kecerahan foto contoh"),
    ]
    for k, (img, ket, alt) in zip(kolom, isi):
        with k:
            tampil(img, ket, alt)
    st.subheader("Rata-rata HSV di dalam tiap objek")
    st.markdown("Program hanya merata-ratakan piksel **di dalam** objek (masker kontur, lubang dikeluarkan), lalu hasilnya dipakai di aturan klasifikasi.")
    if not data["objek"]:
        st.warning("Tidak ada objek pada foto ini.")
        return
    with st.grid(min(len(data["objek"]), 4), gap="small"):
        for nomor, objek in enumerate(data["objek"], start=1):
            f = objek["fitur"]
            warna = cv2.cvtColor(np.uint8([[[f["hue_rata"], f["saturasi_rata"], f["kecerahan_rata"]]]]), cv2.COLOR_HSV2BGR)[0, 0]
            with st.container(border=True):
                contoh = np.full((50, 120, 3), warna, np.uint8)
                tampil(contoh, None, f"Warna rata-rata objek {nomor}")
                st.markdown(f"**Objek {nomor}: {objek['kelas']}**")
                st.caption(f"H {f['hue_rata']:.0f} · S {f['saturasi_rata']:.0f} · V {f['kecerahan_rata']:.0f}")


def cek_aturan(fitur):
    hasil = []
    for kelas, syarat in ATURAN:
        baris = []
        for kunci, label, bawah, atas in syarat:
            nilai = fitur[kunci]
            lolos = (bawah is None or nilai >= bawah) and (atas is None or nilai <= atas)
            if bawah is not None and atas is not None:
                batas = f"{bawah} sampai {atas}"
            elif bawah is not None:
                batas = f"≥ {bawah}"
            else:
                batas = f"≤ {atas}"
            baris.append({"Syarat": label, "Nilai terukur": round(nilai, 2), "Batas": batas, "Lolos": "Ya" if lolos else "Tidak"})
        hasil.append((kelas, baris))
    return hasil


def bagian_aturan(m2, data):
    st.markdown(
        "Langkah terakhir adalah daftar **if-else**. Kelas dicek **berurutan** dari atas, dan sebuah kelas dipilih jika **semua** syaratnya lolos. "
        "Kalau tidak ada yang lolos, objek diberi label `tidak_dikenali`. Batasnya sengaja lebih longgar dari nilai foto kalibrasi supaya foto "
        "dengan jarak atau cahaya berbeda tetap masuk."
    )
    objek = pilih_objek(data, "aturan_objek")
    if objek is None:
        return
    f = objek["fitur"]
    hasil = cek_aturan(f)
    pertama = next((kelas for kelas, baris in hasil if all(b["Lolos"] == "Ya" for b in baris)), "tidak_dikenali")
    kiri, kanan = st.columns([2, 3], vertical_alignment="center")
    with kiri:
        tampil(gambar_ukur(data["citra"], objek), None, f"Objek yang sedang dicek, label program: {objek['kelas']}")
    with kanan:
        st.metric("Label hasil aturan", pertama, border=True)
    if pertama != objek["kelas"]:
        st.warning(
            f"Tabel aturan di halaman ini memberi `{pertama}`, tetapi klasifikasi.py memberi `{objek['kelas']}`. "
            "Daftar ATURAN di penjelasan.py perlu disamakan dengan klasifikasi.py.",
            icon=":material/sync_problem:",
        )
    for urutan, (kelas, baris) in enumerate(hasil, start=1):
        gagal = sum(b["Lolos"] == "Tidak" for b in baris)
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{urutan}. {kelas}**")
                if gagal == 0:
                    st.badge("Semua syarat lolos", icon=":material/check_circle:", color="green")
                else:
                    st.badge(f"{gagal} syarat gagal", icon=":material/cancel:", color="red")
            st.dataframe(baris, hide_index=True, alt=f"Syarat kelas {kelas} dengan nilai terukur dan status lolos atau tidak")
    st.info(
        "Coba foto multi_test_2.jpg dan pilih objek `tidak_dikenali` yang paling panjang: itu penggaris baja. "
        "Pada foto ini ia tampak gelap dan sebagian terpotong, sehingga gagal di rasio aspek, extent, saturasi, dan kecerahan sekaligus. "
        "Aturan penggaris disetel untuk foto penggaris yang terang di atas meja gelap.",
        icon=":material/lightbulb:",
    )


# ----------------------------------------------------------------------- halaman


def tampilkan_panduan(m1, m2, folder_tahap1, folder_testing):
    mn2 = m2["main"]
    st.title("Panduan: cara kerja program")
    st.caption(
        "Penjelasan langkah demi langkah untuk yang belum pernah belajar pengolahan citra. "
        "Semua gambar dan angka dihitung langsung dari kode Tahap 1 dan Tahap 2, jadi bisa diutak-atik."
    )
    daftar = [os.path.basename(p) for p in mn2.daftar_file_citra(folder_testing)]
    nama = st.sidebar.selectbox(
        "Foto contoh (Tahap 2)",
        daftar,
        index=daftar.index("ruler_test_1.jpg") if "ruler_test_1.jpg" in daftar else 0,
        key="panduan_foto",
        help="Foto yang dipakai pada semua tab di halaman Panduan, kecuali tab sudut yang memakai gambar Tahap 1.",
    )
    path = os.path.join(folder_testing, nama)
    tab_nama = ["Alur besar", "Piksel", "Blur", "Meja kosong", "Warna Lab", "Bersihkan", "Kontur dan sudut", "Fitur bentuk", "Warna HSV", "Aturan"]
    tabs = st.tabs(tab_nama, on_change="rerun", key="panduan_tab")
    data = jalankan(m2, path)
    isi = {
        "Alur besar": lambda: bagian_alur(m2, data),
        "Piksel": lambda: bagian_piksel(data),
        "Blur": lambda: bagian_blur(m2, data),
        "Meja kosong": lambda: bagian_median(m2, folder_testing, path, data),
        "Warna Lab": lambda: bagian_lab(m2, data),
        "Bersihkan": lambda: bagian_morfologi(m2, folder_testing, path),
        "Kontur dan sudut": lambda: bagian_kontur_sudut(m1, folder_tahap1),
        "Fitur bentuk": lambda: bagian_fitur(m2, data),
        "Warna HSV": lambda: bagian_hsv(m2, data),
        "Aturan": lambda: bagian_aturan(m2, data),
    }
    for tab, judul in zip(tabs, tab_nama):
        if tab.open:
            with tab:
                isi[judul]()
