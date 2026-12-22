import importlib
import os
import sys

import cv2
import numpy as np
import streamlit as st

from kanvas import kanvas_gambar_tahap1
from penjelasan import tampilkan_panduan

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_TAHAP1 = os.path.join(ROOT_DIR, "tahap1")
DIR_TAHAP2 = os.path.join(ROOT_DIR, "tahap2")
DATASET_TAHAP1 = os.path.join(DIR_TAHAP1, "dataset")
DATASET_TAHAP2_TESTING = os.path.join(DIR_TAHAP2, "dataset", "testing")
DATASET_TAHAP2_KALIBRASI = os.path.join(DIR_TAHAP2, "dataset", "kalibrasi")


@st.cache_resource
def muat_modul_tahap(folder_tahap, daftar_modul):
    """Impor modul tahap1/tahap2 secara terisolasi agar nama modul yang sama tidak bentrok."""
    nama_bentrok = set(daftar_modul)
    backup_modules = {k: sys.modules.pop(k) for k in list(sys.modules) if k in nama_bentrok}
    backup_path = list(sys.path)
    try:
        sys.path.insert(0, folder_tahap)
        hasil = {}
        for nama in daftar_modul:
            hasil[nama] = importlib.import_module(nama)
        return hasil
    finally:
        for k in list(sys.modules):
            if k in nama_bentrok:
                sys.modules.pop(k, None)
        sys.modules.update(backup_modules)
        sys.path[:] = backup_path


def baca_unggahan_bgr(file_unggahan):
    isi = np.frombuffer(file_unggahan.getvalue(), dtype=np.uint8)
    citra = cv2.imdecode(isi, cv2.IMREAD_COLOR)
    if citra is None:
        raise ValueError("Gagal membaca file gambar yang diunggah.")
    return citra


def jalankan_tahap1():
    m1 = muat_modul_tahap(DIR_TAHAP1, ["pra_proses", "fitur", "klasifikasi", "visualisasi", "main"])
    pra = m1["pra_proses"]
    fit = m1["fitur"]
    kls = m1["klasifikasi"]
    vis = m1["visualisasi"]
    mn = m1["main"]

    st.title("Tahap 1 — Deteksi Bentuk Geometri 2D")
    st.caption("Pengolahan citra klasik pada citra biner sintetis: threshold → kontur → fitur bentuk → aturan if-else.")

    sumber = st.sidebar.radio(
        "Sumber citra",
        ["Dataset uji (Tahap 1)", "Unggah gambar", "Gambar sendiri"],
        key="t1_sumber",
    )
    ambang = st.sidebar.slider("Ambang biner", 0, 255, int(pra.AMBANG_BINER), key="t1_ambang")

    if sumber == "Dataset uji (Tahap 1)":
        daftar_path = mn.daftar_file_citra(DATASET_TAHAP1)
        daftar_nama = [os.path.basename(p) for p in daftar_path]
        nama_file = st.sidebar.selectbox("Pilih gambar", daftar_nama, key="t1_file")
        citra, abu = pra.baca_citra(os.path.join(DATASET_TAHAP1, nama_file))
    elif sumber == "Unggah gambar":
        file_unggahan = st.sidebar.file_uploader(
            "Gambar biner (.png/.jpg/.jpeg/.bmp)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="t1_upload",
        )
        if file_unggahan is None:
            st.info("Unggah gambar biner di sidebar untuk memulai demo Tahap 1.")
            return
        citra = baca_unggahan_bgr(file_unggahan)
        abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    else:
        st.subheader("Kanvas Gambar (Latar Hitam, Objek Putih)")
        citra = kanvas_gambar_tahap1(width=640, height=480, key="t1_canvas")
        if citra is None:
            st.info("Gambar bentuk pada kanvas di atas (mode Isi Otomatis, Kuas, atau Poligon) untuk melihat hasil deteksi secara langsung.")
            return
        abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)

    _, biner = cv2.threshold(abu, ambang, 255, cv2.THRESH_BINARY)
    daftar_objek = []
    for kontur in fit.cari_kontur(biner):
        f = fit.hitung_fitur(kontur)
        bentuk = kls.tentukan_bentuk(f)
        daftar_objek.append({"kontur": kontur, "fitur": f, "bentuk": bentuk})

    jumlah = mn.hitung_jumlah(daftar_objek)
    st.code(mn.format_hasil(jumlah), language=None)

    kolom_kartu = st.columns(len(kls.KELAS_BENTUK))
    for col, kelas in zip(kolom_kartu, kls.KELAS_BENTUK):
        col.metric(kelas, jumlah[kelas])

    k1, k2, k3 = st.columns(3)
    k1.subheader("1. Citra asli")
    k1.image(citra, channels="BGR", width="stretch")
    k2.subheader("2. Citra biner")
    k2.image(biner, width="stretch")
    k3.subheader("3. Hasil deteksi")
    k3.image(vis.gambar_label(citra, daftar_objek), channels="BGR", width="stretch")

    st.subheader("Fitur tiap objek")
    tabel = [
        {
            "No": nomor,
            "Bentuk": obj["bentuk"],
            "Luas (px)": round(obj["fitur"]["luas"]),
            "Jumlah Sudut": obj["fitur"]["jumlah_sudut"],
            "Rasio Aspek": round(obj["fitur"]["rasio_aspek"], 2),
            "Kebulatan": round(obj["fitur"]["kebulatan"], 2),
            "Soliditas": round(obj["fitur"]["soliditas"], 2),
        }
        for nomor, obj in enumerate(daftar_objek, start=1)
    ]
    st.dataframe(tabel, hide_index=True, width="stretch")

    with st.expander("Aturan klasifikasi (Tahap 1)"):
        st.markdown(
            "1. Soliditas < 0,80 → **bintang**\n"
            "2. Jumlah sudut = 3 → **segitiga**\n"
            "3. Jumlah sudut = 4 → **kotak**\n"
            "4. Jumlah sudut = 5 → **segilima**\n"
            "5. Kebulatan ≥ 0,80 dan rasio aspek ≤ 1,20 → **lingkaran**\n"
            "6. Selain itu → **tidak_dikenali**"
        )


def daftar_file_kalibrasi(mn2):
    hasil = []
    if not os.path.isdir(DATASET_TAHAP2_KALIBRASI):
        return hasil
    for kelas in sorted(os.listdir(DATASET_TAHAP2_KALIBRASI)):
        folder = os.path.join(DATASET_TAHAP2_KALIBRASI, kelas)
        if not os.path.isdir(folder):
            continue
        for p in mn2.daftar_file_citra(folder):
            hasil.append((f"{kelas}/{os.path.basename(p)}", p))
    return hasil


def proses_tahap2_kustom(citra_asli, m2, faktor_kroma, ambang_kroma_min, ukuran_kernel, luas_min):
    pra = m2["pra_proses"]
    fit = m2["fitur"]
    kls = m2["klasifikasi"]
    vis = m2["visualisasi"]

    citra = pra.perkecil_citra(citra_asli)
    citra_halus = pra.haluskan(citra)
    latar = pra.perkirakan_latar(citra_halus)
    selisih_cahaya, selisih_kroma = pra.hapus_latar(citra_halus, latar)
    selisih_visual = pra.gabung_selisih_visual(selisih_cahaya, selisih_kroma)

    cahaya_u8 = np.clip(selisih_cahaya, 0, 255).astype(np.uint8)
    _, biner_cahaya = cv2.threshold(cahaya_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    median_kroma = float(np.median(selisih_kroma))
    mad_kroma = max(float(np.median(np.abs(selisih_kroma - median_kroma))), 0.5)
    ambang_kroma = max(median_kroma + faktor_kroma * 1.4826 * mad_kroma, ambang_kroma_min)
    biner_kroma = (selisih_kroma > ambang_kroma).astype(np.uint8) * 255
    biner = cv2.bitwise_or(biner_cahaya, biner_kroma)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ukuran_kernel, ukuran_kernel))
    setelah_opening = cv2.morphologyEx(biner, cv2.MORPH_OPEN, kernel)
    setelah_closing = cv2.morphologyEx(setelah_opening, cv2.MORPH_CLOSE, kernel)

    semua_kontur, hierarki = cv2.findContours(setelah_closing, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    daftar_objek = []
    if hierarki is not None:
        for nomor, kontur in enumerate(semua_kontur):
            if hierarki[0][nomor][3] == -1 and cv2.contourArea(kontur) >= luas_min:
                lubang = fit.cari_lubang(semua_kontur, hierarki, nomor)
                f = fit.hitung_fitur(citra, kontur, lubang)
                kelas = kls.tentukan_objek(f)
                daftar_objek.append({"kontur": kontur, "fitur": f, "kelas": kelas})

    tahapan = {
        "1. Citra Asli": citra,
        "2. Gaussian Blur": citra_halus,
        "3. Estimasi Latar": latar,
        "4. Selisih Lab": selisih_visual,
        "5. Binerisasi (Otsu OR MAD)": biner,
        "6. Opening": setelah_opening,
        "7. Closing": setelah_closing,
        "8. Hasil Deteksi": vis.gambar_label(citra, daftar_objek),
    }
    return citra, daftar_objek, tahapan, ambang_kroma


def proses_tahap2_lama(citra_asli, m2):
    pra = m2["pra_proses"]
    morf = m2["morfologi"]
    citra = pra.perkecil_citra(citra_asli)
    halus = pra.haluskan(citra)
    latar = pra.perkirakan_latar(halus)
    diff = cv2.absdiff(halus, latar)
    b, g, r = cv2.split(diff)
    dmax = cv2.max(cv2.max(b, g), r)
    _, biner = cv2.threshold(dmax, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bersih = morf.closing(morf.opening(biner))

    kontur_semua, hier = cv2.findContours(bersih, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hasil = citra.copy()
    jumlah_kontur = 0
    if hier is not None:
        for i, c in enumerate(kontur_semua):
            if hier[0][i][3] == -1 and cv2.contourArea(c) >= 500:
                cv2.drawContours(hasil, [c], -1, (0, 0, 255), 3)
                jumlah_kontur += 1
    return bersih, hasil, jumlah_kontur


def jalankan_tahap2():
    m2 = muat_modul_tahap(
        DIR_TAHAP2,
        ["pra_proses", "morfologi", "fitur", "klasifikasi", "visualisasi", "main", "uji"],
    )
    pra = m2["pra_proses"]
    morf = m2["morfologi"]
    fit = m2["fitur"]
    kls = m2["klasifikasi"]
    mn = m2["main"]
    uji = m2["uji"]

    st.title("Tahap 2 — Real-World Object Detection")
    st.caption(
        "Domain Alat Tulis Kantor (eraser, lead_refill, marker, pencil, ruler). "
        "Pipeline klasik CIE Lab (Otsu OR MAD) → Morfologi → RETR_TREE + Momen Bentuk/Warna → Rule-Based."
    )

    sumber = st.sidebar.radio(
        "Sumber foto",
        ["Dataset testing (13 foto)", "Dataset kalibrasi (15 foto)", "Unggah foto"],
        key="t2_sumber",
    )

    if sumber == "Dataset testing (13 foto)":
        daftar_path = mn.daftar_file_citra(DATASET_TAHAP2_TESTING)
        daftar_nama = [os.path.basename(p) for p in daftar_path]
        nama_file = st.sidebar.selectbox("Pilih foto uji", daftar_nama, key="t2_test_file")
        citra_asli = pra.baca_citra(os.path.join(DATASET_TAHAP2_TESTING, nama_file))
    elif sumber == "Dataset kalibrasi (15 foto)":
        items = daftar_file_kalibrasi(m2["main"])
        label_map = dict(items)
        label = st.sidebar.selectbox("Pilih foto kalibrasi", list(label_map.keys()), key="t2_kal_file")
        citra_asli = pra.baca_citra(label_map[label])
    else:
        file_unggahan = st.sidebar.file_uploader(
            "Foto objek (.png/.jpg/.jpeg)",
            type=["png", "jpg", "jpeg"],
            key="t2_upload",
        )
        if file_unggahan is None:
            st.info("Unggah foto objek di sidebar untuk memulai demo Tahap 2.")
            return
        citra_asli = baca_unggahan_bgr(file_unggahan)

    with st.sidebar.expander("Parameter pipeline", expanded=False):
        faktor_kroma = st.slider("Faktor ambang kroma (MAD)", 2.0, 10.0, float(pra.FAKTOR_AMBANG_KROMA), 0.5)
        ambang_kroma_min = st.slider("Ambang kroma minimum", 1.0, 20.0, float(pra.AMBANG_KROMA_MIN), 0.5)
        ukuran_kernel = st.select_slider("Kernel morfologi (elips)", [3, 5, 7, 9, 11], value=int(morf.UKURAN_KERNEL))
        luas_min = st.slider("Luas kontur minimum (px)", 100, 5000, int(fit.LUAS_MINIMUM), 100)

    bandingkan_lama = st.sidebar.checkbox("Bandingkan dengan metode lama (max-BGR + Otsu + RETR_CCOMP)", value=False)

    _, daftar_objek, tahapan, ambang_kroma = proses_tahap2_kustom(
        citra_asli, m2, faktor_kroma, ambang_kroma_min, ukuran_kernel, luas_min
    )
    jumlah = mn.hitung_jumlah(daftar_objek)

    st.code(mn.format_hasil(jumlah), language=None)

    kolom_kartu = st.columns(len(kls.KELAS_OBJEK))
    for col, kelas in zip(kolom_kartu, kls.KELAS_OBJEK):
        col.metric(kelas, jumlah[kelas])

    if bandingkan_lama:
        st.subheader("Perbandingan: Metode Lama vs Pipeline Akhir")
        biner_lama, hasil_lama, n_lama = proses_tahap2_lama(citra_asli, m2)
        c1, c2 = st.columns(2)
        c1.markdown(f"**Sebelum: max-BGR + Otsu + RETR_CCOMP** (`{n_lama}` kontur)")
        c1.image(hasil_lama, channels="BGR", width="stretch")
        c1.image(biner_lama, caption="Masker metode lama", width="stretch")
        c2.markdown(f"**Sesudah: CIE Lab (Otsu OR MAD) + RETR_TREE** (`{len(daftar_objek)}` kontur)")
        c2.image(tahapan["8. Hasil Deteksi"], channels="BGR", width="stretch")
        c2.image(tahapan["7. Closing"], caption=f"Masker akhir (ambang kroma={ambang_kroma:.1f})", width="stretch")

    st.subheader("Visualisasi 8 Tahapan Pipeline")
    item_tahapan = list(tahapan.items())
    for baris in (item_tahapan[:4], item_tahapan[4:]):
        cols = st.columns(4)
        for col, (judul, img) in zip(cols, baris):
            if img.ndim == 2:
                col.image(img, caption=judul, width="stretch")
            else:
                col.image(img, channels="BGR", caption=judul, width="stretch")

    st.subheader("Fitur Objek Terdeteksi")
    tab_utama, tab_momen = st.tabs(["Fitur Utama", "Momen Hu (1–7) & Momen Warna (HSV)"])
    with tab_utama:
        tabel_utama = [
            {
                "No": no,
                "Kelas": obj["kelas"],
                "Luas": round(obj["fitur"]["luas"]),
                "Sudut": obj["fitur"]["jumlah_sudut"],
                "Rasio Aspek": round(obj["fitur"]["rasio_aspek"], 2),
                "Extent": round(obj["fitur"]["extent"], 2),
                "Kebulatan": round(obj["fitur"]["kebulatan"], 2),
                "Soliditas": round(obj["fitur"]["soliditas"], 2),
                "Eksentrisitas": round(obj["fitur"]["eksentrisitas"], 2),
                "Lubang": obj["fitur"]["jumlah_lubang"],
                "Euler": obj["fitur"]["bilangan_euler"],
                "Hu 1": round(obj["fitur"]["hu_1"], 2),
                "Hue Rata": round(obj["fitur"]["hue_rata"], 1),
                "Sat Rata": round(obj["fitur"]["saturasi_rata"], 1),
                "Val Rata": round(obj["fitur"]["kecerahan_rata"], 1),
            }
            for no, obj in enumerate(daftar_objek, start=1)
        ]
        st.dataframe(tabel_utama, hide_index=True, width="stretch")

    with tab_momen:
        tabel_momen = []
        for no, obj in enumerate(daftar_objek, start=1):
            f = obj["fitur"]
            baris = {"No": no, "Kelas": obj["kelas"]}
            for i in range(1, 8):
                baris[f"Hu {i}"] = round(f[f"hu_{i}"], 2)
            for kanal in ("hue", "saturasi", "kecerahan"):
                for stat in ("rata", "simpangan", "kemiringan"):
                    kunci = f"{kanal}_{stat}"
                    baris[kunci] = round(f[kunci], 2)
            tabel_momen.append(baris)
        st.dataframe(tabel_momen, hide_index=True, width="stretch")

    with st.expander("Evaluasi seluruh dataset testing (13 foto)"):
        if st.button("Jalankan Evaluasi Dataset Testing", key="btn_eval_t2"):
            kunci_semua = uji.baca_kunci(DATASET_TAHAP2_TESTING)
            rekap = {}
            baris_uji = []
            total_benar = 0
            total_objek = 0
            for fn, kunci in kunci_semua.items():
                _, objs, _ = mn.deteksi_objek(os.path.join(DATASET_TAHAP2_TESTING, fn))
                jml = mn.hitung_jumlah(objs)
                benar, salah = uji.periksa_gambar(jml, kunci)
                uji.tambah_rekap_kelas(rekap, jml, kunci)
                n_obj = sum(kunci.values())
                total_benar += benar
                total_objek += n_obj
                baris_uji.append({
                    "File": fn,
                    "Hasil": f"{benar}/{n_obj}",
                    "Status": "BENAR" if not salah else "SALAH",
                    "Catatan": "-" if not salah else "; ".join(salah),
                })
            persen = (100 * total_benar / total_objek) if total_objek > 0 else 0.0
            st.success(f"Akurasi total: {total_benar}/{total_objek} ({persen:.1f}%)")
            st.dataframe(baris_uji, hide_index=True, width="stretch")
            st.write("**Rekap per kelas:**")
            cols_r = st.columns(len(rekap))
            for col, (k, v) in zip(cols_r, rekap.items()):
                p_k = (100 * v["benar"] / v["total"]) if v["total"] > 0 else 0.0
                col.metric(k, f"{v['benar']}/{v['total']}", f"{p_k:.1f}%")

    with st.expander("Aturan klasifikasi (Tahap 2)"):
        st.markdown(
            "- **eraser**: `1,1 ≤ AR ≤ 3,0`, `Bulat ≥ 0,55`, `Solid ≥ 0,85`, `Extent ≥ 0,70`, `Sat Rata ≤ 50`, `Val Rata ≥ 130`\n"
            "- **lead_refill**: `2,6 ≤ AR ≤ 5,8`, `Solid ≥ 0,85`, `Extent ≥ 0,65`, `115 ≤ Hue Rata ≤ 160`, `Sat Rata ≥ 50`, `Val Rata ≤ 130`\n"
            "- **marker**: `5,8 ≤ AR ≤ 10,0`, `Solid ≥ 0,80`, `Extent ≥ 0,65`, `30 ≤ Sat Rata ≤ 100`, `100 ≤ Val Rata ≤ 200`\n"
            "- **ruler**: `9,0 ≤ AR ≤ 14,0`, `Solid ≥ 0,90`, `Extent ≥ 0,80`, `Sat Rata ≤ 35`, `Val Rata ≥ 170`\n"
            "- **pencil**: `AR ≥ 12,5`, `Bulat ≤ 0,22`, `Solid ≥ 0,85`, `Extent ≥ 0,65`, `60 ≤ Hue Rata ≤ 115`, `Sat Rata ≥ 85`, `Val Rata ≤ 125`\n"
            "- Selain itu → **tidak_dikenali**"
        )


def jalankan_panduan():
    m1 = muat_modul_tahap(DIR_TAHAP1, ["pra_proses", "fitur", "klasifikasi", "visualisasi", "main"])
    m2 = muat_modul_tahap(
        DIR_TAHAP2,
        ["pra_proses", "morfologi", "fitur", "klasifikasi", "visualisasi", "main", "uji"],
    )
    tampilkan_panduan(m1, m2, DATASET_TAHAP1, DATASET_TAHAP2_TESTING)


def main():
    st.set_page_config(page_title="Demo PCD — Tahap 1 & Tahap 2", layout="wide")
    st.sidebar.title("Demo Tugas Besar 2")
    st.sidebar.caption("Pengolahan Citra Digital (Non-ML / Non-DL)")

    pilihan = st.sidebar.radio(
        "Pilih Tahap",
        ["Tahap 2 — Objek Dunia Nyata", "Tahap 1 — Bentuk Geometri 2D", "Panduan — Cara Kerja Program"],
        key="menu_tahap",
    )
    st.sidebar.divider()

    if pilihan.startswith("Tahap 1"):
        jalankan_tahap1()
    elif pilihan.startswith("Panduan"):
        jalankan_panduan()
    else:
        jalankan_tahap2()

    st.sidebar.divider()
    st.sidebar.caption(
        "Kelompok:\n"
        "• Ameta Noveolyn (103012300240)\n"
        "• Muhammad Ghozy Abdurrahman (103012330264)\n"
        "• Syahdan Rizqi Ruhendy (103012330308)"
    )


if __name__ == "__main__":
    main()
