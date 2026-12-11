import os

import cv2
import numpy as np
import streamlit as st

from fitur import cari_kontur, hitung_fitur
from klasifikasi import tentukan_bentuk
from main import daftar_file_citra, format_hasil, hitung_jumlah
from pra_proses import AMBANG_BINER
from visualisasi import gambar_label

FOLDER_DATASET = "dataset"


def baca_unggahan(file_unggahan):
    isi_file = np.frombuffer(file_unggahan.read(), dtype=np.uint8)
    citra = cv2.imdecode(isi_file, cv2.IMREAD_COLOR)
    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    return citra, abu


def baca_dari_dataset(nama_file):
    citra = cv2.imread(os.path.join(FOLDER_DATASET, nama_file))
    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    return citra, abu


def proses_citra(abu, ambang):
    _, biner = cv2.threshold(abu, ambang, 255, cv2.THRESH_BINARY)
    daftar_objek = []
    for kontur in cari_kontur(biner):
        fitur = hitung_fitur(kontur)
        bentuk = tentukan_bentuk(fitur)
        daftar_objek.append({"kontur": kontur, "fitur": fitur, "bentuk": bentuk})
    return biner, daftar_objek


def buat_tabel_fitur(daftar_objek):
    tabel = []
    for nomor, objek in enumerate(daftar_objek, start=1):
        f = objek["fitur"]
        tabel.append({
            "No": nomor,
            "Bentuk": objek["bentuk"],
            "Luas": round(f["luas"]),
            "Jumlah Sudut": f["jumlah_sudut"],
            "Rasio Aspek": round(f["rasio_aspek"], 2),
            "Kebulatan": round(f["kebulatan"], 2),
            "Soliditas": round(f["soliditas"], 2),
        })
    return tabel


st.set_page_config(page_title="Shape Recognition", layout="wide")
st.title("Deteksi Bentuk Geometri 2D")
st.write("Pengolahan citra klasik: citra biner → kontur → fitur bentuk → aturan if-else.")

sumber = st.sidebar.radio("Sumber citra", ["Dataset uji", "Unggah gambar"])
ambang = st.sidebar.slider("Ambang biner", 0, 255, AMBANG_BINER)

if sumber == "Dataset uji":
    daftar_nama = [os.path.basename(p) for p in daftar_file_citra(FOLDER_DATASET)]
    nama_file = st.sidebar.selectbox("Pilih gambar", daftar_nama)
    citra, abu = baca_dari_dataset(nama_file)
else:
    file_unggahan = st.sidebar.file_uploader("Gambar biner (.png/.jpg/.bmp)", type=["png", "jpg", "jpeg", "bmp"])
    if file_unggahan is None:
        st.info("Unggah gambar di sidebar untuk memulai.")
        st.stop()
    citra, abu = baca_unggahan(file_unggahan)

biner, daftar_objek = proses_citra(abu, ambang)

st.code(format_hasil(hitung_jumlah(daftar_objek)), language=None)

kolom_1, kolom_2, kolom_3 = st.columns(3)
kolom_1.subheader("1. Citra asli")
kolom_1.image(citra, channels="BGR", use_container_width=True)
kolom_2.subheader("2. Citra biner")
kolom_2.image(biner, use_container_width=True)
kolom_3.subheader("3. Hasil deteksi")
kolom_3.image(gambar_label(citra, daftar_objek), channels="BGR", use_container_width=True)

st.subheader("4. Fitur tiap objek")
st.dataframe(buat_tabel_fitur(daftar_objek), hide_index=True, use_container_width=True)

st.subheader("Aturan klasifikasi")
st.markdown(
    "1. Soliditas < 0,80 → **bintang**\n"
    "2. Jumlah sudut = 3 → **segitiga**\n"
    "3. Jumlah sudut = 4 → **kotak**\n"
    "4. Jumlah sudut = 5 → **segilima**\n"
    "5. Kebulatan ≥ 0,80 dan rasio aspek ≤ 1,20 → **lingkaran**\n"
    "6. Selain itu → **tidak_dikenali**"
)
