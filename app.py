"""
Antarmuka interaktif Streamlit untuk menggambar bentuk geometri 2D secara langsung
dan mengklasifikasikannya menggunakan pendekatan pengolahan citra klasik
(shape_recognition.py, tanpa Machine Learning / Deep Learning).
"""

from __future__ import annotations

import os
from typing import List

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from shape_recognition import (
    SHAPE_CLASSES,
    DetectedShape,
    detect_shapes_from_array,
    format_output_line,
)

st.set_page_config(
    page_title="Pengenalan Bentuk Geometri 2D",
    page_icon="🔷",
    layout="wide",
)


def rgba_to_bgr_on_black(rgba: np.ndarray) -> np.ndarray:
    """Mengonversi gambar RGBA kanvas ke BGR di atas latar belakang hitam (0)."""
    if rgba.shape[2] == 4:
        rgb = rgba[:, :, :3].astype(np.float32)
        alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
        composited = np.clip(rgb * alpha, 0, 255).astype(np.uint8)
    else:
        composited = rgba[:, :, :3].astype(np.uint8)
    return cv2.cvtColor(composited, cv2.COLOR_RGB2BGR)


def detections_to_dataframe(detections: List[DetectedShape]) -> pd.DataFrame:
    """Mengubah daftar hasil deteksi menjadi DataFrame untuk tampilan tabel."""
    rows = [
        {
            "ID": f"#{d.obj_id}",
            "Bentuk": d.label,
            "Sudut (V)": d.vertices,
            "Aspect Ratio": round(d.aspect_ratio, 2),
            "Circularity": round(d.circularity, 2),
            "Solidity": round(d.solidity, 2),
            "Extent": round(d.extent, 2),
            "Luas (px)": int(round(d.area)),
        }
        for d in detections
    ]
    return pd.DataFrame(rows)


def render_results_panel(
    annotated_bgr: np.ndarray,
    binary_mask: np.ndarray,
    counts: dict,
    detections: List[DetectedShape],
) -> None:
    """Menampilkan ringkasan hitungan, gambar overlay, dan tabel fitur geometri."""
    st.subheader("Hasil Deteksi")

    cols = st.columns(len(SHAPE_CLASSES))
    emoji_map = {
        "lingkaran": "⚪",
        "segitiga": "🔺",
        "kotak": "⬜",
        "bintang": "⭐",
        "segilima": "⬠",
    }
    for col, cls_name in zip(cols, SHAPE_CLASSES):
        col.metric(f"{emoji_map.get(cls_name, '')} {cls_name.capitalize()}", counts.get(cls_name, 0))

    st.code(format_output_line(counts), language="text")

    if not detections:
        st.info("Belum ada bentuk terdeteksi. Gambar salah satu bentuk pada kanvas di sebelah kiri.")
        return

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    st.image(annotated_rgb, caption="Overlay Kontur & Prediksi Bentuk", use_container_width=True)

    with st.expander("Lihat Citra Biner Hasil Pra-pemrosesan"):
        st.image(binary_mask, caption="Masker Biner (0 = Latar, 255 = Objek)", use_container_width=True)

    st.markdown("**Detail Deskriptor Geometri per Objek:**")
    st.dataframe(detections_to_dataframe(detections), use_container_width=True, hide_index=True)


def main() -> None:
    if "canvas_version" not in st.session_state:
        st.session_state.canvas_version = 0

    st.title("🔷 Pengenalan Bentuk Geometri 2D Interaktif")
    st.caption(
        "Gambar bentuk pada kanvas (lingkaran, segitiga, kotak, bintang, segilima) — "
        "klasifikasi berjalan secara klasik berbasis analisis kontur dan fitur geometri (tanpa ML/DL)."
    )

    with st.sidebar:
        st.header("Pengaturan Kanvas & Detektor")
        mode_labels = {
            "freedraw": "Gambar Bebas (Freehand)",
            "polygon": "Poligon (klik titik, tutup di awal)",
            "rect": "Persegi / Persegi Panjang",
            "circle": "Lingkaran",
        }
        drawing_mode = st.selectbox(
            "Mode Menggambar",
            options=list(mode_labels.keys()),
            format_func=lambda k: mode_labels[k],
            index=0,
        )
        stroke_width = st.slider("Ketebalan Garis (px)", min_value=3, max_value=24, value=8)
        default_hand_drawn = drawing_mode == "freedraw"
        hand_drawn = st.checkbox(
            "Tutup celah & isi area goresan (disarankan untuk gambar bebas)",
            value=default_hand_drawn,
        )
        min_area = st.slider(
            "Luas Kontur Minimum (px)",
            min_value=30,
            max_value=500,
            value=120,
            step=10,
            help="Menyaring titik klik kecil atau noise.",
        )

        if st.button("🗑️ Bersihkan Kanvas", use_container_width=True):
            st.session_state.canvas_version += 1
            st.rerun()

        st.divider()
        st.markdown(
            "**Tips Menggambar (Mode Bebas):**\n"
            "- Tutup garis gambar hingga ujung bertemu (membentuk kurva tertutup).\n"
            "- Beri jarak antar bentuk agar tidak saling menempel.\n"
            "- Untuk **bintang**, buat 5 ujung runcing dengan lekukan masuk yang jelas."
        )

    tab_draw, tab_upload = st.tabs(["✏️ Gambar di Kanvas", "📁 Uji File / Dataset"])

    with tab_draw:
        col_canvas, col_result = st.columns([1.05, 1.0], gap="large")

        with col_canvas:
            st.subheader("Kanvas Gambar (Latar Hitam, Garis Putih)")
            fill_col = "#FFFFFF" if drawing_mode in ("polygon", "rect", "circle") else "rgba(255, 255, 255, 0)"
            canvas_result = st_canvas(
                fill_color=fill_col,
                stroke_width=stroke_width,
                stroke_color="#FFFFFF",
                background_color="#000000",
                update_streamlit=True,
                height=440,
                width=560,
                drawing_mode=drawing_mode,
                return_image_data=True,
                key=f"shape_canvas_{st.session_state.canvas_version}",
            )

        with col_result:
            if canvas_result.image_data is not None:
                bgr = rgba_to_bgr_on_black(canvas_result.image_data)
                annotated, binary_mask, counts, detections = detect_shapes_from_array(
                    bgr,
                    min_area=float(min_area),
                    threshold=127,
                    hand_drawn=hand_drawn,
                )
                render_results_panel(annotated, binary_mask, counts, detections)
            else:
                st.info("Mulai menggambar pada kanvas untuk melihat hasil deteksi.")

    with tab_upload:
        col_src, col_res2 = st.columns([1.0, 1.0], gap="large")
        with col_src:
            uploaded = st.file_uploader("Unggah citra biner (.png, .jpg, .bmp)", type=["png", "jpg", "jpeg", "bmp"])
            dataset_files = []
            if os.path.isdir("dataset"):
                dataset_files = sorted(
                    f for f in os.listdir("dataset") if os.path.splitext(f)[1].lower() in {".png", ".jpg", ".jpeg", ".bmp"}
                )
            sample_choice = st.selectbox("Atau pilih contoh dari dataset uji:", ["(Tidak dipilih)"] + dataset_files)

            bgr_in = None
            if uploaded is not None:
                file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
                bgr_in = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            elif sample_choice != "(Tidak dipilih)":
                bgr_in = cv2.imread(os.path.join("dataset", sample_choice), cv2.IMREAD_COLOR)

            if bgr_in is not None:
                st.image(cv2.cvtColor(bgr_in, cv2.COLOR_BGR2RGB), caption="Citra Masukan", use_container_width=True)

        with col_res2:
            if bgr_in is not None:
                annotated2, binary2, counts2, detections2 = detect_shapes_from_array(
                    bgr_in,
                    min_area=50.0,
                    threshold=127,
                    hand_drawn=False,
                )
                render_results_panel(annotated2, binary2, counts2, detections2)
            else:
                st.info("Unggah gambar atau pilih salah satu citra dari dataset uji.")


if __name__ == "__main__":
    main()
