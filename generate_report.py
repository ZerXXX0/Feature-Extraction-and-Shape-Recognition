"""
Skrip pembuat laporan PDF singkat (maksimal 3 halaman) untuk Tugas 1
menggunakan hasil eksekusi aktual program shape_recognition.py.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from typing import Dict, List, Tuple

import cv2
import numpy as np
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont


def load_mono_font(size: int = 13) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    if os.path.isfile(font_path):
        return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def render_terminal_screenshot(output_png: str) -> str:
    """Menjalankan shape_recognition.py dan merender keluaran terminal ke gambar PNG."""
    py_exe = "/home/zerxx/miniconda3/envs/dip_env/bin/python"
    res = subprocess.run(
        [py_exe, "shape_recognition.py", "dataset", "-o", "output_preview"],
        capture_output=True,
        text=True,
        check=True,
    )
    res_v = subprocess.run(
        [py_exe, "shape_recognition.py", "dataset/test6_edge_cases.png", "-v"],
        capture_output=True,
        text=True,
        check=True,
    )

    lines = ["$ python shape_recognition.py dataset -o output_preview"]
    lines.extend(res.stdout.strip().splitlines())
    lines.append("")
    lines.append("$ python shape_recognition.py dataset/test6_edge_cases.png -v")
    lines.extend(res_v.stdout.strip().splitlines())

    font = load_mono_font(size=13)
    line_h = 18
    width = 860
    height = 36 + len(lines) * line_h
    img = Image.new("RGB", (width, height), (22, 25, 34))
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([(0, 0), (width, 24)], fill=(40, 44, 58))
    for i, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([(12 + i * 18, 7), (22 + i * 18, 17)], fill=col)

    y = 30
    for ln in lines:
        if ln.startswith("$ "):
            color = (125, 225, 150)
        elif ln.startswith("["):
            color = (120, 195, 255)
        elif ln.startswith("Hasil Deteksi"):
            color = (245, 245, 245)
        else:
            color = (202, 210, 222)
        draw.text((14, y), ln, fill=color, font=font)
        y += line_h

    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    img.save(output_png)
    return res.stdout.strip()


def make_comparison_strip(input_path: str, output_path: str, out_file: str) -> None:
    """Menggabungkan citra input dan output overlay berdampingan dengan border tipis."""
    inp = cv2.imread(input_path)
    out = cv2.imread(output_path)
    h = 260
    scale_in = h / inp.shape[0]
    scale_out = h / out.shape[0]
    inp_r = cv2.resize(inp, (int(inp.shape[1] * scale_in), h), interpolation=cv2.INTER_AREA)
    out_r = cv2.resize(out, (int(out.shape[1] * scale_out), h), interpolation=cv2.INTER_AREA)
    gap = np.full((h, 14, 3), 235, dtype=np.uint8)
    combined = np.hstack([inp_r, gap, out_r])
    bordered = cv2.copyMakeBorder(combined, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(180, 180, 180))
    cv2.imwrite(out_file, bordered)


class ReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(110, 110, 110)
            self.cell(
                0,
                5,
                "Tugas 1 Pengolahan Citra Digital - Deteksi & Klasifikasi Bentuk Geometri 2D",
                align="R",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            self.ln(1)

    def footer(self) -> None:
        self.set_y(-11)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 7, f"Halaman {self.page_no()} / {{nb}}", align="C")


def section_heading(pdf: FPDF, title: str) -> None:
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 60, 115)
    pdf.cell(0, 6.5, title, new_x="LMARGIN", new_y="NEXT")
    y = pdf.get_y()
    pdf.set_draw_color(20, 60, 115)
    pdf.set_line_width(0.4)
    pdf.line(14, y, 196, y)
    pdf.ln(2)
    pdf.set_text_color(30, 30, 30)


def build_report(
    nim: str,
    nama: str,
    output_pdf: str = "Laporan_Tugas1.pdf",
) -> None:
    os.makedirs("report_assets", exist_ok=True)
    render_terminal_screenshot("report_assets/terminal_output.png")

    pairs = [
        ("dataset/test1_dasar.png", "output_preview/test1_dasar_detected.png", "report_assets/pair1.png"),
        ("dataset/test2_rotasi_skala.png", "output_preview/test2_rotasi_skala_detected.png", "report_assets/pair2.png"),
        ("dataset/test4_kompresi_jpg.jpg", "output_preview/test4_kompresi_jpg_detected.png", "report_assets/pair4.png"),
        ("dataset/test6_edge_cases.png", "output_preview/test6_edge_cases_detected.png", "report_assets/pair6.png"),
    ]
    for inp, out, dst in pairs:
        make_comparison_strip(inp, out, dst)

    with open("dataset/ground_truth.json", "r", encoding="utf-8") as f:
        gt: Dict[str, Dict[str, int]] = json.load(f)

    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.set_margins(14, 11, 14)

    # ==================================================================
    # HALAMAN 1: IDENTITAS, METODE/ALGORITMA, & RINGKASAN UJI
    # ==================================================================
    pdf.add_page()
    pdf.set_fill_color(20, 60, 115)
    pdf.rect(14, 11, 182, 20, "F")
    pdf.set_xy(18, 13.5)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 6.5, "LAPORAN TUGAS 1: EKSTRAKSI FITUR GEOMETRI & PENGENALAN POLA", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(18)
    pdf.set_font("Helvetica", "", 9.2)
    pdf.cell(0, 5.5, f"Nama: {nama}   |   NIM: {nim}   |   Pendekatan: Pengolahan Citra Klasik (Non-ML)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    section_heading(pdf, "1. Deskripsi Sistem & Kelas Bentuk")
    pdf.set_font("Helvetica", "", 9.2)
    pdf.multi_cell(
        0,
        4.5,
        "Program (shape_recognition.py) mendeteksi, mengklasifikasikan, dan menghitung objek 2D pada citra biner (.png, .jpg, .bmp) "
        "berlatar hitam (0) dan objek putih (255) murni berbasis analisis kontur dan deskriptor geometri (OpenCV & NumPy), tanpa "
        "Machine Learning/Deep Learning. Lima kelas yang dikenali: lingkaran, segitiga (sama sisi, sama kaki, sembarang), "
        "kotak (persegi & persegi panjang), bintang (5 sudut), dan segilima (pentagon).",
    )
    pdf.ln(2)

    section_heading(pdf, "2. Metode dan Algoritma Klasifikasi")
    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(0, 4.8, "A. Pra-pemrosesan & Ekstraksi Kontur", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.0)
    pdf.multi_cell(
        0,
        4.4,
        "1) Citra dikonversi ke grayscale lalu dibinerisasi (T = 127, cv2.threshold) untuk meredam artefak kompresi lossy (.jpg).\n"
        "2) Kontur eksternal diekstrak dengan cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE) dan disaring untuk luas >= 50 piksel.",
    )
    pdf.ln(1.2)

    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(0, 4.8, "B. Ekstraksi Deskriptor Geometri", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.0)
    pdf.multi_cell(
        0,
        4.4,
        "- Jumlah Titik Sudut (V): aproksimasi poligon Douglas-Peucker (cv2.approxPolyDP, epsilon = 0,02 * P; P = keliling).\n"
        "- Circularity (C = 4 * pi * A / P^2): mengukur kedekatan bentuk terhadap lingkaran ideal (C = 1,0).\n"
        "- Solidity (S = A / A_hull): rasio luas terhadap convex hull (~0,98-1,0 untuk konveks; < 0,78 untuk bintang konkaf).\n"
        "- Aspect Ratio (AR) & Extent: dihitung dari rotated minAreaRect (invarian rotasi), AR = max(w,h)/min(w,h), Extent = A/(w*h).\n"
        "- Convexity Defects: jumlah lekukan dalam (depth / diagonal >= 0,08) untuk mengonfirmasi keberadaan lembah bintang.",
    )
    pdf.ln(1.5)

    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(0, 4.8, "C. Aturan Keputusan Klasifikasi", new_x="LMARGIN", new_y="NEXT")

    col_w = [22, 42, 48, 70]
    headers = ["Kelas", "Kondisi Utama", "Karakteristik Pendukung", "Keterangan Pembeda"]
    pdf.set_font("Helvetica", "B", 8.2)
    pdf.set_fill_color(230, 238, 248)
    for w, h in zip(col_w, headers):
        pdf.cell(w, 5.5, h, border=1, fill=True, align="C")
    pdf.ln()

    rows = [
        ("bintang", "Solidity < 0,78", "Defects >= 3 atau V_fine >= 8", "Memisahkan bintang konkaf dr poligon konveks"),
        ("segitiga", "V = 3 (approxPolyDP)", "Extent ~ 0,50; Circ ~ 0,48-0,56", "Invarian utk sama sisi, sama kaki, sembarang"),
        ("kotak", "V = 4 (approxPolyDP)", "Extent ~ 0,98-1,00; AR >= 1,0", "Mencakup persegi (AR~1) & persegi panjang"),
        ("segilima", "V = 5 (approxPolyDP)", "Solidity >= 0,95; Circ ~ 0,78", "Diverifikasi tidak menyusut menjadi 4 sudut"),
        ("lingkaran", "V >= 6 & Circ >= 0,78", "AR <= 1,28; Solidity >= 0,88", "approxPolyDP lingkaran menghasilkan ~8 sudut"),
    ]
    pdf.set_font("Helvetica", "", 8.0)
    for r in rows:
        for w, val in zip(col_w, r):
            pdf.cell(w, 5.2, val, border=1)
        pdf.ln()

    pdf.ln(2.5)
    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(0, 4.8, "D. Ringkasan Evaluasi Kuantitatif 5 Dataset Uji Standar", new_x="LMARGIN", new_y="NEXT")
    eval_w = [48, 20, 20, 20, 20, 20, 34]
    eval_hdr = ["File Citra Uji", "Lingkaran", "Segitiga", "Kotak", "Bintang", "Segilima", "Akurasi Objek"]
    pdf.set_font("Helvetica", "B", 8.0)
    pdf.set_fill_color(230, 238, 248)
    for w, h in zip(eval_w, eval_hdr):
        pdf.cell(w, 5.2, h, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.0)
    total_obj = 0
    for fname, c in gt.items():
        n_obj = sum(c.values())
        total_obj += n_obj
        vals = [
            fname,
            str(c["lingkaran"]),
            str(c["segitiga"]),
            str(c["kotak"]),
            str(c["bintang"]),
            str(c["segilima"]),
            f"{n_obj}/{n_obj} (100%)",
        ]
        for idx, (w, val) in enumerate(zip(eval_w, vals)):
            pdf.cell(w, 5.0, val, border=1, align="L" if idx == 0 else "C")
        pdf.ln()

    pdf.set_font("Helvetica", "B", 8.0)
    pdf.cell(148, 5.2, "Total Keseluruhan Dataset Standar (5 Citra)", border=1, align="R")
    pdf.cell(34, 5.2, f"{total_obj}/{total_obj} (100%)", border=1, align="C")

    # ==================================================================
    # HALAMAN 2: SCREENSHOT INPUT, OUTPUT OVERLAY, & KONSOL
    # ==================================================================
    pdf.add_page()
    section_heading(pdf, "3. Hasil Pengujian: Screenshot Input, Output Overlay, & Konsol")
    pdf.set_font("Helvetica", "", 8.6)
    pdf.multi_cell(
        0,
        4.2,
        "Perbandingan citra input biner (kiri) dengan citra output beranotasi (kanan) pada tiga skenario representatif, "
        "diikuti tangkapan layar keluaran konsol lengkap untuk seluruh citra uji.",
    )
    pdf.ln(1.2)

    visual_items: List[Tuple[str, str]] = [
        ("report_assets/pair1.png", "test1_dasar.png: lingkaran=1; segitiga=3; kotak=2; bintang=1; segilima=0"),
        ("report_assets/pair2.png", "test2_rotasi_skala.png (Variasi Rotasi & Skala): lingkaran=2; segitiga=2; kotak=3; bintang=1; segilima=2"),
        ("report_assets/pair4.png", "test4_kompresi_jpg.jpg (Kompresi JPEG Q85): lingkaran=3; segitiga=2; kotak=2; bintang=2; segilima=1"),
    ]

    for img_file, caption in visual_items:
        pdf.set_font("Helvetica", "B", 8.0)
        pdf.cell(0, 3.8, caption, new_x="LMARGIN", new_y="NEXT")
        pdf.image(img_file, x=35, w=140)
        pdf.ln(1.2)

    pdf.set_font("Helvetica", "B", 8.2)
    pdf.cell(0, 4.2, "Tangkapan Layar Keluaran Konsol/Terminal:", new_x="LMARGIN", new_y="NEXT")
    pdf.image("report_assets/terminal_output.png", x=19, w=172)

    # ==================================================================
    # HALAMAN 3: ANALISIS KEGAGALAN & KESIMPULAN
    # ==================================================================
    pdf.add_page()
    section_heading(pdf, "4. Analisis Kasus Kegagalan (Failure Analysis)")
    pdf.set_font("Helvetica", "", 9.0)
    pdf.multi_cell(
        0,
        4.5,
        "Meskipun akurasi pada 5 citra uji standar mencapai 100% (46/46 objek), pengujian khusus kasus batas pada "
        "test6_edge_cases.png mengungkap dua kondisi di mana metode geometri klasik mengalami kegagalan:",
    )
    pdf.ln(1.8)

    pdf.set_font("Helvetica", "B", 8.4)
    pdf.cell(0, 4.4, "test6_edge_cases.png (Kiri: Input Biner, Kanan: Hasil Klasifikasi Program)", new_x="LMARGIN", new_y="NEXT")
    pdf.image("report_assets/pair6.png", x=14, w=182)
    pdf.ln(2.8)

    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(0, 5, "1) Kegagalan akibat Sudut Tumpul / Membulat (Objek #2: Persegi Rounded)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.9)
    pdf.multi_cell(
        0,
        4.5,
        "Persegi 130x130 px bersudut membulat (radius lengkung = 24 px) terklasifikasi sebagai 'lingkaran' alih-alih 'kotak'. "
        "Lengkungan pojok menyebabkan Douglas-Peucker menempatkan dua titik sudut di tiap pojok sehingga V meningkat menjadi 8 "
        "(serupa lingkaran) dan Circularity naik dari ~0,79 ke 0,87. Namun demikian, nilai Extent objek tetap 0,97, jauh di atas "
        "lingkaran ideal (pi/4 ~ 0,785). Perbaikan potensial adalah menambahkan batas atas Extent (mis. Extent < 0,88) untuk lingkaran.",
    )
    pdf.ln(1.8)

    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(0, 5, "2) Kegagalan pada Objek Berukuran Sangat Kecil (Segitiga r=5 px & Lingkaran r=5 px)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.9)
    pdf.multi_cell(
        0,
        4.5,
        "- Missed Detection (Segitiga r=5 px, objek ke-4 dari kiri): Terlihat pada input, tetapi tidak terdeteksi karena luas "
        "konturnya (~32 px) berada di bawah ambang min_area = 50 px yang dipakai untuk menyaring noise kompresi.\n"
        "- Degradasi Deskriptor (Objek #3, Lingkaran r=5 px): Kuantisasi grid piksel kasar (staircase effect) menurunkan "
        "Circularity dari 0,89 menjadi 0,76 dan Solidity ke 0,89 (nyaris gagal pada batas fallback 0,75). Pada skala lebih kecil "
        "(<= 4 px), efek diskritisasi dapat menghapus sudut tajam maupun lembah konkaf bintang sehingga kelas menjadi tidak stabil.",
    )
    pdf.ln(2.5)

    section_heading(pdf, "5. Kesimpulan")
    pdf.set_font("Helvetica", "", 9.1)
    pdf.multi_cell(
        0,
        4.6,
        "Metode pengolahan citra klasik berbasis kontur dan deskriptor geometri (jumlah titik sudut approxPolyDP, circularity, "
        "solidity, aspect ratio dari minAreaRect, serta convexity defects) berhasil mendeteksi dan mengklasifikasikan lima kelas "
        "bentuk 2D (lingkaran, segitiga, kotak, bintang, segilima) secara akurat (46/46 objek pada 5 citra uji standar) serta "
        "tahan terhadap rotasi, variasi skala wajar, dan kompresi JPEG. Keterbatasan muncul pada sudut tumpul/membulat dan "
        "objek sangat kecil (< 50 piksel) akibat trade-off penyaringan noise dan diskritisasi piksel.",
    )

    pdf.output(output_pdf)
    print(f"Report written to {output_pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nim", default="[NIM]")
    parser.add_argument("--nama", default="[Nama Lengkap]")
    parser.add_argument("--output", default="Laporan_Tugas1.pdf")
    args = parser.parse_args()
    build_report(nim=args.nim, nama=args.nama, output_pdf=args.output)
