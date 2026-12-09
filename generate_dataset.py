"""
Skrip pembuat dataset uji mandiri (citra biner latar hitam 0, objek putih 255)
dengan variasi ukuran, posisi, rotasi, format (.png, .bmp, .jpg), dan kasus uji batas.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np


def make_canvas(width: int = 900, height: int = 650) -> np.ndarray:
    """Membuat kanvas citra biner hitam (nilai piksel 0)."""
    return np.zeros((height, width), dtype=np.uint8)


def regular_polygon_pts(
    center: Tuple[int, int],
    radius: float,
    sides: int,
    angle_deg: float = -90.0,
) -> np.ndarray:
    """Menghasilkan titik-titik sudut poligon beraturan."""
    cx, cy = center
    angles = np.deg2rad(angle_deg + np.arange(sides) * (360.0 / sides))
    pts = np.stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)], axis=1)
    return np.round(pts).astype(np.int32)


def star_pts(
    center: Tuple[int, int],
    outer_radius: float,
    inner_radius: float,
    points: int = 5,
    angle_deg: float = -90.0,
) -> np.ndarray:
    """Menghasilkan titik-titik sudut bintang bersudut N."""
    cx, cy = center
    total = points * 2
    angles = np.deg2rad(angle_deg + np.arange(total) * (360.0 / total))
    radii = np.array([outer_radius if i % 2 == 0 else inner_radius for i in range(total)])
    pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1)
    return np.round(pts).astype(np.int32)


def rotated_rect_pts(
    center: Tuple[int, int],
    width: float,
    height: float,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Menghasilkan titik sudut persegi/persegi panjang terotasi."""
    rect = (center, (width, height), angle_deg)
    box = cv2.boxPoints(rect)
    return np.round(box).astype(np.int32)


def triangle_pts(
    center: Tuple[int, int],
    offsets: List[Tuple[float, float]],
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Menghasilkan titik sudut segitiga sembarang/sama kaki/sama sisi dari offset relatif."""
    cx, cy = center
    rad = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    pts = np.array(offsets, dtype=np.float64) @ rot.T + np.array([cx, cy])
    return np.round(pts).astype(np.int32)


def draw_rounded_rect(
    canvas: np.ndarray,
    center: Tuple[int, int],
    size: Tuple[int, int],
    radius: int,
) -> None:
    """Menggambar persegi dengan sudut tumpul/membulat untuk uji kasus batas."""
    cx, cy = center
    w, h = size
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = x0 + w, y0 + h
    cv2.rectangle(canvas, (x0 + radius, y0), (x1 - radius, y1), 255, -1)
    cv2.rectangle(canvas, (x0, y0 + radius), (x1, y1 - radius), 255, -1)
    for px, py in [
        (x0 + radius, y0 + radius),
        (x1 - radius, y0 + radius),
        (x0 + radius, y1 - radius),
        (x1 - radius, y1 - radius),
    ]:
        cv2.circle(canvas, (px, py), radius, 255, -1)


def generate_all(output_dir: str = "dataset") -> Dict[str, Dict[str, int]]:
    os.makedirs(output_dir, exist_ok=True)
    ground_truth: Dict[str, Dict[str, int]] = {}

    # ------------------------------------------------------------------
    # 1. test1_dasar.png: Kombinasi klasik sesuai contoh spesifikasi
    #    lingkaran=1, segitiga=3 (sama sisi, sama kaki, sembarang),
    #    kotak=2 (persegi & persegi panjang), bintang=1, segilima=0
    # ------------------------------------------------------------------
    img1 = make_canvas(1000, 640)
    cv2.circle(img1, (150, 165), 68, 255, -1)
    cv2.fillPoly(img1, [regular_polygon_pts((450, 175), 75, 3, angle_deg=-90)], 255)  # sama sisi
    cv2.fillPoly(img1, [triangle_pts((790, 170), [(0, -75), (-45, 65), (45, 65)], 12)], 255)  # sama kaki
    cv2.fillPoly(img1, [triangle_pts((155, 460), [(-70, 50), (-15, -70), (75, 40)], 0)], 255)  # sembarang
    cv2.fillPoly(img1, [rotated_rect_pts((410, 460), 110, 110, 0)], 255)  # persegi
    cv2.fillPoly(img1, [rotated_rect_pts((640, 460), 155, 88, 0)], 255)  # persegi panjang
    cv2.fillPoly(img1, [star_pts((875, 460), 68, 28, points=5, angle_deg=-90)], 255)  # bintang 5 sudut
    cv2.imwrite(os.path.join(output_dir, "test1_dasar.png"), img1)
    ground_truth["test1_dasar.png"] = {
        "lingkaran": 1, "segitiga": 3, "kotak": 2, "bintang": 1, "segilima": 0
    }

    # ------------------------------------------------------------------
    # 2. test2_rotasi_skala.png: Variasi ukuran (kecil-besar) & rotasi miring
    #    lingkaran=2, segitiga=2, kotak=3, bintang=1, segilima=2
    # ------------------------------------------------------------------
    img2 = make_canvas(1000, 680)
    cv2.circle(img2, (120, 130), 32, 255, -1)
    cv2.circle(img2, (830, 520), 82, 255, -1)
    cv2.fillPoly(img2, [regular_polygon_pts((330, 140), 55, 3, angle_deg=25)], 255)
    cv2.fillPoly(img2, [triangle_pts((610, 145), [(-90, 45), (10, -75), (85, 55)], -20)], 255)
    cv2.fillPoly(img2, [rotated_rect_pts((850, 145), 95, 95, 35)], 255)  # persegi miring 35 deg
    cv2.fillPoly(img2, [rotated_rect_pts((155, 390), 145, 70, -28)], 255)  # persegi panjang miring
    cv2.fillPoly(img2, [rotated_rect_pts((415, 390), 75, 75, 15)], 255)  # persegi kecil
    cv2.fillPoly(img2, [regular_polygon_pts((650, 385), 68, 5, angle_deg=-72)], 255)  # segilima besar
    cv2.fillPoly(img2, [regular_polygon_pts((165, 565), 42, 5, angle_deg=-15)], 255)  # segilima kecil
    cv2.fillPoly(img2, [star_pts((480, 560), 65, 26, points=5, angle_deg=-55)], 255)  # bintang miring
    cv2.imwrite(os.path.join(output_dir, "test2_rotasi_skala.png"), img2)
    ground_truth["test2_rotasi_skala.png"] = {
        "lingkaran": 2, "segitiga": 2, "kotak": 3, "bintang": 1, "segilima": 2
    }

    # ------------------------------------------------------------------
    # 3. test3_kombinasi.bmp: Format BMP dengan kelima kelas seimbang (2 tiap kelas)
    # ------------------------------------------------------------------
    img3 = make_canvas(1000, 640)
    cv2.circle(img3, (125, 140), 58, 255, -1)
    cv2.circle(img3, (520, 480), 46, 255, -1)
    cv2.fillPoly(img3, [regular_polygon_pts((330, 145), 64, 3, angle_deg=-90)], 255)
    cv2.fillPoly(img3, [triangle_pts((730, 485), [(0, -60), (-70, 50), (50, 55)], 10)], 255)
    cv2.fillPoly(img3, [rotated_rect_pts((540, 145), 110, 110, 0)], 255)
    cv2.fillPoly(img3, [rotated_rect_pts((150, 480), 150, 80, 18)], 255)
    cv2.fillPoly(img3, [star_pts((750, 150), 68, 27, points=5, angle_deg=-90)], 255)
    cv2.fillPoly(img3, [star_pts((335, 480), 52, 22, points=5, angle_deg=-72)], 255)
    cv2.fillPoly(img3, [regular_polygon_pts((900, 155), 55, 5, angle_deg=-90)], 255)
    cv2.fillPoly(img3, [regular_polygon_pts((900, 480), 62, 5, angle_deg=-54)], 255)
    cv2.imwrite(os.path.join(output_dir, "test3_kombinasi.bmp"), img3)
    ground_truth["test3_kombinasi.bmp"] = {
        "lingkaran": 2, "segitiga": 2, "kotak": 2, "bintang": 2, "segilima": 2
    }

    # ------------------------------------------------------------------
    # 4. test4_kompresi_jpg.jpg: Format JPG (menguji ketahanan thd artefak kompresi)
    #    lingkaran=3, segitiga=2, kotak=2, bintang=2, segilima=1
    # ------------------------------------------------------------------
    img4 = make_canvas(1020, 660)
    cv2.circle(img4, (130, 135), 55, 255, -1)
    cv2.circle(img4, (510, 135), 38, 255, -1)
    cv2.circle(img4, (870, 495), 65, 255, -1)
    cv2.fillPoly(img4, [regular_polygon_pts((320, 145), 60, 3, angle_deg=-90)], 255)
    cv2.fillPoly(img4, [triangle_pts((695, 145), [(-60, 50), (0, -65), (65, 50)], -12)], 255)
    cv2.fillPoly(img4, [rotated_rect_pts((880, 145), 115, 78, 22)], 255)
    cv2.fillPoly(img4, [rotated_rect_pts((145, 485), 105, 105, 45)], 255)
    cv2.fillPoly(img4, [star_pts((360, 485), 66, 26, points=5, angle_deg=-90)], 255)
    cv2.fillPoly(img4, [star_pts((545, 485), 48, 20, points=5, angle_deg=-60)], 255)
    cv2.fillPoly(img4, [regular_polygon_pts((710, 485), 58, 5, angle_deg=-90)], 255)
    cv2.imwrite(
        os.path.join(output_dir, "test4_kompresi_jpg.jpg"),
        img4,
        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
    )
    ground_truth["test4_kompresi_jpg.jpg"] = {
        "lingkaran": 3, "segitiga": 2, "kotak": 2, "bintang": 2, "segilima": 1
    }

    # ------------------------------------------------------------------
    # 5. test5_segilima_bintang.png: Variasi segilima & bintang serta bentuk lain
    #    lingkaran=1, segitiga=1, kotak=1, bintang=3, segilima=3
    # ------------------------------------------------------------------
    img5 = make_canvas(1000, 660)
    cv2.fillPoly(img5, [regular_polygon_pts((145, 150), 64, 5, angle_deg=-90)], 255)
    cv2.fillPoly(img5, [regular_polygon_pts((375, 150), 48, 5, angle_deg=-36)], 255)
    cv2.fillPoly(img5, [regular_polygon_pts((605, 150), 72, 5, angle_deg=18)], 255)
    cv2.circle(img5, (845, 150), 60, 255, -1)

    cv2.fillPoly(img5, [star_pts((150, 470), 70, 28, points=5, angle_deg=-90)], 255)
    cv2.fillPoly(img5, [star_pts((375, 470), 58, 26, points=5, angle_deg=-72)], 255)  # bintang agak tebal
    cv2.fillPoly(img5, [star_pts((595, 470), 65, 20, points=5, angle_deg=-50)], 255)  # bintang runcing
    cv2.fillPoly(img5, [rotated_rect_pts((785, 470), 100, 140, -10)], 255)
    cv2.fillPoly(img5, [regular_polygon_pts((920, 480), 52, 3, angle_deg=-90)], 255)
    cv2.imwrite(os.path.join(output_dir, "test5_segilima_bintang.png"), img5)
    ground_truth["test5_segilima_bintang.png"] = {
        "lingkaran": 1, "segitiga": 1, "kotak": 1, "bintang": 3, "segilima": 3
    }

    # ------------------------------------------------------------------
    # 6. test6_edge_cases.png: Uji kasus batas untuk analisis kegagalan di laporan
    #    - Objek normal pembanding (segitiga)
    #    - Persegi bersudut tumpul (rounded rectangle) -> sudut ekstra dari approxPolyDP
    #    - Bintang sangat kecil (outer=9, inner=4) -> lembah hilang saat kuantisasi piksel
    #    - Lingkaran sangat kecil (r=5) -> diskritisasi kasar (area ~78 px)
    #    - Segitiga sangat kecil (r=5) -> area < min_area (tersaring sebagai noise)
    # ------------------------------------------------------------------
    img6 = make_canvas(880, 400)
    cv2.fillPoly(img6, [regular_polygon_pts((130, 200), 60, 3, angle_deg=-90)], 255)
    draw_rounded_rect(img6, (340, 200), (130, 130), radius=24)
    cv2.circle(img6, (530, 200), 5, 255, -1)
    cv2.fillPoly(img6, [regular_polygon_pts((645, 200), 5, 3, angle_deg=-90)], 255)
    cv2.fillPoly(img6, [star_pts((765, 200), 9, 4, points=5, angle_deg=-90)], 255)
    cv2.imwrite(os.path.join(output_dir, "test6_edge_cases.png"), img6)

    with open(os.path.join(output_dir, "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2)

    return ground_truth


if __name__ == "__main__":
    gt = generate_all("dataset")
    for fname, counts in gt.items():
        print(f"Generated {fname}: {counts}")
