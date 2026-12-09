"""
Program Deteksi dan Klasifikasi Bentuk Geometri 2D (Shape Recognition)
Pendekatan pengolahan citra klasik berbasis ekstraksi kontur dan fitur geometri
(tanpa Machine Learning / Deep Learning).

Kelas bentuk yang dikenali:
- lingkaran
- segitiga (sama sisi, sama kaki, sembarang)
- kotak (persegi dan persegi panjang)
- bintang (umumnya bintang 5 sudut)
- segilima (pentagon)
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SHAPE_CLASSES: Tuple[str, ...] = (
    "lingkaran",
    "segitiga",
    "kotak",
    "bintang",
    "segilima",
)

# Warna BGR untuk visualisasi overlay tiap kelas
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "lingkaran": (255, 180, 0),    # Biru-cyan
    "segitiga": (0, 210, 0),       # Hijau
    "kotak": (0, 140, 255),        # Oranye
    "bintang": (0, 225, 255),      # Kuning
    "segilima": (235, 80, 220),    # Magenta
    "tidak_dikenali": (128, 128, 255),
}


@dataclass
class DetectedShape:
    """Menyimpan informasi fitur geometri dan hasil klasifikasi satu objek."""

    obj_id: int
    label: str
    area: float
    perimeter: float
    vertices: int
    aspect_ratio: float
    circularity: float
    solidity: float
    extent: float
    centroid: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    contour: np.ndarray


def load_binary_image(image_path: str, threshold: int = 127) -> Tuple[np.ndarray, np.ndarray]:
    """Membaca file citra dan mengonversinya menjadi citra biner (0 dan 255)."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"File citra tidak ditemukan: {image_path}")

    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Gagal membaca citra (format tidak didukung atau rusak): {image_path}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return bgr, binary


def count_significant_defects(contour: np.ndarray, min_depth_ratio: float = 0.08) -> int:
    """
    Menghitung jumlah convexity defects yang signifikan relatif terhadap ukuran objek.
    Berguna untuk membedakan bintang (konkaf dengan lembah dalam) dari poligon konveks.
    """
    if len(contour) < 5:
        return 0

    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 3:
        return 0

    # Pastikan indeks hull monoton tanpa duplikat agar convexityDefects tidak error
    hull_indices = np.sort(np.unique(hull_indices.flatten()))[::-1].reshape(-1, 1)
    if len(hull_indices) < 3:
        return 0

    try:
        defects = cv2.convexityDefects(contour, hull_indices)
    except cv2.error:
        return 0

    if defects is None:
        return 0

    _, _, w, h = cv2.boundingRect(contour)
    diag = float(np.hypot(w, h))
    if diag <= 0:
        return 0

    significant = 0
    for i in range(defects.shape[0]):
        depth = defects[i, 0, 3] / 256.0  # OpenCV menyimpan depth dalam fixed-point 1/256 px
        if (depth / diag) >= min_depth_ratio:
            significant += 1
    return significant


def compute_shape_features(
    contour: np.ndarray,
    obj_id: int,
    eps_factor: float = 0.02,
) -> Optional[DetectedShape]:
    """Mengekstrak fitur geometri dari sebuah kontur dan mengklasifikasikannya."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area <= 0.0 or perimeter <= 0.0:
        return None

    # Convex hull & solidity
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0.0 else 0.0

    # Circularity = 4 * pi * Area / Perimeter^2
    circularity = (4.0 * np.pi * area) / (perimeter ** 2)

    # Rotated bounding rectangle untuk aspect ratio yang invarian terhadap rotasi
    rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), _ = rect
    if rw <= 0.0 or rh <= 0.0:
        return None
    major_dim = max(rw, rh)
    minor_dim = min(rw, rh)
    aspect_ratio = major_dim / minor_dim
    rect_area = rw * rh
    extent = area / rect_area if rect_area > 0.0 else 0.0

    # Aproksimasi poligon Douglas-Peucker
    approx = cv2.approxPolyDP(contour, eps_factor * perimeter, True)
    vertices = len(approx)

    # Hitung centroid menggunakan momen citra
    moments = cv2.moments(contour)
    if moments["m00"] > 0:
        cx = int(round(moments["m10"] / moments["m00"]))
        cy = int(round(moments["m01"] / moments["m00"]))
    else:
        bx, by, bw, bh = cv2.boundingRect(contour)
        cx, cy = bx + bw // 2, by + bh // 2

    bbox = cv2.boundingRect(contour)
    defects_count = count_significant_defects(contour)

    label = classify_contour(
        contour=contour,
        vertices=vertices,
        aspect_ratio=aspect_ratio,
        circularity=circularity,
        solidity=solidity,
        extent=extent,
        defects_count=defects_count,
        perimeter=perimeter,
    )

    return DetectedShape(
        obj_id=obj_id,
        label=label,
        area=area,
        perimeter=perimeter,
        vertices=vertices,
        aspect_ratio=aspect_ratio,
        circularity=circularity,
        solidity=solidity,
        extent=extent,
        centroid=(cx, cy),
        bbox=bbox,
        contour=contour,
    )


def classify_contour(
    contour: np.ndarray,
    vertices: int,
    aspect_ratio: float,
    circularity: float,
    solidity: float,
    extent: float,
    defects_count: int,
    perimeter: float,
) -> str:
    """
    Klasifikasi bentuk 2D menggunakan aturan geometris berbasis:
    1. Solidity & convexity defects (memisahkan bentuk konkaf seperti bintang)
    2. Jumlah titik sudut (approxPolyDP) pada variasi epsilon
    3. Circularity, aspect ratio, dan extent untuk disambiguasi bentuk konveks
    """
    # 1. Deteksi bintang (objek konkaf dengan solidity rendah & beberapa lembah dalam)
    approx_fine = cv2.approxPolyDP(contour, 0.015 * perimeter, True)
    if solidity < 0.78 and (defects_count >= 3 or len(approx_fine) >= 8):
        return "bintang"

    # 2. Klasifikasi poligon konveks berdasarkan jumlah titik sudut
    if vertices == 3:
        return "segitiga"

    if vertices == 4:
        # Pastikan tidak tertukar dengan segitiga yang sudutnya sedikit terpotong
        if extent < 0.62 and circularity < 0.70:
            approx_coarse = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            if len(approx_coarse) == 3:
                return "segitiga"
        return "kotak"

    if vertices == 5:
        # Segilima memiliki solidity tinggi dan biasanya sudutnya terjaga pada epsilon 0.025*P
        approx_mid = cv2.approxPolyDP(contour, 0.028 * perimeter, True)
        if len(approx_mid) == 4 and extent >= 0.78:
            return "kotak"
        if len(approx_mid) == 3:
            return "segitiga"
        return "segilima"

    # 3. Jumlah titik sudut >= 6: umumnya lingkaran atau poligon kecil dengan sedikit noise sudut
    if circularity >= 0.78 and aspect_ratio <= 1.28 and solidity >= 0.88:
        return "lingkaran"

    # Coba aproksimasi sedikit lebih kasar untuk mengatasi noise JPEG / tepi bergerigi
    approx_coarse = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
    coarse_v = len(approx_coarse)
    if coarse_v == 3:
        return "segitiga"
    if coarse_v == 4 and extent >= 0.72:
        return "kotak"
    if coarse_v == 5:
        return "segilima"

    # Fallback berbasis circularity & aspect_ratio
    if circularity >= 0.75 and aspect_ratio <= 1.35 and solidity >= 0.85:
        return "lingkaran"

    return "tidak_dikenali"


def preprocess_hand_drawn(binary: np.ndarray, close_ksize: int = 11) -> np.ndarray:
    """
    Pra-pemrosesan tambahan untuk gambar sketsa tangan (outline / freedraw):
    menutup celah kecil pada garis, mengisi area tertutup, dan meratakan tepi bergetar.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Isi kontur terluar agar goresan outline menjadi objek biner solid
    ext_contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for cnt in ext_contours:
        cv2.drawContours(filled, [cnt], -1, 255, thickness=-1)

    blurred = cv2.GaussianBlur(filled, (5, 5), 0)
    _, smoothed = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    return smoothed


def detect_shapes_from_array(
    image_bgr: np.ndarray,
    min_area: float = 50.0,
    threshold: int = 127,
    hand_drawn: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], List[DetectedShape]]:
    """
    Mendeteksi dan mengklasifikasikan objek langsung dari array BGR di memori.

    Returns:
        annotated_bgr: citra BGR dengan anotasi kontur, centroid, dan label
        binary: citra biner hasil pra-pemrosesan yang dianalisis
        counts: kamus jumlah per kelas bentuk
        detections: daftar objek DetectedShape terurut dari atas-kiri ke kanan-bawah
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    if hand_drawn:
        binary = preprocess_hand_drawn(binary)
        eps_factor = 0.032
    else:
        eps_factor = 0.02

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter noise kecil lalu urutkan secara konsisten (atas -> bawah, kiri -> kanan)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    valid_contours.sort(key=lambda c: (cv2.boundingRect(c)[1] // 40, cv2.boundingRect(c)[0]))

    counts: Dict[str, int] = {cls_name: 0 for cls_name in SHAPE_CLASSES}
    detections: List[DetectedShape] = []

    for idx, cnt in enumerate(valid_contours, start=1):
        feat = compute_shape_features(cnt, obj_id=idx, eps_factor=eps_factor)
        if feat is None:
            continue
        detections.append(feat)
        if feat.label in counts:
            counts[feat.label] += 1

    annotated = draw_annotations(image_bgr, detections)
    return annotated, binary, counts, detections


def detect_shapes(
    image_path: str,
    min_area: float = 50.0,
    threshold: int = 127,
    hand_drawn: bool = False,
) -> Tuple[np.ndarray, Dict[str, int], List[DetectedShape]]:
    """
    Mendeteksi dan mengklasifikasikan seluruh objek pada file citra biner.

    Returns:
        annotated_bgr: citra BGR dengan anotasi kontur, bounding box, dan label
        counts: kamus jumlah per kelas bentuk
        detections: daftar objek DetectedShape terurut dari atas-kiri ke kanan-bawah
    """
    bgr, _ = load_binary_image(image_path, threshold=threshold)
    annotated, _, counts, detections = detect_shapes_from_array(
        bgr, min_area=min_area, threshold=threshold, hand_drawn=hand_drawn
    )
    return annotated, counts, detections


def draw_annotations(image_bgr: np.ndarray, detections: List[DetectedShape]) -> np.ndarray:
    """Menggambar kontur, centroid, dan label kelas pada citra hasil."""
    annotated = image_bgr.copy()
    for det in detections:
        color = CLASS_COLORS.get(det.label, (128, 128, 255))
        cv2.drawContours(annotated, [det.contour], -1, color, 2)
        cv2.circle(annotated, det.centroid, 4, (0, 0, 255), -1)

        label_text = f"#{det.obj_id} {det.label}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

        cx, cy = det.centroid
        tx = max(4, min(annotated.shape[1] - tw - 6, cx - tw // 2))
        ty = max(th + 6, det.bbox[1] - 6)
        if ty <= th + 6:
            ty = min(annotated.shape[0] - 6, det.bbox[1] + det.bbox[3] + th + 10)

        cv2.rectangle(
            annotated,
            (tx - 3, ty - th - 4),
            (tx + tw + 3, ty + baseline + 2),
            (20, 20, 20),
            -1,
        )
        cv2.putText(annotated, label_text, (tx, ty), font, font_scale, color, thickness, cv2.LINE_AA)

    return annotated


def format_output_line(counts: Dict[str, int]) -> str:
    """Memformat output konsol sesuai spesifikasi standar tugas."""
    parts = [f"{cls_name}={counts.get(cls_name, 0)}" for cls_name in SHAPE_CLASSES]
    return "Hasil Deteksi Bentuk: " + "; ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi dan klasifikasi bentuk geometri 2D dari citra biner."
    )
    parser.add_argument(
        "image",
        help="Path ke file citra biner (.png, .jpg, atau .bmp) atau folder berisi citra.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Path file atau folder untuk menyimpan citra hasil anotasi/overlay.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=50.0,
        help="Luas kontur minimum (piksel) untuk menyaring noise (default: 50.0).",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=127,
        help="Ambang binerisasi grayscale (default: 127).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Tampilkan detail fitur geometri per objek yang terdeteksi.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Tampilkan jendela preview hasil anotasi menggunakan OpenCV.",
    )
    args = parser.parse_args()

    valid_ext = {".png", ".jpg", ".jpeg", ".bmp"}
    if os.path.isdir(args.image):
        image_files = sorted(
            os.path.join(args.image, f)
            for f in os.listdir(args.image)
            if os.path.splitext(f)[1].lower() in valid_ext
        )
        if not image_files:
            raise FileNotFoundError(f"Tidak ada citra (.png/.jpg/.bmp) pada folder: {args.image}")
    else:
        image_files = [args.image]

    if args.output and len(image_files) > 1:
        os.makedirs(args.output, exist_ok=True)

    for img_path in image_files:
        annotated, counts, detections = detect_shapes(
            img_path, min_area=args.min_area, threshold=args.threshold
        )

        if len(image_files) > 1:
            print(f"[{os.path.basename(img_path)}]")
        print(format_output_line(counts))

        if args.verbose:
            print(
                f"  Total objek valid: {len(detections)} | "
                f"tidak_dikenali={sum(1 for d in detections if d.label == 'tidak_dikenali')}"
            )
            for d in detections:
                print(
                    f"  - #{d.obj_id:02d} {d.label:<14} | area={d.area:7.1f} | "
                    f"V={d.vertices:2d} | AR={d.aspect_ratio:4.2f} | "
                    f"circ={d.circularity:4.2f} | sol={d.solidity:4.2f} | ext={d.extent:4.2f}"
                )

        if args.output:
            if os.path.isdir(args.output) or len(image_files) > 1:
                stem, _ = os.path.splitext(os.path.basename(img_path))
                out_path = os.path.join(args.output, f"{stem}_detected.png")
            else:
                out_dir = os.path.dirname(args.output)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                out_path = args.output
            cv2.imwrite(out_path, annotated)

        if args.show:
            cv2.imshow(f"Hasil Deteksi - {os.path.basename(img_path)}", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
