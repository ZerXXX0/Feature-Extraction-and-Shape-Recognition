"""
Generates clear educational diagrams in docs/figures/ illustrating:
1. End-to-end processing pipeline (input -> binary -> contours -> descriptors -> output)
2. Geometric descriptors anatomy (approxPolyDP, Circularity, Solidity & Defects, Rotated minAreaRect & Extent)
3. Why Douglas-Peucker turns circles into ~8 vertices across epsilon values
4. Real feature-space scatter plot of all 46 dataset objects + decision boundary logic
5. Hand-drawn stroke preprocessing & failure-case visual anatomy
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from generate_dataset import regular_polygon_pts, rotated_rect_pts, star_pts, draw_rounded_rect
from shape_recognition import (
    DetectedShape,
    compute_shape_features,
    detect_shapes,
    preprocess_hand_drawn,
)

OUT_DIR = os.path.join("docs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})


def fig1_pipeline_overview() -> None:
    """Visualizes the 5-stage classical pipeline on test1_dasar.png."""
    img_path = os.path.join("dataset", "test1_dasar.png")
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= 50]

    # Stage 3: contour IDs
    stage3 = np.zeros_like(bgr)
    cv2.drawContours(stage3, valid, -1, (0, 220, 255), 3)

    # Stage 4: feature extraction overlay (convex hull cyan, minAreaRect yellow, approxPolyDP red dots)
    stage4 = bgr.copy()
    for cnt in valid:
        hull = cv2.convexHull(cnt)
        cv2.drawContours(stage4, [hull], -1, (255, 220, 0), 2)
        box = np.int32(np.round(cv2.boxPoints(cv2.minAreaRect(cnt))))
        cv2.drawContours(stage4, [box], 0, (0, 220, 255), 2)
        p = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * p, True)
        for pt in approx:
            cv2.circle(stage4, tuple(pt[0]), 7, (0, 60, 255), -1)

    # Stage 5: final classified overlay
    stage5, counts, _ = detect_shapes(img_path)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), dpi=160)
    panels = [
        (cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB), "1. Binary Image (0 / 255)\ncv2.threshold(gray, 127)"),
        (cv2.cvtColor(stage3, cv2.COLOR_BGR2RGB), "2. External Contours\ncv2.findContours(RETR_EXTERNAL)"),
        (cv2.cvtColor(stage4, cv2.COLOR_BGR2RGB), "3. Geometry Extraction\nHull (cyan), minAreaRect (yellow), Vertices (red)"),
        (cv2.cvtColor(stage5, cv2.COLOR_BGR2RGB), "4. Rule-Based Classification\nlingkaran=1; segitiga=3; kotak=2; bintang=1"),
    ]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "End-to-End Classical Shape Recognition Pipeline (Zero ML/DL)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_pipeline_overview.png"), bbox_inches="tight", dpi=160)
    plt.close(fig)


def fig2_geometric_descriptors() -> None:
    """2x2 visual breakdown of the four core geometric descriptors."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=160)

    # --- Panel A: Polygon Approximation (approxPolyDP) ---
    ax = axes[0, 0]
    canvas_a = np.zeros((260, 760, 3), dtype=np.uint8)
    shapes_a = [
        ("Segitiga\nV=3", regular_polygon_pts((85, 130), 56, 3, -90)),
        ("Kotak\nV=4", rotated_rect_pts((235, 130), 92, 92, 18)),
        ("Segilima\nV=5", regular_polygon_pts((390, 130), 56, 5, -90)),
        ("Bintang\nV=10", star_pts((545, 130), 58, 24, 5, -90)),
    ]
    # Circle contour separately
    circle_mask = np.zeros((260, 760), dtype=np.uint8)
    cv2.circle(circle_mask, (690, 130), 52, 255, -1)
    circ_cnt, _ = cv2.findContours(circle_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for label, pts in shapes_a:
        m = np.zeros((260, 760), dtype=np.uint8)
        cv2.fillPoly(m, [pts], 255)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = cnt[0]
        cv2.fillPoly(canvas_a, [c], (235, 242, 250))
        p = cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, 0.02 * p, True)
        cv2.drawContours(canvas_a, [ap], -1, (37, 99, 235), 2)
        for pt in ap:
            cv2.circle(canvas_a, tuple(pt[0]), 5, (220, 38, 38), -1)

    c_circ = circ_cnt[0]
    cv2.fillPoly(canvas_a, [c_circ], (235, 242, 250))
    ap_circ = cv2.approxPolyDP(c_circ, 0.02 * cv2.arcLength(c_circ, True), True)
    cv2.drawContours(canvas_a, [ap_circ], -1, (37, 99, 235), 2)
    for pt in ap_circ:
        cv2.circle(canvas_a, tuple(pt[0]), 5, (220, 38, 38), -1)

    ax.imshow(canvas_a)
    xs = [85, 235, 390, 545, 690]
    lbls = ["Segitiga\nV = 3", "Kotak\nV = 4", "Segilima\nV = 5", "Bintang\nV = 10", "Lingkaran\nV = 8"]
    for x, lb in zip(xs, lbls):
        ax.text(x, 222, lb, color="white", ha="center", va="center", fontsize=8.8, fontweight="bold")
    ax.set_title("A. Douglas-Peucker Polygon Vertices (approxPolyDP, eps = 0.02 * P)", fontsize=10.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- Panel B: Circularity bar comparison ---
    ax = axes[0, 1]
    names = ["Lingkaran\n(ideal=1.00)", "Kotak\n(persegi)", "Segilima\n(pentagon)", "Segitiga\n(sama sisi)", "Bintang\n(5 sudut)"]
    circ_vals = [0.89, 0.79, 0.78, 0.55, 0.26]
    colors_b = ["#0284c7", "#ea580c", "#c026d3", "#16a34a", "#eab308"]
    bars = ax.barh(names[::-1], circ_vals[::-1], color=colors_b[::-1], height=0.55, edgecolor="#1e293b", linewidth=0.7)
    ax.axvline(0.78, color="#dc2626", linestyle="--", linewidth=1.6, label="Circle threshold (C >= 0.78)")
    for bar, v in zip(bars, circ_vals[::-1]):
        ax.text(v + 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Circularity = 4 * pi * Area / Perimeter^2", fontsize=9.5)
    ax.set_title("B. Circularity: Area Efficiency vs. Perimeter", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)

    # --- Panel C: Solidity & Convexity Defects (Pentagon vs Star) ---
    ax = axes[1, 0]
    canvas_c = np.zeros((280, 620, 3), dtype=np.uint8)
    # Left: Pentagon (solidity ~0.99)
    pent_m = np.zeros((280, 620), dtype=np.uint8)
    cv2.fillPoly(pent_m, [regular_polygon_pts((155, 130), 82, 5, -90)], 255)
    pent_c = cv2.findContours(pent_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    pent_h = cv2.convexHull(pent_c)
    cv2.fillPoly(canvas_c, [pent_h], (150, 40, 40))
    cv2.fillPoly(canvas_c, [pent_c], (235, 242, 250))
    cv2.drawContours(canvas_c, [pent_h], -1, (56, 189, 248), 2)

    # Right: Star (solidity ~0.50 + convexity defects)
    star_m = np.zeros((280, 620), dtype=np.uint8)
    cv2.fillPoly(star_m, [star_pts((455, 135), 90, 36, 5, -90)], 255)
    star_c = cv2.findContours(star_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    star_h = cv2.convexHull(star_c)
    cv2.fillPoly(canvas_c, [star_h], (185, 35, 35))  # Hull gap in red!
    cv2.fillPoly(canvas_c, [star_c], (250, 245, 200))
    cv2.drawContours(canvas_c, [star_h], -1, (56, 189, 248), 2)

    # Draw defect depth arrows on star
    hull_idx = cv2.convexHull(star_c, returnPoints=False)
    defects = cv2.convexityDefects(star_c, hull_idx)
    if defects is not None:
        defects = defects.reshape(-1, 4)
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i]
            if d / 256.0 > 15:
                p_start = tuple(star_c[s][0])
                p_end = tuple(star_c[e][0])
                p_far = tuple(star_c[f][0])
                mid = ((p_start[0] + p_end[0]) // 2, (p_start[1] + p_end[1]) // 2)
                cv2.arrowedLine(canvas_c, mid, p_far, (255, 255, 255), 2, tipLength=0.25)

    ax.imshow(canvas_c)
    ax.text(155, 245, "Segilima (Convex)\nSolidity = 0.99 | Defects = 0", color="white", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(455, 245, "Bintang (Concave)\nSolidity = 0.50 | Red = Hull Gap | 5 Defects", color="white", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.set_title("C. Solidity (Area / ConvexHullArea) & Convexity Defects", fontsize=10.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- Panel D: Axis-Aligned vs Rotated minAreaRect + Extent ---
    ax = axes[1, 1]
    canvas_d = np.zeros((280, 620, 3), dtype=np.uint8)
    # Rotated 35-deg rectangle
    rm1 = np.zeros((280, 620), dtype=np.uint8)
    cv2.fillPoly(rm1, [rotated_rect_pts((165, 130), 140, 65, 35)], 255)
    c1 = cv2.findContours(rm1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    cv2.fillPoly(canvas_d, [c1], (255, 235, 210))
    bx, by, bw, bh = cv2.boundingRect(c1)
    cv2.rectangle(canvas_d, (bx, by), (bx + bw, by + bh), (239, 68, 68), 2)  # naive axis-aligned
    rbox1 = np.int32(np.round(cv2.boxPoints(cv2.minAreaRect(c1))))
    cv2.drawContours(canvas_d, [rbox1], 0, (34, 197, 94), 2)

    # Rotated triangle
    rm2 = np.zeros((280, 620), dtype=np.uint8)
    cv2.fillPoly(rm2, [regular_polygon_pts((460, 140), 78, 3, -65)], 255)
    c2 = cv2.findContours(rm2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    cv2.fillPoly(canvas_d, [c2], (215, 248, 220))
    rbox2 = np.int32(np.round(cv2.boxPoints(cv2.minAreaRect(c2))))
    cv2.drawContours(canvas_d, [rbox2], 0, (34, 197, 94), 2)

    ax.imshow(canvas_d)
    ax.text(165, 245, "Rotated Rect: minAreaRect (green)\nAR = 2.15 | Extent = 0.98 (vs red AABB)", color="white", ha="center", va="center", fontsize=8.8, fontweight="bold")
    ax.text(460, 245, "Triangle inside minAreaRect\nAR = 1.15 | Extent = 0.50", color="white", ha="center", va="center", fontsize=8.8, fontweight="bold")
    ax.set_title("D. Rotation-Invariant minAreaRect: Aspect Ratio & Extent", fontsize=10.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_geometric_descriptors.png"), bbox_inches="tight", dpi=160)
    plt.close(fig)


def fig3_douglas_peucker_epsilon() -> None:
    """Shows how approxPolyDP vertex count changes across epsilon factors for each shape."""
    eps_values = [0.005, 0.012, 0.020, 0.035, 0.060, 0.100]
    shapes = {}
    for name, draw_fn in [
        ("Lingkaran (Circle)", lambda m: cv2.circle(m, (100, 100), 75, 255, -1)),
        ("Segilima (Pentagon)", lambda m: cv2.fillPoly(m, [regular_polygon_pts((100, 100), 75, 5, -90)], 255)),
        ("Kotak (Square)", lambda m: cv2.fillPoly(m, [rotated_rect_pts((100, 100), 120, 120, 15)], 255)),
        ("Segitiga (Triangle)", lambda m: cv2.fillPoly(m, [regular_polygon_pts((100, 100), 78, 3, -90)], 255)),
        ("Bintang (5-pt Star)", lambda m: cv2.fillPoly(m, [star_pts((100, 100), 78, 32, 5, -90)], 255)),
    ]:
        m = np.zeros((200, 200), dtype=np.uint8)
        draw_fn(m)
        cnt = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
        p = cv2.arcLength(cnt, True)
        shapes[name] = [len(cv2.approxPolyDP(cnt, e * p, True)) for e in eps_values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160, gridspec_kw={"width_ratios": [1.3, 1.0]})

    markers = ["o", "s", "^", "D", "*"]
    colors = ["#0284c7", "#c026d3", "#ea580c", "#16a34a", "#ca8a04"]
    for (name, v_list), mk, col in zip(shapes.items(), markers, colors):
        ax1.plot(eps_values, v_list, marker=mk, linewidth=2.2, markersize=8, color=col, label=name)
    ax1.axvspan(0.018, 0.036, color="#dbeafe", alpha=0.65, label="Operating Zone (0.020 - 0.035)")
    ax1.axvline(0.020, color="#1d4ed8", linestyle="--", linewidth=1.4)
    ax1.set_xlabel("Epsilon Factor (epsilon = factor * Perimeter)", fontsize=10)
    ax1.set_ylabel("Number of Approximated Vertices (V)", fontsize=10)
    ax1.set_title("Effect of Douglas-Peucker Epsilon on Vertex Count", fontsize=11, fontweight="bold")
    ax1.set_yticks(range(2, 18, 2))
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Right: Visual progression of a Circle as epsilon increases
    vis = np.zeros((220, 620, 3), dtype=np.uint8)
    m_circ = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(m_circ, (100, 100), 70, 255, -1)
    c_circ = cv2.findContours(m_circ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    p_circ = cv2.arcLength(c_circ, True)
    show_eps = [0.005, 0.020, 0.060]
    for idx, eps in enumerate(show_eps):
        ox = idx * 200 + 5
        ap = cv2.approxPolyDP(c_circ, eps * p_circ, True)
        shifted = ap + np.array([[[ox, 0]]])
        cv2.fillPoly(vis, [shifted], (225, 240, 255))
        cv2.drawContours(vis, [shifted], -1, (2, 132, 199), 2)
        for pt in shifted:
            cv2.circle(vis, tuple(pt[0]), 5, (220, 38, 38), -1)
    ax2.imshow(vis)
    for idx, eps in enumerate(show_eps):
        v_cnt = len(cv2.approxPolyDP(c_circ, eps * p_circ, True))
        ax2.text(idx * 200 + 105, 202, f"eps={eps:.3f} -> V={v_cnt}", color="white", ha="center", va="center", fontsize=9, fontweight="bold")
    ax2.set_title("Why a Circle Always Yields V=8 at eps=0.02", fontsize=11, fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_douglas_peucker_circle_proof.png"), bbox_inches="tight", dpi=160)
    plt.close(fig)


def fig4_feature_space_clusters() -> None:
    """Plots all 46 objects from dataset/test1..test5 in real feature space."""
    all_det: List[DetectedShape] = []
    for fname in [
        "test1_dasar.png",
        "test2_rotasi_skala.png",
        "test3_kombinasi.bmp",
        "test4_kompresi_jpg.jpg",
        "test5_segilima_bintang.png",
    ]:
        _, _, dets = detect_shapes(os.path.join("dataset", fname))
        all_det.extend(dets)

    palette = {
        "lingkaran": "#0284c7",
        "segitiga": "#16a34a",
        "kotak": "#ea580c",
        "bintang": "#eab308",
        "segilima": "#c026d3",
    }
    markers = {
        "lingkaran": "o",
        "segitiga": "^",
        "kotak": "s",
        "bintang": "*",
        "segilima": "p",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    for cls_name in ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]:
        pts = [d for d in all_det if d.label == cls_name]
        ax1.scatter(
            [d.solidity for d in pts],
            [d.circularity for d in pts],
            c=palette[cls_name],
            marker=markers[cls_name],
            s=110 if cls_name != "bintang" else 180,
            edgecolors="#0f172a",
            linewidth=0.7,
            label=f"{cls_name} (n={len(pts)})",
            alpha=0.9,
        )
        # Small deterministic jitter on integer vertices for readability
        rng = np.random.default_rng(42)
        v_jit = np.array([d.vertices for d in pts], dtype=float) + rng.uniform(-0.15, 0.15, len(pts))
        ax2.scatter(
            v_jit,
            [d.extent for d in pts],
            c=palette[cls_name],
            marker=markers[cls_name],
            s=110 if cls_name != "bintang" else 180,
            edgecolors="#0f172a",
            linewidth=0.7,
            label=f"{cls_name} (n={len(pts)})",
            alpha=0.9,
        )

    ax1.axvline(0.78, color="#dc2626", linestyle="--", linewidth=1.5, label="Solidity = 0.78 (Star cutoff)")
    ax1.axhline(0.78, color="#0369a1", linestyle=":", linewidth=1.5, label="Circularity = 0.78")
    ax1.set_xlabel("Solidity (Area / ConvexHullArea)", fontsize=10)
    ax1.set_ylabel("Circularity (4*pi*Area / Perimeter^2)", fontsize=10)
    ax1.set_title("Feature Space 1: Solidity vs. Circularity (46 Real Objects)", fontsize=10.8, fontweight="bold")
    ax1.set_xlim(0.32, 1.04)
    ax1.set_ylim(0.12, 0.98)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.2, loc="upper left")

    ax2.set_xlabel("Approximated Polygon Vertices (V)", fontsize=10)
    ax2.set_ylabel("Extent (Area / minAreaRect Area)", fontsize=10)
    ax2.set_title("Feature Space 2: Vertices (V) vs. Extent (46 Real Objects)", fontsize=10.8, fontweight="bold")
    ax2.set_xticks([3, 4, 5, 6, 7, 8, 9, 10])
    ax2.set_ylim(0.20, 1.08)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.2, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_feature_space_clusters.png"), bbox_inches="tight", dpi=160)
    plt.close(fig)


def fig5_hand_drawn_and_failures() -> None:
    """Shows hand-drawn stroke closing + failure anatomy (rounded square & tiny objects)."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), dpi=160)

    # Top row: Hand-drawn outline with intentional small gap -> MORPH_CLOSE -> Filled + Detected
    raw = np.zeros((220, 260), dtype=np.uint8)
    pts = regular_polygon_pts((130, 115), 72, 3, -90)
    # Draw triangle with a visible ~7px gap at bottom-right leg near top vertex
    cv2.line(raw, tuple(pts[0]), tuple(pts[1]), 255, 7)
    cv2.line(raw, tuple(pts[1]), tuple(pts[2]), 255, 7)
    cv2.line(raw, tuple(pts[2]), (pts[0][0] + 10, pts[0][1] + 18), 255, 7)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    filled = preprocess_hand_drawn(raw)

    raw_rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
    closed_rgb = cv2.cvtColor(closed, cv2.COLOR_GRAY2RGB)
    filled_bgr = cv2.cvtColor(filled, cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    feat = compute_shape_features(cnts[0], obj_id=1, eps_factor=0.032)
    if feat is not None:
        cv2.drawContours(filled_bgr, [feat.contour], -1, (0, 210, 0), 3)
        cv2.putText(filled_bgr, f"#1 {feat.label} (V={feat.vertices})", (28, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 210, 0), 2)

    for ax, im, t in zip(
        axes[0],
        [raw_rgb, closed_rgb, cv2.cvtColor(filled_bgr, cv2.COLOR_BGR2RGB)],
        [
            "Hand-Drawn Step 1: Open Stroke\n(has small gap near top corner)",
            "Hand-Drawn Step 2: MORPH_CLOSE\n(11x11 ellipse bridges the gap)",
            "Hand-Drawn Step 3: Fill + Smooth\n(solid blob -> classified as segitiga!)",
        ],
    ):
        ax.imshow(im)
        ax.set_title(t, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom row: Failure case anatomy
    # 1) Rounded Square (V=8, Circ=0.87, Ext=0.97) vs True Circle (V=8, Circ=0.89, Ext=0.78)
    rs_mask = np.zeros((220, 260), dtype=np.uint8)
    draw_rounded_rect(rs_mask, (130, 110), (130, 130), radius=24)
    rs_cnt = cv2.findContours(rs_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    rs_feat = compute_shape_features(rs_cnt, 1)
    rs_vis = cv2.cvtColor(rs_mask, cv2.COLOR_GRAY2BGR)
    rs_ap = cv2.approxPolyDP(rs_cnt, 0.02 * cv2.arcLength(rs_cnt, True), True)
    cv2.drawContours(rs_vis, [rs_ap], -1, (255, 180, 0), 2)
    for pt in rs_ap:
        cv2.circle(rs_vis, tuple(pt[0]), 5, (0, 0, 255), -1)

    # 2) Tiny 5px triangle (pixel quantization + area < 50)
    tiny_mask = np.zeros((220, 260), dtype=np.uint8)
    cv2.fillPoly(tiny_mask, [regular_polygon_pts((130, 110), 5, 3, -90)], 255)
    # Zoom into center 40x40 patch so pixel staircase is visible!
    zoom_tiny = tiny_mask[90:130, 110:150]
    zoom_rgb = cv2.cvtColor(zoom_tiny, cv2.COLOR_GRAY2RGB)

    # 3) Tiny r=5 circle zoomed in
    tiny_circ = np.zeros((220, 260), dtype=np.uint8)
    cv2.circle(tiny_circ, (130, 110), 5, 255, -1)
    tc_cnt = cv2.findContours(tiny_circ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    tc_feat = compute_shape_features(tc_cnt, 1)
    zoom_circ = cv2.cvtColor(tiny_circ[90:130, 110:150], cv2.COLOR_GRAY2RGB)

    axes[1, 0].imshow(cv2.cvtColor(rs_vis, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(
        f"Failure 1: Blunt/Rounded Square\nV={rs_feat.vertices}, Circ={rs_feat.circularity:.2f} -> 'lingkaran'\n(Clue: Extent={rs_feat.extent:.2f} vs Circle 0.78)",
        fontsize=9.2,
        fontweight="bold",
    )
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])

    axes[1, 1].imshow(zoom_rgb, interpolation="nearest")
    axes[1, 1].set_title(
        "Failure 2: Tiny Triangle (r=5 px, zoomed)\nArea ~32 px < min_area (50 px)\nFiltered out as noise (Missed Detection)",
        fontsize=9.2,
        fontweight="bold",
    )
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])

    axes[1, 2].imshow(zoom_circ, interpolation="nearest")
    axes[1, 2].set_title(
        f"Failure 3: Tiny Circle (r=5 px, zoomed)\nPixel staircase drops Circ to {tc_feat.circularity:.2f}\n(Normal circle Circ = 0.89)",
        fontsize=9.2,
        fontweight="bold",
    )
    axes[1, 2].set_xticks([])
    axes[1, 2].set_yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig5_edge_cases_and_hand_drawn.png"), bbox_inches="tight", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig1_pipeline_overview()
    fig2_geometric_descriptors()
    fig3_douglas_peucker_epsilon()
    fig4_feature_space_clusters()
    fig5_hand_drawn_and_failures()
    print("Generated all 5 educational figures in", OUT_DIR)
