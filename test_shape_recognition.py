"""Pengujian otomatis program shape_recognition terhadap ground_truth dataset."""

import json
import os
import unittest

import cv2
import numpy as np

from generate_dataset import regular_polygon_pts, rotated_rect_pts, star_pts
from shape_recognition import detect_shapes, detect_shapes_from_array, format_output_line


class TestShapeRecognition(unittest.TestCase):
    def test_ground_truth_dataset(self) -> None:
        gt_path = os.path.join("dataset", "ground_truth.json")
        with open(gt_path, "r", encoding="utf-8") as f:
            ground_truth = json.load(f)

        self.assertGreaterEqual(len(ground_truth), 5)

        for filename, expected_counts in ground_truth.items():
            img_path = os.path.join("dataset", filename)
            with self.subTest(image=filename):
                _, counts, detections = detect_shapes(img_path)
                self.assertEqual(counts, expected_counts)
                self.assertTrue(
                    all(d.label != "tidak_dikenali" for d in detections),
                    f"Ada objek tidak dikenali pada {filename}",
                )
                line = format_output_line(counts)
                self.assertTrue(line.startswith("Hasil Deteksi Bentuk: "))

    def test_hand_drawn_outlines(self) -> None:
        canvas = np.zeros((500, 900, 3), dtype=np.uint8)
        cv2.circle(canvas, (110, 140), 55, (255, 255, 255), 8)
        cv2.polylines(canvas, [regular_polygon_pts((290, 145), 60, 3)], True, (255, 255, 255), 8)
        cv2.polylines(canvas, [rotated_rect_pts((480, 140), 100, 100, 10)], True, (255, 255, 255), 8)
        cv2.polylines(canvas, [star_pts((670, 145), 62, 26, points=5)], True, (255, 255, 255), 8)
        cv2.polylines(canvas, [regular_polygon_pts((190, 350), 58, 5)], True, (255, 255, 255), 8)

        _, _, counts, detections = detect_shapes_from_array(canvas, min_area=100.0, hand_drawn=True)
        self.assertEqual(
            counts,
            {"lingkaran": 1, "segitiga": 1, "kotak": 1, "bintang": 1, "segilima": 1},
        )
        self.assertEqual(len(detections), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
