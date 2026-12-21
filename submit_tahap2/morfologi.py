import cv2

UKURAN_KERNEL = 5

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (UKURAN_KERNEL, UKURAN_KERNEL))


def opening(biner):
    return cv2.morphologyEx(biner, cv2.MORPH_OPEN, KERNEL)


def closing(biner):
    return cv2.morphologyEx(biner, cv2.MORPH_CLOSE, KERNEL)
