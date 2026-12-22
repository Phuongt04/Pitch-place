"""White staggered 4 x 5 grid, in raw full-frame pixel coordinates."""

import cv2 as cv
import numpy as np


# Unit = half the horizontal pitch. Odd rows are shifted left.
def board_points():
    """Lưới 5 hàng, mỗi hàng 4 chấm. Hàng lẻ lệch trái nửa bước ngang."""
    points = []
    for row in range(5):
        offset = row % 2
        for column in range(4):
            points.append((2 * column - offset, row, 0))
    return np.float32(points)


BOARD = board_points()


def detect(gray):
    _, mask = cv.threshold(gray, 0, 255, cv.THRESH_OTSU)
    dots = []
    for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
        if not 65000 < cv.contourArea(c) < 185000:
            continue
        center, axes, _ = cv.fitEllipse(c)
        if min(axes) < 290 or max(axes) > 510:
            continue
        if cv.contourArea(c) < 0.9 * np.pi * np.prod(axes) / 4:
            continue
        dots.append(center)
    if len(dots) != 20:
        raise ValueError(f"{len(dots)} dots")
    p = np.float32(dots)
    angle = (cv.minAreaRect(p)[2] + 45) % 90 - 45
    angle_rad = np.deg2rad(angle)
    # Chiếu lên trục dọc của bảng để nhóm hàng ngay cả khi ảnh bị xoay.
    vertical = [-np.sin(angle_rad), np.cos(angle_rad)]
    order = np.argsort(p @ vertical)
    rows = p[order].reshape(5, 4, 2)
    ordered_rows = []
    for row in rows:
        left_to_right = np.argsort(row[:, 0])
        ordered_rows.append(row[left_to_right])
    uv = np.vstack(ordered_rows)
    h, _ = cv.findHomography(BOARD[:, :2], uv)
    projected = cv.perspectiveTransform(BOARD[None, :, :2], h)[0]
    errors_px = np.linalg.norm(projected - uv, axis=1)
    if np.max(errors_px) > 30:
        raise ValueError("check dot ordering")
    return uv
