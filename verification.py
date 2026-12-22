import cv2
import numpy as np


def verify_contour(contour, rect, bbox, roi, settings):
    area = cv2.contourArea(contour)
    _, (w, h), _ = rect
    x, y, bw, bh = bbox
    rx, ry, rw, rh = roi
    margin = settings.border_margin
    if area < settings.min_area or area > settings.max_area_fraction * rw * rh:
        return "contour_area"
    if min(w, h) < settings.min_side or max(w, h) > settings.max_side:
        return "side_length"
    aspect_ratio = max(w, h) / min(w, h)
    if aspect_ratio > settings.max_aspect_ratio:
        return "aspect_ratio"
    rectangularity = area / (w * h)
    if rectangularity < settings.min_rectangularity:
        return "rectangularity"
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if hull_area <= 0 or area / hull_area < settings.min_solidity:
        return "solidity"
    if x < rx + margin or y < ry + margin or x + bw > rx + rw - margin or y + bh > ry + rh - margin:
        return "roi_border"
    return None


def verify_surface(surface, settings):
    # Chỉ đo độ sáng bên trong vật, tránh nền đen làm giảm trung bình.
    alpha = surface[:, :, 3]
    valid = alpha >= 128
    if not valid.any() or valid.mean() < settings.min_surface_coverage:
        return "surface_coverage"
    gray = cv2.cvtColor(surface, cv2.COLOR_BGRA2GRAY)
    mean = np.mean(gray[valid])
    if not settings.min_surface_mean <= mean <= settings.max_surface_mean:
        return "surface_exposure"
    return None
