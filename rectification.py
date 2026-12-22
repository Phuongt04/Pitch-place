import cv2
import numpy as np


SURFACE_SIZE = (400, 400)


def order_box_points(points):
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    # Bắt đầu ở góc có tổng x + y nhỏ nhất để giữ hướng ảnh sau khi nắn.
    first = np.argmin(ordered.sum(axis=1))
    ordered = np.roll(ordered, -first, axis=0)
    return ordered.astype(np.float32)


def surface_corners(contour):
    perimeter = cv2.arcLength(contour, True)
    for ratio in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
        approx = cv2.approxPolyDP(contour, ratio * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_box_points(approx.reshape(4, 2))
    return order_box_points(cv2.boxPoints(cv2.minAreaRect(contour)))


def rectify(image, contour):
    """Đưa tứ giác về BGRA 400×400. Kênh alpha giữ mặt nạ của vật."""
    if cv2.contourArea(contour) <= 0:
        raise ValueError("Object contour has no area")
    # Warp only the candidate's local crop, including its alpha mask.
    x, y, w, h = cv2.boundingRect(contour)
    # Include surrounding samples used by bilinear interpolation at the edge.
    right, bottom = min(image.shape[1], x + w + 2), min(image.shape[0], y + h + 2)
    x, y = max(0, x - 2), max(0, y - 2)
    w, h = right - x, bottom - y
    local = contour - np.array([x, y], dtype=contour.dtype)
    object_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(object_mask, [local], -1, 255, cv2.FILLED)
    width, height = SURFACE_SIZE
    destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    source = surface_corners(local)
    perspective = cv2.getPerspectiveTransform(source, destination)
    if not np.isfinite(perspective).all() or abs(np.linalg.det(perspective)) < 1e-12:
        raise ValueError("Degenerate object perspective")
    # Warp color and coverage on the identical grid before assembling BGRA.
    # This avoids expanding the entire multi-megapixel crop to four channels.
    color = cv2.warpPerspective(image[y:y+h, x:x+w], perspective, SURFACE_SIZE)
    alpha = cv2.warpPerspective(object_mask, perspective, SURFACE_SIZE)
    bgra = cv2.cvtColor(color, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    return bgra
