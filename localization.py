import cv2


def locate(contour):
    """Tâm theo pixel, góc cạnh dài theo chiều kim đồng hồ trong [−90°, 90°)."""
    rect = cv2.minAreaRect(contour)
    center, (width, height), angle = rect
    if width < height:
        angle += 90
    center_px = (float(center[0]), float(center[1]))
    angle_deg = (angle + 90) % 180 - 90
    bbox = cv2.boundingRect(contour)
    return rect, center_px, angle_deg, bbox
