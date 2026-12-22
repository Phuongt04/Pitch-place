import cv2
import numpy as np


def binary_mask(image, polarity="auto", background=None, difference=25):
    """Tạo mask 0/255 bằng hiệu ảnh nền hoặc Otsu theo độ sáng của vật."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if background is not None:
        return cv2.threshold(cv2.absdiff(blurred, background), difference, 255, cv2.THRESH_BINARY)[1]
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if polarity == "auto":
        size = max(1, min(mask.shape) // 20)
        top_left = mask[:size, :size]
        top_right = mask[:size, -size:]
        bottom_left = mask[-size:, :size]
        bottom_right = mask[-size:, -size:]
        corners = np.concatenate(
            (top_left.ravel(), top_right.ravel(), bottom_left.ravel(), bottom_right.ravel())
        )
        polarity = "dark" if np.median(corners) > 127 else "bright"
    if polarity == "dark":
        return cv2.bitwise_not(mask)
    return mask
