import cv2


def external_contours(mask):
    """Lấy biên ngoài để ký hiệu bên trong hộp không thành vật riêng."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours
