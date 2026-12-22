import cv2


def apply_canny(img):
    """Vẽ contour lên ảnh đầu vào và trả mask cạnh Canny."""
    edges = cv2.Canny(img, 255, 255)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (255, 0, 0), 2)
    return edges
