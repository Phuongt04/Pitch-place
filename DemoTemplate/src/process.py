import cv2
import numpy as np
from copy import deepcopy
import supervision as sv

from src.UL.ULObjectDetection import ULObjectDetection
from src.utils.funcs import *

TMini_rect = [[[90, 155, 102, 167], [131, 168, 119, 156], [163, 156, 174, 167]]]

Hik_cookies_rect = [
    [
        [1615, 82, 1848, 305],
        [1602, 343, 1827, 553],
        [1601, 588, 1852, 845],
        [1606, 954, 1843, 1190],
        [1607, 1219, 1832, 1431],
        [1621, 1472, 1820, 1669],
        [1621, 1715, 1818, 1907],
        [1957, 497, 2197, 739],
        [1965, 766, 2178, 975],
        [1958, 1021, 2208, 1258],
        [1952, 1300, 2177, 1525],
    ]
]

COOKIE_THRESH = 90
COOKIE_ZERO_MIN = 36000  # zero-pixel count below this => fault


def rectangle_groups(rectangles):
    """Chấp nhận một danh sách ROI hoặc nhiều nhóm ROI."""
    if rectangles and isinstance(rectangles[0][0], (list, tuple)):
        return rectangles
    return [rectangles]


def rectangle_bounds(rect, width, height):
    """Giữ quy ước giới hạn và thứ tự hai đầu ROI của camera."""
    x1, y1, x2, y2 = [int(value) for value in rect]
    left, right = sorted((max(0, x1), min(width, x2)))
    top, bottom = sorted((max(0, y1), min(height, y2)))
    return left, top, right, bottom


class Monitor:
    def __init__(self) -> None:
        # Anomaly
        self.model = None
        self.last_depth_means = []
        self.last_cookie_faults = []  # list of {"idx", "zero_count", "rect"}

    def Detect(self, img, task_idx="tmini", depth_map=None):
        # Write your code here
        if task_idx == "tmini":
            return self.Depth_Processing(img, depth_map)
        if task_idx in ("hik", "cookies"):
            return self.cookies_processing(img)
        return img

    @staticmethod
    def _to_rgb_numpy(img):
        if img is None:
            return None
        # PIL.Image
        if hasattr(img, "convert"):
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
        arr = np.asarray(img)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return np.ascontiguousarray(arr)
        return np.ascontiguousarray(arr)

    def Depth_Processing(self, preview_img, depth_map=None):
        """
        Average original metric depth inside each TMini_rect ROI.

        depth_map: float32 HxW from _depth_to_colormap / sensor distance (0 = invalid).
        preview_img: display image (RGB/BGR) used for overlay.
        """
        if depth_map is None:
            # Fallback: grayscale of preview (NOT metric) — avoid if possible
            if preview_img.ndim == 3:
                src = cv2.cvtColor(preview_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            else:
                src = preview_img.astype(np.float32)
            depth = src
        else:
            depth = np.asarray(depth_map, dtype=np.float32)

        if preview_img is None:
            return None

        if preview_img.ndim == 2:
            vis = cv2.cvtColor(preview_img, cv2.COLOR_GRAY2RGB)
        elif preview_img.shape[2] == 3:
            vis = preview_img.copy()
        else:
            vis = preview_img.copy()

        h, w = depth.shape[:2]
        means = []
        rect_groups = rectangle_groups(TMini_rect)

        for group in rect_groups:
            for rect in group:
                xa, ya, xb, yb = rectangle_bounds(rect, w, h)
                if xa >= xb or ya >= yb:
                    means.append(None)
                    continue

                roi = depth[ya:yb, xa:xb]
                valid = roi > 0
                if np.any(valid):
                    mean_d = float(roi[valid].mean())
                else:
                    mean_d = None
                means.append(mean_d)

                label = "N/A" if mean_d is None else "{:.1f}".format(mean_d)
                draw_dot_center(vis, xa, ya, xb, yb, label)

        self.last_depth_means = means
        return vis

    def cookies_processing(self, preview_img, depth_map=None):
        """Đếm pixel đen sau Otsu và lưu các ROI dưới ngưỡng COOKIE_ZERO_MIN."""
        vis = self._to_rgb_numpy(preview_img)
        if vis is None:
            self.last_cookie_faults = []
            return None

        gray = cv2.cvtColor(vis, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        faults = []
        cookie_idx = 0

        rect_groups = rectangle_groups(Hik_cookies_rect)

        for group in rect_groups:
            for rect in group:
                cookie_idx += 1
                xa, ya, xb, yb = rectangle_bounds(rect, w, h)
                if xa >= xb or ya >= yb:
                    continue

                crop = gray[ya:yb, xa:xb]
                _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                zero_count = int(np.count_nonzero(binary == 0))
                is_fault = zero_count < COOKIE_ZERO_MIN
                ratio = (zero_count / COOKIE_ZERO_MIN) * 100
                ratio = round(ratio, 2)
                if ratio > 100:
                    ratio = 100
                ratio_text = "{}%".format(ratio)

                # vis is RGB for Qt display
                color = (255, 0, 0) if is_fault else (0, 255, 0)
                cv2.rectangle(vis, (xa, ya), (xb, yb), color, 2)
                if is_fault:
                    label = "NG:{}".format(ratio_text)
                else:
                    label = "OK:{}".format(ratio_text)
                cv2.putText(
                    vis,
                    label,
                    (xa, max(ya - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

                if is_fault:
                    faults.append(
                        {
                            "idx": cookie_idx,
                            "zero_count": ratio_text,
                            "rect": [xa, ya, xb, yb],
                        }
                    )

        self.last_cookie_faults = faults
        return np.ascontiguousarray(vis)
