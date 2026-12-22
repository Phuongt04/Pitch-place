from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from classification import INVALID_OBJECT, NO_OBJECT
from detection import external_contours
from feature_extraction import compute_hog
from localization import locate
from preprocessing import preprocess, read_image
from rectification import rectify
from segmentation import binary_mask
from verification import verify_contour, verify_surface


@dataclass
class ObjectResult:
    status: str
    geometry_valid: bool
    center: tuple[float, float]
    angle_deg: float
    bbox: tuple[int, int, int, int]
    reason: str | None = None
    feature_distance: float | None = None
    rotated_box: list[list[float]] | None = None


@dataclass
class FrameResult:
    objects: list[ObjectResult]
    roi: tuple[int, int, int, int]
    elapsed_ms: float
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def statuses(self):
        return list(dict.fromkeys(obj.status for obj in self.objects)) or [NO_OBJECT]

    def to_dict(self):
        return {**asdict(self), "statuses": self.statuses}


@dataclass
class DebugImages:
    mask: np.ndarray
    contours: list
    surfaces: dict
    preprocessed: dict


def extract_surface(frame, contour, settings):
    """Nắn mặt vật. Giữ ảnh để debug cả khi độ sáng hoặc độ phủ không đạt."""
    try:
        surface = rectify(frame, contour)
        return surface, verify_surface(surface, settings)
    except (ValueError, cv2.error):
        return None, "rectification_failed"


class Pipeline:
    """Giữ model và ảnh nền giữa các frame. LinePipeline chỉ thay bước phát hiện."""

    def __init__(self, settings, classifier):
        self.settings = settings
        self.classifier = classifier
        self.background = None
        if settings.background_image:
            self.background = read_image(Path(settings.background_image), cv2.IMREAD_COLOR)
        self.background_cache = {}

    def process(self, frame, debug=False):
        """Nhận BGR uint8, trả kết quả theo pixel ảnh gốc và ảnh debug nếu bật."""
        start = perf_counter()
        if (
            frame is None
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
            or not frame.size
        ):
            raise ValueError("Expected a nonempty uint8 BGR frame")
        frame_height, frame_width = frame.shape[:2]
        x, y, width, height = self.settings.roi
        # Làm tròn từng biên trước khi tính kích thước để không lệch một pixel.
        left = round(x * frame_width)
        top = round(y * frame_height)
        right = round((x + width) * frame_width)
        bottom = round((y + height) * frame_height)
        roi_width = right - left
        roi_height = bottom - top
        if min(roi_width, roi_height) < 5:
            raise ValueError("Workspace ROI is too small for this frame")
        roi = left, top, roi_width, roi_height
        candidates, images, mask_ready = self._detect(frame, roi, debug)
        return self._classify(frame, roi, candidates, images, start, mask_ready)

    def _detect(self, frame, roi, debug):
        rx, ry, rw, rh = roi
        crop = frame[ry : ry + rh, rx : rx + rw]
        scale = min(1, self.settings.segmentation_width / rw)
        sw, sh = max(1, round(rw * scale)), max(1, round(rh * scale))
        small = crop
        if scale < 1:
            small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
        background = None
        if self.background is not None:
            if self.background.shape != frame.shape:
                raise ValueError("Background and frame must have identical dimensions")
            if roi not in self.background_cache:
                ref = self.background[ry : ry + rh, rx : rx + rw]
                ref = cv2.resize(ref, (sw, sh), interpolation=cv2.INTER_AREA)
                self.background_cache[roi] = cv2.GaussianBlur(
                    cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0
                )
            background = self.background_cache[roi]
        mask = binary_mask(
            small, self.settings.polarity, background, self.settings.background_difference
        )
        images = None
        if debug:
            images = DebugImages(mask, [], {}, {})
        candidates = []
        mask_ready = perf_counter()
        contours = sorted(external_contours(mask), key=lambda c: cv2.boundingRect(c)[:2])
        for candidate in contours:
            # Bỏ nhiễu nhỏ hơn một pixel diện tích trên mask.
            if cv2.contourArea(candidate) < 1:
                continue
            # Đổi theo tâm pixel rồi cộng gốc ROI trước khi làm tròn.
            contour = np.rint((candidate + 0.5) * [rw / sw, rh / sh] - 0.5 + [rx, ry]).astype(np.int32)
            candidates.append((contour, *locate(contour)))
        return candidates, images, mask_ready

    def _classify(self, frame, roi, candidates, images, start, mask_ready):
        objects = []
        classification_ms = 0.0
        for index, (contour, rect, center, angle, bbox) in enumerate(candidates):
            reason = verify_contour(contour, rect, bbox, roi, self.settings)
            if reason is None:
                surface, reason = extract_surface(frame, contour, self.settings)
                if images is not None and surface is not None:
                    images.surfaces[index] = surface

            if reason is not None:
                objects.append(ObjectResult(INVALID_OBJECT, False, center, angle, bbox, reason))
                continue

            # UNKNOWN vẫn có hình học hợp lệ, nhưng không được gửi sang robot.
            classify_started = perf_counter()
            processed = preprocess(surface)
            hog = compute_hog(processed)
            status, reason, distance = self.classifier.classify(hog)
            classification_ms += (perf_counter() - classify_started) * 1000
            if images is not None:
                images.contours.append(contour)
                images.preprocessed[index] = processed
            corners = cv2.boxPoints(rect).tolist()
            objects.append(ObjectResult(status, True, center, angle, bbox, reason, distance, corners))
        finished = perf_counter()
        timings = {
            "roi_and_mask_ms": (mask_ready - start) * 1000,
            "detection_ms": (finished - mask_ready) * 1000 - classification_ms,
            "classification_ms": classification_ms,
        }
        return FrameResult(objects, roi, (finished - start) * 1000, timings), images
