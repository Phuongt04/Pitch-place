"""Kiểm định phép đổi pixel sang mm trên mặt phẳng cho CLI offline."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def _points(values):
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite pairs of coordinates")
    return points


def _project(points, matrix):
    # Mỗi điểm là một hàng nên nhân H chuyển vị rồi chia cho thành phần w.
    homogeneous = np.c_[points, np.ones(len(points))] @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        projected = homogeneous[:, :2] / homogeneous[:, 2:]
    if not np.isfinite(projected).all():
        raise ValueError("Nonfinite mapped coordinate")
    return projected


def fit_homography(pixels, xy):
    """Fit H thuận từ pixel sang mm bằng tất cả các cặp điểm."""
    matrix, _ = cv2.findHomography(pixels, xy, method=0)
    if matrix is None or not np.isfinite(matrix).all():
        raise ValueError("Cannot fit homography")
    return matrix


def load_mapping(path, data, pixels, xy):
    """Kiểm tra ma trận lưu sẵn với phép fit lại trên đúng các cặp pixel và mm."""
    fitted = fit_homography(pixels, xy)
    matrix = fitted
    if "matrix_file" in data:
        matrix = np.load(path.parent / data["matrix_file"], allow_pickle=False)
    if (
        matrix.shape != (3, 3)
        or not np.issubdtype(matrix.dtype, np.floating)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Invalid homography matrix")
    matrix_scale = np.max(np.abs(matrix))
    if matrix_scale == 0:
        raise ValueError("Invalid homography matrix")
    matrix = matrix.astype(np.float64) / matrix_scale
    if np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Invalid homography matrix")
    denominators = np.c_[pixels, np.ones(len(pixels))] @ matrix[2]
    if not (np.all(denominators > 0) or np.all(denominators < 0)):
        raise ValueError("Homography crosses infinity in the calibrated region")
    projected = _project(pixels, matrix)
    if not np.allclose(projected, _project(pixels, fitted), atol=1e-4, rtol=0):
        raise ValueError("Homography does not match ordered pixel-to-mm pairs")
    return matrix


@dataclass
class Calibration:
    resolution: tuple[int, int]
    robot_frame: str
    tool: str
    plane: str
    plane_z_mm: float
    pixels: np.ndarray
    matrix: np.ndarray
    validation: dict
    max_error_mm: float

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        resolution = tuple(data["resolution"])
        if len(resolution) != 2 or any(type(n) is not int or n < 2 for n in resolution):
            raise ValueError("resolution must contain image width and height")
        frame = data["robot_frame"]
        tool = data["tool"]
        plane = data["plane"]
        if (
            not isinstance(frame, str)
            or not frame.strip()
            or not isinstance(tool, str)
            or not tool.strip()
        ):
            raise ValueError("Explicit robot frame and tool identifiers are required")
        if plane not in ("table", "box_top_50mm"):
            raise ValueError("plane must be table or box_top_50mm")
        z, limit = float(data["plane_z_mm"]), float(data["max_error_mm"])
        if not np.isfinite([z, limit]).all() or limit <= 0:
            raise ValueError("Invalid plane Z or error tolerance")
        pixels = _points(data["pixels"])
        xy = _points(data["robot_xy_mm"])
        if len(pixels) < 4 or pixels.shape != xy.shape:
            raise ValueError("At least four paired points are required")
        if np.any(pixels < 0) or np.any(pixels >= resolution):
            raise ValueError("Calibration pixels lie outside the image")
        for corners in (pixels, xy):
            polygon = corners[:4].astype(np.float32)
            if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) <= 0:
                raise ValueError("Corners must follow the perimeter in paired order")
            if any(cv2.pointPolygonTest(polygon, tuple(pt), False) < 0 for pt in corners[4:]):
                raise ValueError("Extra points must lie within the first four corners")
        matrix = load_mapping(path, data, pixels, xy)
        calibration = cls(resolution, frame, tool, plane, z, pixels[:4], matrix, {}, limit)
        calibration.validation = calibration.validate_points(data["validation"], pixels)
        return calibration

    def validate_points(self, checks, pixels):
        """Đo sai số mm tại các điểm không tham gia fit."""
        if len(checks) < 1:
            raise ValueError("Independent validation measurements required")
        rows = []
        for check in checks:
            pixel = _points([check["pixel"]])[0]
            if np.any(np.linalg.norm(pixels - pixel, axis=1) < 1):
                raise ValueError("Validation pixels must differ from fit points")
            measured = _points([check["robot_xy_mm"]])[0]
            error = np.asarray(self.map_pixel(pixel)) - measured
            rows.append(
                {
                    "pixel": pixel.tolist(),
                    "error_x_mm": float(error[0]),
                    "error_y_mm": float(error[1]),
                    "error_mm": float(np.linalg.norm(error)),
                }
            )
        errors = np.array([row["error_mm"] for row in rows])
        return {
            "points": rows,
            "mean_mm": float(errors.mean()),
            "rmse_mm": float(np.sqrt(np.mean(errors**2))),
            "max_mm": float(errors.max()),
            "within_tolerance": bool(errors.max() <= self.max_error_mm),
        }

    def save_matrix(self, path: Path):
        with path.open("xb") as output:
            np.save(output, self.matrix)

    def map_pixel(self, pixel):
        point = _points([pixel])
        if cv2.pointPolygonTest(self.pixels.astype(np.float32), tuple(point[0]), False) < 0:
            raise ValueError("Pixel outside calibrated polygon")
        return _project(point, self.matrix)[0].tolist()

    def dry_run(self, result, shape):
        if tuple(shape[1::-1]) != self.resolution:
            raise ValueError("Frame resolution differs from calibration")
        if self.plane != "box_top_50mm":
            raise ValueError("Box top mapping requires calibration on the 50 mm plane")
        if not self.validation["within_tolerance"]:
            raise ValueError("Independent validation exceeds error tolerance")
        points, rejected = [], []
        for index, obj in enumerate(result.objects, 1):
            if not obj.geometry_valid or obj.status not in ("X", "O", "BLANK"):
                continue
            try:
                xy = self.map_pixel(obj.center)
            except ValueError as error:
                rejected.append({"id": index, "reason": str(error)})
                continue
            points.append(
                {"id": index, "class": obj.status, "xy_mm": xy, "top_plane_z_mm": self.plane_z_mm}
            )
        return {
            "robot_frame": self.robot_frame,
            "tool": self.tool,
            "calibration": "validated",
            "communication": "offline",
            "candidates": points,
            "rejected": rejected,
        }
