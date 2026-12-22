from pathlib import Path

import cv2
import numpy as np

FRAME_SIZE = (5120, 3840)
OBJECT_HEIGHT_MM = 50.0
PROFILE = Path(__file__).resolve().parent / "Calibration" / "fit16_20261216" / "fit16_unvalidated.npz"

# Registered raw pixels, intrinsics and corrected-plane H belong to the same session.
with np.load(PROFILE, allow_pickle=False) as params:
    if tuple(params["image_size"]) != FRAME_SIZE or str(params["tool"]) != "TOOL_1":
        raise ValueError("Incompatible HIK frame or tool")
    K, DIST, H_UNDISTORTED = params["mtx"], params["dist"], params["H"]
    TOP_Z_MM = float(params["z_mm"])
    fit = ~params["check"]
    point_ids = np.flatnonzero(fit) + 1
    camera_points = params["uv"][fit].astype(np.float64)
    robot_points = params["xy"][fit]
if len(point_ids) != 16 or not np.isfinite(robot_points).all() or TOP_Z_MM != -164.5:
    raise ValueError("Unexpected fit16 measurements or plane Z")

# The ROI test and the GUI overlay both operate on uncorrected image pixels.
CALIBRATION_HULL = cv2.convexHull(camera_points.astype(np.float32))[:, 0]
_corrected = cv2.undistortPoints(camera_points[:, None], K, DIST, P=K)
_projected = cv2.perspectiveTransform(_corrected, H_UNDISTORTED)[:, 0]
if not np.isfinite(_projected).all() or np.max(np.linalg.norm(_projected - robot_points, axis=1)) > 2:
    raise ValueError("Check intrinsic calibration and matching table homography")


def pixel_to_robot(u: float, v: float) -> tuple[float, float]:
    """Đổi tâm pixel raw sang XY robot (mm) trên mặt phẳng TOOL_1."""
    point = np.array([[[u, v]]], dtype=np.float64)
    # P=K giữ đơn vị pixel sau sửa méo. H16 ánh xạ pixel đã sửa sang mm.
    point = cv2.undistortPoints(point, K, DIST, P=K)
    result = cv2.perspectiveTransform(point, H_UNDISTORTED)
    x, y = result[0, 0]
    return float(x), float(y)


def apply_height_offset(surface_z_mm: float) -> float:
    """Tính Z mặt trên của vật từ Z mặt đặt, với trục +Z hướng lên."""
    return surface_z_mm + OBJECT_HEIGHT_MM


if __name__ == "__main__":
    print("TOOL_1 | 16-point top plane Z=-164.5 mm | homography after undistortPoints (P=K):")
    print(H_UNDISTORTED)

    predictions = []
    for u, v in camera_points:
        predictions.append(pixel_to_robot(u, v))
    predicted = np.array(predictions)
    errors = np.linalg.norm(predicted - robot_points, axis=1)
    for i, error in zip(point_ids, errors):
        print(f"P{i:02d}: {error:.4f} mm")
    print(f"Fit RMSE: {np.sqrt(np.mean(errors**2)):.4f} mm")
    print(f"Max: {errors.max():.4f} mm")
