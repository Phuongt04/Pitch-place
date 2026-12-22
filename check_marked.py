"""Offline correspondence check for the marked 5120x3840 frame."""

from pathlib import Path
import sys
import cv2
import numpy as np
from calibration import fit_homography

ids = [1, 4, 6, 8, 10, 14, 16, 17, 20]
xy = np.array(
    [
        [673.8, -240.0],
        [674.2, -442.6],
        [638.6, -275.7],
        [639.1, -408.0],
        [605.6, -308.8],
        [572.7, -275.4],
        [573.4, -409.6],
        [540.1, -242.5],
        [541.1, -443.2],
    ]
)


def centers(image):
    green = image[:, :, 1]
    contours, _ = cv2.findContours((green > 85).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    points = []
    for contour in contours:
        if not 85000 < cv2.contourArea(contour) < 120000:
            continue
        if max(cv2.boundingRect(contour)[2:]) > 390:
            continue
        c = contour.reshape(-1, 2)
        for _ in range(4):
            center, axes, _ = cv2.fitEllipse(c)
            radius_px = np.linalg.norm(c - center, axis=1)
            c = c[np.abs(radius_px - 182) < 7]
        points.append(center)
    if len(points) != 20:
        raise ValueError(f"Detected {len(points)} circles, expected 20")
    rows = np.array(sorted(points, key=lambda p: p[1])).reshape(5, 4, 2)
    return np.array([sorted(row, key=lambda p: -p[0]) for row in rows]).reshape(-1, 2)


def check(uv):
    h = fit_homography(uv, xy)
    pred = cv2.perspectiveTransform(uv[:, None], h)[:, 0]
    errors = np.linalg.norm(pred - xy, axis=1)
    print(np.round(np.column_stack((ids, uv, xy, pred, errors)), 3))
    print("RMSE", np.sqrt(np.mean(errors**2)), "max", max(errors))
    return h


if __name__ == "__main__":
    image = cv2.imread(sys.argv[1])
    if image is None or image.shape[:2] != (3840, 5120):
        raise ValueError("Expected original 5120x3840 image")
    points = centers(image)
    print(points.round(2))
    check(points[np.array(ids) - 1])
    print("Alternate staggered rows")
    uv = points[[0, 3, 4, 6, 9, 12, 14, 16, 19]]
    h = check(uv)
    print(h)
    np.save("homography_marked_candidate.npy", h)
    pred = cv2.perspectiveTransform(uv[:, None], h)[:, 0]
    error_mm = np.linalg.norm(pred - xy, axis=1)
    measurements = np.column_stack((ids, uv, xy, pred, error_mm))
    np.savetxt(
        "calib_marked.csv",
        measurements,
        delimiter=",",
        header="id,u,v,x_mm,y_mm,fit_x_mm,fit_y_mm,error_mm",
        comments="",
        fmt=["%02d"] + ["%.6f"] * 7,
    )
    assert np.allclose(np.load("homography_marked_candidate.npy"), h)
