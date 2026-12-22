"""Hiệu chuẩn nội tại HIK từ các ảnh lưới chấm trắng 4×5."""

from pathlib import Path
import csv
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "hik_5120"
SIZE = (5120, 3840)
# Keep direct script execution working from any directory.
if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(ROOT.parent))
from dot_grid import BOARD, detect


def collect():
    OUT.mkdir(exist_ok=True)
    paths = sorted((ROOT.parent / "data").glob("*.bmp"))
    views = []
    for path in paths:
        gray = cv.imread(str(path), 0)
        if gray is None or gray.shape[::-1] != SIZE:
            raise ValueError(path)
        try:
            views.append(detect(gray))
        except ValueError as err:
            raise ValueError(f"{path}: {err}") from err
    names = [path.name for path in paths]
    np.savez(OUT / "measurements.npz", pixels=views, names=names, board=BOARD)
    return np.array(views), names


def fit(views, flags=0):
    return cv.calibrateCameraExtended(
        [BOARD] * len(views), list(views), SIZE, None, None, flags=flags | cv.CALIB_USE_QR
    )


def group_views(views):
    """Gom các ảnh lệch trung bình dưới 1 pixel so với ảnh đầu nhóm."""
    groups = []
    for index, points in enumerate(views):
        for group in groups:
            first_view = views[group[0]]
            distances_px = np.linalg.norm(points - first_view, axis=1)
            if distances_px.mean() < 1:
                group.append(index)
                break
        else:
            groups.append([index])
    return groups


def residual(uv, K, d):
    ok, r, t = cv.solvePnP(BOARD, uv, K, d)
    if not ok:
        raise ValueError("pose fit failed")
    delta = cv.projectPoints(BOARD, r, t, K, d)[0][:, 0] - uv
    return np.sqrt(np.mean(np.sum(delta**2, axis=1)))


def select_model(views, models):
    """Lần lượt bỏ một tư thế để so sai số chiếu lại của các mô hình méo."""
    scores = []
    for label, flags in models:
        hold = []
        for index, validation_view in enumerate(views):
            training_views = np.delete(views, index, axis=0)
            _, camera_matrix, distortion, *_ = fit(training_views, flags)
            hold.append(residual(validation_view, camera_matrix, distortion))
        score = np.sqrt(np.mean(np.square(hold)))
        print(label, score)
        scores.append((score, label, flags, hold))
    return min(scores)


def run():
    views, names = collect()
    groups = group_views(views)
    unique = np.float32([views[g].mean(axis=0) for g in groups])
    if len(groups) < 5:
        raise ValueError("Insufficient distinct poses")
    print("images, poses:", len(views), len(groups))
    fixed = cv.CALIB_FIX_K3
    models = [
        ("no_distortion", fixed | cv.CALIB_FIX_K1 | cv.CALIB_FIX_K2 | cv.CALIB_ZERO_TANGENT_DIST),
        ("k1", fixed | cv.CALIB_FIX_K2),
        ("k1_k2", fixed),
        ("full", 0),
    ]
    score, label, flags, hold = select_model(unique, models)
    rms, K, d, rs, ts, std, _, errors = fit(unique, flags)
    print(label, rms, K, d)
    np.savez(
        OUT / "camera_matrix.npz",
        mtx=K,
        dist=d,
        image_size=SIZE,
        rms=rms,
        held_out_rms=score,
        model=label,
        flags=flags,
        std_intrinsics=std,
    )
    with (OUT / "errors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "pose", "rms_px", "held_out_pose_rms_px"])
        for j, g in enumerate(groups):
            for i in g:
                writer.writerow([names[i], j + 1, residual(views[i], K, d), hold[j]])
    # Refit XY in undistorted pixel coordinates, retaining K and full image dimensions.
    data = np.loadtxt(ROOT.parent / "calib_marked.csv", delimiter=",", skiprows=1)
    raw, xy = data[:, 1:3].copy(), data[:, 3:5].copy()

    def correct(p):
        return cv.undistortPoints(p[:, None], K, d, P=K)[:, 0]

    def project(p, h):
        return cv.perspectiveTransform(p[:, None], h)[:, 0]

    h0 = cv.findHomography(raw, xy, 0)[0]
    h1 = cv.findHomography(correct(raw), xy, 0)[0]
    np.save(OUT / "table_undistorted_candidate.npy", h1)
    point = project(np.float64([[625.04, -367.58]]), np.linalg.inv(h0))
    print("comparison", point, project(correct(point), h1))
    for p, h in [(raw, h0), (correct(raw), h1)]:
        print("table RMS mm", np.sqrt(np.mean(np.sum((project(p, h) - xy) ** 2, axis=1))))
    img = cv.imread(str(ROOT.parent / "data" / names[0]))
    cv.imwrite(str(OUT / "undistorted.jpg"), cv.undistort(img, K, d, None, K))


if __name__ == "__main__":
    run()
