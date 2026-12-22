"""Xem tâm X/O và gửi một mẫu XYZR cho màn hình ControlStudio."""

import argparse
from pathlib import Path
import socket

import cv2
import numpy as np

from camera import open_camera
from classification import Classifier
from config import DEFAULT_MODEL, Settings
from coordinate_transform import FRAME_SIZE, CALIBRATION_HULL, TOP_Z_MM, pixel_to_robot
from inference import Pipeline
from robot_tcp import serve_test

# TOOL_1 calibration surface, assuming positive Z points up. Display only.
ROLL_DEG = -3.1


def candidates(objects):
    # Allow 0.01 px for centers rounded to two decimal places at the boundary.
    corners = CALIBRATION_HULL
    for obj in objects:
        if not obj.geometry_valid or obj.status not in ("X", "O"):
            continue
        uv = tuple(map(float, obj.center))
        if not np.isfinite(uv).all():
            continue
        distance_px = cv2.pointPolygonTest(corners, uv, True)
        if distance_px >= -0.01:
            x, y = pixel_to_robot(*uv)
            payload = f"{x:.2f},{y:.2f},{TOP_Z_MM:.2f},{ROLL_DEG:.2f}"
            yield obj.status, uv, payload.encode("ascii")


def preview(args):
    settings = Settings.load(args.config)
    pipeline = Pipeline(settings, Classifier(DEFAULT_MODEL, settings))
    index = misses = 0
    with open_camera("hikrobot", args.camera, args.sdk_path) as read:
        while True:
            frame = read()
            if frame is None or not frame.size:
                misses += 1
                if misses >= 5:
                    raise OSError("Camera returned no image")
                continue
            misses = 0
            h, w = frame.shape[:2]
            if (w, h) != FRAME_SIZE:
                raise ValueError("Expected full 5120x3840 frame from calibrated camera.")
            result, _ = pipeline.process(frame)
            items = sorted(candidates(result.objects), key=lambda item: item[1])
            scale = min(1200 / w, 800 / h)
            view = cv2.resize(frame, None, fx=scale, fy=scale)
            if view.ndim == 2:
                view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
            cv2.polylines(view, [(CALIBRATION_HULL * scale).astype(np.int32)], True, (255, 200, 0), 2)
            label = f"No valid X/O inside calibration area | Top Z {TOP_Z_MM:.2f} mm"
            if items:
                status, uv, payload = items[index % len(items)]
                cv2.circle(view, tuple(np.rint(np.array(uv) * scale).astype(int)), 16, (0, 255, 0), 3)
                label = f"{status}  {payload.decode()}  (H16 top plane)"
            cv2.rectangle(view, (0, 0), (view.shape[1], 42), (0, 0, 0), -1)
            cv2.putText(view, label, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Display only | N: next | Space: freeze for TCP | Q: quit", view)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")):
                return None
            if key == ord("n"):
                index += 1
            if key == 32 and items:
                return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="10.11.132.21")
    parser.add_argument("--port", type=int, default=5002)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--sdk-path", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("hik_workspace.json"))
    try:
        args = parser.parse_args()
        sample = preview(args)
    finally:
        cv2.destroyAllWindows()
    if sample:
        with socket.create_server((args.host, args.port)) as listener:
            print("Display only:", sample.decode(), "Listening on", listener.getsockname(), flush=True)
            serve_test(listener, 15, sample)
