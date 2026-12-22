import json

import cv2
import numpy as np

from classification import INVALID_OBJECT, NO_OBJECT, UNKNOWN


def draw(frame, result, capture_to_result_ms=None, report=None, *, show_roi=True, display_width=None):
    scale = display_width / frame.shape[1] if display_width else 1
    if display_width:
        annotated = cv2.resize(frame, (display_width, round(frame.shape[0] * scale)),
                               interpolation=cv2.INTER_LINEAR)
    else:
        annotated = frame.copy()
    if show_roi:
        rx, ry, rw, rh = (round(v * scale) for v in result.roi)
        cv2.rectangle(annotated, (rx, ry), (rx + rw - 1, ry + rh - 1), (255, 180, 50), 2)
    timing = f"Vision {result.elapsed_ms:.1f} ms"
    if capture_to_result_ms is not None:
        timing += f" | Read to result {capture_to_result_ms:.1f} ms"
    cv2.putText(
        annotated,
        timing + " | " + ", ".join(result.statuses),
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 220),
        2,
        cv2.LINE_AA,
    )
    mapped = {}
    if report:
        dry = report.get("dry_run", {})
        mapped = {row["id"]: row["xy_mm"] for row in dry.get("candidates", [])}
        status = f"{report['mode']} | calibration {dry.get('calibration', 'unused')} | TCP offline"
        if "loop_fps" in report:
            status += f" | {report['loop_fps']:.1f} read/process FPS"
        cv2.putText(
            annotated, status, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 220), 2, cv2.LINE_AA
        )
    for index, obj in enumerate(result.objects, 1):
        x, y, w, h = (round(v * scale) for v in obj.bbox)
        cx, cy = map(round, obj.center)
        color = {INVALID_OBJECT: (70, 70, 255), UNKNOWN: (0, 190, 255)}.get(obj.status, (60, 240, 80))
        thickness = max(2, round(annotated.shape[1] / 1000))
        if obj.rotated_box is not None:
            polygon = np.rint(np.asarray(obj.rotated_box) * scale).astype(np.int32)
            cv2.polylines(annotated, [polygon], True, color, thickness, cv2.LINE_AA)
        else:
            cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.drawMarker(
            annotated, tuple(round(v * scale) for v in obj.center), color,
            cv2.MARKER_CROSS, thickness * 10, thickness, cv2.LINE_AA
        )
        validity = "VALID" if obj.geometry_valid else "INVALID"
        caption = f"#{index} {obj.status} {validity} ({cx},{cy}) {obj.angle_deg:.1f} deg"
        if obj.reason:
            caption += f" {obj.reason}"
        if obj.feature_distance is not None:
            caption += f" d={obj.feature_distance:.3f}"
        if index in mapped:
            robot_x, robot_y = mapped[index]
            caption += f" XY=({robot_x:.2f},{robot_y:.2f}) mm"
        origin = x, max(19, y - 6)
        cv2.putText(annotated, caption, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(annotated, caption, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return annotated


def contour_view(frame, debug):
    canvas = np.zeros_like(frame)
    cv2.drawContours(canvas, debug.contours, -1, (50, 240, 100), 3)
    return canvas


def _gallery(images, size):
    if not images:
        return np.zeros((size, size, 3), dtype=np.uint8)
    tiles = []
    for index, image in images.items():
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        tile = cv2.resize(image[:, :, :3], (size, size))
        cv2.putText(tile, str(index), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(tile)
    columns = min(6, len(tiles))
    # Bổ sung ô trống để mọi hàng có cùng chiều rộng.
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = []
    for start in range(0, len(tiles), columns):
        rows.append(np.hstack(tiles[start : start + columns]))
    return np.vstack(rows)


def show(frame, annotated, debug):
    cv2.namedWindow("Classification Result", cv2.WINDOW_NORMAL)
    cv2.imshow("Classification Result", annotated)
    if debug is not None:
        cv2.namedWindow("Original Frame", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Binary Mask", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Valid Contours", cv2.WINDOW_NORMAL)
        cv2.imshow("Original Frame", frame)
        cv2.imshow("Binary Mask", debug.mask)
        cv2.imshow("Valid Contours", contour_view(frame, debug))
        cv2.imshow("Rectified Surface", _gallery(debug.surfaces, 160))
        cv2.imshow("Preprocessed before HOG", _gallery(debug.preprocessed, 96))


def save_debug(directory, frame, annotated, result, debug, report=None):
    directory.mkdir(parents=True, exist_ok=False)
    images = {
        "original": frame,
        "result": annotated,
        "mask": debug.mask,
        "valid_contours": contour_view(frame, debug),
    }
    for index, surface in debug.surfaces.items():
        images[f"surface_{index}"] = surface
    for index, image in debug.preprocessed.items():
        images[f"preprocessed_{index}"] = image
    for name, img in images.items():
        ok, encoded = cv2.imencode(".png", img)
        if not ok:
            raise OSError(f"Could not write {name}")
        (directory / f"{name}.png").write_bytes(encoded.tobytes())
    if report is None:
        report = result.to_dict()
    prediction = json.dumps(report, indent=2)
    (directory / "prediction.json").write_text(prediction, encoding="utf-8")
