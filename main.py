"""CLI xử lý ảnh hoặc camera, chỉ xuất kết quả cục bộ.

Luồng CLI: Settings + Calibration tùy chọn → Classifier → Pipeline.process.
Pipeline tìm tâm/góc ảnh, kiểm hình học, nắn mặt, tính HOG và phân loại.
_report chỉ đổi pixel sang mm khi dry-run. Context open_camera đóng camera.

Luồng robot riêng: BasicDemo → CameraWorker → nearest_target → pipe → robot_sender.
GUI sửa méo tâm bằng K trước H16. Sender dùng Roll cố định, không dùng góc ảnh.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from calibration import Calibration
from camera import open_camera
from classification import Classifier
from config import DEFAULT_MODEL, IMAGE_EXTENSIONS, Settings
from inference import Pipeline
from preprocessing import read_image
from visualization import draw, save_debug, show


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int)
    source.add_argument("--image-dir", type=Path)
    parser.add_argument("--camera-only", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--benchmark", type=int, metavar="REPEATS")
    parser.add_argument("--backend", choices=("webcam", "hikrobot"))
    parser.add_argument("--sdk-path", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--save-debug", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, help="Stop after this many camera frames")
    args = parser.parse_args()
    if args.sdk_path and args.backend == "webcam":
        parser.error("--sdk-path applies to Hikrobot, not webcam")
    if not args.backend:
        args.backend = "hikrobot" if args.sdk_path else "webcam"
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be nonnegative")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")

    if (args.dry_run or args.calibration_test) and not args.calibration:
        parser.error("--calibration is required")
    if args.camera_only and (args.image or args.image_dir or args.dry_run or args.save_debug):
        parser.error("--camera-only requires a camera source")
    if args.benchmark is not None and (
        args.benchmark < 1
        or args.camera is not None
        or args.camera_only
        or args.debug
        or args.save_debug
        or args.backend == "hikrobot"
        or args.sdk_path
    ):
        parser.error("--benchmark requires offline input and positive repeats without debug")
    if not any(
        (args.image, args.image_dir, args.camera is not None, args.camera_only, args.calibration_test)
    ):
        if args.backend == "hikrobot" or args.sdk_path:
            args.camera = 0
        else:
            args.image = DEFAULT_MODEL.parent / "1.bmp"
    if args.headless and args.save_debug and args.camera is not None and args.frames is None:
        parser.error("Headless camera snapshots require --frames to bound output")
    if args.image_dir or args.benchmark is not None or args.calibration_test:
        args.headless = True
    return parser, args


def main():
    """Nạp tài nguyên một lần rồi chọn nguồn ảnh theo tham số CLI."""
    parser, args = parse_arguments()
    try:
        calibration = None
        if args.calibration:
            calibration = Calibration.load(args.calibration)
        if args.calibration_test:
            print(json.dumps(calibration.validation, indent=2))
            if calibration.validation["within_tolerance"]:
                return 0
            return 1
        pipeline = None
        if not args.camera_only:
            settings = Settings.load(args.config)
            classifier = Classifier(args.model, settings, args.reference_dir)
            pipeline = Pipeline(settings, classifier)
        if args.image or args.image_dir:
            _run_offline(args, pipeline, calibration)
        else:
            with open_camera(args.backend, args.camera or 0, args.sdk_path) as read:
                _run_camera(args, pipeline, read, calibration)
    except (OSError, TypeError, KeyError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")
    except KeyboardInterrupt:
        return
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


def _snapshot_path(directory):
    return directory / datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _report(args, result, frame, calibration, acquisition_ms, started):
    report = result.to_dict()
    report["acquisition_ms"] = acquisition_ms
    report["mode"] = "dry-run" if args.dry_run else "vision"
    report["communication"] = "offline"
    mapping_started = perf_counter()
    if args.dry_run:
        report["dry_run"] = calibration.dry_run(result, frame.shape)
        report["mapping_ms"] = (perf_counter() - mapping_started) * 1000
    report["read_to_output_ms"] = (perf_counter() - started) * 1000
    return report


def benchmark_frame(args, pipeline, frame, calibration, metrics):
    """Đo ảnh đã nạp sau một lượt làm nóng, không tính thời gian đọc đĩa."""
    pipeline.process(frame)
    for _ in range(args.benchmark):
        started = perf_counter()
        result, _ = pipeline.process(frame)
        report = _report(args, result, frame, calibration, 0.0, started)
        sample = {"vision_ms": result.elapsed_ms, **result.timings_ms}
        sample["loaded_frame_to_report_ms"] = report["read_to_output_ms"]
        if args.dry_run:
            sample["mapping_ms"] = report["mapping_ms"]
        for name, value in sample.items():
            metrics.setdefault(name, []).append(value)


def _run_offline(args, pipeline, calibration):
    if args.image:
        paths = [args.image]
    else:
        paths = []
        for path in args.image_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(path)
        paths.sort()
    if not paths:
        raise ValueError("No supported images found")
    metrics = {}
    for path in paths:
        started = perf_counter()
        frame = read_image(path, cv2.IMREAD_COLOR)
        if args.benchmark is not None:
            benchmark_frame(args, pipeline, frame, calibration, metrics)
            continue
        acquisition_ms = (perf_counter() - started) * 1000
        result, images = pipeline.process(frame, args.debug or bool(args.save_debug))
        report = _report(args, result, frame, calibration, acquisition_ms, started)
        print(json.dumps({"image": str(path), **report}))
        if not args.headless or args.save_debug:
            annotated = draw(frame, result, report=report)
            if args.save_debug:
                save_debug(_snapshot_path(args.save_debug), frame, annotated, result, images, report)
            if not args.headless:
                show(frame, annotated, images)
                cv2.waitKey(0)
    if metrics:
        summary = {}
        for name, values in metrics.items():
            summary[name] = {
                "n": len(values),
                "mean": float(np.mean(values)),
                "p95": float(np.percentile(values, 95)),
                "p99": float(np.percentile(values, 99)),
                "max": max(values),
            }
        print(json.dumps(summary, indent=2))


def window_closed(key):
    """Dừng khi nhấn Esc, Q hoặc đóng cửa sổ kết quả."""
    return (
        key in (27, ord("q"), ord("Q"))
        or cv2.getWindowProperty("Classification Result", cv2.WND_PROP_VISIBLE) < 1
    )


def _run_camera(args, pipeline, read, calibration):
    count = misses = 0
    while args.frames is None or count < args.frames:
        start = perf_counter()
        frame = read()
        if frame is None or not frame.size:
            misses += 1
            if misses >= 5:
                raise OSError("Camera returned five consecutive empty frames")
            if not args.headless and cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            continue
        misses = 0
        acquisition_ms = (perf_counter() - start) * 1000
        if args.camera_only:
            count += 1
            if args.headless:
                print(json.dumps({"shape": frame.shape, "acquisition_ms": acquisition_ms}))
            else:
                show(frame, frame, None)
                if window_closed(cv2.waitKey(1) & 0xFF):
                    break
            continue
        result, images = pipeline.process(frame, args.debug or bool(args.save_debug))
        report = _report(args, result, frame, calibration, acquisition_ms, start)
        count += 1
        report["loop_fps"] = 1 / max(perf_counter() - start, 1e-9)
        if args.headless:
            if args.save_debug:
                save_debug(
                    _snapshot_path(args.save_debug),
                    frame,
                    draw(frame, result, report=report),
                    result,
                    images,
                    report,
                )
            print(
                json.dumps({**report, "capture_to_result_ms": report["read_to_output_ms"]}), flush=True
            )
            continue
        annotated = draw(frame, result, report["read_to_output_ms"], report)
        show(frame, annotated, images if args.debug else None)
        key = cv2.waitKey(1) & 0xFF
        if window_closed(key):
            break
        if key in (ord("s"), ord("S")) and args.save_debug:
            directory = _snapshot_path(args.save_debug)
            save_debug(directory, frame, annotated, result, images, report)
            print(f"Saved {directory}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
