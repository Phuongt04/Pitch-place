from weakref import finalize
import cv2
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from time import perf_counter
from inference import DebugImages, Pipeline
from DemoTemplate import fast_roi
from shape_matching.python_test.match_pair_c import Library, ShapeModel


import json
import subprocess
import sys
from types import SimpleNamespace


def _serve():
    engine = LinePipeline(None, None)
    while data := sys.stdin.buffer.read(800 * 600):
        search = np.frombuffer(data, np.uint8).reshape(600, 800)
        poses = engine.model.find(search, threshold=85, pad=64)
        results = []
        for pose in poses:
            results.append(
                dict(
                    x=pose.x,
                    y=pose.y,
                    angle=pose.angle,
                    scale=pose.scale,
                    width=pose.width,
                    height=pose.height,
                )
            )
        print(json.dumps(results), flush=True)


def _stop(child, prep):
    if prep is not None:
        prep.pool.shutdown(wait=True)
    child.stdin.close()
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    child.stdout.close()


class CompactPrep:
    """One instance per sequential camera pipeline, with disjoint output slices."""
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="roi")
        self.small = np.empty((360, 600, 3), np.uint8)
        self.gray = np.zeros((600, 800), np.uint8)
        self.search = np.empty_like(self.gray)
        self.outputs = np.split(self.small, 8)

    def _strip(self, crop, index):
        # 288 rows map to exactly 45 rows. No INTER_AREA footprint crosses a seam.
        y = index * 288
        cv2.resize(crop[y:y+288], (600, 45), dst=self.outputs[index], interpolation=cv2.INTER_AREA)

    def resize(self, crop):
        jobs = [self.pool.submit(self._strip, crop, i) for i in range(8)]
        for job in jobs:
            job.result()
        return self.small


def prepare_gray(frame, compact=False, prep=None):
    """Skip only the known zero padding, keeping the full-frame sampling grid."""
    if compact and frame.shape[:2] == fast_roi.FULL[1::-1]:
        w, h, x, y = fast_roi.COMPACT
        # 5120/800 = 3840/600 = 32/5. Every boundary must land on a whole pixel.
        if all(v % 32 == 0 for v in (w, h, x, y)):
            sw, sh, left, top = (v // 32 * 5 for v in (w, h, x, y))
            crop = frame[y:y+h, x:x+w]
            if prep is not None and (sw, sh) == (600, 360):
                small = prep.resize(crop)
                gray = prep.gray
            else:
                small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
                gray = np.zeros((600, 800), np.uint8)
            cv2.cvtColor(small, cv2.COLOR_BGR2GRAY, dst=gray[top:top+sh, left:left+sw])
            return gray
    small = cv2.resize(frame, (800, 600), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class LinePipeline(Pipeline):
    def __init__(self, settings, classifier, *, isolated=False, compact=False):
        self.settings = settings
        self.compact = compact
        self.classifier = classifier
        self.child = None
        self.prep = None
        if isolated:
            # Spawn directly so the matcher never imports Qt or the camera SDK.
            self.child = subprocess.Popen(
                [sys.executable, __file__, "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if compact:
                self.prep = CompactPrep()
            self.close = finalize(self, _stop, self.child, self.prep)
            return
        self.model = ShapeModel(Library(), gray=True, weak_threshold=15, strong_threshold=30)
        self.close = finalize(self, self.model.close)
        # Outer dimensions in the 800 x 600 search image. No printed marks.
        for name, w, h in (("short", 238, 200), ("long", 288, 166)):
            template = np.full((h + 80, w + 80), 60, np.uint8)
            template[40 : 40 + h, 40 : 40 + w] = 160
            self.model.train(
                name,
                template,
                roi=(32, 32, w + 16, h + 16),
                angle_range=(0, 180),
                angle_step=4,
                num_features=96,
                scale_range=(0.45, 1.20),
                scale_step=0.05,
            )

    def find_poses(self, search):
        """Gửi ảnh xám 800×600 cho tiến trình con hoặc tìm trực tiếp khi c         hạy offline."""
        if self.child is None:
            return self.model.find(search, threshold=85, pad=64)

        self.child.stdin.write(memoryview(np.ascontiguousarray(search)).cast("B"))
        self.child.stdin.flush()
        reply = self.child.stdout.readline()
        if not reply:
            raise RuntimeError("Line2Dup worker stopped")
        return json.loads(reply, object_hook=lambda values: SimpleNamespace(**values))

    def _detect(self, frame, roi, debug):
        h, w = frame.shape[:2]
        if w * 3 != h * 4:
            raise ValueError("Line2Dup templates require a 4:3 frame")
        scale = w / 800
        gray = prepare_gray(frame, self.compact, self.prep)
        ready = perf_counter()
        search = cv2.convertScaleAbs(gray, dst=self.prep.search if self.prep else None, alpha=2)
        poses = self.find_poses(search)

        mask = None
        if debug:
            mask = np.zeros_like(gray)
        candidates = []
        for pose in poses:
            center_x = (pose.x + 0.5) * scale - 0.5
            center_y = (pose.y + 0.5) * scale - 0.5
            center = (center_x, center_y)
            # DLL trả kích thước chưa scale. Bỏ lề 8 px mỗi bên, đổi góc sang chiều kim đồng hồ.
            size = ((pose.width - 16) * pose.scale * scale, (pose.height - 16) * pose.scale * scale)
            angle = (90 - pose.angle) % 180 - 90
            rect = center, size, angle
            contour = np.rint(cv2.boxPoints(rect)).astype(np.int32).reshape(4, 1, 2)
            candidates.append((contour, rect, center, angle, cv2.boundingRect(contour)))
            if debug:
                cv2.fillConvexPoly(mask, np.rint(contour / scale).astype(np.int32), 255)
        images = None
        if debug:
            images = DebugImages(mask, [], {}, {})
        return candidates, images, ready


def measure_files(engine, paths):
    from preprocessing import read_image
    from DemoTemplate.inspection import display_result, nearest_target, TOP_Z_MM
    from robot_sender import pack_reply

    if not paths:
        raise SystemExit("No Image*.bmp files found")
    engine.process(read_image(paths[0], cv2.IMREAD_COLOR))  # Warm up the worker.
    print("Time (ms): file | status | read | prep | detect+verify | HOG+SVM | XY | pack | processing | total")
    rows = []
    for path in paths:
        start = perf_counter()
        frame = read_image(path, cv2.IMREAD_COLOR)
        loaded = perf_counter()
        result, _ = engine.process(frame)
        detected = perf_counter()
        target = nearest_target(display_result(result).objects, frame.shape[1::-1])
        located = perf_counter()
        data = {"status": "empty"}
        if target:
            _, code, x, y, _ = target
            data = dict(status="ok", id=code, x=float(x), y=float(y), z=float(TOP_Z_MM))
        pack_reply(data)
        end = perf_counter()
        t = result.timings_ms
        row = [(loaded - start) * 1000, t["roi_and_mask_ms"], t["detection_ms"],
               t["classification_ms"], (located - detected) * 1000, (end - located) * 1000,
               (end - loaded) * 1000, (end - start) * 1000]
        rows.append(row)
        print(path.name, result.statuses, *[f"{v:.3f}" for v in row], sep=" | ")
    print("Mean", "-", *[f"{v:.3f}" for v in np.mean(rows, axis=0)], sep=" | ")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _serve()
        sys.exit()
    from classification import Classifier
    from config import DEFAULT_MODEL, ROOT, Settings
    from preprocessing import read_image
    from pathlib import Path

    settings = Settings.load(ROOT / "hik_workspace.json")
    classifier = Classifier(DEFAULT_MODEL, settings)
    if sys.argv[1:2] == ["--timing"]:
        paths = list(map(Path, sys.argv[2:])) or sorted(ROOT.glob("Image*.bmp"))
        engine = LinePipeline(settings, classifier, isolated=True)
        try:
            measure_files(engine, paths)
        finally:
            engine.close()
        sys.exit()
    baseline = Pipeline(settings, classifier)
    hybrid = LinePipeline(settings, classifier)
    output = ROOT / "shape_matching" / "comparison"
    output.mkdir(exist_ok=True)
    for path in list(map(Path, sys.argv[1:])) or sorted(ROOT.glob("Image*.bmp")):
        frame = read_image(path, cv2.IMREAD_COLOR)
        previews = []
        for name, engine in (("Contour", baseline), ("Line2Dup", hybrid)):
            result, _ = engine.process(frame)
            print(path.name, name, result.statuses, round(result.elapsed_ms, 1), "ms")
            view = cv2.resize(frame, (800, 600), interpolation=cv2.INTER_AREA)
            ratio = np.array([800 / frame.shape[1], 600 / frame.shape[0]])
            for obj in result.objects:
                if obj.rotated_box:
                    box = np.rint(np.array(obj.rotated_box) * ratio).astype(np.int32)
                    cv2.polylines(view, [box], True, (30, 230, 90), 2)
                    cv2.drawMarker(view, tuple(np.rint(obj.center * ratio).astype(int)), (30, 230, 90))
            cv2.putText(
                view,
                name + " + SVM  " + ", ".join(result.statuses),
                (15, 35),
                0,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            previews.append(view)
        cv2.imwrite(str(output / (path.stem + ".jpg")), np.hstack(previews))
    hybrid.close()
