"""Điều phối ảnh HIK, kết quả nhận diện và yêu cầu tọa độ của sender."""

import argparse
from time import perf_counter
import json
from datetime import datetime
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event, Condition
from queue import SimpleQueue
import numpy as np
from DemoTemplate import fast_roi
from math import hypot, isfinite
import cv2
from PyQt5 import QtNetwork, QtCore, QtGui, QtWidgets

from calibration_tab import CalibrationTab
from classification import Classifier
from config import DEFAULT_MODEL, Settings
from coordinate_transform import FRAME_SIZE, CALIBRATION_HULL, TOP_Z_MM, pixel_to_robot
from DemoTemplate.PyUICBasicDemo import Ui_Bearing
from inference import Pipeline
from visualization import draw


def preview(frame):
    height, width = frame.shape[:2]
    if width > 1200:
        frame = cv2.resize(
            frame, (1200, max(1, round(height * 1200 / width))), interpolation=cv2.INTER_LINEAR
        )
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QtGui.QImage(rgb.data, width, height, rgb.strides[0], QtGui.QImage.Format_RGB888).copy()


def display_result(result):
    objects = [obj for obj in result.objects if obj.geometry_valid and obj.status in ("X", "O", "BLANK")]
    return replace(result, objects=sorted(objects, key=lambda obj: obj.center[0]))


def detection_text(obj, frame_size):
    if not obj.geometry_valid or obj.status not in IDS:
        return f"{obj.status} | {obj.reason or 'rejected'}", "No calibrated coordinates"
    u, v = obj.center
    pixels = f"{obj.status}  ({u:.1f}, {v:.1f}) px"
    if frame_size != FRAME_SIZE:
        return pixels, "XY requires a 5120x3840 frame"
    if cv2.pointPolygonTest(CALIBRATION_HULL, (float(u), float(v)), True) < -0.01:
        return f"{obj.status} ({u:.0f},{v:.0f}) px", "Outside calibration | " + pixels
    x, y = pixel_to_robot(u, v)
    return (f"{obj.status}  X={x:.2f} Y={y:.2f}", f"{pixels} | H16 | TOOL_1 | Z={TOP_Z_MM:.2f} mm")


# XY of the waiting pose, used only to rank camera detections.
STANDBY = (400.0, -10.0)
IDS = {"X": 1, "O": 2, "BLANK": 3}


def nearest_target(objects, size):
    if size != FRAME_SIZE:
        return None
    choices = []
    corners = CALIBRATION_HULL
    for obj in objects:
        if not obj.geometry_valid or obj.status not in IDS:
            continue
        uv = tuple(map(float, obj.center))
        if not all(map(isfinite, uv)) or cv2.pointPolygonTest(corners, uv, True) < -0.01:
            continue
        x, y = pixel_to_robot(*uv)
        choices.append((hypot(x - STANDBY[0], y - STANDBY[1]), IDS[obj.status], x, y, uv))
    return min(choices, default=None)


class CameraWorker(QtCore.QThread):
    unavailable = QtCore.pyqtSignal(bool, bool)
    stream_status = QtCore.pyqtSignal(str)
    models_ready = QtCore.pyqtSignal(object)
    captured = QtCore.pyqtSignal(object)
    detected = QtCore.pyqtSignal(int, object, object)
    checked = QtCore.pyqtSignal(object, QtGui.QImage, object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, args, parent):
        super().__init__(parent)
        self.args = args
        self.check_requested = Event()
        self.capture_requested = Event()
        self.requests = SimpleQueue()
        self.latest_preview = None

        self.changed = Condition()
        self.latest = None
        self.lost_packets = 0
        self.flush_requested = None
        self.frame_number = None
        self.previous_detection = None
        self.grab_started = None
        self.measurement_frame = None
        self.compact_rgb = None

    def receive_rgb(self, rgb, lost, started, frame_number=None):
        # BasicDemo publishes a new RGB array on each grab.
        with self.changed:
            self.latest = (rgb, lost, started, frame_number)
            self.changed.notify()

    def read(self, fresh=False):
        with self.changed:
            if fresh and self.flush_requested is not None:
                self.flush_requested.set()
            after = perf_counter() if fresh else 0
            ready = self.changed.wait_for(
                lambda: (
                    self.isInterruptionRequested()
                    or (
                        self.latest is not None
                        and self.latest[2] >= after
                        and (
                            not fresh
                            or (
                                not self.latest[1]
                                and (self.latest[3] is None or self.latest[3] != self.previous_detection)
                            )
                        )
                    )
                ),
                timeout=2.5,
            )
            if not ready or self.isInterruptionRequested():
                return None
            (rgb, self.lost_packets, started, self.frame_number), self.latest = self.latest, None
            if fresh:
                self.previous_detection = self.frame_number
                self.grab_started = started
        self.frame_received = perf_counter()
        if self.measurement_frame is not None:
            self.compact_rgb = rgb
            return self.convert_compact(rgb)
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if getattr(self.args, "fast_roi", False):
            return fast_roi.full_frame(frame, fast_roi.profile(self.args))
        return frame

    def convert_compact(self, rgb):
        """Worker-only scratch space. The border stays zero across measurements."""
        w, h, x, y = fast_roi.COMPACT
        if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected compact RGB frame")
        if self.measurement_frame is None:
            self.measurement_frame = np.zeros((*FRAME_SIZE[::-1], 3), np.uint8)
        dst = self.measurement_frame[y:y+h, x:x+w]
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR, dst=dst)
        return self.measurement_frame

    def stop(self):
        self.requestInterruption()
        with self.changed:
            self.changed.notify()

    def report_missing_frame(self, request, checking, capture):
        """Báo lỗi đúng yêu cầu đang chờ, kể cả khi CHECK trùng lúc chụp bảng."""
        if request is not None:
            self.detected.emit(request, [], None)
        if checking or capture:
            if checking:
                self.check_requested.clear()
            if capture:
                self.capture_requested.clear()
            self.unavailable.emit(checking, capture)

    def inspect_frame(self, frame, pipeline, request, checking, mode, detect_start):
        """Phát tọa độ trước khi vẽ để sender không phải chờ ảnh hiển thị."""
        result, _ = pipeline.process(frame)
        if getattr(self.args, "fast_roi", False):
            roi = fast_roi.profile(self.args)
            result = replace(result, objects=[o for o in result.objects if fast_roi.inside(o, roi)])
        accepted = display_result(result)
        if request is not None:
            t = result.timings_ms
            self.stage_times = (
                request,
                {
                    "Grab": (self.frame_received - self.grab_started) * 1000,
                    "RGB->BGR + ROI": (detect_start - self.frame_received) * 1000,
                    "Prep": t["roi_and_mask_ms"],
                    "Detect + verify": t["detection_ms"],
                    "HOG + SVM": t["classification_ms"],
                },
            )
            self.detected.emit(request, accepted.objects, frame.shape[1::-1])
            print(
                f"Detection {request} | CU frame {self.frame_number} | "
                f"classes {[o.status for o in accepted.objects]}",
                flush=True,
            )
        if mode and checking:
            rejected = [o for o in result.objects if not o.geometry_valid or o.status not in IDS]
            result = replace(accepted, objects=accepted.objects + rejected)
        else:
            result = accepted
        display_width = 1200 if frame is self.measurement_frame else None
        annotated = draw(frame, result, show_roi=False, display_width=display_width)
        self.checked.emit(result, preview(annotated), frame.shape[1::-1])

    def run(self):
        pipelines = {}
        try:
            settings = Settings.load(self.args.config)
            compact = fast_roi.profile(self.args) == fast_roi.COMPACT
            self.stream_status.emit("Loading inspection models…")
            classifier = Classifier(self.args.model, settings, self.args.reference_dir)
            classifier.model.predict(classifier.reference[:1])
            if compact:
                w, h = fast_roi.COMPACT[:2]
                self.convert_compact(np.zeros((h, w, 3), np.uint8))

            def prepare(mode):
                if mode in pipelines:
                    return
                if mode:
                    from line_pipeline import LinePipeline

                    engine = LinePipeline(settings, classifier, isolated=True, compact=compact)
                    pipelines[mode] = engine
                    # Block until the child has trained templates and completed a real search.
                    if compact:
                        engine.process(self.measurement_frame)
                    else:
                        engine.find_poses(np.zeros((600, 800), np.uint8))
                else:
                    pipelines[mode] = Pipeline(settings, classifier)

            prepare(self.args.line2dup)
            self.stream_status.emit("Inspection models ready")
            self.models_ready.emit(self)
            misses = 0
            while not self.isInterruptionRequested():
                if self.requests.empty():
                    request = None
                else:
                    request = self.requests.get_nowait()
                # Chốt yêu cầu trước khi đọc để CHECK không dùng nhầm ảnh preview.
                checking = self.check_requested.is_set()
                capture = self.capture_requested.is_set()
                mode = self.args.line2dup
                if request is not None or checking:
                    prepare(mode)
                frame = self.read(fresh=request is not None or checking or capture)
                if frame is None or not frame.size:
                    self.report_missing_frame(request, checking, capture)
                    misses += 1
                    if misses == 1:
                        self.stream_status.emit("Hikrobot | No new frame, waiting for camera...")
                    continue
                if misses:
                    self.stream_status.emit("Hikrobot | Live preview resumed")
                misses = 0
                if self.lost_packets:
                    # Fresh reads already reject incomplete frames. Never display
                    # or save a partially received preview either.
                    self.latest_preview = (None, None, self.lost_packets)
                    continue
                if capture:
                    self.capture_requested.clear()
                    self.captured.emit(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                if request is not None or checking:
                    detect_start = perf_counter()
                    if checking:
                        self.check_requested.clear()
                    self.inspect_frame(frame, pipelines[mode], request, checking, mode, detect_start)
                # Each SDK RGB array is owned by one capture. Keep it for saving,
                # never share the mutable full-frame scratch space with the GUI.
                snapshot = self.compact_rgb if frame is self.measurement_frame else frame
                self.latest_preview = (preview(frame), snapshot, self.lost_packets)
        except (OSError, TypeError, KeyError, ValueError, ImportError, RuntimeError, cv2.error) as error:
            self.failed.emit(str(error))
        finally:
            if True in pipelines:
                pipelines[True].close()


class InspectionWindow(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.worker = None
        self.last_preview = None
        self.tmini_active = lambda: False
        self.sequence = 0
        self.pending_peer = None
        self.local = QtNetwork.QLocalServer(self)
        self.local.setSocketOptions(QtNetwork.QLocalServer.UserAccessOption)
        self.local.newConnection.connect(self.request_coordinates)
        self.ui = ui = Ui_Bearing()
        ui.setupUi(self)
        if not self.local.listen(getattr(args, "pipe", "pitch-place-vision")):
            self.statusBar().addPermanentWidget(
                QtWidgets.QLabel("Coordinate sharing unavailable | " + self.local.errorString())
            )
        self.snapshot_key = QtWidgets.QShortcut(QtGui.QKeySequence("F8"), self)
        self.snapshot_key.activated.connect(self.save_full_frame)
        self.pages = QtWidgets.QTabWidget()
        self.pages.setStyleSheet(
            "QTabBar::tab { background:#303b49; color:white; padding:7px 16px; }"
            "QTabBar::tab:selected { background:#146478; }"
        )
        self.pages.addTab(self.takeCentralWidget(), "INSPECTION")
        self.calib = CalibrationTab()
        self.pages.addTab(self.calib, "CALIBRATION")
        if getattr(args, "fast_roi", False):
            self.pages.setTabEnabled(1, False)
            w, h, _, _ = fast_roi.profile(args)
            self.statusBar().addPermanentWidget(QtWidgets.QLabel(f"Fast ROI {w} × {h}"))
        self.setCentralWidget(self.pages)
        self.calib.capture.connect(self.capture_board)
        self.algorithm = QtWidgets.QComboBox()
        self.algorithm.addItem("Contour + SVM", False)
        self.algorithm.addItem("Line2Dup + SVM", True)
        self.algorithm.setCurrentIndex(int(args.line2dup))
        self.algorithm.setAccessibleName("Detection algorithm")
        self.algorithm.currentIndexChanged.connect(self.change_algorithm)
        ui.tabInference.layout().insertWidget(0, self.algorithm)
        self.auto_status = QtWidgets.QLabel("AUTO | Waiting for READY")
        self.statusBar().addPermanentWidget(self.auto_status)
        self.baskets = {}
        row = QtWidgets.QHBoxLayout()
        for code, name in [(b"3", "Rổ trơn"), (b"1", "Rổ X"), (b"2", "Rổ O")]:
            box = QtWidgets.QFrame()
            box.setStyleSheet(
                "QFrame {background:white; border:2px solid #ff792b;}"
                "QLabel {border:none; color:#203039; font-size:16px;}"
            )
            layout = QtWidgets.QHBoxLayout(box)
            layout.setContentsMargins(12, 4, 16, 4)
            layout.addWidget(QtWidgets.QLabel(name))
            value = QtWidgets.QLabel("0")
            value.setStyleSheet("font-size:24px; font-weight:bold;")
            layout.addWidget(value, 0, QtCore.Qt.AlignRight)
            self.baskets[code] = value
            row.addWidget(box, 1)
        reset = QtWidgets.QPushButton("Đặt lại")
        reset.clicked.connect(self.reset_counts)
        row.addWidget(reset)
        bench = QtWidgets.QHBoxLayout()
        self.latency = QtWidgets.QLabel()
        self.history = QtWidgets.QComboBox()
        self.history.setMinimumWidth(280)
        self.history.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.history.setPlaceholderText("Lịch sử 100 lần gửi gần nhất")
        bench.addWidget(self.latency, 1)
        bench.addWidget(self.history)
        ui.centralwidget.layout().insertLayout(1, bench)
        ui.centralwidget.layout().insertLayout(2, row)
        self.details = QtWidgets.QLabel()
        self.details.setStyleSheet("background:#253342;color:white;padding:4px;")
        ui.centralwidget.layout().insertWidget(2, self.details)
        self.history.currentIndexChanged.connect(self.show_stages)
        self.stages = {}
        self.reset_counts()
        self.count_server = QtNetwork.QLocalServer(self)
        self.count_server.setSocketOptions(QtNetwork.QLocalServer.UserAccessOption)
        self.count_server.newConnection.connect(self.accept_count)
        if self.local.isListening() and not self.count_server.listen(self.local.serverName() + "-done"):
            self.statusBar().showMessage("Không mở được bộ đếm")
        ui.checkbtn.setEnabled(False)
        self.timer = QtCore.QTimer(self, interval=50)
        self.timer.timeout.connect(self.refresh_preview)
        self.timer.start()

    def reset_counts(self):
        for label in self.baskets.values():
            label.setText("0")
        self.samples = self.over_limit = self.peak = 0
        self.history.clear()
        self.latency.setText("Camera → TCP   |   Chờ gửi tọa độ   |   Mục tiêu < 150 ms")
        self.latency.setStyleSheet("background:#303b49;color:white;padding:6px;")

    def show_stages(self, index):
        self.details.setText(self.history.itemData(index) or "")
        self.details.setVisible(bool(self.details.text()))

    def record_latency(self, token, ms, tcp=None):
        if not isfinite(ms) or ms < 0:
            return
        missed = ms >= 150
        self.samples += 1
        self.over_limit += int(missed)
        self.peak = max(self.peak, ms)
        if missed:
            result = "KHÔNG ĐẠT"
            color = "#ac3028"
        else:
            result = "ĐẠT"
            color = "#096451"
        entry = f"#{token}   {ms:.2f} ms   {result}"
        if tcp is not None:
            # Trừ thời gian sendall để hiển thị độ trễ trước TCP.
            before_tcp = ms - tcp
            entry += f"   |   Trước TCP: {before_tcp:.2f} ms"
        self.latency.setText(
            f"Camera → TCP   {entry}   |   ≥150 ms: {self.over_limit}/{self.samples}   |   Max: {self.peak:.2f} ms"
        )
        self.latency.setStyleSheet(f"background:{color};color:white;font-weight:bold;padding:6px;")
        detail = ""
        stages = self.stages.pop(token, None)
        if stages and tcp is not None:
            stages["IPC + other"] = before_tcp - sum(stages.values())
            detail = " | ".join(f"{name}: {value:.2f} ms" for name, value in stages.items())
            print(f"#{token} | {detail} | Before TCP: {before_tcp:.2f} ms", flush=True)
            detail += f" | TCP sendall: {tcp:.2f} ms"
        self.history.insertItem(0, entry, detail)
        if self.history.count() > 100:
            self.history.removeItem(100)
        self.history.setCurrentIndex(0)
        self.show_stages(0)

    def accept_count(self):
        peer = self.count_server.nextPendingConnection()

        def finish():
            msg = bytes(peer.readAll())
            label = self.baskets.get(msg)
            if label is not None:
                label.setText(str(int(label.text()) + 1))
            elif msg.startswith(b"TX "):
                try:
                    _, token, elapsed, *extra = msg.split()
                    self.record_latency(int(token), float(elapsed), float(extra[0]) if extra else None)
                except ValueError:
                    pass
            peer.deleteLater()

        peer.disconnected.connect(finish)
        if peer.state() == QtNetwork.QLocalSocket.UnconnectedState:
            finish()

    def change_algorithm(self, index):
        self.args.line2dup = self.algorithm.itemData(index)
        self.ui.result.setImage(None)
        self.ui.procTime.setText("-- ms")
        self.ui.groupDetection.setToolTip("")
        for label in self.ui.detectionLines:
            label.setText("—")
            label.setToolTip("")
        self.statusBar().showMessage(self.algorithm.currentText())

    def capture_board(self):
        if self.worker is not None:
            self.worker.capture_requested.set()

    def board_ready(self, gray):
        self.calib.snap.setEnabled(True)
        self.calib.load_frame(gray)

    def request_coordinates(self):
        # One local connection requests exactly one fresh detection.
        while self.local.hasPendingConnections():
            peer = self.local.nextPendingConnection()
            peer.disconnected.connect(peer.deleteLater)
            if (
                self.pending_peer is not None
                or self.worker is None
                or self.worker.isInterruptionRequested()
                or self.pages.currentIndex() != 0
            ):
                peer.disconnectFromServer()
                continue
            self.pending_peer = peer
            peer.disconnected.connect(self.peer_closed)
            self.sequence += 1
            self.auto_status.setText(f"AUTO #{self.sequence} | Capturing")
            self.worker.requests.put(self.sequence)

    def peer_closed(self):
        if self.sender() is self.pending_peer:
            self.pending_peer = None

    def coordinate_reply(self, token, objects, size):
        """Tạo phản hồi cho đúng phiên và giữ thống kê thời gian theo token."""
        error = {"status": "error", "frame_size": size, "detail": self.statusBar().currentMessage()}
        if (
            size != FRAME_SIZE
            or self.worker is None
            or self.worker.isInterruptionRequested()
            or self.pages.currentIndex() != 0
        ):
            return error

        coord_start = perf_counter()
        target = nearest_target(objects, size)
        coord_ms = (perf_counter() - coord_start) * 1000
        if target is None:
            return {"status": "empty"}

        _, code, x, y, _ = target
        if not isfinite(x) or not isfinite(y):
            return error

        grab_started = getattr(self.worker, "grab_started", None)
        stages = getattr(self.worker, "stage_times", None)
        if stages and stages[0] == token and grab_started is not None:
            self.stages[token] = dict(stages[1], XY=coord_ms)
            if len(self.stages) > 100:
                self.stages.pop(next(iter(self.stages)))
        return dict(
            status="ok",
            id=code,
            x=float(x),
            y=float(y),
            z=float(TOP_Z_MM),
            token=token,
            grab_started=grab_started,
        )

    def publish_coordinates(self, token, objects, size):
        if token != self.sequence or self.pending_peer is None:
            return
        peer, self.pending_peer = self.pending_peer, None
        data = self.coordinate_reply(token, objects, size)
        frame = getattr(self.worker, "previous_detection", None)
        self.auto_status.setText(f"AUTO #{token} | Frame {frame or '-'} | {data['status']}")
        peer.write(json.dumps(data).encode("ascii") + b"\n")
        peer.disconnectFromServer()

    def start_camera(self, on_ready=None):
        if self.worker is not None:
            return
        self.open_started = perf_counter()
        self.worker = CameraWorker(self.args, self)
        if on_ready is not None:
            self.worker.models_ready.connect(on_ready, QtCore.Qt.QueuedConnection)
        self.worker.unavailable.connect(self.frame_unavailable)
        self.worker.captured.connect(self.board_ready)
        self.worker.checked.connect(self.show_result)
        self.worker.detected.connect(self.publish_coordinates)
        self.camera_error = ""
        self.worker.failed.connect(self.camera_failed)
        self.worker.stream_status.connect(self.statusBar().showMessage)
        self.worker.finished.connect(self.camera_finished)
        self.statusBar().showMessage("Connecting to Hikrobot…")
        self.worker.start()

    def frame_unavailable(self, checking, capture):
        if self.worker is None or self.worker.isInterruptionRequested():
            return
        if checking:
            self.algorithm.setEnabled(True)
            self.ui.checkbtn.setEnabled(True)
        if capture:
            self.calib.snap.setEnabled(True)
            self.calib.summary.setText("No complete frame. Check the camera and retry.")
        self.statusBar().showMessage("No complete frame. Check the camera and retry.")

    def camera_failed(self, message):
        self.camera_error = message
        self.statusBar().showMessage(message)

    def stop_camera(self):
        self.publish_coordinates(self.sequence, [], None)
        if self.worker is not None:
            self.worker.stop()
            self.ui.checkbtn.setEnabled(False)
            self.statusBar().showMessage("Stopping camera…")

    def camera_finished(self):
        if self.sender() is not self.worker:
            return
        self.publish_coordinates(self.sequence, [], None)
        self.calib.snap.setEnabled(False)
        if self.worker.capture_requested.is_set():
            self.calib.summary.setText("Camera stopped before capture. Open an image or reconnect HIK.")
        if self.camera_error:
            self.statusBar().showMessage(self.camera_error)
        self.worker.deleteLater()
        self.worker = None
        self.last_preview = None
        self.ui.raw.setImage(None)
        self.algorithm.setEnabled(True)
        self.ui.checkbtn.setEnabled(False)
        if self.statusBar().currentMessage() == "Stopping camera…":
            self.statusBar().showMessage("Camera stopped")

    def refresh_preview(self):
        if self.worker is None or self.worker.isInterruptionRequested():
            return
        pair = self.worker.latest_preview
        if pair is None or pair is self.last_preview:
            return
        if self.last_preview is None:
            if sys.stdout is not None:
                print(f"HIK first preview: {perf_counter() - self.open_started:.2f}s", flush=True)
            self.calib.snap.setEnabled(True)
            self.ui.checkbtn.setEnabled(True)
            self.statusBar().showMessage("Hikrobot connected")
        if pair[2]:
            self.statusBar().showMessage(f"HIK lost {pair[2]} packets | Check Ethernet")
            self.last_preview = pair
            if not self.tmini_active():
                self.ui.raw.setImage(None)
            return
        elif self.last_preview and self.last_preview[2]:
            self.statusBar().showMessage("Hikrobot connected")
        self.last_preview = pair
        if not self.tmini_active():
            self.ui.raw.setImage(QtGui.QPixmap.fromImage(pair[0]))

    def save_full_frame(self):
        if self.last_preview is None:
            self.statusBar().showMessage("No HIK frame available")
            return
        if self.last_preview[2]:
            self.statusBar().showMessage("Cannot save incomplete HIK frame")
            return
        folder = Path(__file__).resolve().parents[1] / "captures"
        path = folder / datetime.now().strftime("hik_%Y%m%d_%H%M%S_%f.bmp")
        try:
            folder.mkdir(exist_ok=True)
            snapshot = self.last_preview[1]
            if fast_roi.profile(self.args) == fast_roi.COMPACT:
                snapshot = fast_roi.full_frame(cv2.cvtColor(snapshot, cv2.COLOR_RGB2BGR), fast_roi.COMPACT)
            if not cv2.imwrite(str(path), snapshot):
                raise OSError("Cannot save HIK frame")
        except (OSError, cv2.error) as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.statusBar().showMessage(f"Saved full frame: {path}")

    def check_class(self):
        self.algorithm.setEnabled(False)
        self.ui.checkbtn.setEnabled(False)
        self.worker.check_requested.set()

    def show_result(self, result, image, frame_size):
        self.ui.result.setImage(QtGui.QPixmap.fromImage(image))
        self.ui.procTime.setText(f"{result.elapsed_ms:.1f} ms")
        self.ui.groupDetection.setTitle("H16 | Top XY (mm)")
        target = nearest_target(result.objects, frame_size)
        if target is not None:
            _, code, x, y, (u, v) = target
            name = next(k for k, value in IDS.items() if value == code)
            self.statusBar().showMessage(
                f"Nearest: {name} | U={u:.1f} V={v:.1f} px | H16 Z={TOP_Z_MM:.2f}"
                f" | Corrected ({x:.2f}, {y:.2f}) mm"
            )
        elif self.args.line2dup and not result.objects:
            self.statusBar().showMessage("Line2Dup | No matching outline (score >= 85)")
        elif self.args.line2dup and not display_result(result).objects:
            self.statusBar().showMessage("Line2Dup | Rejected: " + str(result.objects[0].reason))
        else:
            self.statusBar().showMessage("No calibrated target")
        rows = [detection_text(obj, frame_size) for obj in result.objects]
        if not rows:
            rows = [("NO_OBJECT", "")]
        lines = self.ui.detectionLines
        for label, (text, detail) in zip(lines, rows + [("—", "")] * len(lines)):
            label.setText(text)
            label.setToolTip(detail)
        self.ui.groupDetection.setToolTip("\n".join(text for text, _ in rows))
        self.ui.checkbtn.setEnabled(not self.worker.isInterruptionRequested())
        self.algorithm.setEnabled(True)

    def closeEvent(self, event):
        if not self.calib.confirm_replace():
            event.ignore()
            return
        self.local.close()
        self.count_server.close()
        self.publish_coordinates(self.sequence, [], None)
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait()
        super().closeEvent(event)


def camera_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--line2dup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Line2Dup + SVM by default. Use --no-line2dup for Contour + SVM.",
    )
    parser.add_argument("--pipe", default="pitch-place-vision")
    parser.add_argument("--camera", type=int, help="Auto-open the selected Hikrobot camera")
    parser.add_argument(
        "--fast-roi", nargs="?", const="4096x2816", choices=tuple(fast_roi.PROFILES),
        help="Native CU crop with original pixel coordinates (default crop: 4096x2816)"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "hik_workspace.json"
    )
    return parser
