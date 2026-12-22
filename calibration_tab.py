"""Offline hand-eye plane calibration. Never modifies the active TCP mapping."""

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as W

from calibration import fit_homography
from coordinate_transform import FRAME_SIZE, K, DIST
from dot_grid import detect
from DemoTemplate.PyUICBasicDemo import ZoomableImageLabel

ROOT = Path(__file__).resolve().parent / "Calibration" / "sessions"
CHECK = np.isin(np.arange(1, 21), [6, 8, 13, 15])
Qt = QtCore.Qt


def solve(uv, xy):
    uv = np.asarray(uv, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64)
    for a in (uv, xy):
        if a.shape != (20, 2) or not np.isfinite(a).all() or len(np.unique(a, axis=0)) != 20:
            raise ValueError("Enter 20 distinct, finite coordinate pairs.")
    pixels = cv2.undistortPoints(uv[:, None], K, DIST, P=K)[:, 0]
    matrix = fit_homography(pixels[~CHECK], xy[~CHECK])
    mapped = np.c_[pixels, np.ones(20)] @ matrix.T
    if np.linalg.matrix_rank(matrix) != 3 or np.any(mapped[:, 2] * mapped[0, 2] <= 0):
        raise ValueError("Invalid homography. Check the point pairs.")
    delta = mapped[:, :2] / mapped[:, 2:] - xy
    if not np.isfinite(delta).all():
        raise ValueError("Invalid projection.")
    return matrix, delta


class CalibrationTab(W.QWidget):
    capture = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setObjectName("planeCalibration")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.frame = self.uv = self.solution = None
        self.dirty = False
        self.setStyleSheet("""
            QWidget#planeCalibration {background:#1c2128;}
            QDoubleSpinBox {color:white; background:#303b49; padding:5px;}
            QLabel {color:#d7e3ec; font-size:13px;}
            QPushButton {background:#303b49; color:white; padding:8px; border-radius:4px;}
            QPushButton:disabled {color:#85909b; background:#262c34;}
            QPushButton:hover:enabled {background:#226f83;}
            QTableWidget {background:#111820; color:white; gridline-color:#303b49;
                          selection-background-color:#145264; selection-color:white;}
            QHeaderView::section {background:#263442; color:white; padding:4px;}
            QLineEdit {color:white; background:#144459;}
        """)
        layout = W.QVBoxLayout(self)
        buttons = W.QHBoxLayout()
        layout.addLayout(buttons)

        def button(title, action):
            b = W.QPushButton(title)
            b.clicked.connect(action)
            buttons.addWidget(b)
            return b

        self.snap = button("CAPTURE HIK", self.request_frame)
        self.snap.setEnabled(False)
        button("OPEN IMAGE / DRAFT", self.open_file)
        self.save_draft = button("SAVE DRAFT", lambda: self.save(False))
        self.fit = button("FIT 16 + CHECK 4", self.calculate)
        self.export = button("SAVE CANDIDATE", lambda: self.save(True))
        self.export.setEnabled(False)
        self.fit.setEnabled(False)
        self.save_draft.setEnabled(False)
        self.plane = W.QDoubleSpinBox()
        self.plane.setRange(-9999, 9999)
        self.plane.setDecimals(2)
        self.plane.setValue(-164.50)
        self.plane.setSuffix(" mm")
        self.plane.valueChanged.connect(self.invalidate)
        buttons.addWidget(W.QLabel("Plane Z"))
        buttons.addWidget(self.plane)
        body = W.QHBoxLayout()
        layout.addLayout(body, 1)
        left = W.QVBoxLayout()
        body.addLayout(left, 3)
        left.addWidget(
            W.QLabel("TOOL_1   /   Frozen frame   /   01 starts at top right, then right to left")
        )
        self.view = ZoomableImageLabel()
        self.view.setStyleSheet("background:#0c1117;")
        self.view.setMinimumSize(280, 220)
        left.addWidget(self.view, 1)
        hint = W.QLabel(
            "Select a row to highlight its center. Enter pendant X and Y in mm. "
            "Gold points are held out. Keep the board fixed. Verify Z before saving."
        )
        hint.setWordWrap(True)
        left.addWidget(hint)
        self.table = t = W.QTableWidget(20, 6)
        t.setHorizontalHeaderLabels(["ID", "U px", "V px", "X mm", "Y mm", "Err mm"])
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(27)
        t.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.Fixed)
        t.setColumnWidth(0, 46)
        t.setMinimumWidth(465)
        t.setEnabled(False)
        body.addWidget(t, 2)
        for i in range(20):
            for j in range(6):
                cell = W.QTableWidgetItem(f"{i + 1:02}" if j == 0 else "")
                cell.setTextAlignment(Qt.AlignCenter)
                if j not in (3, 4):
                    cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                else:
                    cell.setBackground(QtGui.QColor("#1d3140"))
                if CHECK[i]:
                    cell.setForeground(QtGui.QColor("#ffcc55"))
                t.setItem(i, j, cell)
        t.currentCellChanged.connect(self.highlight)
        t.cellChanged.connect(self.invalidate)
        self.summary = W.QLabel("Offline only. Capture or open a 5120 x 3840 image of all 20 dots.")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.summary)

    def confirm_replace(self):
        return (
            not self.dirty
            or W.QMessageBox.question(
                self,
                "Unsaved coordinates",
                "Discard the current unsaved entries?",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            == W.QMessageBox.Yes
        )

    def request_frame(self):
        if self.confirm_replace():
            self.snap.setEnabled(False)
            self.summary.setText("Waiting for a fresh HIK frame...")
            self.capture.emit()

    def open_file(self):
        path, _ = W.QFileDialog.getOpenFileName(
            self,
            "Board image or saved session",
            str(ROOT.parent.parent),
            "Board (*.bmp *.png *.jpg *.npz)",
        )
        if not path or not self.confirm_replace():
            return
        try:
            if path.lower().endswith(".npz"):
                with np.load(path, allow_pickle=False) as d:
                    self.load_frame(d["gray"], d["entries"], float(d["z_mm"]), d["uv"])
            else:
                self.load_frame(cv2.imdecode(np.fromfile(path, np.uint8), 0))
        except (KeyError, OSError, ValueError, cv2.error) as e:
            self.summary.setText(str(e))

    def load_frame(self, gray, entries=None, z=None, previous=None):
        try:
            if gray is None or gray.shape != FRAME_SIZE[::-1] or gray.dtype != np.uint8:
                raise ValueError("Expected a full 5120 x 3840 image.")
            # Đánh số như trên tay dạy: điểm 01 ở góc trên bên phải.
            rows = detect(gray).reshape(5, 4, 2)
            right_to_left = rows[:, ::-1]
            uv = right_to_left.reshape(20, 2).copy()
            if entries is not None and (entries.shape != (20, 2) or not np.allclose(previous, uv)):
                raise ValueError("Saved dot order does not match this frame.")
        except (ValueError, cv2.error) as e:
            self.summary.setText(f"Capture rejected. Previous data unchanged. {e}")
            return
        self.frame, self.uv = gray, uv
        if z is not None:
            self.plane.setValue(z)
        small = cv2.resize(gray, (1600, 1200), interpolation=cv2.INTER_AREA)
        annotated = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
        for i, (u, v) in enumerate(uv):
            x, y = round(u * 1600 / 5120), round(v * 1200 / 3840)
            color = (255, 204, 85) if CHECK[i] else (67, 229, 250)
            cv2.drawMarker(annotated, (x, y), (10, 10, 10), cv2.MARKER_CROSS, 28, 6)
            cv2.rectangle(annotated, (x - 29, y + 16), (x + 29, y + 54), (16, 25, 35), -1)
            cv2.putText(
                annotated,
                f"{i + 1:02}",
                (x - 23, y + 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.15,
                color,
                3,
                cv2.LINE_AA,
            )
        self.base = QtGui.QPixmap.fromImage(
            QtGui.QImage(annotated.data, 1600, 1200, annotated.strides[0], QtGui.QImage.Format_RGB888)
        )
        self.view.resetView()
        t = self.table
        t.blockSignals(True)
        for i, (u, v) in enumerate(uv):
            values = [f"{u:.2f}", f"{v:.2f}"]
            if entries is None:
                values.extend(["", ""])
            else:
                values.extend(entries[i])
            for column, value in enumerate(values, 1):
                t.item(i, column).setText(str(value))
        t.setEnabled(True)
        t.setCurrentCell(0, 3)
        t.blockSignals(False)
        self.fit.setEnabled(True)
        self.save_draft.setEnabled(True)
        self.invalidate()
        self.dirty = False
        self.highlight()

    def highlight(self, *_):
        if self.uv is None:
            return
        image = self.base.copy()
        painter = QtGui.QPainter(image)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        row = self.table.currentRow()
        if row >= 0:
            u, v = self.uv[row]
            x, y = round(u * 1600 / 5120), round(v * 1200 / 3840)
            painter.setPen(QtGui.QPen(QtGui.QColor("#ff436e"), 9))
            painter.drawEllipse(QtCore.QPoint(x, y), 62, 62)
        painter.end()
        self.view.setImage(image)

    def entries(self):
        """Đọc hai cột X và Y robot theo mm, giữ nguyên ô trống khi lưu nháp."""
        pairs = []
        for row in range(20):
            x = self.table.item(row, 3).text().strip()
            y = self.table.item(row, 4).text().strip()
            pairs.append([x, y])
        return np.array(pairs)

    def invalidate(self, *_):
        if self.uv is None:
            return
        self.dirty = True
        self.solution = None
        self.export.setEnabled(False)
        with QtCore.QSignalBlocker(self.table):
            for i in range(20):
                self.table.item(i, 5).setText("")
                self.table.item(i, 5).setToolTip("")
        count = np.all(self.entries() != "", axis=1).sum()
        self.summary.setText(
            f"20 dots detected   |   {count}/20 pairs entered   |   Check 06, 08, 13, 15"
        )

    def calculate(self):
        try:
            xy = np.char.replace(self.entries(), ",", ".").astype(float)
            H, delta = solve(self.uv, xy)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as err:
            self.summary.setText(f"Check X/Y entries. {err}")
            return
        errors = np.linalg.norm(delta, axis=1)
        with QtCore.QSignalBlocker(self.table):
            for i, e in enumerate(errors):
                cell = self.table.item(i, 5)
                cell.setText(f"{e:.3f}")
                cell.setToolTip("Computed minus measured: dX %.3f, dY %.3f mm" % tuple(delta[i]))
        self.solution = H, xy, delta
        self.export.setEnabled(True)
        summaries = []
        for name, distances in [("Fit", errors[~CHECK]), ("Check", errors[CHECK])]:
            rmse = np.sqrt(np.mean(distances * distances))
            summaries.append(f"{name} RMSE {rmse:.3f} mm, max {max(distances):.3f} mm")
        self.report = "   |   ".join(summaries)
        self.summary.setText(self.report)

    def save(self, complete):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder = ROOT / stamp
        try:
            folder.mkdir(parents=True)
            np.savez(
                folder / "session.npz",
                gray=self.frame,
                uv=self.uv,
                entries=self.entries(),
                z_mm=self.plane.value(),
                tool="TOOL_1",
            )
            if complete:
                H, xy, delta = self.solution
                np.savez(
                    folder / "candidate.npz",
                    H=H,
                    mtx=K,
                    dist=DIST,
                    uv=self.uv,
                    xy=xy,
                    check=CHECK,
                    z_mm=self.plane.value(),
                    tool="TOOL_1",
                    image_size=FRAME_SIZE,
                )
                with (folder / "errors.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["id", "role", "u", "v", "x_mm", "y_mm", "dx_mm", "dy_mm", "error_mm"]
                    )
                    for i in range(20):
                        writer.writerow(
                            [
                                i + 1,
                                "check" if CHECK[i] else "fit",
                                *self.uv[i],
                                *xy[i],
                                *delta[i],
                                np.linalg.norm(delta[i]),
                            ]
                        )
        except OSError as err:
            self.summary.setText(str(err))
            return
        self.dirty = False
        message = f"Saved {folder}"
        if complete:
            message = self.report + "   |   " + message
        self.summary.setText(message)
