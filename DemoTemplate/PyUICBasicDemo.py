# -*- coding: utf-8 -*-

import os

from PyQt5 import QtCore, QtGui, QtWidgets


APP_STYLESHEET = """
QMainWindow, QWidget#centralwidget {
    background-color: #1c2128;
    color: #e6edf3;
    font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
    font-size: 13px;
}

QLabel#titleLabel {
    color: #f0f3f6;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: 0.5px;
}

QLabel#subtitleLabel {
    color: #8b949e;
    font-size: 12px;
}

QLabel#viewCaption {
    color: #8b949e;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.4px;
}

QLabel#raw,
QLabel#result {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    color: #484f58;
}

QFrame#sidePanel {
    background-color: #22272e;
    border: 1px solid #30363d;
    border-radius: 10px;
}

QFrame#taskBar {
    background-color: #161b22;
    border-top: 1px solid #30363d;
}

QTabWidget#sideTabs::pane {
    border: none;
    background: transparent;
    top: -1px;
}

QTabWidget#sideTabs QTabBar::tab {
    background: #21262d;
    color: #8b949e;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 6px;
    margin-right: 1px;
    min-width: 0px;
}

QLabel#logoLabel {
    background: transparent;
    border: none;
    padding: 0px;
}

QTabWidget#sideTabs QTabBar::tab:selected {
    background: #22272e;
    color: #e6edf3;
    border-color: #58a6ff;
    border-bottom: 1px solid #22272e;
}

QTabWidget#sideTabs QTabBar::tab:hover:!selected {
    color: #c9d1d9;
    background: #30363d;
}

QTabBar#taskTabs {
    background: transparent;
    qproperty-drawBase: 0;
}

QTabBar#taskTabs::tab {
    background: #21262d;
    color: #8b949e;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 6px 18px;
    margin-right: 2px;
    margin-top: 4px;
    min-width: 72px;
}

QTabBar#taskTabs::tab:selected {
    background: #1c2128;
    color: #e6edf3;
    border-color: #58a6ff;
    border-bottom: 1px solid #1c2128;
    font-weight: 600;
}

QTabBar#taskTabs::tab:hover:!selected {
    background: #30363d;
    color: #c9d1d9;
}

QGroupBox {
    background-color: transparent;
    border: 1px solid #30363d;
    border-radius: 8px;
    margin-top: 12px;
    padding: 14px 10px 10px 10px;
    font-weight: 600;
    color: #c9d1d9;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: #8b949e;
    font-size: 11px;
    font-weight: 600;
}

QComboBox {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 10px;
    color: #e6edf3;
    min-height: 28px;
}

QComboBox:hover {
    border-color: #58a6ff;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox QAbstractItemView {
    background-color: #161b22;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    color: #e6edf3;
    outline: none;
}

QLineEdit {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 8px;
    color: #e6edf3;
    selection-background-color: #1f6feb;
}

QLineEdit:focus {
    border-color: #58a6ff;
}

QPushButton {
    background-color: #30363d;
    border: 1px solid #484f58;
    border-radius: 6px;
    padding: 8px 12px;
    color: #e6edf3;
    font-weight: 500;
    min-height: 28px;
}

QPushButton:hover {
    background-color: #3d444d;
    border-color: #6e7681;
}

QPushButton:pressed {
    background-color: #21262d;
}

QPushButton:disabled {
    background-color: #21262d;
    border-color: #30363d;
    color: #484f58;
}

QPushButton#bnEnum,
QPushButton#bnOpen,
QPushButton#bnStart,
QPushButton#bnGetParam,
QPushButton#bnSetParam {
    background-color: #1f6feb;
    border-color: #1f6feb;
    color: #ffffff;
}

QPushButton#bnEnum:hover,
QPushButton#bnOpen:hover,
QPushButton#bnStart:hover,
QPushButton#bnGetParam:hover,
QPushButton#bnSetParam:hover {
    background-color: #388bfd;
    border-color: #388bfd;
}

QPushButton#bnClose,
QPushButton#bnStop {
    background-color: #da3633;
    border-color: #da3633;
    color: #ffffff;
}

QPushButton#bnClose:hover,
QPushButton#bnStop:hover {
    background-color: #f85149;
    border-color: #f85149;
}

QPushButton#checkbtn {
    background-color: #238636;
    border-color: #238636;
    color: #ffffff;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 1px;
    min-height: 40px;
}

QPushButton#checkbtn:hover {
    background-color: #2ea043;
    border-color: #2ea043;
}

QPushButton#bnSoftwareTrigger,
QPushButton#bnSaveImage {
    background-color: #21262d;
    border-color: #30363d;
}

QRadioButton {
    color: #c9d1d9;
    spacing: 8px;
}

QRadioButton::indicator {
    width: 16px;
    height: 16px;
    border-radius: 9px;
    border: 2px solid #484f58;
    background: #0d1117;
}

QRadioButton::indicator:checked {
    border-color: #58a6ff;
    background: qradialgradient(
        cx:0.5, cy:0.5, radius:0.4,
        fx:0.5, fy:0.5,
        stop:0 #58a6ff, stop:1 #0d1117
    );
}

QLabel#procTime {
    color: #3fb950;
    font-size: 14px;
    font-weight: 600;
    font-family: "Cascadia Mono", "Consolas", monospace;
}

QLabel.detectionLine {
    color: #c9d1d9;
    font-size: 12px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 6px 8px;
    min-height: 18px;
}

QScrollArea {
    border: none;
    background: transparent;
}
"""


class ZoomableImageLabel(QtWidgets.QLabel):
    """Image view with mouse-wheel zoom, drag pan, double-click reset."""

    MIN_ZOOM = 0.25
    MAX_ZOOM = 20.0
    ZOOM_STEP = 1.15

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source = QtGui.QPixmap()
        self._zoom = 1.0
        self._offset = QtCore.QPointF(0.0, 0.0)
        self._panning = False
        self._last_pos = QtCore.QPoint()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setScaledContents(False)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.ArrowCursor)

    def setImage(self, pixmap):
        """Update source image; keeps current zoom/pan."""
        if pixmap is None or pixmap.isNull():
            self._source = QtGui.QPixmap()
        else:
            self._source = pixmap
        self.update()

    def resetView(self):
        self._zoom = 1.0
        self._offset = QtCore.QPointF(0.0, 0.0)
        self.update()

    def _fit_scale(self):
        if self._source.isNull() or self.width() <= 0 or self.height() <= 0:
            return 1.0
        return min(
            self.width() / self._source.width(),
            self.height() / self._source.height(),
        )

    def _image_rect(self):
        if self._source.isNull():
            return QtCore.QRectF()
        scale = self._fit_scale() * self._zoom
        dw = self._source.width() * scale
        dh = self._source.height() * scale
        x = (self.width() - dw) / 2.0 + self._offset.x()
        y = (self.height() - dh) / 2.0 + self._offset.y()
        return QtCore.QRectF(x, y, dw, dh)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

        # Match panel background / border is drawn by stylesheet around widget
        painter.fillRect(self.rect(), QtGui.QColor("#0d1117"))

        if self._source.isNull():
            painter.setPen(QtGui.QColor("#484f58"))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, self.text())
            return

        target = self._image_rect()
        painter.drawPixmap(target, self._source, QtCore.QRectF(self._source.rect()))

    def wheelEvent(self, event):
        if self._source.isNull():
            event.ignore()
            return

        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return

        old_zoom = self._zoom
        if delta > 0:
            factor = self.ZOOM_STEP
        else:
            factor = 1.0 / self.ZOOM_STEP
        self._zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self._zoom * factor))
        if old_zoom:
            r = self._zoom / old_zoom
        else:
            r = 1.0

        # Zoom toward cursor
        center = QtCore.QPointF(self.width() / 2.0, self.height() / 2.0)
        mouse = QtCore.QPointF(event.pos())
        self._offset = (mouse - center) * (1.0 - r) + self._offset * r

        self.update()
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and not self._source.isNull():
            self._panning = True
            self._last_pos = event.pos()
            self.setCursor(QtCore.Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning:
            delta = event.pos() - self._last_pos
            self._last_pos = event.pos()
            self._offset += QtCore.QPointF(delta)
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._panning:
            self._panning = False
            self.setCursor(QtCore.Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.resetView()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update()


class Ui_Bearing(object):
    def setupUi(self, Bearing):
        Bearing.setObjectName("Bearing")
        Bearing.resize(1500, 920)
        Bearing.setMinimumSize(1200, 720)
        Bearing.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        icon = QtGui.QIcon()
        icon.addPixmap(QtGui.QPixmap("THADOSOFT.ico"), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        Bearing.setWindowIcon(icon)

        self.centralwidget = QtWidgets.QWidget(Bearing)
        self.centralwidget.setObjectName("centralwidget")

        outer = QtWidgets.QVBoxLayout(self.centralwidget)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ===== Main content =====
        content = QtWidgets.QWidget(self.centralwidget)
        content.setObjectName("contentArea")
        root = QtWidgets.QHBoxLayout(content)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(16)

        # --- Preview column (dual view) ---
        preview_col = QtWidgets.QVBoxLayout()
        preview_col.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        title_block = QtWidgets.QVBoxLayout()
        title_block.setSpacing(2)

        self.titleLabel = QtWidgets.QLabel(content)
        self.titleLabel.setObjectName("titleLabel")
        title_block.addWidget(self.titleLabel)

        self.subtitleLabel = QtWidgets.QLabel(content)
        self.subtitleLabel.setObjectName("subtitleLabel")
        title_block.addWidget(self.subtitleLabel)

        header.addLayout(title_block)
        header.addStretch(1)
        preview_col.addLayout(header)

        views_row = QtWidgets.QHBoxLayout()
        views_row.setSpacing(12)

        # Live camera
        live_col = QtWidgets.QVBoxLayout()
        live_col.setSpacing(6)
        self.liveCaption = QtWidgets.QLabel(content)
        self.liveCaption.setObjectName("viewCaption")
        live_col.addWidget(self.liveCaption)

        self.raw = ZoomableImageLabel(content)
        self.raw.setObjectName("raw")
        self.raw.setMinimumSize(320, 280)
        self.raw.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )
        live_col.addWidget(self.raw, 1)
        views_row.addLayout(live_col, 1)

        # Inference result
        result_col = QtWidgets.QVBoxLayout()
        result_col.setSpacing(6)
        self.resultCaption = QtWidgets.QLabel(content)
        self.resultCaption.setObjectName("viewCaption")
        result_col.addWidget(self.resultCaption)

        self.result = ZoomableImageLabel(content)
        self.result.setObjectName("result")
        self.result.setMinimumSize(320, 280)
        self.result.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )
        result_col.addWidget(self.result, 1)
        views_row.addLayout(result_col, 1)

        preview_col.addLayout(views_row, 1)
        root.addLayout(preview_col, 1)

        # --- Side panel with 3 tabs ---
        self.sidePanel = QtWidgets.QFrame(content)
        self.sidePanel.setObjectName("sidePanel")
        self.sidePanel.setFixedWidth(340)
        self.sidePanel.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Expanding,
        )

        side = QtWidgets.QVBoxLayout(self.sidePanel)
        side.setContentsMargins(10, 10, 10, 10)
        side.setSpacing(0)

        self.sideTabs = QtWidgets.QTabWidget(self.sidePanel)
        self.sideTabs.setObjectName("sideTabs")
        self.sideTabs.setDocumentMode(True)
        self.sideTabs.setUsesScrollButtons(False)
        self.sideTabs.tabBar().setExpanding(True)
        self.sideTabs.tabBar().setElideMode(QtCore.Qt.ElideNone)
        self.sideTabs.tabBar().setUsesScrollButtons(False)

        # Tab 1: Inference
        self.tabInference = QtWidgets.QWidget()
        self.tabInference.setObjectName("tabInference")
        inf_layout = QtWidgets.QVBoxLayout(self.tabInference)
        inf_layout.setContentsMargins(4, 12, 4, 4)
        inf_layout.setSpacing(12)

        self.checkbtn = QtWidgets.QPushButton(self.tabInference)
        self.checkbtn.setObjectName("checkbtn")
        inf_layout.addWidget(self.checkbtn)

        self.groupBox_2 = QtWidgets.QGroupBox(self.tabInference)
        self.groupBox_2.setAlignment(QtCore.Qt.AlignCenter)
        self.groupBox_2.setObjectName("groupBox_2")
        time_layout = QtWidgets.QVBoxLayout(self.groupBox_2)
        time_layout.setContentsMargins(8, 16, 8, 8)

        self.procTime = QtWidgets.QLabel(self.groupBox_2)
        self.procTime.setText("")
        self.procTime.setAlignment(QtCore.Qt.AlignCenter)
        self.procTime.setObjectName("procTime")
        time_layout.addWidget(self.procTime)
        inf_layout.addWidget(self.groupBox_2)

        self.groupDetection = QtWidgets.QGroupBox(self.tabInference)
        self.groupDetection.setObjectName("groupDetection")
        det_layout = QtWidgets.QVBoxLayout(self.groupDetection)
        det_layout.setContentsMargins(8, 16, 8, 8)
        det_layout.setSpacing(6)

        self.detectionLines = []
        for i in range(5):
            line = QtWidgets.QLabel(self.groupDetection)
            line.setObjectName("detectionLine%d" % (i + 1))
            line.setProperty("class", "detectionLine")
            line.setText("—")
            line.setWordWrap(True)
            # Apply class via stylesheet selector workaround: set objectName pattern
            det_layout.addWidget(line)
            self.detectionLines.append(line)

        # Alias for convenience
        self.detectionLine1 = self.detectionLines[0]
        self.detectionLine2 = self.detectionLines[1]
        self.detectionLine3 = self.detectionLines[2]
        self.detectionLine4 = self.detectionLines[3]
        self.detectionLine5 = self.detectionLines[4]

        inf_layout.addWidget(self.groupDetection)
        inf_layout.addStretch(1)

        # AITS logo — bottom of Inference tab (larger)
        self.logoLabel = QtWidgets.QLabel(self.tabInference)
        self.logoLabel.setObjectName("logoLabel")
        self.logoLabel.setAlignment(QtCore.Qt.AlignCenter)
        logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aits_logo.png")
        logo_pix = QtGui.QPixmap(logo_path)
        if not logo_pix.isNull():
            self.logoLabel.setPixmap(
                logo_pix.scaled(
                    220,
                    160,
                    QtCore.Qt.KeepAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
            )
        inf_layout.addWidget(self.logoLabel, 0, QtCore.Qt.AlignHCenter | QtCore.Qt.AlignBottom)

        self.sideTabs.addTab(self.tabInference, "")

        # Tab 2: Camera
        self.tabCamera = QtWidgets.QWidget()
        self.tabCamera.setObjectName("tabCamera")
        cam_layout = QtWidgets.QVBoxLayout(self.tabCamera)
        cam_layout.setContentsMargins(4, 12, 4, 4)
        cam_layout.setSpacing(12)

        self.ComboDevices = QtWidgets.QComboBox(self.tabCamera)
        self.ComboDevices.setObjectName("ComboDevices")
        self.ComboDevices.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )
        cam_layout.addWidget(self.ComboDevices)

        self.groupInit = QtWidgets.QGroupBox(self.tabCamera)
        self.groupInit.setObjectName("groupInit")
        init_layout = QtWidgets.QGridLayout(self.groupInit)
        init_layout.setContentsMargins(8, 16, 8, 8)
        init_layout.setSpacing(8)

        self.bnEnum = QtWidgets.QPushButton(self.groupInit)
        self.bnEnum.setObjectName("bnEnum")
        init_layout.addWidget(self.bnEnum, 0, 0, 1, 2)

        self.bnOpen = QtWidgets.QPushButton(self.groupInit)
        self.bnOpen.setObjectName("bnOpen")
        init_layout.addWidget(self.bnOpen, 1, 0, 1, 1)

        self.bnClose = QtWidgets.QPushButton(self.groupInit)
        self.bnClose.setEnabled(False)
        self.bnClose.setObjectName("bnClose")
        init_layout.addWidget(self.bnClose, 1, 1, 1, 1)

        cam_layout.addWidget(self.groupInit)

        self.groupGrab = QtWidgets.QGroupBox(self.tabCamera)
        self.groupGrab.setEnabled(False)
        self.groupGrab.setObjectName("groupGrab")
        grab_layout = QtWidgets.QGridLayout(self.groupGrab)
        grab_layout.setContentsMargins(8, 16, 8, 8)
        grab_layout.setSpacing(8)

        self.radioContinueMode = QtWidgets.QRadioButton(self.groupGrab)
        self.radioContinueMode.setObjectName("radioContinueMode")
        grab_layout.addWidget(self.radioContinueMode, 0, 0, 1, 1)

        self.radioTriggerMode = QtWidgets.QRadioButton(self.groupGrab)
        self.radioTriggerMode.setObjectName("radioTriggerMode")
        grab_layout.addWidget(self.radioTriggerMode, 0, 1, 1, 1)

        self.bnStart = QtWidgets.QPushButton(self.groupGrab)
        self.bnStart.setEnabled(False)
        self.bnStart.setObjectName("bnStart")
        grab_layout.addWidget(self.bnStart, 1, 0, 1, 1)

        self.bnStop = QtWidgets.QPushButton(self.groupGrab)
        self.bnStop.setEnabled(False)
        self.bnStop.setObjectName("bnStop")
        grab_layout.addWidget(self.bnStop, 1, 1, 1, 1)

        self.bnSoftwareTrigger = QtWidgets.QPushButton(self.groupGrab)
        self.bnSoftwareTrigger.setEnabled(False)
        self.bnSoftwareTrigger.setObjectName("bnSoftwareTrigger")
        grab_layout.addWidget(self.bnSoftwareTrigger, 2, 0, 1, 2)

        self.bnSaveImage = QtWidgets.QPushButton(self.groupGrab)
        self.bnSaveImage.setEnabled(False)
        self.bnSaveImage.setObjectName("bnSaveImage")
        grab_layout.addWidget(self.bnSaveImage, 3, 0, 1, 2)

        cam_layout.addWidget(self.groupGrab)

        self.groupParam = QtWidgets.QGroupBox(self.tabCamera)
        self.groupParam.setEnabled(False)
        self.groupParam.setObjectName("groupParam")
        param_layout = QtWidgets.QGridLayout(self.groupParam)
        param_layout.setContentsMargins(8, 16, 8, 8)
        param_layout.setSpacing(8)
        param_layout.setColumnStretch(0, 2)
        param_layout.setColumnStretch(1, 3)

        self.label_8 = QtWidgets.QLabel(self.groupParam)
        self.label_8.setObjectName("label_8")
        param_layout.addWidget(self.label_8, 0, 0, 1, 1)

        self.edtExposureTime = QtWidgets.QLineEdit(self.groupParam)
        self.edtExposureTime.setObjectName("edtExposureTime")
        param_layout.addWidget(self.edtExposureTime, 0, 1, 1, 1)

        self.label_7 = QtWidgets.QLabel(self.groupParam)
        self.label_7.setObjectName("label_7")
        param_layout.addWidget(self.label_7, 1, 0, 1, 1)

        self.edtGain = QtWidgets.QLineEdit(self.groupParam)
        self.edtGain.setObjectName("edtGain")
        param_layout.addWidget(self.edtGain, 1, 1, 1, 1)

        self.label_6 = QtWidgets.QLabel(self.groupParam)
        self.label_6.setObjectName("label_6")
        param_layout.addWidget(self.label_6, 2, 0, 1, 1)

        self.edtFrameRate = QtWidgets.QLineEdit(self.groupParam)
        self.edtFrameRate.setObjectName("edtFrameRate")
        param_layout.addWidget(self.edtFrameRate, 2, 1, 1, 1)

        self.bnGetParam = QtWidgets.QPushButton(self.groupParam)
        self.bnGetParam.setObjectName("bnGetParam")
        param_layout.addWidget(self.bnGetParam, 3, 0, 1, 1)

        self.bnSetParam = QtWidgets.QPushButton(self.groupParam)
        self.bnSetParam.setObjectName("bnSetParam")
        param_layout.addWidget(self.bnSetParam, 3, 1, 1, 1)

        cam_layout.addWidget(self.groupParam)
        cam_layout.addStretch(1)

        self.sideTabs.addTab(self.tabCamera, "")

        # Tab 3: T-Mini 3D
        self.tabTMini = QtWidgets.QWidget()
        self.tabTMini.setObjectName("tabTMini")
        tmini_layout = QtWidgets.QVBoxLayout(self.tabTMini)
        tmini_layout.setContentsMargins(4, 12, 4, 4)
        tmini_layout.setSpacing(12)

        self.groupTMiniConn = QtWidgets.QGroupBox(self.tabTMini)
        self.groupTMiniConn.setObjectName("groupTMiniConn")
        tmini_conn_layout = QtWidgets.QGridLayout(self.groupTMiniConn)
        tmini_conn_layout.setContentsMargins(8, 16, 8, 8)
        tmini_conn_layout.setSpacing(8)
        tmini_conn_layout.setColumnStretch(0, 2)
        tmini_conn_layout.setColumnStretch(1, 3)

        self.labelTMiniIp = QtWidgets.QLabel(self.groupTMiniConn)
        self.labelTMiniIp.setObjectName("labelTMiniIp")
        tmini_conn_layout.addWidget(self.labelTMiniIp, 0, 0, 1, 1)

        self.edtTMiniIp = QtWidgets.QLineEdit(self.groupTMiniConn)
        self.edtTMiniIp.setObjectName("edtTMiniIp")
        self.edtTMiniIp.setText("192.168.2.128")
        tmini_conn_layout.addWidget(self.edtTMiniIp, 0, 1, 1, 1)

        self.labelTMiniPort = QtWidgets.QLabel(self.groupTMiniConn)
        self.labelTMiniPort.setObjectName("labelTMiniPort")
        tmini_conn_layout.addWidget(self.labelTMiniPort, 1, 0, 1, 1)

        self.edtTMiniPort = QtWidgets.QLineEdit(self.groupTMiniConn)
        self.edtTMiniPort.setObjectName("edtTMiniPort")
        self.edtTMiniPort.setText("2114")
        tmini_conn_layout.addWidget(self.edtTMiniPort, 1, 1, 1, 1)

        self.labelTMiniDisplay = QtWidgets.QLabel(self.groupTMiniConn)
        self.labelTMiniDisplay.setObjectName("labelTMiniDisplay")
        tmini_conn_layout.addWidget(self.labelTMiniDisplay, 2, 0, 1, 1)

        self.comboTMiniDisplay = QtWidgets.QComboBox(self.groupTMiniConn)
        self.comboTMiniDisplay.setObjectName("comboTMiniDisplay")
        self.comboTMiniDisplay.addItems(["intensity", "depth", "X-Y", "X-Z", "Y-Z"])
        tmini_conn_layout.addWidget(self.comboTMiniDisplay, 2, 1, 1, 1)

        self.bnTMiniOpen = QtWidgets.QPushButton(self.groupTMiniConn)
        self.bnTMiniOpen.setObjectName("bnTMiniOpen")
        tmini_conn_layout.addWidget(self.bnTMiniOpen, 3, 0, 1, 1)

        self.bnTMiniClose = QtWidgets.QPushButton(self.groupTMiniConn)
        self.bnTMiniClose.setEnabled(False)
        self.bnTMiniClose.setObjectName("bnTMiniClose")
        tmini_conn_layout.addWidget(self.bnTMiniClose, 3, 1, 1, 1)

        tmini_layout.addWidget(self.groupTMiniConn)

        self.groupTMiniGrab = QtWidgets.QGroupBox(self.tabTMini)
        self.groupTMiniGrab.setEnabled(False)
        self.groupTMiniGrab.setObjectName("groupTMiniGrab")
        tmini_grab_layout = QtWidgets.QGridLayout(self.groupTMiniGrab)
        tmini_grab_layout.setContentsMargins(8, 16, 8, 8)
        tmini_grab_layout.setSpacing(8)

        self.bnTMiniStart = QtWidgets.QPushButton(self.groupTMiniGrab)
        self.bnTMiniStart.setEnabled(False)
        self.bnTMiniStart.setObjectName("bnTMiniStart")
        tmini_grab_layout.addWidget(self.bnTMiniStart, 0, 0, 1, 1)

        self.bnTMiniStop = QtWidgets.QPushButton(self.groupTMiniGrab)
        self.bnTMiniStop.setEnabled(False)
        self.bnTMiniStop.setObjectName("bnTMiniStop")
        tmini_grab_layout.addWidget(self.bnTMiniStop, 0, 1, 1, 1)

        self.labelTMiniStatus = QtWidgets.QLabel(self.groupTMiniGrab)
        self.labelTMiniStatus.setObjectName("labelTMiniStatus")
        self.labelTMiniStatus.setWordWrap(True)
        tmini_grab_layout.addWidget(self.labelTMiniStatus, 1, 0, 1, 2)

        tmini_layout.addWidget(self.groupTMiniGrab)
        tmini_layout.addStretch(1)

        self.sideTabs.addTab(self.tabTMini, "")
        side.addWidget(self.sideTabs)
        root.addWidget(self.sidePanel, 0)

        outer.addWidget(content, 1)

        # ===== Bottom Excel-style task bar =====
        self.taskBar = QtWidgets.QFrame(self.centralwidget)
        self.taskBar.setObjectName("taskBar")
        self.taskBar.setFixedHeight(36)
        task_layout = QtWidgets.QHBoxLayout(self.taskBar)
        task_layout.setContentsMargins(12, 0, 12, 0)
        task_layout.setSpacing(0)

        self.taskTabs = QtWidgets.QTabBar(self.taskBar)
        self.taskTabs.setObjectName("taskTabs")
        self.taskTabs.setExpanding(False)
        self.taskTabs.setDrawBase(False)
        self.taskTabs.setUsesScrollButtons(False)
        self.taskTabs.addTab("Task 1")
        self.taskTabs.addTab("Task 2")
        self.taskTabs.addTab("Task 3")
        self.taskTabs.setCurrentIndex(0)
        task_layout.addWidget(self.taskTabs)
        task_layout.addStretch(1)

        outer.addWidget(self.taskBar, 0)

        Bearing.setCentralWidget(self.centralwidget)
        Bearing.setStyleSheet(APP_STYLESHEET)

        # Style detection lines (Qt stylesheet class attribute is unreliable)
        for line in self.detectionLines:
            line.setStyleSheet(
                "color: #c9d1d9; font-size: 12px;"
                "font-family: 'Cascadia Mono', 'Consolas', monospace;"
                "background-color: #0d1117; border: 1px solid #30363d;"
                "border-radius: 4px; padding: 6px 8px; min-height: 18px;"
            )

        self.retranslateUi(Bearing)
        QtCore.QMetaObject.connectSlotsByName(Bearing)

    def retranslateUi(self, Bearing):
        _translate = QtCore.QCoreApplication.translate
        Bearing.setWindowTitle(_translate("Bearing", "AITS ROBOT"))
        self.titleLabel.setText(_translate("Bearing", "AITS ROBOT"))
        self.subtitleLabel.setText(_translate("Bearing", "Camera inspection console"))
        self.liveCaption.setText(
            _translate("Bearing", "LIVE CAMERA  ·  scroll zoom · drag pan · double-click reset")
        )
        self.resultCaption.setText(
            _translate("Bearing", "INFERENCE RESULT  ·  scroll zoom · drag pan · double-click reset")
        )
        self.checkbtn.setText(_translate("Bearing", "CHECK"))
        self.groupBox_2.setTitle(_translate("Bearing", "Processing Time"))
        self.groupDetection.setTitle(_translate("Bearing", "Detection Info"))
        self.groupInit.setTitle(_translate("Bearing", "Initialization"))
        self.bnClose.setText(_translate("Bearing", "Turn off"))
        self.bnOpen.setText(_translate("Bearing", "Turn on"))
        self.bnEnum.setText(_translate("Bearing", "Find device"))
        self.groupGrab.setTitle(_translate("Bearing", "Collection"))
        self.bnSaveImage.setText(_translate("Bearing", "Save image"))
        self.radioContinueMode.setText(_translate("Bearing", "Continuous"))
        self.radioTriggerMode.setText(_translate("Bearing", "Trigger"))
        self.bnStop.setText(_translate("Bearing", "Stop"))
        self.bnStart.setText(_translate("Bearing", "Start"))
        self.bnSoftwareTrigger.setText(_translate("Bearing", "Software trigger"))
        self.groupParam.setTitle(_translate("Bearing", "Parameter"))
        self.label_6.setText(_translate("Bearing", "Frame rate"))
        self.edtGain.setText(_translate("Bearing", "0"))
        self.label_7.setText(_translate("Bearing", "Gain"))
        self.label_8.setText(_translate("Bearing", "Exposure"))
        self.edtExposureTime.setText(_translate("Bearing", "0"))
        self.bnGetParam.setText(_translate("Bearing", "Get"))
        self.bnSetParam.setText(_translate("Bearing", "Set"))
        self.edtFrameRate.setText(_translate("Bearing", "0"))
        self.raw.setText(_translate("Bearing", "No signal"))
        self.result.setText(_translate("Bearing", "No result"))
        self.ComboDevices.setPlaceholderText(_translate("Bearing", "Select camera…"))
        self.sideTabs.setTabText(0, _translate("Bearing", "Inference"))
        self.sideTabs.setTabText(1, _translate("Bearing", "Camera"))
        self.sideTabs.setTabText(2, _translate("Bearing", "T-Mini"))
        self.groupTMiniConn.setTitle(_translate("Bearing", "Connection"))
        self.labelTMiniIp.setText(_translate("Bearing", "IP address"))
        self.labelTMiniPort.setText(_translate("Bearing", "Stream port"))
        self.labelTMiniDisplay.setText(_translate("Bearing", "Preview"))
        self.bnTMiniOpen.setText(_translate("Bearing", "Connect"))
        self.bnTMiniClose.setText(_translate("Bearing", "Disconnect"))
        self.groupTMiniGrab.setTitle(_translate("Bearing", "Stream"))
        self.bnTMiniStart.setText(_translate("Bearing", "Start"))
        self.bnTMiniStop.setText(_translate("Bearing", "Stop"))
        self.labelTMiniStatus.setText(_translate("Bearing", "Default camera for Task 1"))
        for i in range(5):
            self.detectionLines[i].setText(_translate("Bearing", "—"))


if __name__ == "__main__":
    import sys

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    Bearing = QtWidgets.QMainWindow()
    ui = Ui_Bearing()
    ui.setupUi(Bearing)
    Bearing.show()
    sys.exit(app.exec_())
