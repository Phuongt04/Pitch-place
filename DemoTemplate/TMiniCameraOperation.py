# -*- coding: utf-8 -*-
"""Visionary-T Mini camera operation for BasicDemo UI."""

import threading
import time
import traceback

import cv2
import numpy as np
from PyQt5 import QtGui
from PyQt5.QtCore import Qt

from python_base.Control import Control
from python_base.Stream import Streaming
from python_base.Streaming import Data
from python_base.Streaming.BlobServerConfiguration import BlobClientConfig
from python_base.Usertypes import FrontendMode
from shared.python.devices_config import get_device_config
from pointcloud_visualizer import (
    build_point_cloud,
    depth_to_colormap,
    get_valid_points,
    project_point_cloud,
)

from src.process import Monitor


class TMiniCameraOperation:
    """Connect / stream Visionary-T Mini and expose the latest RGB preview frame."""

    def __init__(
        self,
        ip_address="192.168.2.128",
        streaming_port=2114,
        transport_protocol="TCP",
        device_type="Visionary-T Mini",
        display_mode="intensity",
    ):
        self.ip_address = ip_address
        self.streaming_port = int(streaming_port)
        self.transport_protocol = transport_protocol
        self.device_type = device_type
        self.display_mode = display_mode  # intensity | depth | X-Y | X-Z | Y-Z

        self.cola_protocol, self.control_port, _ = get_device_config(device_type)

        self.device_control = None
        self.streaming_settings = None
        self.streaming_device = None

        self.b_open_device = False
        self.b_start_grabbing = False
        self.b_exit = False
        self.b_thread_closed = False
        self.h_thread_handle = None

        self.buf_lock = threading.Lock()
        self.monitor = Monitor()
        self.raw_points_map = None
        self.currentImg = None
        self.currentDepth = None  # float32 HxW original distance map
        self.processedTime = -1
        self.frame_number = 0
        self.last_error = ""

    def Open_device(self):
        if self.b_open_device:
            return 0

        try:
            self.device_control = Control(self.ip_address, self.cola_protocol, self.control_port)
            self.device_control.open()
            self.device_control.login(Control.USERLEVEL_SERVICE, "CUST_SERV")

            self.streaming_settings = BlobClientConfig(self.device_control)
            self.streaming_settings.setTransportProtocol(self.streaming_settings.PROTOCOL_TCP)
            self.streaming_settings.setBlobTcpPort(self.streaming_port)

            self.streaming_device = Streaming(self.ip_address, self.streaming_port)
            self.streaming_device.openStream()

            self.device_control.setFrontendMode(FrontendMode.Continuous)
            self.device_control.logout()

            # Warm-up dummy frame for Visionary-T Mini
            if self.device_type == "Visionary-T Mini":
                try:
                    self.streaming_device.getFrame()
                except Exception:
                    pass

            self.b_open_device = True
            self.last_error = ""
            print("T-Mini open device successfully: {}".format(self.ip_address))
            return 0
        except Exception as exc:
            self.last_error = str(exc)
            traceback.print_exc()
            self._cleanup_partial_open()
            return -1

    def Start_grabbing(self, winHandle=None, widgets=None):
        if not self.b_open_device:
            return -1
        if self.b_start_grabbing:
            return 0

        self.b_exit = False
        self.b_start_grabbing = True
        self.h_thread_handle = threading.Thread(target=self.Work_thread, args=(), daemon=True)
        self.h_thread_handle.start()
        self.b_thread_closed = True
        print("T-Mini start grabbing successfully!")
        return 0

    def Stop_grabbing(self):
        if not self.b_start_grabbing:
            return 0

        self.b_exit = True
        if self.b_thread_closed and self.h_thread_handle is not None:
            self.h_thread_handle.join(timeout=2.0)
            self.b_thread_closed = False
            self.h_thread_handle = None

        self.b_start_grabbing = False
        print("T-Mini stop grabbing successfully!")
        return 0

    def Close_device(self):
        self.Stop_grabbing()
        try:
            if self.streaming_device is not None:
                if self.device_control is not None:
                    try:
                        self.device_control.login(Control.USERLEVEL_AUTH_CLIENT, "CLIENT")
                    except Exception:
                        pass
                self.streaming_device.closeStream()
                if self.streaming_settings is not None:
                    self.streaming_settings.setBlobTcpPort(2114)
                if self.device_control is not None:
                    try:
                        self.device_control.logout()
                    except Exception:
                        pass
        except Exception:
            traceback.print_exc()

        try:
            if self.device_control is not None:
                self.device_control.close()
        except Exception:
            traceback.print_exc()

        self.device_control = None
        self.streaming_settings = None
        self.streaming_device = None
        self.b_open_device = False
        self.b_start_grabbing = False
        self.b_exit = True
        print("T-Mini close device successfully!")
        return 0

    def _cleanup_partial_open(self):
        try:
            if self.streaming_device is not None:
                self.streaming_device.closeStream()
        except Exception:
            pass
        try:
            if self.device_control is not None:
                self.device_control.close()
        except Exception:
            pass
        self.streaming_device = None
        self.streaming_settings = None
        self.device_control = None
        self.b_open_device = False

    def Work_thread(self):
        sensor_data = Data.Data()
        while not self.b_exit:
            try:
                start_time = time.time()
                self.streaming_device.getFrame()
                whole_frame = self.streaming_device.frame
                if whole_frame is None:
                    continue

                if hasattr(whole_frame, "copy"):
                    frame_copy = whole_frame.copy()
                else:
                    frame_copy = bytes(whole_frame)

                sensor_data.read(frame_copy, convertToMM=False)
                if not sensor_data.hasDepthMap:
                    continue

                preview = self._build_preview(sensor_data)
                with self.buf_lock:
                    self.currentImg = preview
                    self.frame_number = sensor_data.depthmap.frameNumber
                    self.processedTime = time.time() - start_time

            except Exception as exc:
                if self.b_exit:
                    break
                self.last_error = str(exc)
                print("T-Mini grab error: {}".format(exc))
                time.sleep(0.05)

    def _build_preview(self, sensor_data):
        height = sensor_data.cameraParams.height
        width = sensor_data.cameraParams.width
        mode = self.display_mode.lower().replace("-", "")

        # Always keep original metric depth for process.py averaging
        depth_vis_bgr, depth_raw = depth_to_colormap(sensor_data, height, width)
        self.currentDepth = depth_raw

        if mode == "depth":
            rgb = cv2.cvtColor(depth_vis_bgr, cv2.COLOR_BGR2RGB)
        elif mode in ("xy", "xz", "yz"):
            point_cloud = build_point_cloud(sensor_data, self.device_type)
            points = get_valid_points(point_cloud)
            # Use a square canvas for clearer orthogonal views
            canvas_size = max(width, height, 480)
            bgr, self.raw_points_map = project_point_cloud(
                points,
                plane=mode,
                width=canvas_size,
                height=canvas_size,
            )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            data = np.array(sensor_data.depthmap.intensity, dtype=np.float32).reshape(height, width)
            valid = data > 0
            gray = np.zeros((height, width), dtype=np.uint8)
            if np.any(valid):
                imin = data[valid].min()
                imax = data[valid].max()
                if imax > imin:
                    gray[valid] = ((data[valid] - imin) / (imax - imin) * 255).astype(np.uint8)
                else:
                    gray[valid] = 128
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        return np.ascontiguousarray(rgb)

    def Process_image(self):
        if self.currentImg is None:
            return None
        if self.currentDepth is None:
            depth = None
        else:
            depth = self.currentDepth.copy()
        return self.monitor.Detect(self.currentImg, "tmini", depth_map=depth)

    def showImage(self, widget, img):
        if img is None:
            return
        if widget.width() <= 0 or widget.height() <= 0:
            return

        img_np = np.ascontiguousarray(img)
        if img_np.ndim == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        h, w = img_np.shape[:2]
        bytes_per_line = img_np.strides[0]
        qimage = QtGui.QImage(img_np.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888).copy()
        pixmap = QtGui.QPixmap.fromImage(qimage)

        if hasattr(widget, "setImage"):
            widget.setImage(pixmap)
            return

        scaled = pixmap.scaled(
            widget.width(),
            widget.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        widget.setPixmap(scaled)

    def update_time(self, fps_label):
        if self.processedTime != -1:
            fps_label.setText("{:.4f}".format(self.processedTime))
        else:
            fps_label.setText("0.00")
