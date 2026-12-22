"""Thu ảnh BGR từ webcam hoặc HIKROBOT qua MVS SDK."""

import ctypes
import importlib
import os
import subprocess
from ipaddress import IPv4Address
from pathlib import Path
import sys
from contextlib import contextmanager
from threading import Condition, Thread

import cv2
import numpy as np


def _check(result, operation):
    if result:
        raise OSError(f"Hikrobot {operation}: 0x{result & 0xFFFFFFFF:08x}")


def ethernet_hosts():
    """Resolve active wired IPv4 addresses at discovery time, even after DHCP changes."""
    if os.name != "nt":
        return set()
    script = """
    foreach ($nic in [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
        if ($nic.OperationalStatus -eq 'Up' -and $nic.NetworkInterfaceType -eq 'Ethernet') {
            foreach ($ip in $nic.GetIPProperties().UnicastAddresses) {
                if ($ip.Address.AddressFamily -eq 'InterNetwork') { $ip.Address.IPAddressToString }
            }
        }
    }
    """
    try:
        output = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=5, text=True,
        )
        return {int(IPv4Address(ip)) for ip in output.split()}
    except (ValueError, OSError, subprocess.SubprocessError):
        return set()


def preferred_interface(infos, index, gige_type, wired=None):
    """Ưu tiên card mạng cùng subnet khi nhiều card thấy cùng địa chỉ MAC."""
    selected = infos[index]
    if selected.nTLayerType != gige_type:
        return index
    mac = (selected.nMacAddrHigh, selected.nMacAddrLow)
    if mac == (0, 0):
        return index
    candidates = []
    for i in [index, *range(len(infos))]:
        info = infos[i]
        if info.nTLayerType != gige_type or (info.nMacAddrHigh, info.nMacAddrLow) != mac:
            continue
        net = info.SpecialInfo.stGigEInfo
        mask = net.nCurrentSubNetMask
        if mask and net.nNetExport and not ((net.nCurrentIp ^ net.nNetExport) & mask):
            if i not in candidates:
                candidates.append(i)
    if not candidates:
        return index
    if wired is None and len(candidates) > 1:
        wired = ethernet_hosts()
    for i in candidates:
        if wired and infos[i].SpecialInfo.stGigEInfo.nNetExport in wired:
            return i
    return candidates[0]


class HikrobotCamera:
    def __init__(self, index, sdk_path):
        if sdk_path is None and os.getenv("MVCAM_COMMON_RUNENV"):
            sdk_path = Path(os.environ["MVCAM_COMMON_RUNENV"]) / "Samples/Python/MvImport"
        if sdk_path is not None:
            if not (sdk_path / "MvCameraControl_class.py").is_file():
                raise OSError(f"MVS Python bindings missing: {sdk_path}")
            sys.path.insert(0, str(sdk_path))
        try:
            self.sdk = importlib.import_module("MvCameraControl_class")
        except (ImportError, OSError) as error:
            raise OSError("Install Hikrobot MVS and provide --sdk-path to MvImport") from error
        finally:
            if sdk_path is not None:
                sys.path.pop(0)
        sdk = self.sdk
        self.last_frame_number = None
        self.on_drop = None
        self.camera = sdk.MvCamera()
        self.initialized = self.created = self.opened = self.grabbing = False
        try:
            _check(sdk.MvCamera.MV_CC_Initialize(), "initialize")
            self.initialized = True
            devices = sdk.MV_CC_DEVICE_INFO_LIST()
            _check(
                sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_GIGE_DEVICE | sdk.MV_USB_DEVICE, devices),
                "enumerate",
            )
            if not 0 <= index < devices.nDeviceNum:
                raise OSError(f"Hikrobot index {index} unavailable ({devices.nDeviceNum} devices)")
            infos = [
                ctypes.cast(devices.pDeviceInfo[i], ctypes.POINTER(sdk.MV_CC_DEVICE_INFO)).contents
                for i in range(devices.nDeviceNum)
            ]
            info = infos[preferred_interface(infos, index, sdk.MV_GIGE_DEVICE)]
            self.identity = (info.nTLayerType, info.nMacAddrHigh, info.nMacAddrLow)
            _check(self.camera.MV_CC_CreateHandle(info), "create handle")
            self.created = True
            _check(self.camera.MV_CC_OpenDevice(), "open")
            self.opened = True
            if info.nTLayerType == sdk.MV_GIGE_DEVICE:
                packet = self.camera.MV_CC_GetOptimalPacketSize()
                if packet > 0:
                    _check(
                        self.camera.MV_CC_SetIntValue("GevSCPSPacketSize", packet),
                        "set GigE packet size",
                    )
            _check(self.camera.MV_CC_SetEnumValue("TriggerMode", 0), "disable trigger")
            _check(self.camera.MV_CC_StartGrabbing(), "start grabbing")
            self.grabbing = True
        except BaseException:
            self.close()
            raise

    def read(self, *, fresh=False, preview=False):
        self.lost_packets = 0
        if fresh:
            _check(self.camera.MV_CC_ClearImageBuffer(), "clear buffered frames")
        sdk = self.sdk
        data = sdk.MV_FRAME_OUT()
        result = self.camera.MV_CC_GetImageBuffer(data, 1000)
        if result & 0xFFFFFFFF == sdk.MV_E_NODATA:
            return None
        _check(result, "read frame")
        try:
            info = data.stFrameInfo
            w, h = info.nWidth, info.nHeight
            if not w or not h or not data.pBufAddr:
                return None
            frame_number = getattr(info, "nFrameNum", None)
            if frame_number and frame_number == self.last_frame_number:
                return None
            self.last_frame_number = frame_number
            fmt = info.enPixelType
            lost = getattr(info, "nLostPacket", 0)
            mono_or_bayer = (
                sdk.PixelType_Gvsp_Mono8,
                sdk.PixelType_Gvsp_BayerGR8,
                sdk.PixelType_Gvsp_BayerRG8,
                sdk.PixelType_Gvsp_BayerGB8,
                sdk.PixelType_Gvsp_BayerBG8,
            )
            minimum = 1
            if fmt in mono_or_bayer:
                minimum = w * h
            elif fmt in (sdk.PixelType_Gvsp_BGR8_Packed, sdk.PixelType_Gvsp_RGB8_Packed):
                minimum = w * h * 3
            self.lost_packets = lost
            if lost or info.nFrameLen < minimum:
                message = (
                    f"HIK dropped frame {frame_number}: nLostPacket={lost}, "
                    f"bytes={info.nFrameLen}, expected >= {minimum}"
                )
                if self.on_drop:
                    self.on_drop(message)
                elif sys.stderr is not None:
                    print(message, file=sys.stderr, flush=True)
                if not preview or info.nFrameLen < minimum:
                    return None
            # BasicDemo copies the payload and releases the SDK buffer before conversion.
            raw = np.ctypeslib.as_array(data.pBufAddr, shape=(info.nFrameLen,)).copy()
        finally:
            _check(self.camera.MV_CC_FreeImageBuffer(data), "release frame")
        if fmt == sdk.PixelType_Gvsp_Mono8 and raw.size == w * h:
            return cv2.cvtColor(raw.reshape(h, w), cv2.COLOR_GRAY2BGR)
        if fmt == sdk.PixelType_Gvsp_BGR8_Packed and raw.size == w * h * 3:
            return raw.reshape(h, w, 3)
        output = np.empty((h, w, 3), dtype=np.uint8)
        if preview:
            params = sdk.MV_CC_PIXEL_CONVERT_PARAM()
            convert = self.camera.MV_CC_ConvertPixelType
        else:
            params = sdk.MV_CC_PIXEL_CONVERT_PARAM_EX()
            convert = self.camera.MV_CC_ConvertPixelTypeEx
        params.nWidth, params.nHeight = w, h
        params.enSrcPixelType, params.enDstPixelType = fmt, sdk.PixelType_Gvsp_BGR8_Packed
        params.pSrcData = raw.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        params.nSrcDataLen = raw.nbytes
        params.pDstBuffer = output.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        params.nDstBufferSize = output.nbytes
        _check(convert(params), "convert to BGR")
        if params.nDstLen == output.nbytes:
            return output
        return None

    def close(self):
        if self.grabbing:
            self.camera.MV_CC_StopGrabbing()
        if self.opened:
            self.camera.MV_CC_CloseDevice()
        if self.created:
            self.camera.MV_CC_DestroyHandle()
        if self.initialized:
            self.sdk.MvCamera.MV_CC_Finalize()
        self.initialized = self.created = self.opened = self.grabbing = False


@contextmanager
def open_preview_camera(backend, index, sdk_path=None, *, on_drop=None):
    """Đọc liên tục để giao diện chỉ phải xử lý frame mới nhất."""
    if backend != "hikrobot":
        raise ValueError("Continuous preview requires Hikrobot")
    from contextlib import ExitStack

    with ExitStack() as resources:
        camera = HikrobotCamera(index, sdk_path)
        camera.on_drop = on_drop
        resources.callback(camera.close)
        changed = Condition()
        stopped = False
        error = None
        latest = None
        requested = delivered = 0

        def acquire():
            nonlocal latest, delivered, error
            generation = 0
            # BasicDemo Work_thread: keep grabbing on timeouts, copy the
            # SDK buffer before releasing it and retain only the latest image.
            try:
                while True:
                    with changed:
                        if stopped:
                            return
                        flush = generation != requested
                        generation = requested
                    frame = camera.read(preview=True, fresh=flush)
                    if frame is None:
                        continue
                    with changed:
                        latest = (frame, camera.lost_packets)
                        delivered = generation
                        changed.notify()
            except Exception as exc:
                with changed:
                    error = exc
                    changed.notify()

        def read(*, fresh=False):
            nonlocal requested, latest
            with changed:
                if fresh:
                    requested += 1
                # Only the live view may use frames flagged for packet loss.
                ready = changed.wait_for(
                    lambda: (
                        error is not None
                        or (
                            latest is not None
                            and delivered == requested
                            and (not fresh or not latest[1])
                        )
                    ),
                    timeout=2.5,
                )
                if error is not None:
                    raise OSError(str(error)) from error
                if not ready:
                    return None
                (frame, read.lost_packets), latest = latest, None
                return frame

        thread = Thread(target=acquire, name="Hikrobot acquisition")
        thread.start()
        try:
            yield read
        finally:
            with changed:
                stopped = True
                changed.notify_all()
            thread.join()


@contextmanager
def open_camera(backend, index, sdk_path=None):
    """Cấp hàm đọc frame và đóng camera kể cả khi xử lý ảnh gặp lỗi."""
    if backend == "hikrobot":
        camera = HikrobotCamera(index, sdk_path)
        try:
            yield camera.read
        finally:
            camera.close()
    else:
        camera = cv2.VideoCapture(index)
        try:
            if not camera.isOpened():
                raise OSError(f"Cannot open webcam index {index}")

            def read():
                success, frame = camera.read()
                if success:
                    return frame
                return None

            yield read
        finally:
            camera.release()
