# -- coding: utf-8 --
import sys
import threading
import msvcrt
import numpy as np
import time
import os
import inspect
import ctypes
from ctypes import *
import cv2

from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from PyQt5 import QtGui
from src.process import Monitor
from pathlib import Path

_mvs_root = Path(os.environ.get("MVCAM_COMMON_RUNENV") or r"C:\Program Files (x86)\MVS\Development")
for _bindings in (
    _mvs_root / "Samples/Python/MvImport",
    Path(__file__).resolve().parents[1] / "MvImport",
):
    if (_bindings / "CameraParams_header.py").is_file():
        sys.path.insert(0, str(_bindings))
        break

from CameraParams_header import *
from MvCameraControl_class import *
from PixelType_header import *


# 强制关闭线程
def Async_raise(tid, exctype):
    tid = ctypes.c_long(tid)
    if not inspect.isclass(exctype):
        exctype = type(exctype)
    res = ctypes.pythonapi.PyThreadState_SetAsyncExc(tid, ctypes.py_object(exctype))
    if res == 0:
        raise ValueError("invalid thread id")
    elif res != 1:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(tid, None)
        raise SystemError("PyThreadState_SetAsyncExc failed")


# 停止线程
def Stop_thread(thread):
    Async_raise(thread.ident, SystemExit)


# 转为16进制字符串
def To_hex_str(num):
    chaDic = {10: "a", 11: "b", 12: "c", 13: "d", 14: "e", 15: "f"}
    hexStr = ""
    if num < 0:
        num = num + 2**32
    while num >= 16:
        digit = num % 16
        hexStr = chaDic.get(digit, str(digit)) + hexStr
        num //= 16
    hexStr = chaDic.get(num, str(num)) + hexStr
    return hexStr


# 是否是Mono图像
def Is_mono_data(enGvspPixelType):
    return (
        PixelType_Gvsp_Mono8 == enGvspPixelType
        or PixelType_Gvsp_Mono10 == enGvspPixelType
        or PixelType_Gvsp_Mono10_Packed == enGvspPixelType
        or PixelType_Gvsp_Mono12 == enGvspPixelType
        or PixelType_Gvsp_Mono12_Packed == enGvspPixelType
    )


# 是否是彩色图像
def Is_color_data(enGvspPixelType):
    return (
        PixelType_Gvsp_BayerGR8 == enGvspPixelType
        or PixelType_Gvsp_BayerRG8 == enGvspPixelType
        or PixelType_Gvsp_BayerGB8 == enGvspPixelType
        or PixelType_Gvsp_BayerBG8 == enGvspPixelType
        or PixelType_Gvsp_BayerGR10 == enGvspPixelType
        or PixelType_Gvsp_BayerRG10 == enGvspPixelType
        or PixelType_Gvsp_BayerGB10 == enGvspPixelType
        or PixelType_Gvsp_BayerBG10 == enGvspPixelType
        or PixelType_Gvsp_BayerGR12 == enGvspPixelType
        or PixelType_Gvsp_BayerRG12 == enGvspPixelType
        or PixelType_Gvsp_BayerGB12 == enGvspPixelType
        or PixelType_Gvsp_BayerBG12 == enGvspPixelType
        or PixelType_Gvsp_BayerGR10_Packed == enGvspPixelType
        or PixelType_Gvsp_BayerRG10_Packed == enGvspPixelType
        or PixelType_Gvsp_BayerGB10_Packed == enGvspPixelType
        or PixelType_Gvsp_BayerBG10_Packed == enGvspPixelType
        or PixelType_Gvsp_BayerGR12_Packed == enGvspPixelType
        or PixelType_Gvsp_BayerRG12_Packed == enGvspPixelType
        or PixelType_Gvsp_BayerGB12_Packed == enGvspPixelType
        or PixelType_Gvsp_BayerBG12_Packed == enGvspPixelType
        or PixelType_Gvsp_YUV422_Packed == enGvspPixelType
        or PixelType_Gvsp_YUV422_YUYV_Packed == enGvspPixelType
    )


# Mono图像转为python数组
def Mono_numpy(data, nWidth, nHeight):
    data_ = np.frombuffer(data, count=int(nWidth * nHeight), dtype=np.uint8, offset=0)
    data_mono_arr = data_.reshape(nHeight, nWidth)
    numArray = np.zeros([nHeight, nWidth, 1], "uint8")
    numArray[:, :, 0] = data_mono_arr
    return numArray


# 彩色图像转为python数组
def Color_numpy(data, nWidth, nHeight):
    # Tách dữ liệu RGB khỏi bộ đệm mà SDK sẽ dùng lại.
    return (
        np.frombuffer(data, dtype=np.uint8, count=nWidth * nHeight * 3)
        .reshape(nHeight, nWidth, 3)
        .copy()
    )


# 相机操作类
class CameraOperation:
    def __init__(
        self,
        obj_cam,
        st_device_list,
        n_connect_num=0,
        b_open_device=False,
        b_start_grabbing=False,
        h_thread_handle=None,
        b_thread_closed=False,
        st_frame_info=None,
        b_exit=False,
        b_save_bmp=False,
        b_save_jpg=False,
        buf_save_image=None,
        n_save_image_size=0,
        n_win_gui_id=0,
        frame_rate=0,
        exposure_time=0,
        gain=0,
    ):

        self.obj_cam = obj_cam
        self.st_device_list = st_device_list
        self.n_connect_num = n_connect_num
        self.b_open_device = b_open_device
        self.b_start_grabbing = b_start_grabbing
        self.b_thread_closed = b_thread_closed
        self.st_frame_info = st_frame_info
        self.b_exit = b_exit
        self.b_save_bmp = b_save_bmp
        self.b_save_jpg = b_save_jpg
        self.buf_save_image = buf_save_image
        self.n_save_image_size = n_save_image_size
        self.h_thread_handle = h_thread_handle
        self.frame_rate = frame_rate
        self.exposure_time = exposure_time
        self.gain = gain
        self.buf_lock = threading.Lock()  # 取图和存图的buffer锁

        self.monitor = Monitor()
        self.currentImg = None
        self.on_frame = None
        self.flush_requested = threading.Event()
        self.processedTime = -1

    def Open_device(self):
        if not self.b_open_device:
            if self.n_connect_num < 0:
                return MV_E_CALLORDER

            # ch:选择设备并创建句柄 | en:Select device and create handle
            nConnectionNum = int(self.n_connect_num)
            stDeviceList = cast(
                self.st_device_list.pDeviceInfo[int(nConnectionNum)], POINTER(MV_CC_DEVICE_INFO)
            ).contents
            self.obj_cam = MvCamera()
            ret = self.obj_cam.MV_CC_CreateHandle(stDeviceList)
            if ret != 0:
                self.obj_cam.MV_CC_DestroyHandle()
                return ret

            ret = self.obj_cam.MV_CC_OpenDevice()
            if ret != 0:
                return ret
            print("open device successfully!")
            self.b_open_device = True
            self.b_thread_closed = False

            # ch:探测网络最佳包大小(只对GigE相机有效) | en:Detection network optimal package size(It only works for the GigE camera)
            if (
                stDeviceList.nTLayerType == MV_GIGE_DEVICE
                or stDeviceList.nTLayerType == MV_GENTL_GIGE_DEVICE
            ):
                nPacketSize = self.obj_cam.MV_CC_GetOptimalPacketSize()
                if int(nPacketSize) > 0:
                    ret = self.obj_cam.MV_CC_SetIntValue("GevSCPSPacketSize", nPacketSize)
                    if ret != 0:
                        print("warning: set packet size fail! ret[0x%x]" % ret)
                else:
                    print("warning: set packet size fail! ret[0x%x]" % nPacketSize)

            stBool = c_bool(False)
            ret = self.obj_cam.MV_CC_GetBoolValue("AcquisitionFrameRateEnable", stBool)
            if ret != 0:
                print("get acquisition frame rate enable fail! ret[0x%x]" % ret)

            # ch:设置触发模式为off | en:Set trigger mode as off
            ret = self.obj_cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
            if ret != 0:
                print("set trigger mode fail! ret[0x%x]" % ret)
            return MV_OK

    # 开始取图
    def Start_grabbing(self, winHandle, widgets):
        if not self.b_start_grabbing and self.b_open_device:
            self.b_exit = False
            ret = self.obj_cam.MV_CC_StartGrabbing()
            if ret != 0:
                return ret
            self.b_start_grabbing = True
            print("start grabbing successfully!")
            self.h_thread_handle = threading.Thread(
                target=CameraOperation.Work_thread, args=(self, winHandle, widgets)
            )
            self.h_thread_handle.start()
            self.b_thread_closed = True
            return MV_OK

        return MV_E_CALLORDER

    # 停止取图
    def Stop_grabbing(self):
        if self.b_start_grabbing and self.b_open_device:
            # 退出线程
            if self.b_thread_closed:
                self.b_exit = True
                self.h_thread_handle.join()
                self.b_thread_closed = False
            ret = self.obj_cam.MV_CC_StopGrabbing()
            if ret != 0:
                return ret
            print("stop grabbing successfully!")
            self.b_start_grabbing = False
            self.b_exit = True
            return MV_OK
        else:
            return MV_E_CALLORDER

    # 关闭相机
    def Close_device(self):
        if self.b_open_device:
            # 退出线程
            if self.b_thread_closed:
                self.b_exit = True
                self.h_thread_handle.join()
                self.b_thread_closed = False
            ret = self.obj_cam.MV_CC_CloseDevice()
            if ret != 0:
                return ret

        # ch:销毁句柄 | Destroy handle
        self.obj_cam.MV_CC_DestroyHandle()
        self.b_open_device = False
        self.b_start_grabbing = False
        self.b_exit = True
        print("close device successfully!")

        return MV_OK

    # 设置触发模式
    def Set_trigger_mode(self, is_trigger_mode):
        if not self.b_open_device:
            return MV_E_CALLORDER

        if not is_trigger_mode:
            ret = self.obj_cam.MV_CC_SetEnumValue("TriggerMode", 0)
            if ret != 0:
                return ret
        else:
            ret = self.obj_cam.MV_CC_SetEnumValue("TriggerMode", 1)
            if ret != 0:
                return ret
            ret = self.obj_cam.MV_CC_SetEnumValue("TriggerSource", 0)
            if ret != 0:
                return ret

        return MV_OK

    # 软触发一次
    def Trigger_once(self):
        if self.b_open_device:
            return self.obj_cam.MV_CC_SetCommandValue("TriggerSoftware")

    # 获取参数
    def Get_parameter(self):
        if self.b_open_device:
            stFloatParam_FrameRate = MVCC_FLOATVALUE()
            memset(byref(stFloatParam_FrameRate), 0, sizeof(MVCC_FLOATVALUE))
            stFloatParam_exposureTime = MVCC_FLOATVALUE()
            memset(byref(stFloatParam_exposureTime), 0, sizeof(MVCC_FLOATVALUE))
            stFloatParam_gain = MVCC_FLOATVALUE()
            memset(byref(stFloatParam_gain), 0, sizeof(MVCC_FLOATVALUE))
            ret = self.obj_cam.MV_CC_GetFloatValue("AcquisitionFrameRate", stFloatParam_FrameRate)
            if ret != 0:
                return ret
            self.frame_rate = stFloatParam_FrameRate.fCurValue

            ret = self.obj_cam.MV_CC_GetFloatValue("ExposureTime", stFloatParam_exposureTime)
            if ret != 0:
                return ret
            self.exposure_time = stFloatParam_exposureTime.fCurValue

            ret = self.obj_cam.MV_CC_GetFloatValue("Gain", stFloatParam_gain)
            if ret != 0:
                return ret
            self.gain = stFloatParam_gain.fCurValue

            return MV_OK

    # 设置参数
    def Set_parameter(self, frameRate, exposureTime, gain):
        if "" == frameRate or "" == exposureTime or "" == gain:
            print("show info", "please type in the text box !")
            return MV_E_PARAMETER
        if self.b_open_device:
            ret = self.obj_cam.MV_CC_SetEnumValue("ExposureAuto", 0)
            time.sleep(0.2)
            ret = self.obj_cam.MV_CC_SetFloatValue("ExposureTime", float(exposureTime))
            if ret != 0:
                print("show error", "set exposure time fail! ret = " + To_hex_str(ret))
                return ret

            ret = self.obj_cam.MV_CC_SetFloatValue("Gain", float(gain))
            if ret != 0:
                print("show error", "set gain fail! ret = " + To_hex_str(ret))
                return ret

            ret = self.obj_cam.MV_CC_SetFloatValue("AcquisitionFrameRate", float(frameRate))
            if ret != 0:
                print("show error", "set acquistion frame rate fail! ret = " + To_hex_str(ret))
                return ret

            print("show info", "set parameter success!")

            return MV_OK

    def Work_thread(self, winHandle, widgets):
        stOutFrame = MV_FRAME_OUT()
        memset(byref(stOutFrame), 0, sizeof(stOutFrame))
        mode = None
        numArray = None
        while not self.b_exit:
            started = time.perf_counter()
            if self.flush_requested.is_set():
                if self.obj_cam.MV_CC_ClearImageBuffer() != 0:
                    time.sleep(0.05)
                    continue
                self.flush_requested.clear()
            ret = self.obj_cam.MV_CC_GetImageBuffer(stOutFrame, 1000)
            if 0 == ret:
                # 拷贝图像和图像信息
                if (
                    self.buf_save_image is None
                    or len(self.buf_save_image) < stOutFrame.stFrameInfo.nFrameLen
                ):
                    self.buf_save_image = (c_ubyte * stOutFrame.stFrameInfo.nFrameLen)()
                self.st_frame_info = MV_FRAME_OUT_INFO_EX()

                # 获取缓存锁
                self.buf_lock.acquire()
                cdll.msvcrt.memcpy(
                    byref(self.st_frame_info),
                    byref(stOutFrame.stFrameInfo),
                    sizeof(MV_FRAME_OUT_INFO_EX),
                )
                cdll.msvcrt.memcpy(
                    byref(self.buf_save_image), stOutFrame.pBufAddr, self.st_frame_info.nFrameLen
                )
                self.buf_lock.release()

                lost_packets = getattr(self.st_frame_info, "nLostPacket", 0)
                if lost_packets:
                    print("Incomplete frame", self.st_frame_info.nFrameNum, "lost", lost_packets)
                # 释放缓存
                self.obj_cam.MV_CC_FreeImageBuffer(stOutFrame)
            else:
                print("no data, ret = " + To_hex_str(ret))
                continue

            stConvertParam = MV_CC_PIXEL_CONVERT_PARAM()
            memset(byref(stConvertParam), 0, sizeof(stConvertParam))
            stConvertParam.nWidth = self.st_frame_info.nWidth
            stConvertParam.nHeight = self.st_frame_info.nHeight
            stConvertParam.pSrcData = cast(self.buf_save_image, POINTER(c_ubyte))
            stConvertParam.nSrcDataLen = self.st_frame_info.nFrameLen
            stConvertParam.enSrcPixelType = self.st_frame_info.enPixelType

            if PixelType_Gvsp_RGB8_Packed == self.st_frame_info.enPixelType:
                numArray = Color_numpy(
                    self.buf_save_image, self.st_frame_info.nWidth, self.st_frame_info.nHeight
                )
                mode = "RGB"

            # Mono8直接显示
            elif PixelType_Gvsp_Mono8 == self.st_frame_info.enPixelType:
                numArray = Mono_numpy(
                    self.buf_save_image, self.st_frame_info.nWidth, self.st_frame_info.nHeight
                )
                mode = "L"

            # 如果是彩色且非RGB则转为RGB后显示
            elif Is_color_data(self.st_frame_info.enPixelType):
                nConvertSize = self.st_frame_info.nWidth * self.st_frame_info.nHeight * 3
                stConvertParam.enDstPixelType = PixelType_Gvsp_RGB8_Packed
                # SDK fills the entire owned RGB buffer. Avoid clearing it first.
                numArray = np.empty((stConvertParam.nHeight, stConvertParam.nWidth, 3), np.uint8)
                stConvertParam.pDstBuffer = numArray.ctypes.data_as(POINTER(c_ubyte))
                stConvertParam.nDstBufferSize = nConvertSize
                ret = self.obj_cam.MV_CC_ConvertPixelType(stConvertParam)
                if ret != 0 or stConvertParam.nDstLen != nConvertSize:
                    print("show error", "convert pixel fail! ret = " + To_hex_str(ret))
                    continue
                mode = "RGB"

            # 如果是黑白且非Mono8则转为Mono8后显示
            elif Is_mono_data(self.st_frame_info.enPixelType):
                nConvertSize = self.st_frame_info.nWidth * self.st_frame_info.nHeight
                stConvertParam.enDstPixelType = PixelType_Gvsp_Mono8
                stConvertParam.pDstBuffer = (c_ubyte * nConvertSize)()
                stConvertParam.nDstBufferSize = nConvertSize
                time_start = time.time()
                ret = self.obj_cam.MV_CC_ConvertPixelType(stConvertParam)
                time_end = time.time()
                print("MV_CC_ConvertPixelType to Mono8:", time_end - time_start)
                if ret != 0:
                    print("show error", "convert pixel fail! ret = " + To_hex_str(ret))
                    continue
                cdll.msvcrt.memcpy(byref(self.buf_save_image), stConvertParam.pDstBuffer, nConvertSize)
                numArray = Mono_numpy(
                    self.buf_save_image, self.st_frame_info.nWidth, self.st_frame_info.nHeight
                )
                mode = "L"

            # Keep a numpy RGB copy for cookie processing / Qt display
            if mode == "RGB":
                rgb_img = np.ascontiguousarray(numArray)
            else:
                rgb_img = cv2.cvtColor(np.ascontiguousarray(numArray), cv2.COLOR_GRAY2RGB)

            self.buf_lock.acquire()
            self.currentImg = rgb_img
            self.buf_lock.release()

            callback = self.on_frame
            if callback is not None:
                callback(rgb_img, lost_packets, started, self.st_frame_info.nFrameNum)

    def Process_image(self, task_idx="hik"):
        if self.currentImg is None:
            return None
        img = np.ascontiguousarray(self.currentImg.copy())
        return self.monitor.Detect(img, task_idx)

    # 存jpg图像
    def Save_jpg(self):

        if self.buf_save_image is None:
            return

        # 获取缓存锁
        self.buf_lock.acquire()

        file_path = str(self.st_frame_info.nFrameNum) + ".jpg"
        c_file_path = file_path.encode("ascii")
        stSaveParam = MV_SAVE_IMAGE_TO_FILE_PARAM_EX()
        stSaveParam.enPixelType = (
            self.st_frame_info.enPixelType
        )  # ch:相机对应的像素格式 | en:Camera pixel type
        stSaveParam.nWidth = self.st_frame_info.nWidth  # ch:相机对应的宽 | en:Width
        stSaveParam.nHeight = self.st_frame_info.nHeight  # ch:相机对应的高 | en:Height
        stSaveParam.nDataLen = self.st_frame_info.nFrameLen
        stSaveParam.pData = cast(self.buf_save_image, POINTER(c_ubyte))
        stSaveParam.enImageType = MV_Image_Jpeg  # ch:需要保存的图像类型 | en:Image format to save
        stSaveParam.nQuality = 80
        stSaveParam.pcImagePath = ctypes.create_string_buffer(c_file_path)
        stSaveParam.iMethodValue = 1
        ret = self.obj_cam.MV_CC_SaveImageToFileEx(stSaveParam)

        self.buf_lock.release()
        return ret

    # 存BMP图像
    def Save_Bmp(self):

        if 0 == self.buf_save_image:
            return

        # 获取缓存锁
        self.buf_lock.acquire()

        file_path = str(self.st_frame_info.nFrameNum) + ".bmp"
        c_file_path = file_path.encode("ascii")

        stSaveParam = MV_SAVE_IMAGE_TO_FILE_PARAM_EX()
        stSaveParam.enPixelType = (
            self.st_frame_info.enPixelType
        )  # ch:相机对应的像素格式 | en:Camera pixel type
        stSaveParam.nWidth = self.st_frame_info.nWidth  # ch:相机对应的宽 | en:Width
        stSaveParam.nHeight = self.st_frame_info.nHeight  # ch:相机对应的高 | en:Height
        stSaveParam.nDataLen = self.st_frame_info.nFrameLen
        stSaveParam.pData = cast(self.buf_save_image, POINTER(c_ubyte))
        stSaveParam.enImageType = MV_Image_Bmp  # ch:需要保存的图像类型 | en:Image format to save
        stSaveParam.pcImagePath = ctypes.create_string_buffer(c_file_path)
        stSaveParam.iMethodValue = 1
        ret = self.obj_cam.MV_CC_SaveImageToFileEx(stSaveParam)

        self.buf_lock.release()

        return ret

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

        # ZoomableImageLabel: keep aspect + mouse-wheel zoom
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
            fps_label.setText(f"{self.processedTime:.4f}")
        else:
            fps_label.setText("0.00")
