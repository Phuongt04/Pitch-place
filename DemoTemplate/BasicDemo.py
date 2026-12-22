# -*- coding: utf-8 -*-
import sys
from pathlib import Path

_demo = Path(__file__).resolve().parent
sys.path[:0] = [str(_demo), str(_demo.parent)]
from DemoTemplate.inspection import InspectionWindow, camera_parser
from DemoTemplate import fast_roi
from camera import ethernet_hosts, preferred_interface
from ipaddress import IPv4Address

from PyQt5.QtWidgets import *
from CamOperation_class import CameraOperation
from MvCameraControl_class import *
from MvErrorDefine_const import *
from CameraParams_header import *
from PyQt5 import QtCore, QtGui, QtWidgets
import ctypes


# 获取选取设备信息的索引，通过[]之间的字符去解析
def TxtWrapBy(start_str, end, all):
    start = all.find(start_str)
    if start >= 0:
        start += len(start_str)
        end = all.find(end, start)
        if end >= 0:
            return all[start:end].strip()


# 将返回的错误码转换为十六进制显示
def ToHexStr(num):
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


if __name__ == "__main__":
    # ch:初始化SDK | en: initialize SDK
    args = camera_parser("BasicDemo Hikrobot inspection").parse_args()
    MvCamera.MV_CC_Initialize()

    global deviceList
    deviceList = MV_CC_DEVICE_INFO_LIST()
    global cam
    cam = MvCamera()
    global nSelCamIndex
    nSelCamIndex = 0
    global obj_cam_operation
    obj_cam_operation = 0
    global obj_tmini_operation
    obj_tmini_operation = None
    global isOpen
    isOpen = False
    global isGrabbing
    isGrabbing = False
    global isTMiniOpen
    isTMiniOpen = False
    global isTMiniGrabbing
    isTMiniGrabbing = False
    global isCalibMode  # 是否是标定模式（获取原始图像）
    isCalibMode = True
    # Task 1 defaults to T-Mini 3D camera preview
    global task_camera_source
    task_camera_source = {0: "tmini", 1: "hik", 2: "hik"}

    # 绑定下拉列表至设备信息索引
    def xFunc(event):
        global nSelCamIndex
        nSelCamIndex = TxtWrapBy("[", "]", ui.ComboDevices.get())

    # Decoding Characters
    def decoding_char(c_ubyte_value):
        c_char_p_value = ctypes.cast(c_ubyte_value, ctypes.c_char_p)
        try:
            decode_str = c_char_p_value.value.decode("gbk")  # Chinese characters
        except UnicodeDecodeError:
            decode_str = str(c_char_p_value.value)
        return decode_str

    # ch:枚举相机 | en:enum devices
    def device_label(index, device):
        """Hiển thị IP cho GigE và số serial cho các giao diện còn lại."""
        layer = device.nTLayerType
        info = device.SpecialInfo
        if layer in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            kind, details = "GigE", info.stGigEInfo
        elif layer == MV_USB_DEVICE:
            kind, details = "USB", info.stUsb3VInfo
        elif layer == MV_GENTL_CAMERALINK_DEVICE:
            kind, details = "CML", info.stCMLInfo
        elif layer == MV_GENTL_CXP_DEVICE:
            kind, details = "CXP", info.stCXPInfo
        elif layer == MV_GENTL_XOF_DEVICE:
            kind, details = "XoF", info.stXoFInfo
        else:
            return None

        log_name = {"GigE": "gige", "USB": "u3v"}.get(kind, kind)
        print(f"\n{log_name} device: [{index}]")
        name = decoding_char(details.chUserDefinedName)
        model = decoding_char(details.chModelName)
        print("device user define name: " + name)
        print("device model name: " + model)
        if kind == "GigE":
            address = str(IPv4Address(details.nCurrentIp & 0xFFFFFFFF))
            print(f"current ip: {address} ")
        else:
            address = ""
            for value in details.chSerialNumber:
                if value == 0:
                    break
                address += chr(value)
            print("user serial number: " + address)
        return f"[{index}]{kind}: {name} {model}({address})"

    def enum_devices():
        global deviceList
        global obj_cam_operation

        deviceList = MV_CC_DEVICE_INFO_LIST()
        n_layer_type = (
            MV_GIGE_DEVICE
            | MV_USB_DEVICE
            | MV_GENTL_CAMERALINK_DEVICE
            | MV_GENTL_CXP_DEVICE
            | MV_GENTL_XOF_DEVICE
        )
        ret = MvCamera.MV_CC_EnumDevices(n_layer_type, deviceList)
        if ret != 0:
            strError = "Enum devices fail! ret = :" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
            return ret

        if deviceList.nDeviceNum == 0:
            QMessageBox.warning(mainWindow, "Info", "Find no device", QMessageBox.Ok)
            return ret
        print("Find %d devices!" % deviceList.nDeviceNum)

        devList = []
        infos = []
        for i in range(0, deviceList.nDeviceNum):
            mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            infos.append(mvcc_dev_info)
            label = device_label(i, mvcc_dev_info)
            if label is not None:
                devList.append(label)

        ui.ComboDevices.clear()
        wired = ethernet_hosts()
        for i, label in enumerate(devList):
            target = preferred_interface(infos, i, MV_GIGE_DEVICE, wired)
            if infos[target].nTLayerType == MV_GIGE_DEVICE:
                host = IPv4Address(infos[target].SpecialInfo.stGigEInfo.nNetExport)
                label += f" via {host}"
            ui.ComboDevices.addItem(label, target)
        ui.ComboDevices.setCurrentIndex(0)

    # ch:打开相机 | en:open device
    def open_device():
        global deviceList
        global nSelCamIndex
        global obj_cam_operation
        global isOpen
        if isOpen:
            QMessageBox.warning(mainWindow, "Error", "Camera is Running!", QMessageBox.Ok)
            return MV_E_CALLORDER

        nSelCamIndex = ui.ComboDevices.currentData()
        if nSelCamIndex is None:
            QMessageBox.warning(mainWindow, "Error", "Please select a camera!", QMessageBox.Ok)
            return MV_E_CALLORDER

        ui.ComboDevices.setCurrentIndex(nSelCamIndex)
        print("Opening", ui.ComboDevices.currentText(), flush=True)
        obj_cam_operation = CameraOperation(cam, deviceList, nSelCamIndex)
        ret = obj_cam_operation.Open_device()
        if 0 != ret:
            strError = "Open device failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
            isOpen = False
        else:
            if args.fast_roi:
                try:
                    fast_roi.configure(obj_cam_operation.obj_cam, MVCC_INTVALUE, roi=fast_roi.profile(args))
                except RuntimeError as error:
                    obj_cam_operation.Close_device()
                    QMessageBox.warning(mainWindow, "Fast ROI", str(error))
                    return
            set_continue_mode()

            get_param()

            isOpen = True
            enable_controls()

    # ch:开始取流 | en:Start grab image
    def start_grabbing():
        global obj_cam_operation
        global isGrabbing

        if mainWindow.worker is not None:
            mainWindow.statusBar().showMessage("Wait for the previous inspection to stop")
            return
        mainWindow.start_camera(on_ready=start_ready_camera)

    def start_ready_camera(worker):
        global isGrabbing
        if not isOpen or worker is not mainWindow.worker or worker.isInterruptionRequested():
            return
        worker.flush_requested = obj_cam_operation.flush_requested
        obj_cam_operation.on_frame = worker.receive_rgb
        ret = obj_cam_operation.Start_grabbing(ui.raw.winId(), widgets)
        if ret != 0:
            obj_cam_operation.on_frame = None
            mainWindow.stop_camera()
            strError = "Start grabbing failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            isGrabbing = True
            enable_controls()

    # ch:停止取流 | en:Stop grab image
    def stop_grabbing():
        global obj_cam_operation
        global isGrabbing
        obj_cam_operation.on_frame = None
        mainWindow.stop_camera()
        ret = obj_cam_operation.Stop_grabbing()
        if ret != 0:
            strError = "Stop grabbing failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            isGrabbing = False
            enable_controls()

    # ch:关闭设备 | Close device
    def close_device():
        global isOpen
        global isGrabbing
        global obj_cam_operation

        if isOpen:
            obj_cam_operation.on_frame = None
            mainWindow.stop_camera()
            if args.fast_roi:
                if isGrabbing:
                    obj_cam_operation.Stop_grabbing()
                try:
                    fast_roi.configure(obj_cam_operation.obj_cam, MVCC_INTVALUE, restore=True)
                except RuntimeError as error:
                    QMessageBox.warning(mainWindow, "Restore full frame failed", str(error))
            obj_cam_operation.Close_device()
            isOpen = False

        isGrabbing = False

        enable_controls()

    def enable_tmini_controls():
        global isTMiniOpen
        global isTMiniGrabbing
        if ui.taskTabs.currentIndex() == 0:
            ui.checkbtn.setEnabled(isTMiniGrabbing or mainWindow.last_preview is not None)

        ui.groupTMiniGrab.setEnabled(isTMiniOpen)
        ui.bnTMiniOpen.setEnabled(not isTMiniOpen)
        ui.bnTMiniClose.setEnabled(isTMiniOpen)
        ui.bnTMiniStart.setEnabled(isTMiniOpen and (not isTMiniGrabbing))
        ui.bnTMiniStop.setEnabled(isTMiniOpen and isTMiniGrabbing)
        ui.edtTMiniIp.setEnabled(not isTMiniOpen)
        ui.edtTMiniPort.setEnabled(not isTMiniOpen)
        ui.comboTMiniDisplay.setEnabled(not isTMiniGrabbing)

        if isTMiniGrabbing:
            ui.labelTMiniStatus.setText("Streaming → Task 1 live camera")
        elif isTMiniOpen:
            ui.labelTMiniStatus.setText("Connected · ready to stream")
        else:
            ui.labelTMiniStatus.setText("Default camera for Task 1")

    def open_tmini_device():
        global obj_tmini_operation
        global isTMiniOpen
        try:
            from TMiniCameraOperation import TMiniCameraOperation
        except ImportError as error:
            QMessageBox.warning(mainWindow, "T-Mini", str(error))
            return

        if isTMiniOpen:
            QMessageBox.warning(mainWindow, "Error", "T-Mini is already connected!", QMessageBox.Ok)
            return

        ip_address = ui.edtTMiniIp.text().strip()
        port_text = ui.edtTMiniPort.text().strip()
        if not ip_address:
            QMessageBox.warning(mainWindow, "Error", "Please enter T-Mini IP address!", QMessageBox.Ok)
            return
        try:
            streaming_port = int(port_text)
        except ValueError:
            QMessageBox.warning(mainWindow, "Error", "Invalid stream port!", QMessageBox.Ok)
            return

        display_mode = ui.comboTMiniDisplay.currentText()
        obj_tmini_operation = TMiniCameraOperation(
            ip_address=ip_address,
            streaming_port=streaming_port,
            display_mode=display_mode,
        )
        ret = obj_tmini_operation.Open_device()
        if ret != 0:
            err = obj_tmini_operation.last_error or "unknown error"
            QMessageBox.warning(mainWindow, "Error", "Open T-Mini failed: " + err, QMessageBox.Ok)
            isTMiniOpen = False
            obj_tmini_operation = None
        else:
            isTMiniOpen = True
            enable_tmini_controls()

    def close_tmini_device():
        global obj_tmini_operation
        global isTMiniOpen
        global isTMiniGrabbing

        if obj_tmini_operation is not None:
            obj_tmini_operation.Close_device()
            obj_tmini_operation = None

        isTMiniOpen = False
        isTMiniGrabbing = False
        enable_tmini_controls()

    def start_tmini_grabbing():
        global obj_tmini_operation
        global isTMiniGrabbing

        if obj_tmini_operation is None:
            QMessageBox.warning(mainWindow, "Error", "Please connect T-Mini first!", QMessageBox.Ok)
            return

        obj_tmini_operation.display_mode = ui.comboTMiniDisplay.currentText()
        ret = obj_tmini_operation.Start_grabbing(ui.raw.winId(), widgets)
        if ret != 0:
            err = obj_tmini_operation.last_error or "start failed"
            QMessageBox.warning(mainWindow, "Error", "Start T-Mini failed: " + err, QMessageBox.Ok)
        else:
            isTMiniGrabbing = True
            enable_tmini_controls()

    def stop_tmini_grabbing():
        global obj_tmini_operation
        global isTMiniGrabbing

        if obj_tmini_operation is not None:
            obj_tmini_operation.Stop_grabbing()
        isTMiniGrabbing = False
        enable_tmini_controls()

    # ch:设置触发模式 | en:set trigger mode
    def set_continue_mode():
        ret = obj_cam_operation.Set_trigger_mode(False)
        if ret != 0:
            strError = (
                "Set continue mode failed ret:" + ToHexStr(ret) + " mode is " + str(is_trigger_mode)
            )
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            ui.radioContinueMode.setChecked(True)
            ui.radioTriggerMode.setChecked(False)
            ui.bnSoftwareTrigger.setEnabled(False)

    # ch:设置软触发模式 | en:set software trigger mode
    def set_software_trigger_mode():
        ret = obj_cam_operation.Set_trigger_mode(True)
        if ret != 0:
            strError = "Set trigger mode failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            ui.radioContinueMode.setChecked(False)
            ui.radioTriggerMode.setChecked(True)
            ui.bnSoftwareTrigger.setEnabled(isGrabbing)

    # ch:设置触发命令 | en:set trigger software
    def trigger_once():
        ret = obj_cam_operation.Trigger_once()
        if ret != 0:
            strError = "TriggerSoftware failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)

    # ch:存图 | en:save image
    def save_bmp():
        ret = obj_cam_operation.Save_Bmp()
        if ret != MV_OK:
            strError = "Save BMP failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            print("Save image success")

    def is_float(str):
        try:
            float(str)
            return True
        except ValueError:
            return False

    # ch: 获取参数 | en:get param
    def get_param():
        ret = obj_cam_operation.Get_parameter()
        if ret != MV_OK:
            strError = "Get param failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
        else:
            ui.edtExposureTime.setText("{0:.2f}".format(obj_cam_operation.exposure_time))
            ui.edtGain.setText("{0:.2f}".format(obj_cam_operation.gain))
            ui.edtFrameRate.setText("{0:.2f}".format(obj_cam_operation.frame_rate))

    # ch: 设置参数 | en:set param
    def set_param():
        frame_rate = ui.edtFrameRate.text()
        exposure = ui.edtExposureTime.text()
        gain = ui.edtGain.text()

        if is_float(frame_rate) != True or is_float(exposure) != True or is_float(gain) != True:
            strError = "Set param failed ret:" + ToHexStr(MV_E_PARAMETER)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)
            return MV_E_PARAMETER

        ret = obj_cam_operation.Set_parameter(frame_rate, exposure, gain)
        if ret != MV_OK:
            strError = "Set param failed ret:" + ToHexStr(ret)
            QMessageBox.warning(mainWindow, "Error", strError, QMessageBox.Ok)

        return MV_OK

    # ch: 设置控件状态 | en:set enable status
    def enable_controls():
        global isGrabbing
        global isOpen

        # 先设置group的状态，再单独设置各控件状态
        ui.groupGrab.setEnabled(isOpen)
        ui.groupParam.setEnabled(isOpen)

        ui.bnOpen.setEnabled(not isOpen)
        ui.bnClose.setEnabled(isOpen)

        ui.bnStart.setEnabled(isOpen and (not isGrabbing))
        ui.bnStop.setEnabled(isOpen and isGrabbing)
        ui.bnSoftwareTrigger.setEnabled(isGrabbing and ui.radioTriggerMode.isChecked())

        ui.bnSaveImage.setEnabled(isOpen and isGrabbing)

    def check():
        global obj_cam_operation
        global task_camera_source
        global obj_tmini_operation

        try:
            task_idx = ui.taskTabs.currentIndex()
            source = task_camera_source.get(task_idx, "hik")

            if (
                source == "tmini"
                and obj_tmini_operation is not None
                and obj_tmini_operation.b_start_grabbing
            ):
                obj_tmini_operation.update_time(ui.procTime)
                with obj_tmini_operation.buf_lock:
                    proc_img = obj_tmini_operation.Process_image()
                    means = list(obj_tmini_operation.monitor.last_depth_means)
                obj_tmini_operation.showImage(ui.result, proc_img)
                for i, line in enumerate(ui.detectionLines):
                    if i < len(means):
                        val = means[i]
                        if val is None:
                            text = "ROI{}: N/A".format(i + 1)
                        else:
                            text = "ROI{}: {:.2f}".format(i + 1, val)
                        line.setText(text)
                    else:
                        line.setText("—")
                return

            if isGrabbing and mainWindow.worker is not None:
                mainWindow.check_class()

        except Exception as e:
            print("Error in check")
            print(e)
            pass

    def refresh():
        global obj_cam_operation
        global obj_tmini_operation
        global task_camera_source
        try:
            task_idx = ui.taskTabs.currentIndex()
            source = task_camera_source.get(task_idx, "hik")

            # Task 1 defaults to T-Mini when it is streaming
            if (
                source == "tmini"
                and obj_tmini_operation is not None
                and obj_tmini_operation.b_start_grabbing
            ):
                # obj_tmini_operation.update_time(ui.procTime)
                with obj_tmini_operation.buf_lock:
                    if obj_tmini_operation.currentImg is None:
                        img = None
                    else:
                        img = obj_tmini_operation.currentImg.copy()
                obj_tmini_operation.showImage(ui.raw, img)
                return

        except Exception as e:
            print(e)
            pass

    # High-DPI + Fusion for a sharper modern look
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    mainWindow = InspectionWindow(args)
    ui = mainWindow.ui
    mainWindow.tmini_active = lambda: ui.taskTabs.currentIndex() == 0 and isTMiniGrabbing
    ui.taskTabs.setTabText(1, "Hikrobot")
    ui.bnEnum.clicked.connect(enum_devices)
    ui.bnOpen.clicked.connect(open_device)
    ui.bnClose.clicked.connect(close_device)
    ui.bnStart.clicked.connect(start_grabbing)
    ui.bnStop.clicked.connect(stop_grabbing)

    ui.bnSoftwareTrigger.clicked.connect(trigger_once)
    ui.radioTriggerMode.clicked.connect(set_software_trigger_mode)
    ui.radioContinueMode.clicked.connect(set_continue_mode)

    ui.bnGetParam.clicked.connect(get_param)
    ui.bnSetParam.clicked.connect(set_param)

    ui.bnSaveImage.clicked.connect(save_bmp)
    ui.checkbtn.clicked.connect(check)

    ui.bnTMiniOpen.clicked.connect(open_tmini_device)
    ui.bnTMiniClose.clicked.connect(close_tmini_device)
    ui.bnTMiniStart.clicked.connect(start_tmini_grabbing)
    ui.bnTMiniStop.clicked.connect(stop_tmini_grabbing)
    enable_tmini_controls()

    ui.sideTabs.setCurrentIndex(1)
    ui.taskTabs.setCurrentIndex(1)
    ui.taskTabs.currentChanged.connect(
        lambda index: ui.checkbtn.setEnabled(
            mainWindow.tmini_active() or mainWindow.last_preview is not None
        )
    )
    enable_controls()

    timer = QtCore.QTimer()
    timer.timeout.connect(refresh)
    timer.start(50)

    widgets = {
        "raw": ui.raw,
        "result": ui.result,
        "detectionLines": ui.detectionLines,
        "taskTabs": ui.taskTabs,
    }

    def start_hik():
        enum_devices()
        if not 0 <= args.camera < ui.ComboDevices.count():
            return
        ui.ComboDevices.setCurrentIndex(args.camera)
        open_device()
        if isOpen:
            start_grabbing()

    mainWindow.show()
    if args.camera is not None:
        QtCore.QTimer.singleShot(0, start_hik)

    app.exec_()

    close_tmini_device()
    close_device()

    # ch:反初始化SDK | en: finalize SDK
    MvCamera.MV_CC_Finalize()

    sys.exit()
