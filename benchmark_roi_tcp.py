"""Live HIK -> inspection -> local Qt pipe -> TCP loopback. No robot endpoint."""
import os
import ctypes
from ctypes.wintypes import FILETIME
import socket
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from ipaddress import IPv4Address
from pathlib import Path
from statistics import mean

from DemoTemplate import fast_roi
from DemoTemplate.inspection import InspectionWindow, QtCore, QtWidgets, camera_parser
from robot_sender import request_coordinates
from camera import ethernet_hosts


def cpu_times():
    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        raise ctypes.WinError()
    def ticks(value):
        return (value.dwHighDateTime << 32) + value.dwLowDateTime
    return ticks(idle), ticks(kernel) + ticks(user)


def check(code):
    if code:
        raise RuntimeError(f"HIK error {code:#x}")


def transmit(pipe, sender, receiver):
    timing = {}
    packet = request_coordinates(pipe, timing=timing)
    if not timing or packet in (b"ERROR;", b"EMPTY;"):
        return None
    before = time.perf_counter()
    sender.sendall(packet)
    end = time.perf_counter()
    received = bytearray()
    while len(received) < len(packet):
        block = receiver.recv(len(packet) - len(received))
        if not block:
            break
        received.extend(block)
    if received != packet:
        raise RuntimeError("Incomplete loopback packet")
    return timing["token"], (end - timing["start"]) * 1000, (end - before) * 1000


def open_camera(stack, sdk, host, roi):
    hosts = {int(host)} if host is not None else ethernet_hosts()
    sdk.MvCamera.MV_CC_Initialize()
    stack.callback(sdk.MvCamera.MV_CC_Finalize)
    devices = sdk.MV_CC_DEVICE_INFO_LIST()
    for _ in range(3):
        check(sdk.MvCamera.MV_CC_EnumDevices(sdk.MV_GIGE_DEVICE, devices))
        infos = [devices.pDeviceInfo[i].contents for i in range(devices.nDeviceNum)]
        matches = [i for i in infos if i.SpecialInfo.stGigEInfo.nNetExport in hosts]
        if matches:
            break
    if len(matches) != 1:
        raise RuntimeError(f"Expected one camera via {host or 'Ethernet'}, found {len(matches)}")
    print("HIK via", IPv4Address(matches[0].SpecialInfo.stGigEInfo.nNetExport))
    cam = sdk.MvCamera()
    check(cam.MV_CC_CreateHandle(matches[0]))
    stack.callback(cam.MV_CC_DestroyHandle)
    check(cam.MV_CC_OpenDevice())
    stack.callback(cam.MV_CC_CloseDevice)

    def read(key):
        value = sdk.MVCC_INTVALUE()
        check(cam.MV_CC_GetIntValue(key, value))
        return value.nCurValue

    initial = tuple(read(key) for key in fast_roi.KEYS)
    if initial not in (fast_roi.FULL, *fast_roi.PROFILES.values()):
        raise RuntimeError(f"Unsupported initial geometry {initial}")

    def restore():
        if initial == fast_roi.FULL:
            fast_roi.configure(cam, sdk.MVCC_INTVALUE, restore=True)
        else:
            fast_roi.configure(cam, sdk.MVCC_INTVALUE, roi=initial)
        print("Restored", tuple(read(key) for key in fast_roi.KEYS))

    stack.callback(restore)
    fast_roi.configure(cam, sdk.MVCC_INTVALUE, roi=roi)
    print("ROI", roi, "packet", read("GevSCPSPacketSize"))
    return sdk.CameraOperation(cam, devices, b_open_device=True)


def main():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    sys.path.insert(0, str(Path(__file__).resolve().parent / "DemoTemplate"))
    import CamOperation_class as sdk

    parser = camera_parser("Measure HIK to TCP localhost using the GUI timing convention")
    parser.add_argument("--interface", type=IPv4Address, help="Local IPv4 (default: active Ethernet)")
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    args.fast_roi = args.fast_roi or "3840x2304"
    args.pipe = "roi-test-" + uuid.uuid4().hex
    app = QtWidgets.QApplication([])
    win = InspectionWindow(args)
    rows = []
    with ExitStack() as stack:
        operation = open_camera(stack, sdk, args.interface, fast_roi.profile(args))
        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        sender = stack.enter_context(socket.create_connection(listener.getsockname(), 2))
        receiver = stack.enter_context(listener.accept()[0])
        receiver.settimeout(3)
        pool = stack.enter_context(ThreadPoolExecutor(1))
        ready = []
        startup = time.perf_counter()
        win.start_camera(on_ready=ready.append)
        worker = win.worker
        stack.callback(worker.wait)
        stack.callback(worker.stop)
        while not ready:
            app.processEvents(QtCore.QEventLoop.AllEvents, 5)
            if win.camera_error or win.worker is None or time.perf_counter() - startup > 60:
                raise RuntimeError(win.camera_error or "Model startup failed")
            time.sleep(0.001)
        print(f"Model initialization before camera start: {time.perf_counter()-startup:.3f} s")
        worker.flush_requested = operation.flush_requested
        operation.on_frame = worker.receive_rgb
        check(operation.Start_grabbing(0, None))
        stack.callback(operation.Stop_grabbing)
        idle0, total0 = cpu_times()
        for index in range(args.samples):
            future = pool.submit(transmit, args.pipe, sender, receiver)
            while not future.done():
                app.processEvents(QtCore.QEventLoop.AllEvents, 5)
                time.sleep(0.0005)
            result = future.result()
            if not result:
                print("No coordinate packet", win.camera_error)
                if index >= 2 and not rows:
                    break
                continue
            token, total, tcp = result
            stages = win.stages[token]
            rows.append((total, stages["Grab"]))
            print(token, round(total, 2), "ms", {k: round(v, 2) for k, v in stages.items()},
                  "TCP", round(tcp, 3), flush=True)
        idle1, total1 = cpu_times()
        if total1 > total0:
            print(f"System CPU during measurement: {100*(1-(idle1-idle0)/(total1-total0)):.1f}%")
    if not rows:
        raise SystemExit("No valid measurements")
    totals, grabs = zip(*rows)
    print(f"Grab mean {mean(grabs):.2f} ms, total mean {mean(totals):.2f} ms, "
          f"range {min(totals):.2f}..{max(totals):.2f} ms, "
          f"under 150 ms {sum(t < 150 for t in totals)}/{len(rows)}, "
          f"requested {args.samples}")


if __name__ == "__main__":
    main()
