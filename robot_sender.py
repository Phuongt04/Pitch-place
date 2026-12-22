"""Nhận tọa độ qua pipe cục bộ và gửi theo chế độ TCP đã chọn."""

import argparse
import json
import math
import socket
from time import monotonic, perf_counter
from concurrent.futures import ThreadPoolExecutor

from PyQt5 import QtCore, QtNetwork
from robot_tcp import xyzr_packet

ROLL_DEG = -3.1


def pack_reply(data):
    if data["status"] == "empty":
        return b"EMPTY;"
    if data["status"] != "ok":
        return b"ERROR;"
    code = data["id"]
    x = data["x"]
    y = data["y"]
    z = data["z"]
    if type(code) is not int or code not in (1, 2, 3):
        return b"ERROR;"
    for coordinate in (x, y, z):
        # Không nhận bool dù Python coi bool là lớp con của int.
        if type(coordinate) not in (float, int) or not math.isfinite(coordinate):
            return b"ERROR;"
    return f"{code},{x:.2f},{y:.2f},{z:.2f},{ROLL_DEG:.2f};".encode("ascii")


def pack_client(data, roll):
    # Keep the original camera precision until formatting the robot-server message.
    if pack_reply(data) in (b"EMPTY;", b"ERROR;"):
        raise ValueError("No valid camera target")
    if not math.isfinite(roll):
        raise ValueError("Invalid roll")
    return f",{data['x']:.3f},{data['y']:.3f},{data['z']:.3f},{roll:g}".encode("utf-8")


def request_coordinates(pipe, *, roll=None, timing=None):
    peer = QtNetwork.QLocalSocket()
    try:
        peer.connectToServer(pipe)
        if not peer.waitForConnected(1000):
            raise OSError(peer.errorString())
        deadline = monotonic() + 10
        while not peer.canReadLine():
            remaining = int((deadline - monotonic()) * 1000)
            if remaining <= 0 or peer.bytesAvailable() > 1024 or not peer.waitForReadyRead(remaining):
                raise OSError("No fresh coordinates from GUI")
        data = json.loads(bytes(peer.readLine(1024)))
        if timing is not None and data.get("grab_started") is not None:
            timing.update(start=data["grab_started"], token=data["token"])
        if data.get("status") == "error":
            print("BasicDemo error:", data.get("detail"), "frame:", data.get("frame_size"), flush=True)
        if roll is None:
            return pack_reply(data)
        return pack_client(data, roll)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as error:
        print("GUI error:", error, flush=True)
        return b"ERROR;"
    finally:
        peer.abort()


def receive_token(client, expected):
    buf = b""
    while buf != expected:
        chunk = client.recv(256)
        if not chunk:
            return False
        buf = (buf + chunk).strip()
        if not expected.startswith(buf):
            raise ValueError("Unexpected KUKA message")
    return True


def run_cycles(client, pipe):
    """Sau mỗi mục tiêu, chờ DONE tại ORG trước khi nhận READY tiếp theo."""
    client.settimeout(None)
    last = None
    labels = {b"1": "X", b"2": "O", b"3": "BLANK"}
    with client.makefile("rb") as stream:
        while True:
            line = stream.readline(32)
            if not line:
                return
            if not line.endswith(b"\n") or line.strip() != b"READY":
                raise ValueError("Expected READY line")
            timing = {}
            packet = request_coordinates(pipe, timing=timing)
            if packet == b"EMPTY;":
                last = None
            elif packet != b"ERROR;":
                code, x, y, _, _ = packet.split(b",")
                point = float(x), float(y)
                if last is not None and code == last[0] and math.dist(point, last[1]) <= 2.0:
                    print("Same class within 2 mm. Waiting for a new target.", flush=True)
                    packet = b"EMPTY;"
            send_target(client, packet, pipe, timing)
            if packet in (b"EMPTY;", b"ERROR;"):
                print("TX", packet.decode(), flush=True)
                if packet == b"EMPTY;":
                    continue
                return
            print("TX", labels[packet.split(b",", 1)[0]], packet.decode(), flush=True)
            last = code, point
            line = stream.readline(32)
            if not line.endswith(b"\n") or line.strip() != b"DONE":
                raise ValueError("Missing DONE after ORG. No further target sent.")


def read_status(stream):
    line = stream.readline(160)
    if not line:
        raise ConnectionError("KUKA disconnected; no automatic retry")
    if not line.endswith(b"\n"):
        raise ValueError("Incomplete or oversized robot status")
    return line.removesuffix(b"\n").removesuffix(b"\r")


def notify_done(pipe, code):
    peer = QtNetwork.QLocalSocket()
    peer.connectToServer(pipe + "-done")
    sent = peer.waitForConnected(500) and peer.write(code) == len(code)
    if sent and peer.bytesToWrite():
        peer.waitForBytesWritten(500)
    if not sent or peer.bytesToWrite():
        print("GUI notification unavailable:", peer.errorString(), flush=True)
    peer.disconnectFromServer()


reports = ThreadPoolExecutor(max_workers=1)


def send_target(client, packet, pipe, timing):
    before_send = perf_counter()
    client.sendall(packet)
    end = perf_counter()
    if not timing or packet in (b"EMPTY;", b"ERROR;"):
        return
    ms = (end - timing["start"]) * 1000
    # Báo thời gian cho GUI ở luồng riêng để không chặn bắt tay TCP.
    tcp_ms = (end - before_send) * 1000
    reports.submit(notify_done, pipe, f"TX {timing['token']} {ms} {tcp_ms}".encode("ascii"))


def confirm_receipts(client, stream, packet):
    """Chỉ xác nhận khi cả hai task phản hồi đúng gói, theo bất kỳ thứ tự nào."""
    pending = {b"I got " + packet, b"SEEN " + packet}
    while pending:
        reply = read_status(stream)
        if reply not in pending:
            raise ValueError(f"Unexpected response {reply!r}. No confirmation sent.")
        pending.remove(reply)
    client.sendall(b"OK;")
    if read_status(stream) != b"I got OK;":
        raise ValueError("Confirmation not echoed. Check robot state; do not retry.")


def run_org_sync(client, pipe):
    """Dùng chung kết nối cho phản hồi của task nền và trạng thái PITCHS."""
    last = None
    client.settimeout(180)
    print("Waiting for PITCHS READY on the existing connection", flush=True)
    with client.makefile("rb") as stream:
        while True:
            if read_status(stream) != b"READY":
                raise ValueError("Expected READY from PITCHS")
            timing = {}
            packet = request_coordinates(pipe, timing=timing)
            reason = "No valid camera data from BasicDemo"
            if packet == b"EMPTY;":
                last = None
            elif packet != b"ERROR;":
                code, x, y, z, roll = packet[:-1].split(b",")
                point = float(x), float(y)
                if code not in (b"1", b"2", b"3") or z != b"-164.50" or roll != b"-3.10":
                    reason = f"Unexpected ID, Z or Roll: {packet!r}"
                    packet = b"ERROR;"
                elif not (530 <= point[0] <= 650 and -415 <= point[1] <= -225):
                    reason = (
                        f"Outside test window: ID={code.decode()} "
                        f"X={point[0]:.2f} [530,650] Y={point[1]:.2f} [-415,-225] mm"
                    )
                    packet = b"ERROR;"
                elif last and last[0] == code and math.dist(last[1], point) <= 2:
                    print("Same target within 2 mm. Skip.", flush=True)
                    packet = b"EMPTY;"

            client.settimeout(5)
            send_target(client, packet, pipe, timing)
            print("TX", packet.decode(), flush=True)
            if packet == b"ERROR;":
                raise ValueError(reason)
            if packet == b"EMPTY;":
                if read_status(stream) != b"I got EMPTY;":
                    raise ValueError("Missing EMPTY echo")
                client.settimeout(180)
                continue

            confirm_receipts(client, stream, packet)
            client.settimeout(180)
            status = read_status(stream)
            if status != b"DONE":
                raise ValueError(
                    f"Missing DONE at ORG. Received {status!r} after I got OK;. "
                    "No further target sent. Check robot state before restarting."
                )
            last = code, point
            notify_done(pipe, code)
            print("DONE at ORG", flush=True)


def run_legacy_ready(client, pipe):
    """Chế độ cũ dùng token READY cho cả PC client và PC server."""
    while receive_token(client, b"READY"):
        timing = {}
        payload = request_coordinates(pipe, timing=timing)
        send_target(client, payload, pipe, timing)
        print("TX", payload.decode(), flush=True)


def push_once(client, args):
    """Gửi một gói không có ID rồi đọc phản hồi theo giao thức push."""
    if args.message is not None:
        payload = args.message.encode("utf-8")
    else:
        payload = request_coordinates(args.pipe, roll=args.roll)
        if payload in (b"EMPTY;", b"ERROR;"):
            raise ValueError("No XYZR sent: no valid camera target")
    client.sendall(payload)
    print("TX", payload.decode("utf-8"), flush=True)
    response = client.recv(1024)
    if not response:
        raise ConnectionError("Server closed without a reply after TX")
    print("RX", response.decode("utf-8", errors="replace"), flush=True)


def connect_robot(args):
    with socket.create_connection((args.host, args.port), timeout=10) as client:
        print("Connected to robot", args.host, args.port, flush=True)
        if getattr(args, "org_sync", False):
            return run_org_sync(client, args.pipe)
        if getattr(args, "check_shared", False):
            print("Run PITCHS_8200_CHECK now. Receive only, 60 s.", flush=True)
            client.settimeout(60)
            if not receive_token(client, b"PITCHS_TEST"):
                raise ConnectionError("Disconnected before PITCHS_TEST")
            print("RX PITCHS_TEST - shared socket OK", flush=True)
            return
        if getattr(args, "cycles", False):
            return run_cycles(client, args.pipe)
        if args.push_xy:
            return push_once(client, args)

        run_legacy_ready(client, args.pipe)


def serve_client(client, args):
    if args.push_xy:
        timing = {}
        payload = request_coordinates(args.pipe, timing=timing)
        if payload in (b"EMPTY;", b"ERROR;"):
            print("No XYZR sent:", payload, flush=True)
            return
        packet, echo = xyzr_packet(payload.split(b",", 1)[1][:-1])
        send_target(client, packet, args.pipe, timing)
        print("TX", packet.decode(), flush=True)
        client.settimeout(10)
        if receive_token(client, echo):
            print("KUKA ACK", flush=True)
    else:
        run_legacy_ready(client, args.pipe)


def listen_for_robot(args):
    """Đóng từng kết nối sau khi xử lý rồi chờ client tiếp theo."""
    with socket.create_server((args.host, args.port)) as server:
        print("Listening", server.getsockname(), flush=True)
        while True:
            client, address = server.accept()
            with client:
                print("KUKA", address, flush=True)
                try:
                    serve_client(client, args)
                except (OSError, ValueError) as error:
                    print("KUKA error:", error, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--push-xy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Push XYZR after connecting, or --no-push-xy to wait for READY",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Run the legacy PC-listener mode instead of connecting to the robot",
    )
    parser.add_argument("--host", help="Robot IP in client mode; local PC IP with --listen")
    parser.add_argument(
        "--port", type=int, help="Robot port in client mode; local TCP port with --listen"
    )
    parser.add_argument("--pipe", default="pitch-place-vision")
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--check-shared",
        action="store_true",
        help="Receive-only test of PITCHS access to background socket 23",
    )
    options.add_argument(
        "--org-sync",
        action="store_true",
        help="PITCHS and the background receiver share one robot socket",
    )
    options.add_argument(
        "--cycles",
        action="store_true",
        help="Robot server sends READY and then DONE after each return to ORG",
    )
    options.add_argument("--message", help="Send this exact UTF-8 string once without camera input")
    options.add_argument("--roll", type=float, help="Camera packet roll in degrees (default -3.1)")
    args = parser.parse_args()
    if args.check_shared and (args.listen or not args.push_xy):
        parser.error("--check-shared requires client mode")
    if args.cycles and args.listen:
        parser.error("--cycles requires robot server mode")
    if (args.message is not None or args.roll is not None) and (args.listen or not args.push_xy):
        parser.error("--message and --roll require client push mode")
    if args.message == "":
        parser.error("--message cannot be empty")
    if args.roll is None:
        args.roll = ROLL_DEG
    if args.host is None:
        args.host = "10.11.132.21" if args.listen else "10.11.132.11"
    if args.port is None:
        args.port = 5002 if args.listen else 8200
    if args.org_sync and (args.listen or not args.push_xy or args.port != 8200):
        parser.error("--org-sync uses robot client mode on port 8200")
    app = QtCore.QCoreApplication([])
    if args.listen:
        listen_for_robot(args)
    else:
        try:
            connect_robot(args)
        except (OSError, ValueError) as error:
            print("Robot error:", error, flush=True)
            raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
