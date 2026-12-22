import os, socket, time, unittest
from types import SimpleNamespace
from queue import SimpleQueue
from DemoTemplate.inspection import InspectionWindow, QtWidgets, FRAME_SIZE
import subprocess, sys, uuid
from pathlib import Path


class ReadyTest(unittest.TestCase):
    def test_check_during_preview_uses_next_fresh_frame(self):
        import numpy as np
        from unittest.mock import patch
        from DemoTemplate.inspection import CameraWorker
        from inference import FrameResult

        worker = CameraWorker(
            SimpleNamespace(
                config=None, model=None, reference_dir=None, camera=0, sdk_path=None, line2dup=False
            ),
            None,
        )
        reads = []

        def read(fresh=False):
            reads.append(fresh)
            if len(reads) == 1:
                worker.check_requested.set()
            else:
                worker.requestInterruption()
            return np.full((64, 64, 3), len(reads), dtype=np.uint8)

        with (
            patch.object(worker, "read", side_effect=read),
            patch("DemoTemplate.inspection.Classifier"),
            patch("DemoTemplate.inspection.Pipeline") as pipeline,
            patch.object(worker, "isInterruptionRequested", side_effect=lambda: len(reads) >= 2),
        ):
            pipeline.return_value.process.return_value = (FrameResult([], (0, 0, 64, 64), 0), None)
            worker.run()
            self.assertEqual(reads, [False, True])
            pipeline.return_value.process.assert_called_once()
            self.assertEqual(pipeline.return_value.process.call_args.args[0][0, 0, 0], 2)

    def test_inspection_without_tcp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = InspectionWindow(SimpleNamespace(camera=0, line2dup=False))
        self.assertFalse(hasattr(win, "server"))
        self.assertFalse(hasattr(win, "protocol"))
        win.close()

    def start_pair(self, mode):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        pipe = "vision-" + uuid.uuid4().hex
        win = InspectionWindow(SimpleNamespace(camera=0, line2dup=False, pipe=pipe))
        win.timer.stop()
        self.addCleanup(win.close)
        win.worker = SimpleNamespace(requests=SimpleQueue(), isInterruptionRequested=lambda: False)
        self.addCleanup(setattr, win, "worker", None)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("robot_sender.py")),
                "--listen",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--pipe",
                pipe,
                mode,
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait, 3)
        self.addCleanup(proc.terminate)
        self.address = ("127.0.0.1", int(proc.stdout.readline().split(", ")[1].strip(")\n")))
        return win

    def respond(self, win, objects):
        deadline = time.monotonic() + 3
        while win.worker.requests.empty() and time.monotonic() < deadline:
            self.app.processEvents()
        token = win.worker.requests.get_nowait()
        win.publish_coordinates(token, objects, FRAME_SIZE)
        self.app.processEvents()

    def test_repeated_requests(self):
        win = self.start_pair("--no-push-xy")
        objects = [
            SimpleNamespace(status=name, geometry_valid=True, center=uv)
            for name, uv in [("X", (3800, 2131)), ("O", (2894, 2069)), ("BLANK", (1854, 2017))]
        ]
        with socket.create_connection(self.address, timeout=3) as client:
            for expected, ending in zip((b"3,", b"2,", b"1,", b"EMPTY;"), (b"", b"\r", b"\n", b"\r\n")):
                client.sendall(b"REA")
                client.sendall(b"DY" + ending)
                self.respond(win, objects)
                self.assertTrue(client.recv(100).startswith(expected))
                if objects:
                    objects.pop()
            win.local.close()
            client.sendall(b"READY")
            self.assertEqual(client.recv(100), b"ERROR;")

    def test_push_without_ready(self):
        win = self.start_pair("--push-xy")
        obj = SimpleNamespace(status="X", geometry_valid=True, center=(2614.046785, 1667.914112))
        with socket.create_connection(self.address, timeout=3) as client:
            self.respond(win, [obj])
            payload = client.recv(100)
            self.assertEqual(payload, b"621.06,-317.39,-164.50,-3.10;")
            client.sendall(b"I got " + payload[:-1] + b"\r\n")
            self.assertEqual(client.recv(1), b"")
        with socket.create_connection(self.address, timeout=3) as client:
            self.respond(win, [])
            self.assertEqual(client.recv(1), b"")

    def test_client_pushes_xyzr_to_robot_listener(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from robot_sender import connect_robot, pack_client

        sample = ",696.567,-297.471,-112.882,0"
        data = dict(status="ok", id=2, x=696.567, y=-297.471, z=-112.882)
        self.assertEqual(pack_client(data, 0), sample.encode())
        with self.assertRaises(ValueError):
            pack_client(dict(status="empty"), 0)
        for message in (None, sample):
            with socket.create_server(("127.0.0.1", 0)) as listener:
                listener.settimeout(3)
                args = SimpleNamespace(
                    host="127.0.0.1",
                    port=listener.getsockname()[1],
                    push_xy=True,
                    pipe="unused",
                    roll=-3.1,
                    message=message,
                )
                expected = (message or ",696.567,-297.471,-112.882,-3.1").encode()

                def robot():
                    client, _ = listener.accept()
                    with client:
                        client.settimeout(3)
                        packet = client.recv(128)
                        while packet and len(packet) < len(expected):
                            chunk = client.recv(128)
                            if not chunk:
                                break
                            packet += chunk
                        client.sendall(b"OK")
                        return packet

                with ThreadPoolExecutor(1) as pool:
                    result = pool.submit(robot)
                    with patch(
                        "robot_sender.request_coordinates", return_value=pack_client(data, args.roll)
                    ) as read:
                        connect_robot(args)
                        if message is None:
                            read.assert_called_once_with("unused", roll=-3.1)
                        else:
                            read.assert_not_called()
                    self.assertEqual(result.result(timeout=3), expected)
