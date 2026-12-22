"""Offline regression checks. Synthetic points are test fixtures only."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from calibration import Calibration
from robot_tcp import exchange, serve_test
from main import main


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "calibration.json"
        self.data = {
            "resolution": [100, 100],
            "robot_frame": "test-base",
            "tool": "test-tool",
            "plane": "box_top_50mm",
            "plane_z_mm": 15,
            "pixels": [[10, 10], [90, 10], [90, 90], [10, 90]],
            "robot_xy_mm": [[0, 0], [40, 0], [40, 40], [0, 40]],
            "max_error_mm": 0.1,
            "validation": [{"pixel": [50, 50], "robot_xy_mm": [20, 20]}],
        }

    def load(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return Calibration.load(self.path)

    def test_mapping_round_trip_and_invalid_matrix(self):
        calibration = self.load()
        self.assertTrue(calibration.validation["within_tolerance"])
        np.testing.assert_allclose(calibration.map_pixel([50, 50]), [20, 20])
        with self.assertRaises(ValueError):
            calibration.map_pixel([0, 0])
        matrix_path = self.path.with_name("saved.npy")
        calibration.save_matrix(matrix_path)
        self.data["matrix_file"] = matrix_path.name
        np.testing.assert_allclose(self.load().matrix, calibration.matrix)
        np.save(matrix_path, np.eye(3))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.load()

    def test_dry_run_fail_closed(self):
        calibration = self.load()
        result = SimpleNamespace(
            objects=[
                SimpleNamespace(geometry_valid=True, status="X", center=(50, 50)),
                SimpleNamespace(geometry_valid=True, status="X", center=(0, 0)),
                SimpleNamespace(geometry_valid=True, status="UNKNOWN", center=(50, 50)),
            ]
        )
        output = calibration.dry_run(result, (100, 100, 3))
        self.assertEqual(len(output["candidates"]), 1)
        self.assertEqual(len(output["rejected"]), 1)
        with self.assertRaisesRegex(ValueError, "resolution"):
            calibration.dry_run(result, (50, 100, 3))
        self.data["plane"] = "table"
        with self.assertRaisesRegex(ValueError, "50 mm"):
            self.load().dry_run(result, (100, 100, 3))
        self.data["plane"] = "box_top_50mm"
        self.data["validation"][0]["robot_xy_mm"] = [21, 20]
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.load().dry_run(result, (100, 100, 3))

    def test_homography_scale_does_not_change_coordinates(self):
        calibration = self.load()
        matrix_path = self.path.with_name("scaled.npy")
        np.save(matrix_path, -1e-12 * calibration.matrix)
        self.data["matrix_file"] = matrix_path.name
        np.testing.assert_allclose(self.load().map_pixel([50, 50]), [20, 20])

    def test_validation_cannot_reuse_fit_point(self):
        self.data["validation"][0]["pixel"] = [10, 10]
        with self.assertRaisesRegex(ValueError, "differ"):
            self.load()


class CameraCliTest(unittest.TestCase):
    def test_sdk_path_selects_hikrobot(self):
        with (
            patch(
                "sys.argv",
                ["main.py", "--camera-only", "--sdk-path", "bindings", "--headless", "--frames", "1"],
            ),
            patch("main.open_camera") as open_camera,
            patch("main._run_camera"),
        ):
            main()
        open_camera.assert_called_once_with("hikrobot", 0, Path("bindings"))


class DisplayFilterTest(unittest.TestCase):
    def test_only_recognized_objects_left_to_right(self):
        from DemoTemplate.inspection import display_result
        from inference import FrameResult

        objects = [
            SimpleNamespace(status=s, geometry_valid=valid, center=(x, 2000))
            for s, valid, x in [
                ("X", True, 4000),
                ("UNKNOWN", True, 2200),
                ("INVALID_OBJECT", False, 2000),
                ("X", False, 2500),
                ("O", True, 3000),
                ("BLANK", True, 1900),
            ]
        ]
        raw = FrameResult(objects, (0, 0, 5120, 3840), 1)
        self.assertEqual(display_result(raw).statuses, ["BLANK", "O", "X"])
        self.assertEqual(len(raw.objects), 6)
        raw.objects = objects[:4]
        self.assertEqual(len(display_result(raw).objects), 1)
        raw.objects = objects[1:4]
        self.assertEqual(display_result(raw).objects, [])


class TcpMockTest(unittest.TestCase):
    def test_intrinsic_gui_and_tcp(self):
        from DemoTemplate.inspection import detection_text, FRAME_SIZE
        from robot_sender import pack_reply
        from DemoTemplate.inspection import nearest_target, TOP_Z_MM

        obj = SimpleNamespace(status="X", geometry_valid=True, center=(2614.046785, 1667.914112))
        text, detail = detection_text(obj, FRAME_SIZE)
        self.assertIn("X=621.06 Y=-317.39", text)
        self.assertIn("H16 | TOOL_1 | Z=-164.50", detail)
        _, code, x, y, _ = nearest_target([obj], FRAME_SIZE)
        self.assertEqual(
            pack_reply(dict(status="ok", id=code, x=x, y=y, z=TOP_Z_MM)),
            b"1,621.06,-317.39,-164.50,-3.10;",
        )

    def test_display_coordinates(self):
        from camera_display import candidates

        objects = [
            SimpleNamespace(status=s, geometry_valid=True, center=p)
            for s, p in [
                ("O", (0, 0)),
                ("BLANK", (3000, 1500)),
                ("X", (4205.77, 1011.99)),
                ("X", (4016.18, 1165.33)),
            ]
        ]
        [(_, _, payload)] = candidates(objects)
        self.assertEqual(payload, b"657.28,-421.31,-164.50,-3.10")
        self.check_echo(payload, payload)

    def test_kuka_client_echo(self):
        self.check_echo(b"550.20,-96.30,50.00,0.00")

    def check_echo(self, sample, *args):
        with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(1) as pool:
            listener.settimeout(2)
            result = pool.submit(serve_test, listener, 2, *args)
            with socket.create_connection(listener.getsockname(), timeout=2) as client:
                with client.makefile("rb") as stream:
                    self.assertEqual(stream.read(len(sample) + 1), sample + b";")
                client.sendall(b"I got ")
                client.sendall(sample + b"\r\n")
            result.result()

    def ping(self, chunks):
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as worker:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(2)

            def respond():
                with listener.accept()[0] as client:
                    client.settimeout(2)
                    with client.makefile("rb") as stream:
                        self.assertEqual(stream.readline(), b"PING\n")
                    for chunk in chunks:
                        client.sendall(chunk)

            reply = worker.submit(respond)
            try:
                exchange("127.0.0.1", listener.getsockname()[1], 2, False)
            finally:
                reply.result()

    def test_fragmented_reply(self):
        self.ping([b"PO", b"NG\r", b"\n"])

    def test_missing_delimiter(self):
        with self.assertRaisesRegex(ValueError, "before reply delimiter"):
            self.ping([b"PONG"])

    def test_unexpected_reply(self):
        with self.assertRaisesRegex(ValueError, "Unexpected controller reply"):
            self.ping([b"ERROR\n"])
