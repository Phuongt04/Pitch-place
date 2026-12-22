import socket
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from robot_sender import run_cycles, pack_reply


class Cycles(unittest.TestCase):
    def test_empty_and_repeat_wait_for_a_new_detection(self):
        def target(x):
            return pack_reply(dict(status="ok", id=2, x=x, y=-348, z=-164.5))

        frames = [b"EMPTY;", target(564), target(564.4), target(580), b"ERROR;"]
        with (
            ThreadPoolExecutor(1) as pool,
            patch("robot_sender.request_coordinates", side_effect=frames) as detect,
        ):
            a, b = socket.socketpair()
            with a, b:
                a.settimeout(2)
                future = pool.submit(run_cycles, b, "test")
                for i, expected in enumerate([frames[0], frames[1], b"EMPTY;", frames[3], frames[4]]):
                    a.sendall((b"DONE\n" if i in (2, 4) else b"") + b"READY\n")
                    self.assertEqual(a.recv(128), expected)
                    self.assertEqual(detect.call_count, i + 1)
                future.result(timeout=2)

    def test_fresh_frame(self):
        import numpy as np
        from threading import Event
        from DemoTemplate.inspection import CameraWorker

        w = CameraWorker(None, None)
        w.flush_requested = Event()
        rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        w.previous_detection = 4
        with ThreadPoolExecutor(1) as pool:
            with patch("DemoTemplate.inspection.perf_counter", return_value=10):
                future = pool.submit(w.read, True)
                self.assertTrue(w.flush_requested.wait(1))
                w.receive_rgb(rgb, 0, 9, 5)
                w.receive_rgb(rgb, 0, 11, 4)
                w.receive_rgb(rgb, 2, 12, 6)
                self.assertFalse(future.done())
                w.receive_rgb(rgb, 0, 13, 7)
                self.assertIsNotNone(future.result(timeout=1))
                self.assertEqual(w.frame_number, 7)

    def test_handshake(self):
        packets = [
            pack_reply(dict(status="ok", id=i, x=564.63, y=-348.02, z=-164.5)) for i in (1, 2, 3, 3)
        ]
        with (
            ThreadPoolExecutor(1) as pool,
            patch("robot_sender.request_coordinates", side_effect=packets) as detect,
        ):
            a, b = socket.socketpair()
            with a, b:
                a.settimeout(2)
                future = pool.submit(run_cycles, b, "test")
                for i, expected in enumerate(packets[:3] + [b"EMPTY;"]):
                    a.sendall((b"DONE\r\n" if i else b"") + b"READY\r\n")
                    self.assertEqual(a.recv(100), expected)
                    self.assertEqual(detect.call_count, i + 1)
                a.shutdown(socket.SHUT_WR)
                future.result(timeout=2)

    def test_duplicate_ready(self):
        with (
            ThreadPoolExecutor(1) as pool,
            patch(
                "robot_sender.request_coordinates", return_value=b"1,560,-300,-164.50,-3.10;"
            ) as detect,
        ):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(b"READY\nREADY\n")
                with self.assertRaises(ValueError):
                    pool.submit(run_cycles, b, "test").result(timeout=2)
                detect.assert_called_once()
