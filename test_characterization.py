"""Khóa hành vi trước refactor. Chỉ dùng dữ liệu tại chỗ và thiết bị giả."""

import io
import unittest
from unittest.mock import Mock, patch

from camera import open_camera
from coordinate_transform import apply_height_offset, pixel_to_robot
from robot_sender import pack_reply, run_org_sync


class OfflineContracts(unittest.TestCase):
    def test_height_and_wire_format(self):
        x, y = pixel_to_robot(2614.046785, 1667.914112)
        target = dict(status="ok", id=1, x=x, y=y, z=apply_height_offset(-214.5))
        self.assertEqual(pack_reply(target), b"1,621.06,-317.39,-164.50,-3.10;")
        for invalid in (float("nan"), float("inf"), "600", True):
            self.assertEqual(pack_reply(dict(target, x=invalid)), b"ERROR;")

    def test_camera_cleanup_after_exception(self):
        with patch("camera.HikrobotCamera") as camera:
            with self.assertRaisesRegex(RuntimeError, "offline"):
                with open_camera("hikrobot", 0) as read:
                    self.assertIs(read, camera.return_value.read)
                    raise RuntimeError("offline")
            camera.return_value.close.assert_called_once_with()

    def test_org_sync_requires_both_receipts(self):
        packet = b"2,530.00,-415.00,-164.50,-3.10;"
        echo = b"I got " + packet + b"\n"
        seen = b"SEEN " + packet + b"\n"
        for receipts in (echo + seen, seen + echo, echo + echo):
            client = Mock()
            stream = io.BytesIO(b"READY\n" + receipts + b"I got OK;\nDONE\n")
            client.makefile.return_value = stream
            duplicate = receipts == echo + echo
            # Sau DONE, EOF kết thúc phiên giả thay vì gửi thêm mục tiêu.
            with (
                patch("robot_sender.request_coordinates", return_value=packet),
                patch("robot_sender.notify_done") as done,
            ):
                with self.assertRaises(ValueError if duplicate else ConnectionError):
                    run_org_sync(client, "mock")
                sent = [call.args[0] for call in client.sendall.call_args_list]
                self.assertEqual(sent, [packet] if duplicate else [packet, b"OK;"])
                self.assertEqual(done.call_count, 0 if duplicate else 1)

    def test_org_sync_reports_unexpected_status_without_resending(self):
        packet = b"1,579.65,-260.10,-164.50,-3.10;"
        for status in (b"READY", b"DONE;", b"", b"ERROR"):
            client = Mock()
            replies = b"READY\nI got " + packet + b"\nSEEN " + packet + b"\nI got OK;\n"
            client.makefile.return_value = io.BytesIO(replies + status + b"\r\nREADY\n")
            with (
                patch("robot_sender.request_coordinates", return_value=packet) as request,
                patch("robot_sender.notify_done") as done,
                self.assertRaisesRegex(ValueError, "Missing DONE") as error,
            ):
                run_org_sync(client, "mock")
            self.assertIn(repr(status), str(error.exception))
            request.assert_called_once()
            done.assert_not_called()
            self.assertEqual([c.args[0] for c in client.sendall.call_args_list], [packet, b"OK;"])

    def test_org_sync_rejects_outside_window(self):
        client = Mock()
        client.makefile.return_value = io.BytesIO(b"READY\n")
        packet = b"1,650.01,-300.00,-164.50,-3.10;"
        with patch("robot_sender.request_coordinates", return_value=packet):
            with self.assertRaisesRegex(ValueError, "Outside test window"):
                run_org_sync(client, "mock")
        client.sendall.assert_called_once_with(b"ERROR;")
