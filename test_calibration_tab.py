import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from calibration_tab import CalibrationTab, CHECK, K, DIST, solve


class CalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])
        cls.gray = np.zeros((3840, 5120), np.uint8)
        for row in range(5):
            for col in range(4):
                cv2.circle(cls.gray, (1300 + 800 * col - 400 * (row % 2), 950 + 400 * row), 180, 255, -1)

    def test_draft_and_validation(self):
        t = CalibrationTab()
        t.load_frame(self.gray)
        self.assertEqual(t.uv.shape, (20, 2))
        self.assertGreater(t.uv[0, 0], t.uv[3, 0])
        xy = cv2.undistortPoints(t.uv.astype(float)[:, None], K, DIST, P=K)[:, 0] / 10
        h, _ = solve(t.uv, xy)
        xy[CHECK, 1] += 10
        h2, _ = solve(t.uv, xy)
        np.testing.assert_allclose(h, h2)
        for i, pair in enumerate(xy):
            for j, v in enumerate(pair, 3):
                t.table.item(i, j).setText(str(v))
        t.calculate()
        self.assertIn("Check RMSE 10.000", t.report)
        with tempfile.TemporaryDirectory() as tmp, patch("calibration_tab.ROOT", Path(tmp)):
            t.save(True)
            d = next(Path(tmp).iterdir())
            self.assertTrue((d / "errors.csv").exists())
            with np.load(d / "candidate.npz") as data:
                np.testing.assert_allclose(data["H"], h)
            t.table.item(0, 3).setText("")
            self.assertFalse(t.export.isEnabled())
            with np.load(d / "session.npz") as data:
                t.load_frame(data["gray"], data["entries"], float(data["z_mm"]), data["uv"])
            t.calculate()
            self.assertIn("Check RMSE 10.000", t.report)
            t.load_frame(np.zeros_like(self.gray))
            self.assertIn("rejected", t.summary.text())
