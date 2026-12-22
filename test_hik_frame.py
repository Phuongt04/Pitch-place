import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from camera import HikrobotCamera, preferred_interface


class FrameTests(unittest.TestCase):
    def test_fast_roi_reopen_and_restore(self):
        from DemoTemplate import fast_roi

        state = dict(zip(fast_roi.KEYS, fast_roi.FULL))
        cam = Mock()
        def read(key, value):
            value.nCurValue = state[key]
            return 0

        cam.MV_CC_GetIntValue.side_effect = read
        cam.MV_CC_SetIntValue.side_effect = lambda k, v: state.update({k: v}) or 0
        fast_roi.configure(cam, SimpleNamespace)
        self.assertEqual(tuple(state.values()), fast_roi.ROI)
        cam.MV_CC_SetIntValue.reset_mock()
        fast_roi.configure(cam, SimpleNamespace)
        cam.MV_CC_SetIntValue.assert_not_called()
        fast_roi.configure(cam, SimpleNamespace, roi=fast_roi.COMPACT)
        self.assertEqual(tuple(state.values()), fast_roi.COMPACT)
        state.update(zip(fast_roi.KEYS, fast_roi.PREVIOUS_COMPACT))
        fast_roi.configure(cam, SimpleNamespace, roi=fast_roi.COMPACT)
        self.assertEqual(tuple(state.values()), (3840, 2304, 256, 640))
        fast_roi.configure(cam, SimpleNamespace, roi=fast_roi.ROI)
        self.assertEqual(tuple(state.values()), fast_roi.ROI)
        fast_roi.configure(cam, SimpleNamespace, restore=True)
        self.assertEqual(tuple(state.values()), fast_roi.FULL)
        state["OffsetX"] = 16
        with self.assertRaisesRegex(RuntimeError, "Unexpected camera geometry"):
            fast_roi.configure(cam, SimpleNamespace)

    def test_compact_roi_parity(self):
        import cv2
        import numpy as np
        from DemoTemplate import fast_roi
        from classification import Classifier
        from config import ROOT, DEFAULT_MODEL, Settings
        from line_pipeline import LinePipeline, prepare_gray
        from DemoTemplate.inspection import CameraWorker

        samples = sorted(ROOT.glob("Image*.bmp"))
        if not samples:
            self.skipTest("No HIK sample images")
        settings = Settings.load(ROOT / "hik_workspace.json")
        pipeline = LinePipeline(settings, Classifier(DEFAULT_MODEL, settings), isolated=True, compact=True)
        self.addCleanup(pipeline.close)
        worker = CameraWorker(SimpleNamespace(fast_roi="3840x2304"), None)
        for path in samples:
            frame = cv2.imread(str(path))
            results = []
            for roi in (fast_roi.ROI, fast_roi.PREVIOUS_COMPACT, fast_roi.COMPACT):
                w, h, x, y = roi
                crop = frame[y:y+h, x:x+w].copy()
                restored = fast_roi.full_frame(crop, roi)
                np.testing.assert_array_equal(restored[y:y+h, x:x+w], crop)
                pipeline.compact = False
                result, _ = pipeline.process(restored)
                if roi == fast_roi.COMPACT:
                    np.testing.assert_array_equal(prepare_gray(restored), prepare_gray(restored, True, pipeline.prep))
                    pipeline.compact = True
                    direct = worker.convert_compact(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    np.testing.assert_array_equal(restored, direct)
                    optimized, _ = pipeline.process(direct)
                    self.assertEqual(result.objects, optimized.objects, path.name)
                results.append([o for o in result.objects if fast_roi.inside(o, roi)])
            self.assertEqual(results[0], results[1], path.name)
            self.assertEqual(results[1], results[2], path.name)

    def test_compact_right_edge(self):
        from DemoTemplate import fast_roi

        for right, accepted in ((4087, True), (4088, False), (4200, False)):
            obj = SimpleNamespace(bbox=(right - 1600, 1000, 1600, 1300))
            self.assertTrue(fast_roi.inside(obj, fast_roi.PREVIOUS_COMPACT))
            self.assertEqual(fast_roi.inside(obj, fast_roi.COMPACT), accepted)

    def test_gige_uses_matching_subnet_for_same_camera_only(self):
        def device(mac, host):
            net = SimpleNamespace(nCurrentIp=0xA9FED901, nCurrentSubNetMask=0xFFFFFF00, nNetExport=host)
            return SimpleNamespace(
                nMacAddrHigh=1,
                nMacAddrLow=mac,
                nTLayerType=1,
                SpecialInfo=SimpleNamespace(stGigEInfo=net),
            )

        wifi = device(1, 0x0A0B8415)
        wired = device(1, 0xA9FED914)
        other = device(2, 0xA9FED914)
        self.assertEqual(preferred_interface([wifi, other, wired], 0, 1), 2)
        self.assertEqual(preferred_interface([wired, wifi], 0, 1), 0)
        self.assertEqual(preferred_interface([wifi, other], 0, 1), 0)
        # Both adapters can reach the same camera. Prefer Ethernet regardless of order.
        wifi.SpecialInfo.stGigEInfo.nNetExport = 0xA9FED915
        self.assertEqual(preferred_interface([wifi, other, wired], 0, 1, {0xA9FED914}), 2)
        self.assertEqual(preferred_interface([wired, wifi], 1, 1, {0xA9FED914}), 0)

    def test_drop_before_conversion_and_release(self):
        cam = HikrobotCamera.__new__(HikrobotCamera)
        cam.on_drop = Mock()
        cam.camera = Mock()
        cam.camera.MV_CC_GetImageBuffer.return_value = 0
        cam.camera.MV_CC_FreeImageBuffer.return_value = 0
        cam.last_frame_number = None
        info = SimpleNamespace(
            nWidth=2, nHeight=2, nFrameNum=1, nFrameLen=4, enPixelType=1, nLostPacket=3
        )
        data = SimpleNamespace(stFrameInfo=info, pBufAddr=(ctypes.c_ubyte * 4)(1, 2, 3, 4))
        cam.sdk = SimpleNamespace(
            MV_FRAME_OUT=lambda: data,
            MV_E_NODATA=99,
            PixelType_Gvsp_Mono8=1,
            PixelType_Gvsp_BayerGR8=2,
            PixelType_Gvsp_BayerRG8=3,
            PixelType_Gvsp_BayerGB8=4,
            PixelType_Gvsp_BayerBG8=5,
            PixelType_Gvsp_BGR8_Packed=6,
            PixelType_Gvsp_RGB8_Packed=7,
        )
        self.assertIsNone(cam.read())
        info.nFrameNum, info.nLostPacket, info.nFrameLen = 2, 0, 3
        self.assertIsNone(cam.read())
        info.nFrameNum, info.nFrameLen = 3, 4
        self.assertEqual(cam.read().shape, (2, 2, 3))
        self.assertEqual(cam.on_drop.call_count, 2)
        self.assertEqual(cam.camera.MV_CC_FreeImageBuffer.call_count, 3)
        info.nFrameNum, info.nLostPacket = 4, 7
        self.assertEqual(cam.read(preview=True).shape, (2, 2, 3))
        self.assertEqual(cam.lost_packets, 7)
        info.nFrameNum, info.nFrameLen = 5, 3
        self.assertIsNone(cam.read(preview=True))
        self.assertEqual(cam.camera.MV_CC_FreeImageBuffer.call_count, 5)
