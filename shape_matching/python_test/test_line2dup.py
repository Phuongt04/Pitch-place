"""Automated checks of the line2dup Python module.

    python -m unittest -v test_line2dup        (or: python test_line2dup.py)
"""

import math
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line2dup  # noqa: E402

DATA = HERE.parent / "shape_based_matching" / "test"


def make_part(size=160):
    """Asymmetric test object (so that its rotation is well defined), BGR."""
    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    pts = np.array(
        [
            [c - 45, c - 40],
            [c + 45, c - 40],
            [c + 45, c - 10],
            [c - 10, c - 10],
            [c - 10, c + 45],
            [c - 45, c + 45],
        ],
        np.int32,
    )
    cv2.fillPoly(img, [pts], (230, 230, 230), cv2.LINE_AA)
    cv2.circle(img, (c + 25, c + 25), 14, (150, 150, 150), -1, cv2.LINE_AA)
    return img


def scene_with(part, x0, y0, shape=(384, 512)):
    """Black scene of `shape` with `part` pasted at (x0, y0)."""
    scene = np.zeros(shape + (3,), np.uint8)
    h, w = part.shape[:2]
    scene[y0 : y0 + h, x0 : x0 + w] = part
    return scene


def as_tuples(matches):
    return [(m.x, m.y, round(m.similarity, 4), m.class_id, m.template_id) for m in matches]


class TestMatching(unittest.TestCase):
    def test_finds_translated_part(self):
        part = make_part()
        det = line2dup.Detector(64, [4, 8])
        self.assertEqual(det.add_template(part, "part"), 0)
        t = det.get_templates("part", 0)[0]

        x0, y0 = 203, 117
        matches = det.match(scene_with(part, x0, y0), 90)
        self.assertTrue(matches)
        best = matches[0]
        self.assertEqual(best.similarity, 100)
        # T = 4 makes neighbouring positions score 100 too: allow T pixels
        self.assertLessEqual(abs(best.x - (x0 + t.tl_x)), 4)
        self.assertLessEqual(abs(best.y - (y0 + t.tl_y)), 4)
        self.assertEqual(len(line2dup.nms_matches(det, matches)), 1)

    def test_rotation(self):
        part = make_part(200)
        det = line2dup.Detector(64, [4, 8])
        shapes = line2dup.ShapeInfoProducer(part)
        shapes.angle_range = [0, 350]
        shapes.angle_step = 10
        shapes.produce_infos()
        center = (part.shape[1] / 2.0, part.shape[0] / 2.0)
        first = det.add_template(shapes.src_of(shapes.infos[0]), "part", shapes.mask_of(shapes.infos[0]))
        for info in shapes.infos[1:]:
            det.add_template_rotate("part", first, info.angle, center)
        self.assertEqual(det.num_templates("part"), 36)

        rotated = line2dup.ShapeInfoProducer.transform(part, 60, 1.0)
        matches = det.match(scene_with(rotated, 150, 80), 80)
        best = line2dup.nms_matches(det, matches)[0]
        self.assertAlmostEqual(shapes.infos[best.template_id].angle, 60, delta=10)

    def test_mask_restricts_search(self):
        part = make_part()
        det = line2dup.Detector(64, [4, 8])
        det.add_template(part, "part")
        scene = scene_with(part, 40, 40)
        scene[200:360, 300:460] = part
        mask = np.zeros(scene.shape[:2], np.uint8)
        mask[:, 256:] = 255  # only the right copy
        kept = line2dup.nms_matches(det, det.match(scene, 90, mask=mask))
        self.assertEqual(len(kept), 1)
        self.assertGreater(kept[0].x, 256)

    def test_gray_and_noncontiguous_inputs(self):
        part = make_part()
        det = line2dup.Detector(64, [4, 8])
        det.add_template(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), "part")
        scene = cv2.cvtColor(scene_with(part, 100, 60), cv2.COLOR_BGR2GRAY)
        expected = as_tuples(det.match(scene, 90))
        self.assertTrue(expected)
        big = np.zeros((scene.shape[0], scene.shape[1] * 2), np.uint8)
        big[:, ::2] = scene
        view = big[:, ::2]  # strided view, converted internally
        self.assertFalse(view.flags.c_contiguous)
        self.assertEqual(as_tuples(det.match(view, 90)), expected)
        self.assertEqual(as_tuples(det.match(scene[..., None], 90)), expected)  # (H, W, 1)

    def test_threads_give_same_results(self):
        part = make_part()
        det = line2dup.Detector(64, [4, 8])
        det.add_template(part, "part")
        for angle in range(10, 360, 10):
            det.add_template_rotate("part", 0, angle, (80, 80))
        scenes = [
            scene_with(line2dup.ShapeInfoProducer.transform(part, a, 1.0), 40 + 7 * i, 30 + 5 * i)
            for i, a in enumerate(range(0, 360, 45))
        ]
        expected = [as_tuples(det.match(s, 80)) for s in scenes]
        with ThreadPoolExecutor(4) as pool:
            for _ in range(3):
                got = list(pool.map(lambda s: as_tuples(det.match(s, 80)), scenes))
                self.assertEqual(got, expected)

    def test_save_load_roundtrip(self):
        part = make_part()
        det = line2dup.Detector(64, [4, 8], 25.0, 50.0)
        det.add_template(part, "part")
        det.add_template_rotate("part", 0, 30, (80, 80))
        scene = scene_with(part, 120, 90)
        with tempfile.TemporaryDirectory() as tmp:
            det.write(Path(tmp) / "detector.yaml")
            det.write_classes(str(Path(tmp) / "%s_templ.yaml"))

            det2 = line2dup.Detector()
            det2.read(Path(tmp) / "detector.yaml")
            det2.read_classes(["part"], str(Path(tmp) / "%s_templ.yaml"))

        self.assertEqual(
            (det2.T, det2.num_features, det2.weak_threshold, det2.strong_threshold),
            ([4, 8], 64, 25.0, 50.0),
        )
        self.assertEqual(as_tuples(det2.match(scene, 80)), as_tuples(det.match(scene, 80)))
        f1 = det.get_templates("part", 1)[0].features
        f2 = det2.get_templates("part", 1)[0].features
        self.assertEqual(
            [(f.x, f.y, f.label, f.theta) for f in f1], [(f.x, f.y, f.label, f.theta) for f in f2]
        )


class TestErrors(unittest.TestCase):
    def setUp(self):
        self.det = line2dup.Detector(64, [4, 8])
        self.det.add_template(make_part(), "part")

    def test_bad_images(self):
        with self.assertRaises(TypeError):
            self.det.match(np.zeros((64, 64), np.float32), 90)
        with self.assertRaises(ValueError):
            self.det.match(np.zeros((64, 64, 5), np.uint8), 90)
        with self.assertRaises(ValueError):
            self.det.match(np.zeros((0, 64), np.uint8), 90)
        with self.assertRaises(line2dup.Error):  # not a multiple of required_multiple (16)
            self.det.match(np.zeros((100, 100), np.uint8), 90)
        with self.assertRaises(ValueError):
            self.det.match(np.zeros((64, 64), np.uint8), 90, mask=np.zeros((32, 32), np.uint8))
        self.assertTrue(issubclass(line2dup.Error, RuntimeError))

    def test_bad_arguments(self):
        with self.assertRaises(line2dup.Error):
            line2dup.Detector(64, [])
        with self.assertRaises(line2dup.Error):
            self.det.add_template_rotate("part", 5, 10, (0, 0))
        with self.assertRaises(IndexError):
            self.det.get_templates("part", 1)
        with self.assertRaises(ValueError):
            self.det.write_classes("templ_%d.yaml")
        with self.assertRaises(FileNotFoundError):
            self.det.read_classes("missing", str(HERE / "no_such_dir" / "%s.yaml"))

    def test_featureless_template(self):
        self.assertEqual(self.det.add_template(np.zeros((64, 64), np.uint8), "empty"), -1)

    def test_missing_files(self):
        with self.assertRaises(FileNotFoundError):
            self.det.read(HERE / "no_such_dir" / "detector.yaml")
        with self.assertRaises(FileNotFoundError):
            line2dup.ShapeInfoProducer.load_infos(HERE / "no_such_dir" / "info.yaml")


class TestHelpers(unittest.TestCase):
    def test_pad_and_crop(self):
        img = np.arange(30 * 50 * 3, dtype=np.uint8).reshape(30, 50, 3)
        padded = line2dup.pad_to_multiple(img, 16)
        self.assertEqual(padded.shape, (32, 64, 3))
        np.testing.assert_array_equal(padded[:30, :50], img)
        np.testing.assert_array_equal(padded[31, 63], img[29, 49])  # "edge" mode
        self.assertEqual(line2dup.crop_to_multiple(img, 16).shape, (16, 48, 3))
        self.assertIs(line2dup.pad_to_multiple(padded, 16), padded)

    def test_required_multiple(self):
        self.assertEqual(line2dup.Detector(64, [4, 8]).required_multiple, 16)
        self.assertEqual(line2dup.Detector(64, [4]).required_multiple, 4)
        self.assertEqual(line2dup.Detector(64, [8, 8, 8]).required_multiple, 32)


def place(part, cx, cy, angle, scale, shape=(480, 640)):
    """Scene with `part` rotated/scaled about its center, centered at (cx, cy)."""
    h, w = part.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    m[:, 2] += (cx - w / 2.0, cy - h / 2.0)
    return cv2.warpAffine(part, m, (shape[1], shape[0]))


class TestShapeModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        part = make_part(200)
        # the template is a region of a bigger image, with clutter around it
        cls.big = np.full((300, 400, 3), 40, np.uint8)
        cv2.line(cls.big, (0, 20), (399, 280), (200, 200, 200), 3)
        cls.big[50:250, 100:300] = part
        cls.roi = (110, 60, 180, 180)  # object region; ROI center = part center (200, 150)
        cls.part = part[10:190, 10:190]
        cls.model = line2dup.ShapeModel()
        cls.info = cls.model.train(
            "part",
            cls.big,
            roi=cls.roi,
            angle_range=(0, 360),
            angle_step=5,
            scale_range=(0.8, 1.2),
            scale_step=0.1,
            num_features=96,
        )

    def test_training_summary(self):
        self.assertEqual(self.info["templates"], 72 * 5)
        self.assertEqual(self.model.detector.num_templates("part"), 360)
        poses = self.model.classes["part"]["poses"]
        self.assertEqual(poses[0], [0.0, 0.8])
        self.assertEqual(poses[-1], [355.0, 1.2])

    def test_finds_pose(self):
        for cx, cy, angle, scale in [(320, 240, 40, 1.1), (180, 300, 215, 0.9), (450, 170, 0, 1.0)]:
            scene = place(self.part, cx, cy, angle, scale)
            poses = self.model.find(scene, 80)
            self.assertTrue(poses, (cx, cy, angle, scale))
            p = poses[0]
            self.assertLessEqual(math.hypot(p.x - cx, p.y - cy), 4, (p, cx, cy))
            self.assertLessEqual(abs((p.angle - angle + 180) % 360 - 180), 5, (p, angle))
            self.assertLessEqual(abs(p.scale - scale), 0.1, (p, scale))
            np.testing.assert_allclose(p.to_image([(90, 90)])[0], (p.x, p.y), atol=1e-9)

    def test_small_image_is_padded(self):
        # the object fills the image: scores need room around the template (upstream
        # refinement window), find() pads automatically
        scene = place(self.part, 100, 100, 0, 1.0, shape=(200, 200))
        p = self.model.find(scene, 80)[0]
        self.assertGreaterEqual(p.score, 95)
        self.assertLessEqual(math.hypot(p.x - 100, p.y - 100), 4)

    def test_alpha_template(self):
        bgra = np.dstack(
            [
                np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8),
                np.zeros((200, 200), np.uint8),
            ]
        )
        part = make_part(200)
        inside = part.max(axis=2) > 0
        bgra[inside, :3] = part[inside]
        bgra[cv2.dilate(inside.astype(np.uint8), np.ones((9, 9))) > 0, 3] = 255
        model = line2dup.ShapeModel()
        model.train("alpha", bgra, angle_range=0)
        t = model.detector.get_templates("alpha", 0)[0]
        meta = model.classes["alpha"]
        xy = t.xy + (t.tl_x - meta["pad"][0], t.tl_y - meta["pad"][1])  # template image coords
        self.assertTrue(np.all(bgra[xy[:, 1], xy[:, 0], 3] > 0), "features outside the alpha mask")

    def test_save_load_unicode_path(self):
        scene = place(self.part, 300, 220, 75, 1.0)
        expected = [
            (p.class_id, p.x, p.y, p.angle, p.scale, p.score) for p in self.model.find(scene, 80)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "mô hình thử"
            self.model.save(folder)
            loaded = line2dup.ShapeModel.load(folder)
        got = [(p.class_id, p.x, p.y, p.angle, p.scale, p.score) for p in loaded.find(scene, 80)]
        self.assertEqual(got, expected)
        self.assertEqual(loaded.classes["part"]["poses"], self.model.classes["part"]["poses"])

    def test_retrain_replaces_class(self):
        model = line2dup.ShapeModel()
        model.train("p", self.part, angle_range=(0, 90), angle_step=10)
        model.train("p", self.part, angle_range=(0, 90), angle_step=30)
        self.assertEqual(model.detector.num_templates("p"), 4)
        self.assertEqual(len(model.classes["p"]["poses"]), 4)


@unittest.skipUnless((DATA / "case0" / "circle_templ.yaml").exists(), "C++ test data not found")
class TestCppData(unittest.TestCase):
    def test_reads_cpp_templates(self):
        det = line2dup.Detector(150, [4, 8])
        det.read_classes("circle", str(DATA / "case0" / "%s_templ.yaml"))
        self.assertGreater(det.num_templates("circle"), 50)
        img = line2dup.crop_to_multiple(cv2.imread(str(DATA / "case0" / "1.jpg")), 32)
        kept = line2dup.nms_matches(det, det.match(img, 90, "circle"))
        self.assertTrue(kept)
        # the speed-limit sign is at about (315, 190)
        t = det.get_templates("circle", kept[0].template_id)[0]
        cx, cy = kept[0].x + t.width / 2, kept[0].y + t.height / 2
        self.assertLess(abs(cx - 315) + abs(cy - 190), 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
