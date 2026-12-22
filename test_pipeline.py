"""Regression checks for the legacy descriptor and qualified camera inference."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from classification import Classifier, INVALID_OBJECT, UNKNOWN
from config import DEFAULT_MODEL, ROOT, Settings
from evaluate import evaluate
from feature_extraction import HOG, extract_image_features
from inference import Pipeline
from preprocessing import read_image
from rectification import order_box_points
from train import plan_split
from visualization import draw, save_debug


class RecordingClassifier:
    def __init__(self):
        self.calls = 0

    def classify(self, hog):
        assert hog.shape == (1764,)
        self.calls += 1
        return UNKNOWN, "test", None


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(roi=(0.05, 0.05, 0.9, 0.9))
        self.classifier = RecordingClassifier()
        self.pipeline = Pipeline(self.settings, self.classifier)
        self.frame = np.full((480, 640, 3), 20, np.uint8)

    def test_empty_and_invalid_do_not_classify(self):
        result, _ = self.pipeline.process(self.frame)
        self.assertEqual(result.to_dict()["statuses"], ["NO_OBJECT"])
        cv2.circle(self.frame, (180, 190), 60, (180, 180, 180), -1)
        cv2.rectangle(self.frame, (32, 310), (130, 408), (180, 180, 180), -1)
        result, _ = self.pipeline.process(self.frame)
        self.assertEqual({obj.reason for obj in result.objects}, {"roi_border", "rectangularity"})
        self.assertTrue(all(obj.status == INVALID_OBJECT for obj in result.objects))
        self.assertEqual(self.classifier.calls, 0)

    def test_rotated_multiple_and_debug(self):
        for center, angle in (((170, 220), 22), ((415, 290), -34)):
            box = cv2.boxPoints((center, (115, 98), angle)).astype(np.int32)
            cv2.fillConvexPoly(self.frame, box, (180, 180, 180))
        result, debug = self.pipeline.process(self.frame, debug=True)
        self.assertEqual(self.classifier.calls, 2)
        self.assertEqual([obj.status for obj in result.objects], [UNKNOWN, UNKNOWN])
        for obj, center, angle in zip(result.objects, ((170, 220), (415, 290)), (22, -34)):
            corners = np.asarray(obj.rotated_box)
            np.testing.assert_allclose(corners.mean(axis=0), obj.center, atol=0.001)
            self.assertTrue(np.all(np.abs(corners[1] - corners[0]) > 5))
            np.testing.assert_allclose(obj.center, center, atol=2)
            self.assertAlmostEqual(obj.angle_deg, angle, delta=3)
            self.assertTrue(obj.geometry_valid)
        self.assertEqual(debug.preprocessed[0].shape, (64, 64))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "snapshot"
            save_debug(path, self.frame, draw(self.frame, result), result, debug)
            self.assertTrue((path / "prediction.json").is_file())
            self.assertEqual(read_image(path / "surface_1.png").shape, (400, 400, 4))

    def test_background_and_bad_input(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "background.png"
            self.assertTrue(cv2.imwrite(str(path), self.frame))
            pipeline = Pipeline(replace(self.settings, background_image=str(path)), self.classifier)
            self.assertFalse(pipeline.process(self.frame)[0].objects)
            cv2.rectangle(self.frame, (100, 100), (200, 200), (160, 160, 160), -1)
            self.assertEqual(len(pipeline.process(self.frame)[0].objects), 1)
            with self.assertRaisesRegex(ValueError, "identical dimensions"):
                pipeline.process(self.frame[:400])
        with self.assertRaisesRegex(ValueError, "BGR frame"):
            self.pipeline.process(None)
        with self.assertRaisesRegex(ValueError, "ROI"):
            self.pipeline.process(self.frame[:3, :3])
        with self.assertRaises(ValueError):
            Settings(roi=(0.9, 0, 0.5, 1))

    def test_bad_surface_is_rejected(self):
        self.frame[100:200, 100:200] = 255
        result, _ = self.pipeline.process(self.frame)
        self.assertEqual(result.objects[0].reason, "surface_exposure")
        self.assertEqual(self.classifier.calls, 0)

    def test_testset_exact_duplicate_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "negative" / "empty.png"
            path.parent.mkdir()
            self.assertTrue(cv2.imwrite(str(path), self.frame))
            with self.assertRaisesRegex(ValueError, "duplicates development"):
                evaluate(Path(tmp), self.pipeline, [path])
            report = evaluate(Path(tmp), self.pipeline, [])
            self.assertEqual(report["per_group"]["NEGATIVE"], {"total": 1, "correct": 1})


class DatasetTests(unittest.TestCase):
    def test_three_real_surfaces_in_one_rotated_composite(self):
        frame = np.full((540, 960, 3), 9, np.uint8)
        placements = (
            ("class1", (170, 250), 20, (190, 160)),
            ("class2", (475, 275), -32, (195, 175)),
            ("class3", (775, 240), 61, (240, 145)),
        )
        src = np.float32([[0, 0], [399, 0], [399, 399], [0, 399]])
        for folder, center, angle, size in placements:
            path = sorted((ROOT / "datasets" / folder).glob("*.png"))[0]
            image = read_image(path, cv2.IMREAD_COLOR)
            destination = order_box_points(cv2.boxPoints((center, size, angle)))
            transform = cv2.getPerspectiveTransform(src, destination)
            warped = cv2.warpPerspective(image, transform, (960, 540))
            mask = cv2.warpPerspective(np.full((400, 400), 255, np.uint8), transform, (960, 540))
            frame[mask > 127] = warped[mask > 127]
        settings = Settings()
        pipeline = Pipeline(settings, Classifier(DEFAULT_MODEL, settings))
        result, _ = pipeline.process(frame)
        self.assertEqual(result.statuses, ["X", "O", "BLANK"])
        for obj, (_, center, angle, _) in zip(result.objects, placements, strict=True):
            np.testing.assert_allclose(obj.center, center, atol=2)
            self.assertAlmostEqual(obj.angle_deg, angle, delta=3)

    def test_legacy_hog_and_label_mapping(self):
        settings = Settings()
        classifier = Classifier(DEFAULT_MODEL, settings)
        for folder, label in (("class1", "X"), ("class2", "O"), ("class3", "BLANK")):
            paths = [path for path in classifier.reference_paths if path.parent.name == folder]
            accepted = set()
            for path in paths[:10]:
                image = read_image(path)
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if image.shape[2] == 4:
                    gray = (gray * (image[:, :, 3] / np.iinfo(image.dtype).max)).astype(image.dtype)
                if gray.dtype == np.uint16:
                    gray = (gray >> 8).astype(np.uint8)
                legacy = HOG.compute(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)).ravel()
                hog = extract_image_features(image)
                np.testing.assert_array_equal(legacy, hog)
                accepted.add(classifier.classify(hog)[0])
            self.assertIn(label, accepted)
            self.assertLessEqual(accepted, {label, UNKNOWN})
        noise = np.random.default_rng(42).random(1764, dtype=np.float32)
        self.assertEqual(classifier.classify(noise)[0], UNKNOWN)

    def test_grouped_split(self):
        samples = plan_split(ROOT / "datasets")["samples"]
        self.assertEqual(len(samples), 409)
        train = [s for s in samples if s["split"] == "train"]
        validation = [s for s in samples if s["split"] == "validation"]
        for key in ("session", "sha256"):
            self.assertFalse({s[key] for s in train} & {s[key] for s in validation})
        for group in (train, validation):
            self.assertEqual({s["label"] for s in group}, {"class1", "class2", "class3"})


if __name__ == "__main__":
    unittest.main()
