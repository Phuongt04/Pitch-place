"""Phân loại bằng SVM và đối chiếu khoảng cách HOG với ảnh tham chiếu."""

import json

import cv2
import numpy as np

from config import DEFAULT_MODEL, IMAGE_EXTENSIONS, ROOT
from feature_extraction import FEATURE_PROFILE, HOG, extract_image_features
from preprocessing import read_image
from verification import verify_surface


NO_OBJECT = "NO_OBJECT"
INVALID_OBJECT = "INVALID_OBJECT"
UNKNOWN = "UNKNOWN"
CLASS_MAP = {"class1": "X", "class2": "O", "class3": "BLANK"}


class Classifier:
    def __init__(self, model_path, settings, reference_dir=None):
        self.settings = settings
        self.labels = json.loads(
            model_path.with_name(model_path.name + ".labels.json").read_text(encoding="utf-8")
        )
        if (
            not isinstance(self.labels, list)
            or len(self.labels) != 3
            or not all(isinstance(label, str) for label in self.labels)
            or set(self.labels) != CLASS_MAP.keys()
        ):
            raise ValueError("Expected the three dataset labels class1, class2 and class3")
        metadata_path = model_path.with_name(model_path.name + ".features.json")
        reference_samples = None
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata["profile"] != FEATURE_PROFILE or metadata["labels"] != self.labels:
                raise ValueError("Model feature profile or label order mismatch")
            reference_samples = metadata.get("reference_samples")
        self.model = self.load_model(model_path)
        if reference_dir is None and model_path.resolve() == DEFAULT_MODEL:
            reference_dir = ROOT / "datasets"
        if reference_dir is None:
            raise ValueError("Pass --reference-dir for a custom model")
        self.load_references(reference_dir, reference_samples)

    def load_model(self, model_path):
        """Đối chiếu ID lớp và số chiều HOG trước khi dùng model."""
        storage = cv2.FileStorage(str(model_path), cv2.FILE_STORAGE_READ)
        try:
            ids = storage.getNode("opencv_ml_svm").getNode("class_labels").mat()
        finally:
            storage.release()
        if ids is None or ids.ravel().tolist() != list(range(len(self.labels))):
            raise ValueError("SVM class IDs do not match the label file")
        model = cv2.ml.SVM_load(str(model_path))
        if (
            not model.isTrained()
            or model.getType() != cv2.ml.SVM_C_SVC
            or model.getVarCount() != HOG.getDescriptorSize()
        ):
            raise ValueError("Incompatible SVM type or HOG dimension")

        return model

    def load_references(self, reference_dir, reference_samples):
        """Chuẩn hóa vector để tích vô hướng bằng cosine của hai mẫu."""
        if not reference_dir.is_dir():
            raise ValueError(f"Reference folder missing: {reference_dir}")
        self.reference_paths = []
        vectors, targets = [], []
        for class_id, label in enumerate(self.labels):
            if reference_samples is None:
                paths = (reference_dir / label).rglob("*")
            else:
                paths = []
                for sample in reference_samples:
                    if sample["label"] == label:
                        paths.append(reference_dir / sample["path"])
            for path in sorted(paths):
                if reference_samples is not None and not path.is_file():
                    raise ValueError(f"Training reference image missing: {path}")
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                image = read_image(path)
                has_alpha = image.ndim == 3 and image.shape[2] == 4
                if has_alpha and verify_surface(image, self.settings):
                    continue
                hog = extract_image_features(image)
                norm = np.linalg.norm(hog)
                if norm > 0:
                    self.reference_paths.append(path)
                    vectors.append(hog / norm)
                    targets.append(class_id)
        self.reference = np.asarray(vectors, dtype=np.float32)
        self.targets = np.asarray(targets, dtype=np.int32)
        if len(set(targets)) != len(self.labels):
            raise ValueError("Every class needs a usable reference feature")

    def classify(self, hog):
        """Trả nhãn, lý do loại và khoảng cách cosine, không phải xác suất."""
        norm = np.linalg.norm(hog)
        if norm == 0 or not np.isfinite(norm):
            return UNKNOWN, "missing_reference_or_feature", None
        similarities = np.einsum("ij,j->i", self.reference, hog / norm)
        # Mỗi lớp chỉ lấy mẫu có HOG giống vật đang xét nhất.
        distances = []
        for class_id in range(len(self.labels)):
            class_scores = similarities[self.targets == class_id]
            distance = np.clip(1 - class_scores.max(), 0, 1)
            distances.append(float(distance))

        closest, next_closest = np.argsort(distances)[:2]
        best_distance = distances[closest]
        if best_distance > self.settings.max_feature_distance:
            return UNKNOWN, "feature_distance", best_distance
        gap = distances[next_closest] - best_distance
        if gap < self.settings.min_class_gap:
            return UNKNOWN, "ambiguous_reference", best_distance

        _, predictions = self.model.predict(hog.reshape(1, -1))
        predicted_id = int(predictions[0, 0])
        if predicted_id != closest:
            return UNKNOWN, "svm_reference_disagreement", best_distance
        label = self.labels[predicted_id]
        return CLASS_MAP[label], None, best_distance
