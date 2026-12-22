"""Chấm ảnh toàn khung theo lớp và loại ảnh trùng dữ liệu phát triển."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2

from classification import CLASS_MAP, Classifier
from config import DEFAULT_MODEL, IMAGE_EXTENSIONS, ROOT, Settings
from inference import Pipeline
from preprocessing import read_image


def evaluate(root, pipeline, forbidden_paths):
    labels = {**CLASS_MAP, "negative": "NEGATIVE"}
    forbidden = set()
    capture_ids = set()
    for path in forbidden_paths:
        forbidden.add(hashlib.sha256(path.read_bytes()).digest())
    for path in forbidden_paths:
        capture = re.match(r"Image_\d{17}(?!\d)", path.stem)
        if capture:
            capture_ids.add(capture[0])
    rows = []
    for folder, expected in labels.items():
        for path in sorted((root / folder).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            capture = re.match(r"Image_\d{17}(?!\d)", path.stem)
            if (capture and capture[0] in capture_ids) or hashlib.sha256(
                path.read_bytes()
            ).digest() in forbidden:
                raise ValueError(f"Test image duplicates development data: {path}")
            result, _ = pipeline.process(read_image(path, cv2.IMREAD_COLOR))
            accepted = [item.status for item in result.objects if item.status in CLASS_MAP.values()]
            if expected == "NEGATIVE":
                correct = not accepted
            else:
                correct = accepted == [expected]
            rows.append(
                {
                    "file": path.relative_to(root).as_posix(),
                    "expected": expected,
                    "correct": correct,
                    **result.to_dict(),
                }
            )
    if not rows:
        raise ValueError("No test images in class1, class2, class3 or negative folders")
    per_group = {}
    for label in labels.values():
        per_group[label] = {"total": 0, "correct": 0}
    for row in rows:
        group = per_group[row["expected"]]
        group["total"] += 1
        if row["correct"]:
            group["correct"] += 1
    return {"per_group": per_group, "frames": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--development-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        settings = Settings.load(args.config)
        classifier = Classifier(args.model, settings, args.reference_dir)
        development = [
            path
            for path in args.development_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        report = evaluate(
            args.test_dir, Pipeline(settings, classifier), set(development + classifier.reference_paths)
        )
        if args.output:
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["per_group"], indent=2))
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
