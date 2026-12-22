"""Chia dữ liệu theo phiên và huấn luyện SVM khi có yêu cầu."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import cv2
import numpy as np

from classification import CLASS_MAP
from config import IMAGE_EXTENSIONS, ROOT
from feature_extraction import FEATURE_PROFILE, extract_image_features
from preprocessing import read_image


def group_sessions(samples, session_manifest, session_gap):
    """Ưu tiên nhật ký phiên. Nếu thiếu, dùng khoảng cách thời gian giữa hai ảnh."""
    source = f"filename timestamp gap > {session_gap:g} seconds"
    if session_manifest:
        session_ids = json.loads(session_manifest.read_text(encoding="utf-8-sig"))
        if (
            not isinstance(session_ids, dict)
            or set(session_ids) != {p for p, _ in samples}
            or not all(isinstance(s, str) and s.strip() for s in session_ids.values())
        ):
            raise ValueError("Session manifest must map every relative image path to a session ID")
        source = "explicit session manifest"
    else:
        timestamps = []
        for path, _ in samples:
            match = re.match(r"Image_(\d{17})(?:_|\.)", Path(path).name)
            if match is None:
                raise ValueError(f"No timestamp in {path}. Supply --sessions.")
            timestamp = datetime.strptime(match[1], "%Y%m%d%H%M%S%f")
            timestamps.append((timestamp, path))
        session_ids = {}
        previous = session_start = None
        for timestamp, path in sorted(timestamps):
            if previous is None or (timestamp - previous).total_seconds() > session_gap:
                session_start = timestamp.isoformat(timespec="milliseconds")
            session_ids[path] = session_start
            previous = timestamp
    return session_ids, source


def validation_candidates(session_count):
    """Thử hết tổ hợp nhỏ, lấy mẫu với seed cố định khi có nhiều phiên."""
    if session_count <= 15:
        for size in range(1, session_count):
            yield from combinations(range(session_count), size)
        return

    rng = np.random.default_rng(42)
    for size in range(1, session_count):
        for _ in range(100):
            indices = rng.choice(session_count, size=size, replace=False)
            yield tuple(sorted(indices))


def choose_validation(root, samples, labels, session_ids):
    """Giữ nguyên phiên và ảnh trùng byte khi tìm tập gần 20% nhất."""
    groups = defaultdict(Counter)
    for path, label in samples:
        session = session_ids[path]
        groups[session][label] += 1
    sessions = sorted(groups)
    if len(sessions) < 2:
        raise ValueError("Need at least two collection sessions")

    # Mỗi hàng là một phiên, mỗi cột là số ảnh của một lớp.
    rows = []
    for session in sessions:
        rows.append([groups[session][label] for label in labels])
    counts = np.array(rows)
    totals = counts.sum(axis=0)

    hashes = {}
    same_content = defaultdict(set)
    for path, _ in samples:
        digest = hashlib.sha256((root / path).read_bytes()).hexdigest()
        hashes[path] = digest
        same_content[digest].add(session_ids[path])
    duplicates = [members for members in same_content.values() if len(members) > 1]
    best = None
    for indices in validation_candidates(len(sessions)):
        val_counts = counts[list(indices)].sum(axis=0)
        if np.any(val_counts == 0) or np.any(val_counts == totals):
            continue
        val_sessions = {sessions[i] for i in indices}
        # Loại cách chia nếu cùng một ảnh xuất hiện ở cả hai tập.
        has_leakage = False
        for members in duplicates:
            in_validation = len(members & val_sessions)
            if 0 < in_validation < len(members):
                has_leakage = True
                break
        if has_leakage:
            continue
        overall = abs(val_counts.sum() / totals.sum() - 0.20)
        balance = np.mean(abs(val_counts / totals - 0.20))
        rank = (float(overall + balance), float(overall), indices)
        if best is None or rank < best[0]:
            best = rank, val_sessions
    if best is None:
        raise ValueError("No grouped split covers all classes on both sides without exact duplicates")
    val_sessions = best[1]
    return hashes, val_sessions


def plan_split(root, session_manifest=None, session_gap=120):
    if session_gap <= 0:
        raise ValueError("session gap must be positive")
    labels = sorted(CLASS_MAP)
    samples = []
    for label in labels:
        for path in sorted((root / label).rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path.relative_to(root).as_posix(), label))
    if {label for _, label in samples} != set(labels):
        raise ValueError("Need samples in class1, class2 and class3")
    session_ids, source = group_sessions(samples, session_manifest, session_gap)
    hashes, val_sessions = choose_validation(root, samples, labels, session_ids)
    return {
        "session_source": source,
        "labels": labels,
        "target_validation_fraction": 0.20,
        "samples": [
            {
                "path": path,
                "label": label,
                "session": session_ids[path],
                "sha256": hashes[path],
                "split": "validation" if session_ids[path] in val_sessions else "train",
            }
            for path, label in samples
        ],
    }


def train(root, split, model_path, augment):
    """Chỉ tăng cường ảnh train. Validation dùng ảnh gốc để chấm SVM."""
    labels = split["labels"]
    labels_path = model_path.with_name(model_path.name + ".labels.json")
    features_path = model_path.with_name(model_path.name + ".features.json")
    if any(path.exists() for path in (model_path, labels_path, features_path)):
        raise ValueError("Choose a new model path to preserve existing model and sidecars")
    train_features, train_targets, val_features, val_targets = [], [], [], []
    for sample in split["samples"]:
        target = labels.index(sample["label"])
        image = read_image(root / sample["path"])
        features = extract_image_features(image)
        if sample["split"] == "train":
            train_features.append(features)
            train_targets.append(target)
            if augment:
                for turns in (1, 2, 3):
                    train_features.append(extract_image_features(np.rot90(image, turns).copy()))
                    train_targets.append(target)
        else:
            val_features.append(features)
            val_targets.append(target)
    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(cv2.ml.SVM_LINEAR)
    model.setC(1.0)
    if not model.train(
        np.asarray(train_features, np.float32), cv2.ml.ROW_SAMPLE, np.asarray(train_targets, np.int32)
    ):
        raise ValueError("SVM training failed")
    predictions = model.predict(np.asarray(val_features, np.float32))[1].ravel()
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(confusion, (val_targets, predictions.astype(int)), 1)
    print(
        json.dumps(
            {
                "closed_set_validation_accuracy": float(np.mean(predictions == val_targets)),
                "labels": labels,
                "confusion": confusion.tolist(),
            }
        )
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    labels_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    references = [
        {"path": sample["path"], "label": sample["label"]}
        for sample in split["samples"]
        if sample["split"] == "train"
    ]
    features_path.write_text(
        json.dumps(
            {"profile": FEATURE_PROFILE, "labels": labels, "reference_samples": references}, indent=2
        ),
        encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("split", "train"))
    parser.add_argument("data_dir", type=Path, nargs="?", default=ROOT / "datasets")
    parser.add_argument("--session-gap", type=float, default=120)
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset_split.json")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "train" and args.model is None:
        parser.error("Explicit --model pointing to a new file is required")
    try:
        split = plan_split(args.data_dir, args.sessions, args.session_gap)
        args.output.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
        summary = {}
        for name in ("train", "validation"):
            summary[name] = dict.fromkeys(split["labels"], 0)
        for sample in split["samples"]:
            summary[sample["split"]][sample["label"]] += 1
        print(json.dumps(summary))
        if args.command == "train":
            train(args.data_dir, split, args.model, args.augment)
    except (OSError, ValueError, TypeError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
