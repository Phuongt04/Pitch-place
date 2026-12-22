"""Helpers around Detector.match: image size, non-maximum suppression, drawing."""

import numpy as np


def pad_to_multiple(img, multiple, mode="edge"):
    """Pad bottom/right so height and width are multiples of `multiple`
    (use `detector.required_multiple`).

    Coordinates are unchanged, and objects at the border can still be found
    (unlike cropping). The default "edge" mode repeats the last row/column, so
    it adds no artificial edge; any numpy.pad mode works ("constant" = zeros)."""
    h, w = img.shape[:2]
    ph = (-h) % multiple
    pw = (-w) % multiple
    if ph == 0 and pw == 0:
        return img
    pad = [(0, ph), (0, pw)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode=mode)


def crop_to_multiple(img, multiple):
    """Crop bottom/right to multiples of `multiple` (what the C++ demo does)."""
    h, w = img.shape[:2]
    return img[: h - h % multiple, : w - w % multiple]


def match_boxes(detector, matches):
    """(N, 4) int array of [x, y, w, h] boxes (full-resolution template size)."""
    boxes = np.empty((len(matches), 4), dtype=np.int64)
    cache = {}
    for i, m in enumerate(matches):
        key = (m.class_id, m.template_id)
        if key not in cache:
            t = detector.get_templates(m.class_id, m.template_id)[0]
            cache[key] = (t.width, t.height)
        boxes[i] = (m.x, m.y) + cache[key]
    return boxes


def nms_matches(detector, matches, iou_threshold=0.5, top_k=0):
    """Greedy non-maximum suppression on the template boxes.

    match() returns every template whose score passes the threshold, so one
    object usually yields several matches (neighbouring positions, angles,
    scales). This keeps the best one of each group of boxes overlapping by more
    than `iou_threshold`, like cv::dnn::NMSBoxes in the C++ demo."""
    if not matches:
        return []
    boxes = match_boxes(detector, matches).astype(np.float64)
    scores = np.array([m.similarity for m in matches])
    order = np.argsort(-scores, kind="stable")
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]

    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if top_k and len(keep) >= top_k:
            break
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        intersection = iw * ih
        union = area[i] + area[rest] - intersection
        # Tránh chia cho 0 khi hộp có diện tích bằng 0.
        safe_union = np.maximum(union, 1e-12)
        iou = np.where(union > 0, intersection / safe_union, 0.0)
        order = rest[iou <= iou_threshold]
    return [matches[i] for i in keep]


def draw_match(img, detector, match, color=(0, 0, 255), radius=2, box=True, score=True):
    """Draw the matched template's features (and its box / score) on a BGR image, in place."""
    import cv2

    t = detector.get_templates(match.class_id, match.template_id)[0]
    color = tuple(int(c) for c in color)
    for x, y in t.xy + (match.x, match.y):
        cv2.circle(img, (int(x), int(y)), radius, color, -1)
    if box:
        cv2.rectangle(img, (match.x, match.y), (match.x + t.width, match.y + t.height), color, 1)
    if score:
        cv2.putText(
            img,
            "%d" % round(match.similarity),
            (match.x, max(match.y - 4, 12)),
            cv2.FONT_HERSHEY_PLAIN,
            1.2,
            color,
            1,
            cv2.LINE_AA,
        )
    return img
