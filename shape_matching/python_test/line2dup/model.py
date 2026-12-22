"""ShapeModel: train templates from your own image, then find the object
(center, angle, scale, score) in other images.

    model = ShapeModel()
    model.train("part", cv2.imread("template.png"), roi=(x, y, w, h),
                angle_range=(0, 360), angle_step=1)
    model.save("models/part")
    ...
    model = ShapeModel.load("models/part")
    for pose in model.find(cv2.imread("scene.png"), threshold=85):
        print(pose.class_id, pose.score, pose.x, pose.y, pose.angle, pose.scale)
"""

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ._line2dup import Detector, Match, ShapeInfoProducer
from .utils import nms_matches, pad_to_multiple

MODEL_FILE = "model.json"
MODEL_FORMAT = "line2dup-shape-model"
MODEL_VERSION = 1


# --------------------------------------------------------------------------------------
# image I/O that also works with non-ASCII paths on Windows (cv2.imread does not)


def imread(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise ValueError("cannot decode image %s" % path)
    return img


def imwrite(path, img):
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError("cannot encode image %s" % path)
    buf.tofile(str(path))


def _to_8bit(img):
    img = np.asarray(img)
    if img.dtype == np.uint16:
        return (img >> 8).astype(np.uint8)
    if img.dtype != np.uint8:
        raise TypeError("images must be uint8 or uint16, got %s" % img.dtype)
    return img


def _values(lo, hi, step, wrap=None):
    """lo, lo + step, ... up to hi (inclusive, or exclusive when hi - lo spans `wrap`)."""
    if hi is None or hi == lo:
        return [float(lo)]
    if step <= 0 or hi < lo:
        raise ValueError("range (%g, %g) with step %g is empty" % (lo, hi, step))
    n = int(math.floor((hi - lo) / step + 1e-6)) + 1
    vals = [lo + i * step for i in range(n)]
    if wrap is not None and hi - lo >= wrap - 1e-6:
        vals = [v for v in vals if v < lo + wrap - 1e-6]  # 360 is the same pose as 0
    return [round(float(v), 6) for v in vals]


def _range(r):
    if r is None:
        return None
    if np.isscalar(r):
        return (float(r), float(r))
    r = [float(v) for v in r]
    if len(r) == 1:
        return (r[0], r[0])
    if len(r) != 2:
        raise ValueError("a range is a value or (first, last)")
    return (r[0], r[1])


# --------------------------------------------------------------------------------------


@dataclass
class Pose:
    """One object found by ShapeModel.find.

    (x, y) is where the center of the template ROI lies in the searched image.
    angle is in degrees, counter-clockwise on screen (cv2.getRotationMatrix2D
    convention), relative to the template; scale is relative to the template."""

    class_id: str
    score: float
    x: float
    y: float
    angle: float
    scale: float
    width: int  # template ROI size, before scaling
    height: int
    template_id: int
    match: Match = field(repr=False)

    def matrix(self):
        """2x3 affine matrix from template-ROI pixel coordinates to the image."""
        a = math.radians(self.angle)
        c, s = self.scale * math.cos(a), self.scale * math.sin(a)
        ox, oy = self.width / 2.0, self.height / 2.0
        return np.array([[c, s, self.x - (c * ox + s * oy)], [-s, c, self.y - (-s * ox + c * oy)]])

    def to_image(self, points):
        """Map points (N, 2) given in template-ROI coordinates into the image."""
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        m = self.matrix()
        return pts @ m[:, :2].T + m[:, 2]

    def box_points(self):
        """Corners of the (rotated, scaled) template ROI in the image, (4, 2) float32."""
        w, h = self.width, self.height
        return self.to_image([(0, 0), (w, 0), (w, h), (0, h)]).astype(np.float32)


class ShapeModel:
    """A Detector plus what is needed to turn matches into poses, savable to a folder.

    T, weak_threshold, strong_threshold and gray apply to the whole model (all
    classes); see Detector for their meaning. With gray=True templates and
    searched images are converted to grayscale."""

    def __init__(self, T=(4, 8), weak_threshold=30.0, strong_threshold=60.0, gray=False):
        self.T = [int(t) for t in T]
        self.weak_threshold = float(weak_threshold)
        self.strong_threshold = float(strong_threshold)
        self.gray = bool(gray)
        self.detector = Detector(63, self.T, self.weak_threshold, self.strong_threshold)
        self.classes = {}  # class_id -> metadata (json-serializable)
        self._images = {}  # class_id -> template ROI image (for preview / save)
        self._cache = {}  # (class_id, template_id) -> level-0 Template
        self._min_size = {}  # class_id -> (width, height) an image needs for exact scores

    def __repr__(self):
        return "ShapeModel(T=%s, weak=%g, strong=%g, gray=%s, classes={%s})" % (
            self.T,
            self.weak_threshold,
            self.strong_threshold,
            self.gray,
            ", ".join("%r: %d templates" % (k, len(v["poses"])) for k, v in self.classes.items()),
        )

    # ---------------------------------------------------------------- images
    def _prepare(self, img, keep_alpha=False):
        img = _to_8bit(img)
        alpha = None
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3]
            img = np.ascontiguousarray(img[:, :, :3])
        if img.ndim == 3 and img.shape[2] == 1:
            img = img[:, :, 0]
        if self.gray and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if keep_alpha:
            return (img, alpha)
        return img

    # ---------------------------------------------------------------- training
    def train(
        self,
        class_id,
        image,
        mask=None,
        roi=None,
        angle_range=(0, 360),
        angle_step=1.0,
        scale_range=1.0,
        scale_step=0.1,
        num_features=128,
        rotate_features=True,
    ):
        """Create templates of `image` for every angle and scale; replaces `class_id`.

        image: uint8/uint16 gray, BGR or BGRA. Without `mask`, the alpha channel of
            a BGRA image is used as mask (transparent = background).
        mask: optional, same height/width as image, nonzero = object.
        roi: optional (x, y, w, h) of the object in `image`; poses are reported for
            the center of this rectangle.
        angle_range: (first, last) in degrees, or one angle. (0, 360) = full turn.
        scale_range: (first, last) or one scale, e.g. (0.8, 1.2) with scale_step 0.05.
        num_features: features per template at scale 1 (scaled with the scale).
        rotate_features: rotate the features of the first angle (fast, default) instead
            of extracting them again from every rotated image (slower, a bit more exact).
        Returns a summary dict."""
        t0 = time.perf_counter()
        img, alpha = self._prepare(image, keep_alpha=True)
        if mask is None and alpha is not None:
            mask = alpha
        if mask is not None:
            mask = _to_8bit(mask)
            if mask.ndim == 3:
                mask = mask[:, :, -1] if mask.shape[2] == 4 else mask.max(axis=2)
            if mask.shape[:2] != img.shape[:2]:
                raise ValueError(
                    "mask size %s differs from image size %s" % (mask.shape[:2], img.shape[:2])
                )
            mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        if roi is not None:
            x, y, w, h = [int(round(v)) for v in roi]
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
                raise ValueError("roi %s is outside the %dx%d image" % (roi, img.shape[1], img.shape[0]))
            img = img[y : y + h, x : x + w]
            mask = None if mask is None else mask[y : y + h, x : x + w]
            roi = [x, y, w, h]
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        if mask is None:
            mask = np.full((h, w), 255, np.uint8)
        if not mask.any():
            raise ValueError("the mask is empty")

        a_lo, a_hi = _range(angle_range)
        s_lo, s_hi = _range(scale_range)
        angles = _values(a_lo, a_hi, float(angle_step), wrap=360.0)
        scales = _values(s_lo, s_hi, float(scale_step))
        if min(scales) <= 0:
            raise ValueError("scales must be > 0")

        # Canvas: the ROI centered in a padded image, large enough that every
        # rotated / scaled copy stays inside. Replicated borders add no edges.
        smax = max(1.0, max(scales))
        rotating = len(angles) > 1 or angles[0] % 360 != 0
        ext_w = ext_h = math.hypot(w, h) * smax
        if not rotating:
            ext_w, ext_h = w * smax, h * smax
        margin = max(16, 2 * max(self.T))
        px = int(math.ceil((ext_w - w) / 2)) + margin
        py = int(math.ceil((ext_h - h) / 2)) + margin
        canvas = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE)
        cmask = cv2.copyMakeBorder(mask, py, py, px, px, cv2.BORDER_CONSTANT, value=0)
        center = (canvas.shape[1] / 2.0, canvas.shape[0] / 2.0)  # = ROI center

        def rendered(angle, scale):
            im = ShapeInfoProducer.transform(canvas, angle, scale)
            mk = ShapeInfoProducer.transform(cmask, angle, scale)
            return im, np.where(mk > 0, 255, 0).astype(np.uint8)

        det = self.detector
        self.remove(class_id)
        poses, failed = [], []
        for s in scales:
            nf = min(8191, max(min(num_features, 16), int(round(num_features * s))))
            a0 = angles[0]
            im, mk = rendered(a0, s)
            first = det.add_template(im, class_id, mk, nf)
            if first < 0:
                failed.append(s)
                continue
            poses.append([a0, s])
            for a in angles[1:]:
                if rotate_features:
                    tid = det.add_template_rotate(class_id, first, a - a0, center)
                else:
                    im, mk = rendered(a, s)
                    tid = det.add_template(im, class_id, mk, nf)
                if tid >= 0:
                    poses.append([a, s])
            if det.num_templates(class_id) != len(poses):
                raise RuntimeError("template ids out of sync")
        if not poses:
            det.remove_class(class_id)
            raise ValueError(
                "no features found in the template (too small or too little contrast? "
                "try lower weak/strong thresholds)"
            )

        self.classes[class_id] = {
            "size": [w, h],
            "canvas": [canvas.shape[1], canvas.shape[0]],
            "pad": [px, py],
            "roi": roi,
            "num_features": int(num_features),
            "angle_range": [a_lo, a_hi],
            "angle_step": float(angle_step),
            "scale_range": [s_lo, s_hi],
            "scale_step": float(scale_step),
            "rotate_features": bool(rotate_features),
            "poses": poses,
        }
        self._images[class_id] = img
        t = self._template(class_id, 0)
        return {
            "class_id": class_id,
            "templates": len(poses),
            "angles": len(angles),
            "scales": len(scales),
            "failed_scales": failed,
            "features": len(t.features),
            "seconds": time.perf_counter() - t0,
        }

    def remove(self, class_id):
        self.detector.remove_class(class_id)
        self.classes.pop(class_id, None)
        self._images.pop(class_id, None)
        self._min_size.pop(class_id, None)
        self._cache = {k: v for k, v in self._cache.items() if k[0] != class_id}

    def _template(self, class_id, template_id):
        key = (class_id, template_id)
        if key not in self._cache:
            self._cache[key] = self.detector.get_templates(class_id, template_id)[0]
        return self._cache[key]

    def min_image_size(self, class_id):
        """(width, height) below which scores of `class_id` come out too low.

        line2Dup refines each candidate in a window of 16 x 16 steps of T: at every
        refined pyramid level l (all but the coarsest) the image needs the template
        size + 16 * T[l] pixels, otherwise features are skipped. Upstream behaviour;
        find() pads the image when it is smaller."""
        if class_id not in self._min_size:
            need_w = need_h = 0
            for tid in range(self.detector.num_templates(class_id)):
                levels = self.detector.get_templates(class_id, tid)
                for l in range(len(levels) - 1):
                    need_w = max(need_w, (levels[l].width + 16 * self.T[l]) << l)
                    need_h = max(need_h, (levels[l].height + 16 * self.T[l]) << l)
            self._min_size[class_id] = (need_w, need_h)
        return self._min_size[class_id]

    # ---------------------------------------------------------------- matching
    def find(self, image, threshold=85.0, classes=None, iou=0.5, max_results=0, pad=0, mask=None):
        """Find objects in `image`; returns a list of Pose, best first.

        threshold: minimum score (0..100). classes: None (all), a class id or a list.
        iou: overlap above which weaker detections of the same object are dropped
            (1.0 keeps everything). max_results: 0 = no limit.
        pad: extra border (pixels) added around the image so that objects cut by
            the image border can be found.
        mask: optional uint8 (H, W), only search where nonzero."""
        img = self._prepare(image)
        if mask is not None:
            mask = np.where(_to_8bit(mask) > 0, 255, 0).astype(np.uint8)
            if mask.shape[:2] != img.shape[:2]:
                raise ValueError("mask size differs from image size")
        if pad > 0:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            if mask is not None:
                mask = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

        if classes is None:
            classes = list(self.classes)
        elif isinstance(classes, str):
            classes = [classes]

        # bottom/right padding (coordinates unchanged): small images, then multiples of T
        need_w, need_h = img.shape[1], img.shape[0]
        for c in classes:
            if c in self.classes:
                w, h = self.min_image_size(c)
                need_w, need_h = max(need_w, w), max(need_h, h)
        if (need_w, need_h) != (img.shape[1], img.shape[0]):
            extra = (0, need_h - img.shape[0], 0, need_w - img.shape[1])
            img = cv2.copyMakeBorder(img, *extra, cv2.BORDER_REPLICATE)
            if mask is not None:
                mask = cv2.copyMakeBorder(mask, *extra, cv2.BORDER_REPLICATE)
        img = pad_to_multiple(img, self.detector.required_multiple)
        if mask is not None:
            mask = pad_to_multiple(mask, self.detector.required_multiple)
        matches = self.detector.match(img, float(threshold), list(classes), mask)
        if iou < 1.0:
            kept = nms_matches(self.detector, matches, iou, max_results)
        elif max_results:
            kept = matches[:max_results]
        else:
            kept = matches
        return [self._pose(m, pad) for m in kept]

    def _pose(self, m, pad=0):
        meta = self.classes[m.class_id]
        t = self._template(m.class_id, m.template_id)
        angle, scale = meta["poses"][m.template_id]
        cw, ch = meta["canvas"]
        return Pose(
            class_id=m.class_id,
            score=float(m.similarity),
            x=m.x - t.tl_x + cw / 2.0 - pad,
            y=m.y - t.tl_y + ch / 2.0 - pad,
            angle=float(angle),
            scale=float(scale),
            width=meta["size"][0],
            height=meta["size"][1],
            template_id=m.template_id,
            match=m,
        )

    # ---------------------------------------------------------------- drawing
    def draw(self, image, poses, colors=None, features=True, thickness=2):
        """Return a BGR copy of `image` with the poses drawn on it."""
        vis = _to_8bit(image)
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        else:
            vis = vis[:, :, :3].copy()
        names = list(self.classes)
        for i, p in enumerate(poses):
            if colors is not None:
                color = colors[i % len(colors)]
            else:
                rng = np.random.default_rng(names.index(p.class_id) if p.class_id in names else i)
                color = tuple(int(c) for c in rng.integers(60, 256, 3))
            if features:
                # template top-left from the pose (match.x/y include find()'s `pad`)
                t = self._template(p.class_id, p.template_id)
                cw, ch = self.classes[p.class_id]["canvas"]
                ox = int(round(p.x - cw / 2.0)) + t.tl_x
                oy = int(round(p.y - ch / 2.0)) + t.tl_y
                for fx, fy in t.xy + (ox, oy):
                    cv2.circle(vis, (int(fx), int(fy)), 2, color, -1)
            box = p.box_points()
            cv2.polylines(vis, [np.round(box).astype(np.int32)], True, color, thickness, cv2.LINE_AA)
            cv2.drawMarker(
                vis, (int(round(p.x)), int(round(p.y))), color, cv2.MARKER_CROSS, 16, thickness
            )
            label = "%s %.0f %.1fdeg x%.2f" % (p.class_id, p.score, p.angle, p.scale)
            org = (int(box[:, 0].min()), max(14, int(box[:, 1].min()) - 6))
            cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return vis

    def preview(self, class_id, template_id=0, crop=False):
        """The training canvas of one pose (default: the first) with its features and the ROI
        (green). crop=True keeps only the area around the ROI."""
        meta = self.classes[class_id]
        img = self._images.get(class_id)
        if img is None:
            raise ValueError("the template image of %r is not available" % class_id)
        px, py = meta["pad"]
        angle, scale = meta["poses"][template_id]
        canvas = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE)
        canvas = ShapeInfoProducer.transform(canvas, angle, scale)
        if canvas.ndim == 2:
            vis = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        else:
            vis = canvas.copy()
        t = self._template(class_id, template_id)
        for x, y in t.xy + (t.tl_x, t.tl_y):
            cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 255), -1)
        w, h = meta["size"]
        cw, ch = meta["canvas"]
        pose = Pose(class_id, 100.0, cw / 2.0, ch / 2.0, angle, scale, w, h, 0, None)
        box = pose.box_points()
        cv2.polylines(vis, [np.round(box).astype(np.int32)], True, (0, 255, 0), 1)
        if crop:  # keep the ROI box plus a margin
            m = max(8, int(0.1 * max(np.ptp(box, axis=0))))
            x0, y0 = np.maximum(np.floor(box.min(axis=0)).astype(int) - m, 0)
            x1, y1 = np.ceil(box.max(axis=0)).astype(int) + m + 1
            vis = vis[y0:y1, x0:x1].copy()
        return vis

    # ---------------------------------------------------------------- files
    def save(self, folder):
        """Write model.json and, per class, <name>.yaml (C++-compatible templates),
        <name>_template.png and <name>_features.png (preview). Returns {class_id: name}."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": MODEL_FORMAT,
            "version": MODEL_VERSION,
            "T": self.T,
            "weak_threshold": self.weak_threshold,
            "strong_threshold": self.strong_threshold,
            "gray": self.gray,
            "classes": {},
        }
        stems = {}
        used = set()
        for cid, c in self.classes.items():
            stem = re.sub(r"[^\w\-]+", "_", cid, flags=re.ASCII).strip("_") or "class"
            base, n = stem, 1
            while stem.lower() in used:
                n += 1
                stem = "%s_%d" % (base, n)
            used.add(stem.lower())
            with open(folder / (stem + ".yaml"), "w", encoding="utf-8", newline="\n") as f:
                f.write(self.detector.class_to_string(cid))
            entry = dict(c, templates_file=stem + ".yaml")
            if cid in self._images:
                imwrite(folder / (stem + "_template.png"), self._images[cid])
                imwrite(folder / (stem + "_features.png"), self.preview(cid))
                entry["image_file"] = stem + "_template.png"
            meta["classes"][cid] = entry
            stems[cid] = stem
        text = json.dumps(meta, indent=1, ensure_ascii=False)
        text = re.sub(
            r"\[\s+([^\[\]{}\"]*?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text
        )
        with open(folder / MODEL_FILE, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        return stems

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        path = folder / MODEL_FILE
        if not path.exists():
            raise FileNotFoundError("%s not found (train a model first)" % path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("format") != MODEL_FORMAT:
            raise ValueError("%s is not a line2dup shape model" % path)
        model = cls(meta["T"], meta["weak_threshold"], meta["strong_threshold"], meta.get("gray", False))
        for cid, c in meta["classes"].items():
            text = (folder / c["templates_file"]).read_text(encoding="utf-8")
            model.detector.read_class_string(text, cid)
            if model.detector.num_templates(cid) != len(c["poses"]):
                raise ValueError(
                    "%s: %d templates but %d poses"
                    % (cid, model.detector.num_templates(cid), len(c["poses"]))
                )
            model.classes[cid] = {
                k: v for k, v in c.items() if k not in ("templates_file", "image_file")
            }
            if c.get("image_file") and (folder / c["image_file"]).exists():
                model._images[cid] = model._prepare(
                    imread(folder / c["image_file"], cv2.IMREAD_UNCHANGED)
                )
        return model
