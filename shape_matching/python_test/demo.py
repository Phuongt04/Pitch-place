"""line2dup demos on the C++ test images (../shape_based_matching/test).

    python demo.py circle    # circles at many scales           (case0, like scale_test)
    python demo.py rotate    # one part, 361 rotations          (case1, like angle_test)
    python demo.py noise     # rotations in a very noisy scene  (case2, like noise_test)

Templates are trained on first use and saved in output/<case>/ (--retrain to
train again). Results go to output/<case>/result_*.png and are shown in a
window (any key closes it; --no-show to skip).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line2dup  # noqa: E402

DEFAULT_DATA = HERE.parent / "shape_based_matching" / "test"


def color_for(i):
    rng = np.random.default_rng(i)
    return tuple(int(c) for c in rng.integers(100, 256, 3))


def load_image(path, gray=False):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        sys.exit("cannot read %s (wrong --data folder?)" % path)
    return img


def timed_match(det, img, threshold, class_id, repeats=5):
    """Return (matches, first call ms, best of `repeats` ms).

    The first call also allocates the buffers that later calls reuse."""
    t0 = time.perf_counter()
    matches = det.match(img, threshold, class_id)
    first = (time.perf_counter() - t0) * 1e3
    best = first
    for _ in range(repeats):
        t0 = time.perf_counter()
        det.match(img, threshold, class_id)
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return matches, first, best


def train_or_load(det, out, class_id, train_fn, retrain):
    """Train with train_fn(det) -> infos, or load the files saved by a previous run."""
    templ_fmt = str(out / "%s_templ.yaml")
    info_path = out / (class_id + "_info.yaml")
    if not retrain and info_path.exists() and Path(templ_fmt % class_id).exists():
        det.read_classes(class_id, templ_fmt)
        infos = line2dup.ShapeInfoProducer.load_infos(info_path)
        print("loaded %d templates from %s" % (det.num_templates(class_id), out))
        return infos
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    infos = train_fn(det)
    print("trained %d templates in %.2f s" % (det.num_templates(class_id), time.perf_counter() - t0))
    det.write_classes(templ_fmt)
    line2dup.ShapeInfoProducer.save_infos(infos, info_path)
    return infos


def report(name, img_shape, matches, kept, first, best):
    print(
        "%s: image %dx%d, %d matches, %d after NMS, match() %.2f ms first call, %.2f ms after"
        % (name, img_shape[1], img_shape[0], len(matches), len(kept), first, best)
    )
    for m in kept[:10]:
        print("   ", m)


def show(args, out, name, img):
    path = out / ("result_%s.png" % Path(name).stem)
    cv2.imwrite(str(path), img)
    print("    saved", path)
    if not args.no_show:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, img)
        cv2.waitKey(0)
        cv2.destroyWindow(name)


def to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


# --- case0: circles, scale 0.1 .. 1 ---------------------------------------------------
def demo_circle(args):
    data, out = args.data / "case0", args.out / "circle"
    num_feature = 150
    det = line2dup.Detector(num_feature, [4, 8])

    def train(det):
        shapes = line2dup.ShapeInfoProducer(load_image(data / "templ" / "circle.png"))
        shapes.scale_range = [0.1, 1]
        shapes.scale_step = 0.01
        shapes.produce_infos()
        infos = []
        for info in shapes.infos:
            # fewer features for smaller circles; -1 = not enough features
            if (
                det.add_template(
                    shapes.src_of(info), "circle", shapes.mask_of(info), int(num_feature * info.scale)
                )
                != -1
            ):
                infos.append(info)
        return infos

    train_or_load(det, out, "circle", train, args.retrain)
    for name in ["1.jpg", "2.jpg", "3.png", "4.png"]:
        img = line2dup.pad_to_multiple(load_image(data / name, args.gray), det.required_multiple)
        matches, first, best = timed_match(det, img, args.threshold, "circle")
        kept = line2dup.nms_matches(det, matches, 0.5)
        report(name, img.shape, matches, kept, first, best)

        vis = to_bgr(img)
        for i, m in enumerate(kept):
            t = det.get_templates("circle", m.template_id)[0]
            r = t.width // 2
            cv2.circle(vis, (m.x + r, m.y + t.height // 2), r, color_for(i), 2)
            cv2.putText(
                vis,
                "%d" % round(m.similarity),
                (m.x + r - 10, m.y - 3),
                cv2.FONT_HERSHEY_PLAIN,
                1.5,
                color_for(i),
                2,
            )
        show(args, out, name, vis)


# --- case1: rotations with add_template_rotate ----------------------------------------
def demo_rotate(args):
    data, out = args.data / "case1", args.out / "rotate"
    det = line2dup.Detector(128, [4, 8])
    size, pad = 270, 100  # object crop in train.png, padding so rotations stay inside
    train_wh = size + 2 * pad

    def train(det):
        img = load_image(data / "train.png")[110 : 110 + size, 130 : 130 + size]
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        mask = np.zeros(img.shape[:2], np.uint8)
        mask[pad : pad + size, pad : pad + size] = 255

        shapes = line2dup.ShapeInfoProducer(img, mask)
        shapes.angle_range = [0, 360]
        shapes.angle_step = 1
        shapes.scale_range = [1]
        shapes.produce_infos()
        center = (img.shape[1] / 2.0, img.shape[0] / 2.0)

        # extract features once, then rotate the features (much faster)
        first = shapes.infos[0]
        first_id = det.add_template(shapes.src_of(first), "test", shapes.mask_of(first))
        assert first_id == 0
        for info in shapes.infos[1:]:
            det.add_template_rotate("test", first_id, info.angle - first.angle, center)
        return list(shapes.infos)

    infos = train_or_load(det, out, "test", train, args.retrain)

    img = load_image(data / "test.png", args.gray)
    img = cv2.copyMakeBorder(img, 250, 250, 250, 250, cv2.BORDER_CONSTANT, value=0)
    img = line2dup.pad_to_multiple(img, det.required_multiple)
    matches, first, best = timed_match(det, img, args.threshold, "test")
    kept = line2dup.nms_matches(det, matches, 0.5)
    report("test.png", img.shape, matches, kept, first, best)

    vis = to_bgr(img)
    for i, m in enumerate(kept):
        t = det.get_templates("test", m.template_id)[0]
        info = infos[m.template_id]
        line2dup.draw_match(vis, det, m, color_for(i), radius=3, box=False, score=False)
        # center of the (padded) training image, mapped into the test image
        cx = m.x - t.tl_x + train_wh / 2.0
        cy = m.y - t.tl_y + train_wh / 2.0
        s = size * info.scale
        box = cv2.boxPoints(((cx, cy), (s, s), -info.angle)).astype(np.int32)
        cv2.polylines(vis, [box], True, color_for(i), 2)
        cv2.putText(
            vis,
            "%d deg, %d" % (round(info.angle), round(m.similarity)),
            (int(cx) - 60, int(cy)),
            cv2.FONT_HERSHEY_PLAIN,
            2,
            color_for(i),
            2,
        )
    show(args, out, "test.png", vis)


# --- case2: rotations in a noisy image, one add_template per angle ---------------------
def demo_noise(args):
    data, out = args.data / "case2", args.out / "noise"
    det = line2dup.Detector(30, [4, 8])

    def train(det):
        img = load_image(data / "train.png")
        shapes = line2dup.ShapeInfoProducer(img, np.full(img.shape[:2], 255, np.uint8))
        shapes.angle_range = [0, 360]
        shapes.angle_step = 1
        shapes.produce_infos()
        infos = []
        for info in shapes.infos:
            if det.add_template(shapes.src_of(info), "test", shapes.mask_of(info)) != -1:
                infos.append(info)
        return infos

    infos = train_or_load(det, out, "test", train, args.retrain)

    img = line2dup.pad_to_multiple(load_image(data / "test.png", args.gray), det.required_multiple)
    matches, first, best = timed_match(det, img, args.threshold, "test")
    kept = line2dup.nms_matches(det, matches, 0.5)
    report("test.png", img.shape, matches, kept, first, best)

    vis = to_bgr(img)
    for i, m in enumerate(kept):
        line2dup.draw_match(vis, det, m, color_for(i), radius=2)
        cv2.putText(
            vis,
            "%d deg" % round(infos[m.template_id].angle),
            (m.x, m.y + 30),
            cv2.FONT_HERSHEY_PLAIN,
            1.2,
            color_for(i),
            1,
            cv2.LINE_AA,
        )
    show(args, out, "test.png", vis)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("case", choices=["circle", "rotate", "noise", "all"])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder with case0/ case1/ case2/")
    p.add_argument("--out", type=Path, default=HERE / "output", help="templates and result images")
    p.add_argument("--threshold", type=float, default=90, help="minimum similarity (0..100)")
    p.add_argument("--gray", action="store_true", help="match on the grayscale test image")
    p.add_argument("--retrain", action="store_true", help="train again instead of loading output/")
    p.add_argument("--threads", type=int, default=0, help="threads for line2dup (0 = all cores)")
    p.add_argument("--no-show", action="store_true", help="do not open windows")
    args = p.parse_args()

    if args.threads > 0:
        line2dup.set_num_threads(args.threads)
    print(
        "line2dup %s (OpenCV %s, %d threads)"
        % (line2dup.__version__, line2dup.opencv_version, line2dup.get_num_threads())
    )
    cases = {"circle": demo_circle, "rotate": demo_rotate, "noise": demo_noise}
    for name in cases if args.case == "all" else [args.case]:
        print("\n== %s" % name)
        cases[name](args)


if __name__ == "__main__":
    main()
