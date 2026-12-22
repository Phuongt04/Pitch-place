"""Quick test with two images: a template and a source image to search in.

    python match_pair.py template.png source.jpg
    python match_pair.py template.png source.jpg --scale 0.8,1.2 --threshold 80
    python match_pair.py big_photo.png source.jpg --select          # draw the object box
    python match_pair.py big_photo.png source.jpg --roi 130,110,270,270 --save models/part
    python match_pair.py source.jpg --load models/part             # no training: use a saved model

The template is trained in memory (every angle 0..360 by default, scale 1), then
searched in the source image. Results are printed and drawn in
output/pair/<source>_result.png (left: template features, right: result).
--save writes the trained model to a folder (a new model: the folder's old classes
are dropped); --load searches with a saved model (from --save, match_pair_c.py or
match_tool.py) instead of training, so only the source image is given and the
model's own settings (weak, strong, gray, angles, scales) are used.
For many images or a model with several classes, use match_tool.py instead.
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
from line2dup import ShapeModel, imread, imwrite  # noqa: E402
from match_tool import floats, ints, show  # noqa: E402


def side_by_side(left, right, gap=8):
    """Put `left` next to `right`, resized to right's height (enlarged at most 4x)."""
    h = right.shape[0]
    s = min(4.0, h / left.shape[0])
    if s != 1.0:
        left = cv2.resize(
            left, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_NEAREST
        )
    out = np.full((max(h, left.shape[0]), left.shape[1] + gap + right.shape[1], 3), 255, np.uint8)
    out[: left.shape[0], : left.shape[1]] = left
    out[:h, left.shape[1] + gap :] = right
    return out


def scale_one_template(model, name):
    """The first angle at the scale closest to 1."""
    poses = model.classes[name]["poses"]
    return min(range(len(poses)), key=lambda i: (abs(poses[i][1] - 1.0), i))


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "images",
        nargs="+",
        metavar="IMAGE",
        help="template image (PNG with transparency: alpha = mask) and image to search in; "
        "with --load only the image to search in",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--roi", help="object rectangle x,y,w,h in the template image (default: whole image)")
    g.add_argument("--select", action="store_true", help="draw the object rectangle with the mouse")
    p.add_argument("--mask", help="mask image, white = object (same size as the template image)")
    p.add_argument(
        "--angle", default="0,360", help="'first,last' or one angle (default 0,360; 0 = no rotation)"
    )
    p.add_argument("--angle-step", type=float, default=1.0, help="degrees (default 1)")
    p.add_argument("--scale", default="1", help="'first,last' or one scale (default 1), e.g. 0.8,1.2")
    p.add_argument("--scale-step", type=float, default=0.05, help="default 0.05")
    p.add_argument("--features", type=int, default=128, help="features per template (default 128)")
    p.add_argument("--weak", type=float, default=30.0, help="weak gradient threshold (default 30)")
    p.add_argument("--strong", type=float, default=60.0, help="strong gradient threshold (default 60)")
    p.add_argument("--gray", action="store_true", help="work on grayscale images")
    p.add_argument("--threshold", type=float, default=85, help="minimum score 0..100 (default 85)")
    p.add_argument("--max", type=int, default=0, help="max objects to report (0 = no limit)")
    p.add_argument("--iou", type=float, default=0.5, help="overlap for duplicate removal (1 = keep all)")
    p.add_argument(
        "--pad", type=int, default=0, help="extra border (px) to find objects cut by the edge"
    )
    s = p.add_mutually_exclusive_group()
    s.add_argument("--save", type=Path, help="save the trained model in this folder")
    s.add_argument("--load", type=Path, help="use the model saved in this folder instead of training")
    p.add_argument("--out", type=Path, default=HERE / "output" / "pair", help="output folder")
    p.add_argument("--no-show", action="store_true", help="do not open a window")
    args = p.parse_args()

    if args.load:
        if len(args.images) != 1:
            p.error("with --load give only the image to search in")
        if args.roi or args.select or args.mask:
            p.error("--roi, --select and --mask are for training, not with --load")
    elif len(args.images) != 2:
        p.error("give the template image and the image to search in (or --load a model)")
    source_path = Path(args.images[-1])

    try:
        source = imread(source_path, cv2.IMREAD_UNCHANGED)
        if source.ndim == 3 and source.shape[2] == 4:
            source = source[:, :, :3]

        if args.load:
            model = ShapeModel.load(args.load)
            if not model.classes:
                sys.exit("error: the model in %s has no class" % args.load)
            print("model %s: %s" % (args.load, model))
            name = next(iter(model.classes))
            shown = scale_one_template(model, name)
        else:
            template_path = Path(args.images[0])
            template = imread(template_path, cv2.IMREAD_UNCHANGED)
            mask = None
            if args.mask:
                mask = imread(args.mask, cv2.IMREAD_GRAYSCALE)

            roi = None
            if args.roi:
                roi = ints(args.roi)
                if len(roi) != 4:
                    sys.exit("error: --roi needs x,y,w,h")
            elif args.select:
                title = "select the object - drag a box, Enter = OK, c = cancel"
                if template.ndim == 3:
                    view = template[:, :, :3]
                else:
                    view = template
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                r = cv2.selectROI(title, line2dup.model._to_8bit(view), showCrosshair=True)
                cv2.destroyAllWindows()
                if r[2] <= 0 or r[3] <= 0:
                    sys.exit("no region selected")
                roi = [int(v) for v in r]
                print("ROI: --roi %d,%d,%d,%d" % tuple(roi))

            name = template_path.stem
            model = ShapeModel(weak_threshold=args.weak, strong_threshold=args.strong, gray=args.gray)
            info = model.train(
                name,
                template,
                mask=mask,
                roi=roi,
                angle_range=floats(args.angle),
                angle_step=args.angle_step,
                scale_range=floats(args.scale),
                scale_step=args.scale_step,
                num_features=args.features,
            )
            # template shown on the left: the best match's, else the first angle at the scale closest to 1
            shown = scale_one_template(model, name)
            print(
                "template %s (%dx%d): %d templates (%d angles x %d scales), %d features at scale %g, "
                "trained in %.2f s"
                % (
                    template_path.name,
                    template.shape[1],
                    template.shape[0],
                    info["templates"],
                    info["angles"],
                    info["scales"],
                    len(model.detector.get_templates(name, shown)[0].features),
                    model.classes[name]["poses"][shown][1],
                    info["seconds"],
                )
            )
            if info["failed_scales"]:
                print("  no template for scales %s (too small?)" % info["failed_scales"])
            if args.save:
                model.save(args.save)
                print("model saved in %s" % args.save)

        t0 = time.perf_counter()
        poses = model.find(source, args.threshold, iou=args.iou, max_results=args.max, pad=args.pad)
        ms = (time.perf_counter() - t0) * 1e3
    except (ValueError, FileNotFoundError, line2dup.Error) as e:
        sys.exit("error: %s" % e)

    print(
        "source %s (%dx%d): %d found (score >= %g), %.1f ms"
        % (source_path.name, source.shape[1], source.shape[0], len(poses), args.threshold, ms)
    )
    several = len(model.classes) > 1
    if poses:
        print(
            "   %3s %s%6s %9s %9s %8s %6s"
            % ("#", "%-16s " % "class" if several else "", "score", "x", "y", "angle", "scale")
        )
    for i, q in enumerate(poses, 1):
        print(
            "   %3d %s%6.1f %9.1f %9.1f %8.1f %6.2f"
            % (i, "%-16s " % q.class_id if several else "", q.score, q.x, q.y, q.angle, q.scale)
        )
    if not poses:
        print(
            "nothing found: try a lower --threshold, a --scale range, or --roi/--select to train "
            "only the object"
        )

    if poses:
        name, shown = poses[0].class_id, poses[0].template_id
    result = model.draw(source, poses)
    try:
        vis = side_by_side(model.preview(name, shown, crop=True), result)
    except ValueError:  # a loaded model without its template image
        vis = result
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (source_path.stem + "_result.png")
    imwrite(path, vis)
    print("image: %s" % path)
    if not args.no_show:
        show("left: template features, right: result (any key)", vis)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
