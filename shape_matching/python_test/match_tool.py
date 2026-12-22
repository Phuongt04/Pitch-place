"""Train a shape model from your own template image and find it in your own images.

1) train (once per object; run again with another --name to add more objects):

    python match_tool.py train --template mau.png --model models/mau --select
    python match_tool.py train --template mau.png --model models/mau --roi 120,80,200,150
    python match_tool.py train --template mau_alpha.png --model models/mau --angle 0,360 --scale 0.8,1.2

2) match (files and/or folders):

    python match_tool.py match --model models/mau anh1.png anh2.jpg thu_muc_anh/ --show

Results: printed, saved to <out>/results.csv and drawn in <out>/<image>_result.png.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line2dup  # noqa: E402
from line2dup import ShapeModel, imread, imwrite  # noqa: E402

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".jp2", ".pgm", ".ppm"}


def floats(text):
    return [float(v) for v in text.replace(";", ",").split(",") if v.strip()]


def ints(text):
    return [int(round(v)) for v in floats(text)]


def show(title, img, wait=0):
    """Show an image; returns False when the user pressed Esc or q."""
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    h, w = img.shape[:2]
    scale = min(1.0, 1400.0 / w, 900.0 / h)
    cv2.resizeWindow(title, int(w * scale), int(h * scale))
    cv2.imshow(title, img)
    key = cv2.waitKey(wait) & 0xFF
    return key not in (27, ord("q"))


# --------------------------------------------------------------------------------------
def cmd_train(args):
    template = imread(args.template, cv2.IMREAD_UNCHANGED)
    name = args.name or Path(args.template).stem
    model_dir = Path(args.model)

    # model settings: given ones, else the existing model's, else defaults
    explicit = {
        k: getattr(args, k) for k in ("T", "weak", "strong", "gray") if getattr(args, k) is not None
    }
    if (model_dir / "model.json").exists():
        model = ShapeModel.load(model_dir)
        current = {
            "T": model.T,
            "weak": model.weak_threshold,
            "strong": model.strong_threshold,
            "gray": model.gray,
        }
        for k, v in explicit.items():
            if v != current[k]:
                sys.exit(
                    "error: the model in %s uses %s=%s (got %s). Use another --model folder, or "
                    "delete it to start again." % (model_dir, k, current[k], v)
                )
        if name in model.classes:
            print("replacing class %r" % name)
    else:
        model = ShapeModel(
            T=explicit.get("T", [4, 8]),
            weak_threshold=explicit.get("weak", 30.0),
            strong_threshold=explicit.get("strong", 60.0),
            gray=explicit.get("gray", False),
        )

    mask = None
    if args.mask:
        mask = imread(args.mask, cv2.IMREAD_GRAYSCALE)
    roi = None
    if args.roi:
        roi = ints(args.roi)
        if len(roi) != 4:
            sys.exit("error: --roi needs x,y,w,h")
    elif args.select:
        view = template[:, :, :3] if template.ndim == 3 else template
        cv2.namedWindow("select template - drag a box, Enter = OK, c = cancel", cv2.WINDOW_NORMAL)
        r = cv2.selectROI(
            "select template - drag a box, Enter = OK, c = cancel",
            line2dup.model._to_8bit(view),
            showCrosshair=True,
        )
        cv2.destroyAllWindows()
        if r[2] <= 0 or r[3] <= 0:
            sys.exit("no region selected")
        roi = [int(v) for v in r]
        print("ROI: --roi %d,%d,%d,%d" % tuple(roi))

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
        rotate_features=not args.extract_each,
    )
    stems = model.save(model_dir)
    preview_path = model_dir / (stems[name] + "_features.png")

    print(
        "class %r: %d templates (%d angles x %d scales), %d features in the first one, %.2f s"
        % (name, info["templates"], info["angles"], info["scales"], info["features"], info["seconds"])
    )
    if info["failed_scales"]:
        print("  no template for scales %s (too small?)" % info["failed_scales"])
    print("model saved in %s (classes: %s)" % (model_dir, ", ".join(model.classes)))
    print("features drawn in %s - they should lie on the object's contours" % preview_path)
    if args.show:
        show("features (any key)", model.preview(name))
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------------------
def list_images(sources):
    files = []
    for s in sources:
        p = Path(s)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        elif p.exists():
            files.append(p)
        else:
            sys.exit("error: %s does not exist" % p)
    return files


def cmd_match(args):
    model = ShapeModel.load(args.model)
    if args.threads > 0:
        line2dup.set_num_threads(args.threads)
    classes = None
    if args.classes:
        classes = [c.strip() for c in args.classes.split(",")]
    for c in classes or []:
        if c not in model.classes:
            sys.exit("error: class %r is not in the model (%s)" % (c, ", ".join(model.classes)))
    files = list_images(args.sources)
    if not files:
        sys.exit("error: no images found")
    if args.out:
        out = Path(args.out)
    else:
        out = HERE / "output" / Path(args.model).resolve().name
    out.mkdir(parents=True, exist_ok=True)

    print("model: %s" % model)
    rows, showing = [], args.show
    for path in files:
        img = imread(path, cv2.IMREAD_UNCHANGED)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        t0 = time.perf_counter()
        poses = model.find(
            img, args.threshold, classes, iou=args.iou, max_results=args.max, pad=args.pad
        )
        ms = (time.perf_counter() - t0) * 1e3

        print(
            "\n%s (%dx%d): %d found, %.1f ms" % (path.name, img.shape[1], img.shape[0], len(poses), ms)
        )
        if poses:
            print("   %-16s %6s %9s %9s %8s %6s" % ("class", "score", "x", "y", "angle", "scale"))
        for p in poses:
            print(
                "   %-16s %6.1f %9.1f %9.1f %8.1f %6.2f"
                % (p.class_id, p.score, p.x, p.y, p.angle, p.scale)
            )
            rows.append(
                [
                    str(path),
                    p.class_id,
                    "%.2f" % p.score,
                    "%.2f" % p.x,
                    "%.2f" % p.y,
                    "%.2f" % p.angle,
                    "%.4f" % p.scale,
                    p.template_id,
                ]
                + ["%.1f" % v for v in p.box_points().ravel()]
            )

        vis = model.draw(img, poses)
        imwrite(out / (path.stem + "_result.png"), vis)
        if showing:
            showing = show("result (any key = next, Esc = stop showing)", vis)
    cv2.destroyAllWindows()

    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "image",
                "class",
                "score",
                "x",
                "y",
                "angle",
                "scale",
                "template_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "x3",
                "y3",
                "x4",
                "y4",
            ]
        )
        w.writerows(rows)
    print("\nresults: %s, images: %s" % (out / "results.csv", out))


# --------------------------------------------------------------------------------------
def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="create templates from a template image")
    t.add_argument(
        "--template", required=True, help="template image (PNG with transparency: alpha = mask)"
    )
    t.add_argument("--model", required=True, help="model folder (created or extended)")
    t.add_argument("--name", help="class name (default: template file name)")
    g = t.add_mutually_exclusive_group()
    g.add_argument("--roi", help="object rectangle x,y,w,h in the template image")
    g.add_argument("--select", action="store_true", help="draw the object rectangle with the mouse")
    t.add_argument("--mask", help="mask image, white = object (same size as the template image)")
    t.add_argument(
        "--angle",
        default="0,360",
        help="angle range in degrees: 'first,last' or one angle "
        "(default 0,360 = full turn; 0 = no rotation)",
    )
    t.add_argument("--angle-step", type=float, default=1.0, help="degrees (default 1)")
    t.add_argument("--scale", default="1", help="scale range 'first,last' or one scale (default 1)")
    t.add_argument("--scale-step", type=float, default=0.05, help="default 0.05")
    t.add_argument("--features", type=int, default=128, help="features per template (default 128)")
    t.add_argument(
        "--extract-each",
        action="store_true",
        help="extract features from every rotated image (slower) instead of rotating them",
    )
    t.add_argument("--T", type=ints, default=None, help="pyramid steps of a new model (default 4,8)")
    t.add_argument(
        "--weak", type=float, default=None, help="weak gradient threshold of a new model (default 30)"
    )
    t.add_argument("--strong", type=float, default=None, help="strong gradient threshold (default 60)")
    t.add_argument(
        "--gray", action="store_true", default=None, help="new model works on grayscale images"
    )
    t.add_argument("--show", action="store_true", help="show the extracted features")
    t.set_defaults(func=cmd_train)

    m = sub.add_parser("match", help="find the trained objects in images")
    m.add_argument("sources", nargs="+", help="image files and/or folders")
    m.add_argument("--model", required=True, help="model folder made by 'train'")
    m.add_argument("--threshold", type=float, default=85, help="minimum score 0..100 (default 85)")
    m.add_argument("--classes", help="only these classes, comma separated (default all)")
    m.add_argument("--iou", type=float, default=0.5, help="overlap for duplicate removal (1 = keep all)")
    m.add_argument("--max", type=int, default=0, help="max objects per image (0 = no limit)")
    m.add_argument(
        "--pad", type=int, default=0, help="extra border (px) to find objects cut by the edge"
    )
    m.add_argument("--out", help="output folder (default output/<model name>)")
    m.add_argument("--threads", type=int, default=0, help="0 = all cores")
    m.add_argument("--show", action="store_true", help="show each result")
    m.set_defaults(func=cmd_match)

    args = p.parse_args()
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, line2dup.Error) as e:
        sys.exit("error: %s" % e)


if __name__ == "__main__":
    main()
