"""Quick test with two images, using the C API DLL (line2dup_c.dll) through ctypes.

Same as match_pair.py, but the training and matching run in the DLL used from C#
(../line2dup_capi/bin/line2dup_c.dll) instead of the Python module line2dup.
Nothing has to be built for Python: only numpy and cv2 (windows, --select) are used.

    python match_pair_c.py template.png source.jpg
    python match_pair_c.py template.png source.jpg --scale 0.8,1.2 --threshold 80
    python match_pair_c.py big_photo.png source.jpg --select          # draw the object box
    python match_pair_c.py big_photo.png source.jpg --roi 130,110,270,270 --save models/part
    python match_pair_c.py source.jpg --load models/part             # no training: use a saved model
    python match_pair_c.py template.png source.jpg --dll D:/x/line2dup_c.dll

    python match_pair_c.py train --template part.png --model models/parts --select
    python match_pair_c.py train --template bolt.png --model models/parts --name bolt --scale 0.8,1.2

The template is trained in memory (every angle 0..360 by default, scale 1), then
searched in the source image. Results are printed and drawn in
output/pair_c/<source>_result.png (left: template features, right: result).
A model saved with --save (a new model: the folder's old classes are dropped) can be
used by match_tool.py, line2dup.ShapeModel.load and the C# wrapper. --load searches
with a saved model (from --save, match_pair.py or match_tool.py) instead of training,
so only the source image is given and the model's own settings (weak, strong, gray,
angles, scales) are used.
The train command works like `match_tool.py train`: it adds a class to the model in
--model (created if missing, a class of the same name is replaced) and saves it; the
model settings (--T, --weak, --strong, --gray) can only be chosen for a new model.
"""

import argparse
import ctypes as C
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DLL = HERE.parent / "line2dup_capi" / "bin" / "line2dup_c.dll"
API_VERSION = 1  # L2D_API_VERSION of line2dup_c.h that the structs below follow

# --------------------------------------------------------------------------------------
# structs of line2dup_c.h (ctypes uses the same alignment as MSVC)

i32, f64, u8p, handle = C.c_int32, C.c_double, C.POINTER(C.c_uint8), C.c_void_p


class Image(C.Structure):
    _fields_ = [("data", u8p), ("width", i32), ("height", i32), ("stride", i32), ("channels", i32)]


class TrainParams(C.Structure):
    _fields_ = [
        ("use_roi", i32),
        ("roi_x", i32),
        ("roi_y", i32),
        ("roi_width", i32),
        ("roi_height", i32),
        ("angle_first", f64),
        ("angle_last", f64),
        ("angle_step", f64),
        ("scale_first", f64),
        ("scale_last", f64),
        ("scale_step", f64),
        ("num_features", i32),
        ("rotate_features", i32),
    ]


class TrainInfo(C.Structure):
    _fields_ = [
        ("templates", i32),
        ("angles", i32),
        ("scales", i32),
        ("features", i32),
        ("failed_scales", i32),
        ("seconds", f64),
    ]


class FindParams(C.Structure):
    _fields_ = [("threshold", f64), ("iou", f64), ("max_results", i32), ("pad", i32)]


class Pose(C.Structure):
    _fields_ = [
        ("class_index", i32),
        ("template_id", i32),
        ("score", f64),
        ("x", f64),
        ("y", f64),
        ("angle", f64),
        ("scale", f64),
        ("width", i32),
        ("height", i32),
        ("corners", f64 * 8),
    ]


ERROR_NAMES = {-1: "argument", -2: "file", -3: "format", -4: "no features", -5: "OpenCV", -6: "internal"}


class L2DError(RuntimeError):
    """A status < 0 returned by the DLL; `code` is the L2D_ERR_* value."""

    def __init__(self, code, message):
        super().__init__("%s [%s]" % (message or "error %d" % code, ERROR_NAMES.get(code, code)))
        self.code = code


# --------------------------------------------------------------------------------------
# the DLL

S = "status"  # restype marker: int32 status, raise L2DError when < 0
P = C.POINTER
SIGNATURES = {
    "l2d_api_version": (i32, []),
    "l2d_version": (C.c_char_p, []),
    "l2d_last_error": (C.c_char_p, []),
    "l2d_set_num_threads": (None, [i32]),
    "l2d_get_num_threads": (i32, []),
    "l2d_struct_sizes": (i32, [P(i32), i32]),
    "l2d_train_params_default": (None, [P(TrainParams)]),
    "l2d_find_params_default": (None, [P(FindParams)]),
    "l2d_model_create": (S, [P(i32), i32, f64, f64, i32, P(handle)]),
    "l2d_model_load": (S, [C.c_char_p, P(handle)]),
    "l2d_model_save": (S, [handle, C.c_char_p]),
    "l2d_model_free": (None, [handle]),
    "l2d_model_train": (S, [handle, C.c_char_p, P(Image), P(Image), P(TrainParams), P(TrainInfo)]),
    "l2d_model_class_count": (S, [handle]),
    "l2d_model_class_name": (S, [handle, i32, C.c_char_p, i32]),
    "l2d_model_class_index": (i32, [handle, C.c_char_p]),
    "l2d_model_num_templates": (S, [handle, i32]),
    "l2d_model_template_info": (S, [handle, i32, i32, P(f64), P(f64), P(i32)]),
    "l2d_model_settings": (S, [handle, P(i32), i32, P(i32), P(f64), P(f64), P(i32)]),
    "l2d_model_find": (S, [handle, P(Image), P(Image), P(FindParams), P(i32), i32, P(handle)]),
    "l2d_result_count": (S, [handle]),
    "l2d_result_get": (S, [handle, i32, P(Pose)]),
    "l2d_result_free": (None, [handle]),
    "l2d_bitmap_read": (S, [C.c_char_p, i32, P(handle)]),
    "l2d_bitmap_view": (S, [handle, P(Image)]),
    "l2d_bitmap_write": (S, [C.c_char_p, P(Image)]),
    "l2d_bitmap_free": (None, [handle]),
    "l2d_model_draw": (S, [handle, P(Image), P(Pose), i32, P(handle)]),
    "l2d_model_preview": (S, [handle, i32, i32, i32, P(handle)]),
}


class Library:
    """line2dup_c.dll; each l2d_xxx function is available as self.xxx."""

    def __init__(self, path=DEFAULT_DLL):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(
                "%s not found (build ../line2dup_capi with build.bat, or give --dll)" % path
            )
        if C.sizeof(C.c_void_p) != 8:
            raise OSError("line2dup_c.dll is 64-bit: use a 64-bit Python")
        self.path = path
        # opencv_world*.dll lies next to the DLL
        if hasattr(os, "add_dll_directory"):
            self._dll_dir = os.add_dll_directory(str(path.parent))
        else:
            self._dll_dir = None
        self.dll = C.CDLL(str(path))
        for name, (restype, argtypes) in SIGNATURES.items():
            f = getattr(self.dll, name)
            f.argtypes = argtypes
            if restype is S:
                f.restype, f.errcheck = i32, self._check
            else:
                f.restype = restype
            setattr(self, name[len("l2d_") :], f)

        if self.api_version() != API_VERSION:
            raise OSError(
                "%s has API version %d, this script was written for %d"
                % (path.name, self.api_version(), API_VERSION)
            )
        types = (Image, TrainParams, TrainInfo, FindParams, Pose)
        sizes = (i32 * len(types))()
        n = self.struct_sizes(sizes, len(types))
        if list(sizes[:n]) != [C.sizeof(t) for t in types]:
            raise OSError(
                "struct sizes differ: DLL %s, script %s"
                % (list(sizes[:n]), [C.sizeof(t) for t in types])
            )

    def _check(self, status, func, args):
        if status < 0:
            msg = self.last_error()
            raise L2DError(status, msg.decode("utf-8", "replace") if msg else "")
        return status

    def take_bitmap(self, bitmap):
        """Copy a library-owned l2d_bitmap into a numpy array (H, W) or (H, W, C), then free it."""
        try:
            v = Image()
            self.bitmap_view(bitmap, C.byref(v))
            rows = np.ctypeslib.as_array(v.data, shape=(v.height, v.stride))
            img = rows[:, : v.width * v.channels].reshape(v.height, v.width, v.channels).copy()
            if v.channels == 1:
                return img[:, :, 0]
            return img
        finally:
            self.bitmap_free(bitmap)

    def imread(self, path, mode=-1):
        """mode 0 = gray, 1 = BGR, -1 = as stored (alpha kept, 16-bit reduced to 8-bit). UTF-8 paths."""
        bmp = handle()
        self.bitmap_read(str(path).encode("utf-8"), mode, C.byref(bmp))
        return self.take_bitmap(bmp)

    def imwrite(self, path, img):
        img = np.ascontiguousarray(img)
        self.bitmap_write(str(path).encode("utf-8"), C.byref(image_of(img)))


def image_of(arr):
    """l2d_image pointing into a C-contiguous uint8 array; keep `arr` alive while it is used."""
    if arr.dtype != np.uint8 or arr.ndim not in (2, 3) or not arr.flags.c_contiguous:
        raise TypeError(
            "images must be C-contiguous uint8 arrays (H, W) or (H, W, C), got %s %s"
            % (arr.dtype, arr.shape)
        )
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    return Image(arr.ctypes.data_as(u8p), arr.shape[1], arr.shape[0], arr.strides[0], channels)


def _range(values):
    """'first,last' or one value -> (first, last)."""
    return values[0], values[-1]


class ShapeModel:
    """Thin wrapper of an l2d_model handle (only what this script needs)."""

    def __init__(self, lib, weak_threshold=30.0, strong_threshold=60.0, gray=False, T=None):
        self.lib = lib
        self.h = handle()
        t = (i32 * len(T))(*T) if T else None
        lib.model_create(
            t, len(T) if T else 0, weak_threshold, strong_threshold, int(bool(gray)), C.byref(self.h)
        )

    @classmethod
    def load(cls, lib, folder):
        """Model saved in folder (by --save, match_tool.py or line2dup.ShapeModel.save)."""
        model = cls.__new__(cls)
        model.lib, model.h = lib, handle()
        lib.model_load(str(folder).encode("utf-8"), C.byref(model.h))
        return model

    def close(self):
        if self.h:
            self.lib.model_free(self.h)
            self.h = handle()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def train(
        self,
        class_id,
        image,
        mask=None,
        roi=None,
        angle_range=(0, 360),
        angle_step=1.0,
        scale_range=(1, 1),
        scale_step=0.05,
        num_features=128,
        rotate_features=True,
    ):
        tp = TrainParams()
        self.lib.train_params_default(C.byref(tp))
        if roi is not None:
            tp.use_roi = 1
            tp.roi_x, tp.roi_y, tp.roi_width, tp.roi_height = roi
        tp.angle_first, tp.angle_last = angle_range
        tp.scale_first, tp.scale_last = scale_range
        tp.angle_step, tp.scale_step = angle_step, scale_step
        tp.num_features, tp.rotate_features = num_features, int(bool(rotate_features))
        image = np.ascontiguousarray(image)
        mask = None if mask is None else np.ascontiguousarray(mask)
        info = TrainInfo()
        self.lib.model_train(
            self.h,
            class_id.encode("utf-8"),
            C.byref(image_of(image)),
            None if mask is None else C.byref(image_of(mask)),
            C.byref(tp),
            C.byref(info),
        )
        return info

    def class_names(self):
        names = []
        for i in range(self.lib.model_class_count(self.h)):
            size = self.lib.model_class_name(self.h, i, None, 0)
            buf = C.create_string_buffer(size)
            self.lib.model_class_name(self.h, i, buf, size)
            names.append(buf.value.decode("utf-8", "replace"))
        return names

    def settings(self):
        """(T, weak_threshold, strong_threshold, gray)."""
        t, n, weak, strong, gray = (i32 * 16)(), i32(), f64(), f64(), i32()
        self.lib.model_settings(self.h, t, 16, C.byref(n), C.byref(weak), C.byref(strong), C.byref(gray))
        return list(t[: min(n.value, 16)]), weak.value, strong.value, bool(gray.value)

    def scale_one_template(self, class_index):
        """The first angle at the scale closest to 1."""
        scales = [self.template_info(class_index, t)[1] for t in range(self.num_templates(class_index))]
        return min(range(len(scales)), key=lambda i: (abs(scales[i] - 1.0), i))

    def class_index(self, class_id):
        return self.lib.model_class_index(self.h, class_id.encode("utf-8"))

    def num_templates(self, class_index):
        return self.lib.model_num_templates(self.h, class_index)

    def template_info(self, class_index, template_id):
        """(angle, scale, number of features) of one template."""
        angle, scale, features = f64(), f64(), i32()
        self.lib.model_template_info(
            self.h, class_index, template_id, C.byref(angle), C.byref(scale), C.byref(features)
        )
        return angle.value, scale.value, features.value

    def find(self, image, threshold=85.0, iou=0.5, max_results=0, pad=0):
        fp = FindParams()
        self.lib.find_params_default(C.byref(fp))
        fp.threshold, fp.iou, fp.max_results, fp.pad = threshold, iou, max_results, pad
        image = np.ascontiguousarray(image)
        result = handle()
        self.lib.model_find(
            self.h, C.byref(image_of(image)), None, C.byref(fp), None, 0, C.byref(result)
        )
        try:
            poses = [Pose() for _ in range(self.lib.result_count(result))]
            for i, p in enumerate(poses):
                self.lib.result_get(result, i, C.byref(p))
            return poses
        finally:
            self.lib.result_free(result)

    def draw(self, image, poses):
        """BGR copy of image with the poses drawn."""
        image = np.ascontiguousarray(image)
        arr = (Pose * len(poses))(*poses) if poses else None
        bmp = handle()
        self.lib.model_draw(self.h, C.byref(image_of(image)), arr, len(poses), C.byref(bmp))
        return self.lib.take_bitmap(bmp)

    def preview(self, class_index, template_id, crop=True):
        bmp = handle()
        self.lib.model_preview(self.h, class_index, template_id, int(bool(crop)), C.byref(bmp))
        return self.lib.take_bitmap(bmp)

    def save(self, folder):
        self.lib.model_save(self.h, str(folder).encode("utf-8"))


# --------------------------------------------------------------------------------------
# command line (same output as match_pair.py)


def floats(text):
    return [float(v) for v in text.replace(";", ",").split(",") if v.strip()]


def ints(text):
    return [int(round(v)) for v in floats(text)]


def bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[:, :, :3]
    return img


def show(title, img, wait=0):
    """Show an image; returns False when the user pressed Esc or q."""
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    h, w = img.shape[:2]
    scale = min(1.0, 1400.0 / w, 900.0 / h)
    cv2.resizeWindow(title, int(w * scale), int(h * scale))
    cv2.imshow(title, img)
    key = cv2.waitKey(wait) & 0xFF
    return key not in (27, ord("q"))


def side_by_side(left, right, gap=8):
    """Put `left` next to `right`, resized to right's height (enlarged at most 4x)."""
    left, right = bgr(left), bgr(right)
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


def get_roi(args, template):
    """--roi x,y,w,h, or the rectangle drawn with --select, or None."""
    if args.roi:
        roi = ints(args.roi)
        if len(roi) != 4:
            sys.exit("error: --roi needs x,y,w,h")
        return roi
    if args.select:
        title = "select the object - drag a box, Enter = OK, c = cancel"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        r = cv2.selectROI(title, bgr(template), showCrosshair=True)
        cv2.destroyAllWindows()
        if r[2] <= 0 or r[3] <= 0:
            sys.exit("no region selected")
        roi = [int(v) for v in r]
        print("ROI: --roi %d,%d,%d,%d" % tuple(roi))
        return roi
    return None


def add_train_arguments(p):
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


def add_dll_arguments(p):
    p.add_argument("--threads", type=int, default=0, help="threads used by the DLL (0 = default)")
    p.add_argument(
        "--dll",
        type=Path,
        default=Path(os.environ.get("L2D_DLL", DEFAULT_DLL)),
        help="path of line2dup_c.dll (default ../line2dup_capi/bin, or env L2D_DLL)",
    )


def open_library(args):
    lib = Library(args.dll)
    if args.threads > 0:
        lib.set_num_threads(args.threads)
    print("line2dup_c %s, %d threads (%s)" % (lib.version().decode(), lib.get_num_threads(), lib.path))
    return lib


def train_main(argv):
    """`match_pair_c.py train ...`: add a class to a model folder (like match_tool.py train)."""
    p = argparse.ArgumentParser(
        prog="match_pair_c.py train",
        description="Add (or replace) a class in a model folder and save it.",
    )
    p.add_argument(
        "--template", required=True, help="template image (PNG with transparency: alpha = mask)"
    )
    p.add_argument("--model", required=True, type=Path, help="model folder (created or extended)")
    p.add_argument("--name", help="class name (default: template file name)")
    add_train_arguments(p)
    p.add_argument(
        "--extract-each",
        action="store_true",
        help="extract features from every rotated image (slower) instead of rotating them",
    )
    p.add_argument("--T", type=ints, default=None, help="pyramid steps of a new model (default 4,8)")
    p.add_argument(
        "--weak", type=float, default=None, help="weak gradient threshold of a new model (default 30)"
    )
    p.add_argument("--strong", type=float, default=None, help="strong gradient threshold (default 60)")
    p.add_argument(
        "--gray", action="store_true", default=None, help="new model works on grayscale images"
    )
    p.add_argument("--show", action="store_true", help="show the extracted features")
    add_dll_arguments(p)
    args = p.parse_args(argv)

    try:
        lib = open_library(args)
        template = lib.imread(args.template, -1)
        mask = lib.imread(args.mask, 0) if args.mask else None
        name = args.name or Path(args.template).stem

        # model settings: given ones, else the existing model's, else defaults
        explicit = {
            k: getattr(args, k) for k in ("T", "weak", "strong", "gray") if getattr(args, k) is not None
        }
        if (args.model / "model.json").exists():
            model = ShapeModel.load(lib, args.model)
            T, weak, strong, gray = model.settings()
            current = {"T": T, "weak": weak, "strong": strong, "gray": gray}
            for k, v in explicit.items():
                if v != current[k]:
                    model.close()
                    sys.exit(
                        "error: the model in %s uses %s=%s (got %s). Use another --model folder, or "
                        "delete it to start again." % (args.model, k, current[k], v)
                    )
            if name in model.class_names():
                print("replacing class %r" % name)
        else:
            model = ShapeModel(
                lib,
                weak_threshold=explicit.get("weak", 30.0),
                strong_threshold=explicit.get("strong", 60.0),
                gray=explicit.get("gray", False),
                T=explicit.get("T"),
            )

        with model:
            roi = get_roi(args, template)
            info = model.train(
                name,
                template,
                mask=mask,
                roi=roi,
                angle_range=_range(floats(args.angle)),
                angle_step=args.angle_step,
                scale_range=_range(floats(args.scale)),
                scale_step=args.scale_step,
                num_features=args.features,
                rotate_features=not args.extract_each,
            )
            args.model.mkdir(parents=True, exist_ok=True)
            model.save(args.model)
            ci = model.class_index(name)
            print(
                "class %r: %d templates (%d angles x %d scales), %d features in the first one, %.2f s"
                % (name, info.templates, info.angles, info.scales, info.features, info.seconds)
            )
            if info.failed_scales:
                print("  %d scale(s) without template (too small?)" % info.failed_scales)
            print("model saved in %s (classes: %s)" % (args.model, ", ".join(model.class_names())))
            preview = model.preview(ci, 0, crop=False)
    except (L2DError, OSError, ValueError, TypeError) as e:
        sys.exit("error: %s" % e)
    if args.show:
        show("features (any key)", preview)
        cv2.destroyAllWindows()


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        return train_main(sys.argv[2:])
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
    add_train_arguments(p)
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
    p.add_argument("--repeat", type=int, default=1, help="search n times and print the best time")
    add_dll_arguments(p)
    p.add_argument("--out", type=Path, default=HERE / "output" / "pair_c", help="output folder")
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
        lib = open_library(args)

        # source = lib.imread(source_path, -1)
        # if source.ndim == 3 and source.shape[2] == 4:
        #     source = np.ascontiguousarray(source[:, :, :3])

        if args.load:
            model = ShapeModel.load(lib, args.load)
        else:
            template_path = Path(args.images[0])
            template = lib.imread(template_path, -1)
            mask = lib.imread(args.mask, 0) if args.mask else None
            roi = get_roi(args, template)
            model = ShapeModel(
                lib, weak_threshold=args.weak, strong_threshold=args.strong, gray=args.gray
            )

        with model:
            names = model.class_names()
            if args.load:
                if not names:
                    sys.exit("error: the model in %s has no class" % args.load)
                T, weak, strong, gray = model.settings()
                print(
                    "model %s: T=%s, weak=%g, strong=%g, gray=%s, classes: %s"
                    % (
                        args.load,
                        T,
                        weak,
                        strong,
                        gray,
                        ", ".join(
                            "%r (%d templates)" % (n, model.num_templates(i))
                            for i, n in enumerate(names)
                        ),
                    )
                )
                ci = 0
                shown = model.scale_one_template(ci)
            else:
                name = template_path.stem
                info = model.train(
                    name,
                    template,
                    mask=mask,
                    roi=roi,
                    angle_range=_range(floats(args.angle)),
                    angle_step=args.angle_step,
                    scale_range=_range(floats(args.scale)),
                    scale_step=args.scale_step,
                    num_features=args.features,
                )
                ci = model.class_index(name)
                # template shown on the left: the best match's, else the first angle at the scale closest to 1
                shown = model.scale_one_template(ci)
                scale = model.template_info(ci, shown)[1]
                print(
                    "template %s (%dx%d): %d templates (%d angles x %d scales), %d features at scale %g, "
                    "trained in %.2f s"
                    % (
                        template_path.name,
                        template.shape[1],
                        template.shape[0],
                        info.templates,
                        info.angles,
                        info.scales,
                        model.template_info(ci, shown)[2],
                        scale,
                        info.seconds,
                    )
                )
                if info.failed_scales:
                    print("  %d scale(s) without template (too small?)" % info.failed_scales)
                if args.save:
                    args.save.mkdir(parents=True, exist_ok=True)
                    model.save(args.save)
                    print("model saved in %s" % args.save)

            image_list = []
            if Path.is_dir(source_path):
                image_list = [
                    os.path.join(source_path, file)
                    for file in os.listdir(source_path)
                    if file.endswith((".png", ".jpg", ".jpeg"))
                ]
            else:
                image_list.append(source_path)

            for image in image_list:
                source = lib.imread(image, -1)
                if source.ndim == 3 and source.shape[2] == 4:
                    source = np.ascontiguousarray(source[:, :, :3])

                ms = float("inf")
                for _ in range(max(1, args.repeat)):
                    t0 = time.perf_counter()
                    poses = model.find(
                        source, args.threshold, iou=args.iou, max_results=args.max, pad=args.pad
                    )
                    ms = min(ms, (time.perf_counter() - t0) * 1e3)

                print(
                    "source %s (%dx%d): %d found (score >= %g), %.1f ms"
                    % (
                        source_path.name,
                        source.shape[1],
                        source.shape[0],
                        len(poses),
                        args.threshold,
                        ms,
                    )
                )
                several = len(names) > 1
                if poses:
                    print(
                        "   %3s %s%6s %9s %9s %8s %6s"
                        % (
                            "#",
                            "%-16s " % "class" if several else "",
                            "score",
                            "x",
                            "y",
                            "angle",
                            "scale",
                        )
                    )
                for i, q in enumerate(poses, 1):
                    print(
                        "   %3d %s%6.1f %9.1f %9.1f %8.1f %6.2f"
                        % (
                            i,
                            "%-16s " % names[q.class_index] if several else "",
                            q.score,
                            q.x,
                            q.y,
                            q.angle,
                            q.scale,
                        )
                    )
                if not poses:
                    print(
                        "nothing found: try a lower --threshold, a --scale range, or --roi/--select to train "
                        "only the object"
                    )

                if poses:
                    ci, shown = poses[0].class_index, poses[0].template_id
                result = model.draw(source, poses)
                try:
                    vis = side_by_side(model.preview(ci, shown, crop=True), result)
                except L2DError:  # a loaded model without its template image
                    vis = result

                args.out.mkdir(parents=True, exist_ok=True)
                path = args.out / (source_path.stem + "_result.png")
                lib.imwrite(path, vis)
                print("image: %s" % path)
                if not args.no_show:
                    show("left: template features, right: result (any key)", vis)
                    cv2.destroyAllWindows()

    except (L2DError, OSError, ValueError, TypeError) as e:
        sys.exit("error: %s" % e)


if __name__ == "__main__":
    main()
