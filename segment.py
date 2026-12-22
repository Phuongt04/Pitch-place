"""Nắn mặt vật từ contour lớn nhất để chuẩn bị ảnh huấn luyện."""

from pathlib import Path

import cv2

from config import IMAGE_EXTENSIONS, ROOT
from detection import external_contours
from preprocessing import read_image
from rectification import SURFACE_SIZE, order_box_points, rectify
from segmentation import binary_mask


IMAGE_DIR = ROOT / "datasets"
OUTPUT_DIR = ROOT / "segmented"


def extract_surface(image):
    contours = external_contours(binary_mask(image))
    if not contours:
        raise ValueError("No object contour found in image")
    largest = max(contours, key=cv2.contourArea)
    return rectify(image, largest)


def extract_object_from_background(image_path, output_dir):
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    surface = extract_surface(read_image(image_path, cv2.IMREAD_COLOR))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{image_path.stem}_surface.png"
    ok, encoded = cv2.imencode(".png", surface)
    if not ok:
        raise OSError(f"Could not encode rectified surface: {path}")
    path.write_bytes(encoded.tobytes())
    return path


if __name__ == "__main__":
    paths = sorted(
        path
        for path in IMAGE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No supported source images in {IMAGE_DIR}")
    for path in paths:
        print(
            f"Surface saved to: {extract_object_from_background(path, OUTPUT_DIR / path.parent.relative_to(IMAGE_DIR))}"
        )
