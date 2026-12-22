"""Chuẩn hóa ảnh dùng chung cho huấn luyện và nhận diện."""

from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (64, 64)


def read_image(path: Path, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def preprocess(image: np.ndarray) -> np.ndarray:
    """Ghép alpha trên nền đen rồi resize ảnh xám về 64×64 như lúc train."""
    if image is None or not image.size or image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected nonempty uint8/uint16 surface")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.shape[2] == 4:
            alpha = image[:, :, 3] / np.iinfo(image.dtype).max
            gray = (gray * alpha).astype(image.dtype)
    else:
        raise ValueError("Expected grayscale, BGR or BGRA surface")
    if gray.dtype == np.uint16:
        gray = (gray >> 8).astype(np.uint8)
    return cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
