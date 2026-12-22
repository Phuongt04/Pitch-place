"""Ngưỡng hình học theo pixel ảnh gốc và ngưỡng từ chối phân loại."""

import json
from dataclasses import dataclass, fields
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "svm_model.yml"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png"}


@dataclass(frozen=True)
class Settings:
    # Set a normalized (x, y, width, height) for the actual camera setup.
    roi: tuple[float, float, float, float] = (0.05, 0.05, 0.90, 0.90)
    segmentation_width: int = 960
    polarity: str = "auto"
    # Optional empty-workspace image with the same resolution and exposure.
    background_image: str | None = None
    background_difference: int = 25
    min_area: float = 1000
    max_area_fraction: float = 0.35
    min_side: float = 30
    max_side: float = 4000
    max_aspect_ratio: float = 2.0
    min_rectangularity: float = 0.84
    min_solidity: float = 0.93
    border_margin: int = 4
    min_surface_coverage: float = 0.85
    # A uniform blank cap can be valid. Exposure limits are intentionally broad.
    min_surface_mean: float = 15
    max_surface_mean: float = 250
    max_feature_distance: float = 0.25
    min_class_gap: float = 0.025

    def __post_init__(self):
        if not isinstance(self.roi, (tuple, list)) or len(self.roi) != 4:
            raise ValueError("roi must contain x, y, width, height")
        x, y, w, h = self.roi
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x and 0 < h <= 1 - y):
            raise ValueError("Normalized ROI exceeds the frame or is empty")
        if self.polarity not in {"auto", "bright", "dark"}:
            raise ValueError("polarity must be auto, bright or dark")
        for name in (
            "background_difference",
            "max_area_fraction",
            "min_rectangularity",
            "min_solidity",
            "min_surface_coverage",
            "max_feature_distance",
            "min_class_gap",
        ):
            value = getattr(self, name)
            maximum = 255 if name == "background_difference" else 1
            if not 0 <= value <= maximum:
                raise ValueError(f"Invalid {name}")
        if not (
            self.segmentation_width >= 32
            and self.min_area > 0
            and 0 < self.min_side <= self.max_side
            and self.max_aspect_ratio >= 1
            and self.border_margin >= 0
            and 0 <= self.min_surface_mean <= self.max_surface_mean <= 255
        ):
            raise ValueError("Invalid geometry or surface thresholds")

    @classmethod
    def load(cls, path: Path | None):
        if path is None:
            return cls()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.keys() - {field.name for field in fields(cls)}:
            raise ValueError("Expected a JSON object containing Settings fields")
        if data.get("background_image"):
            data["background_image"] = str(path.parent / data["background_image"])
        return cls(**data)
