"""Python bindings for the line2Dup shape-based matcher (../shape_based_matching).

    import cv2, line2dup
    det = line2dup.Detector(num_features=128, T=[4, 8])
    det.add_template(train_img, "obj", mask)
    img = line2dup.pad_to_multiple(test_img, det.required_multiple)
    matches = line2dup.nms_matches(det, det.match(img, 90))
"""

try:
    from ._line2dup import (  # noqa: F401
        Detector,
        Error,
        Feature,
        Info,
        Match,
        ShapeInfoProducer,
        Template,
        __version__,
        get_num_threads,
        opencv_version,
        set_num_threads,
    )
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "line2dup: the C++ extension is not built or cannot load its OpenCV DLL. "
        "Run build.bat in the python_test folder. (%s)" % e
    ) from e

from .utils import (  # noqa: F401
    crop_to_multiple,
    draw_match,
    match_boxes,
    nms_matches,
    pad_to_multiple,
)

try:  # needs opencv-python
    from .model import Pose, ShapeModel, imread, imwrite  # noqa: F401
except ImportError as e:  # pragma: no cover
    if getattr(e, "name", None) != "cv2":
        raise
