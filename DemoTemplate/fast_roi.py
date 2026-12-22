"""Cắt ảnh tại camera và khôi phục hệ pixel 5120×3840 trước khi đo."""

import cv2

FULL = (5120, 3840, 0, 0)
ROI = (4096, 2816, 256, 512)
COMPACT = (3840, 2304, 256, 640)
# Recognize the previous crop on reconnect, but never use it as the new origin.
PREVIOUS_COMPACT = (3840, 2304, 512, 640)
PROFILES = {"4096x2816": ROI, "3840x2304": COMPACT}
KEYS = ("Width", "Height", "OffsetX", "OffsetY")


def profile(args):
    return PROFILES.get(getattr(args, "fast_roi", None), ROI)


def configure(cam, value_type, restore=False, *, roi=ROI):
    if roi not in PROFILES.values():
        raise ValueError("Unknown ROI profile")
    def read():
        values = []
        for key in KEYS:
            value = value_type()
            if cam.MV_CC_GetIntValue(key, value):
                raise RuntimeError("Cannot read " + key)
            values.append(value.nCurValue)
        return tuple(values)

    def write(target, order):
        for i in order:
            if cam.MV_CC_SetIntValue(KEYS[i], target[i]):
                raise RuntimeError("Cannot set " + KEYS[i])
        if read() != target:
            raise RuntimeError("Camera ROI readback mismatch")

    if restore:
        write(FULL, (2, 3, 0, 1))
        return
    # A previous session may have closed before restoring the full frame.
    current = read()
    if current == roi:
        return
    if current not in (FULL, PREVIOUS_COMPACT) and current not in PROFILES.values():
        raise RuntimeError(
            f"Unexpected camera geometry {current}. Expected {FULL} or a known ROI "
            "(Width, Height, OffsetX, OffsetY)."
        )
    try:
        if current != FULL:
            write(FULL, (2, 3, 0, 1))
        write(roi, (0, 1, 2, 3))
    except RuntimeError:
        write(FULL, (2, 3, 0, 1))
        raise


def full_frame(frame, roi=ROI):
    w, h, x, y = roi
    if frame.shape[:2] != (h, w):
        raise ValueError("Unexpected fast ROI size")
    bottom = FULL[1] - y - h
    right = FULL[0] - x - w
    return cv2.copyMakeBorder(frame, y, bottom, x, right, cv2.BORDER_CONSTANT)


def inside(obj, roi=ROI):
    w, h, x, y = roi
    left, top, width, height = obj.bbox
    return left > x + 8 and top > y + 8 and left + width < x + w - 8 and top + height < y + h - 8
