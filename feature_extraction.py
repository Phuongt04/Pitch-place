import cv2

from preprocessing import IMAGE_SIZE, preprocess, read_image


FEATURE_PROFILE = "legacy-hog64-gray-alpha-no-crop-no-clahe-v1"
HOG = cv2.HOGDescriptor(IMAGE_SIZE, (16, 16), (8, 8), (8, 8), 9)


def compute_hog(preprocessed):
    """Tính 7×7 khối, mỗi khối 4 ô × 9 hướng, tổng 1764 giá trị."""
    return HOG.compute(preprocessed).ravel()


def extract_image_features(image):
    gray = preprocess(image)
    return compute_hog(gray)


def extract_features(path):
    return extract_image_features(read_image(path))
