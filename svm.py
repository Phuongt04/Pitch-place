"""Điểm vào tương thích cho chia tập và huấn luyện SVM."""

from feature_extraction import HOG, extract_features, extract_image_features
from preprocessing import IMAGE_SIZE
from train import main


if __name__ == "__main__":
    main()
