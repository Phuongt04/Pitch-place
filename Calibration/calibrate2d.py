import cv2
import numpy as np
import os
import glob


def calculate_average_neighbor_distance(corners, pattern_size):
    """
    Tính khoảng cách trung bình của các góc lân cận trên bàn cờ.
    corners: Tọa độ các góc (từ cv2.findChessboardCorners).
    pattern_size là số góc trong theo cột và hàng.
    """
    # Chuyển corners thành mảng 2D (x, y)
    corners = corners.reshape(-1, 2)
    rows, cols = pattern_size[1], pattern_size[0]  # Số hàng và cột của góc

    distances = []

    # Tính khoảng cách giữa các góc lân cận theo hàng
    for i in range(rows):
        for j in range(cols - 1):  # Lặp qua các cột, trừ 1 để lấy cặp lân cận
            idx1 = i * cols + j
            idx2 = i * cols + (j + 1)
            dist = np.linalg.norm(corners[idx1] - corners[idx2])  # Khoảng cách Euclidean
            distances.append(dist)

    # Tính khoảng cách giữa các góc lân cận theo cột
    for i in range(rows - 1):  # Lặp qua các hàng, trừ 1 để lấy cặp lân cận
        for j in range(cols):
            idx1 = i * cols + j
            idx2 = (i + 1) * cols + j
            dist = np.linalg.norm(corners[idx1] - corners[idx2])
            distances.append(dist)

    # Tính khoảng cách trung bình
    if not distances:
        return 0
    return np.mean(distances)


CHECKERBOARD = (7, 10)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objpoints = []
imgpoints = []


objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[0, :, :2] = np.mgrid[0 : CHECKERBOARD[0], 0 : CHECKERBOARD[1]].T.reshape(-1, 2)
prev_img_shape = None

# Đường dẫn ảnh tính từ thư mục làm việc của script.
images = glob.glob("imgs/*.bmp")
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )

    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        imgpoints.append(corners2)
        print("imgpoints: ", imgpoints)
        print("objpoints: ", objpoints)

        img = cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)

    showImg = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)
    cv2.imshow("img", showImg)
    cv2.waitKey(0)

cv2.destroyAllWindows()



ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)


np.savez("camera_matrix.npz", mtx=mtx, dist=dist)

print("Camera matrix : \n")
print(mtx)
print("dist : \n")
print(dist)

image = cv2.imread("test.bmp")
h, w = image.shape[:2]

# Tính ma trận camera mới
newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

# Tạo map ánh xạ
mapx, mapy = cv2.initUndistortRectifyMap(mtx, dist, None, newcameramtx, (w, h), 5)

# Chỉnh sửa ảnh
undistorted_image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)

gray = cv2.cvtColor(undistorted_image, cv2.COLOR_BGR2GRAY)

ret, corners = cv2.findChessboardCorners(
    gray,
    CHECKERBOARD,
    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE,
)


first_corner = [0, 0]
avg_distance = 0
if ret:
    objpoints.append(objp)
    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    avg_distance = calculate_average_neighbor_distance(corners2, CHECKERBOARD)
    print(f"Average distance: {avg_distance}")
    for i, corner in enumerate(corners2):
        if i == 0:
            first_corner = corner.ravel()
        print(f"Corner {i}: {corner.ravel()}")

    showImg = cv2.drawChessboardCorners(undistorted_image, CHECKERBOARD, corners2, ret)

np.savez("camera_matrix.npz", mtx=mtx, dist=dist, first_corner=first_corner, avg_distance=avg_distance)

showImg = cv2.resize(showImg, (0, 0), fx=0.5, fy=0.5)
cv2.imshow("showImg", showImg)
cv2.waitKey(0)
cv2.destroyAllWindows()
