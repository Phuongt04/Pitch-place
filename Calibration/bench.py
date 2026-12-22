import cv2
import numpy as np
import time

img = np.random.randint(0, 255, (1280, 2560), dtype=np.uint8)

# Ánh xạ đồng nhất trên ảnh ngẫu nhiên để đo riêng chi phí remap.
src_pixels = np.linspace(0, 2559, 2560).astype(np.float32)
map_x = np.tile(src_pixels, (1280, 1))
map_y = np.tile(np.arange(1280, dtype=np.float32).reshape(-1, 1), (1, 2560))

# Chạy thử trước khi bắt đầu tính thời gian.
cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)

# Benchmark
N = 1000
t0 = time.perf_counter()
for _ in range(N):
    result = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)
elapsed = (time.perf_counter() - t0) / N * 1000

print(f"Average: {elapsed:.2f} ms per frame")
