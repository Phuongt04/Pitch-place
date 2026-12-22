# python_test: dùng line2Dup từ Python

Module Python `line2dup` gọi trực tiếp thư viện C++ đã nâng cấp trong
`../shape_based_matching`, viết bằng pybind11. Kết quả giống hệt bản C++: không
có cài đặt lại thuật toán nào bằng Python. Ảnh đưa vào là mảng numpy, nên dùng
chung được với `cv2`.

```
python_test/
├── build.bat            build module (MSVC + Ninja), đặt vào line2dup/
├── CMakeLists.txt
├── src/bindings.cpp     phần bọc C++ -> Python
├── line2dup/            gói Python (__init__.py, utils.py + file .pyd và DLL OpenCV sau khi build)
├── match_pair.py        test nhanh: 1 ảnh template + 1 ảnh nguồn bất kỳ
├── match_pair_c.py      như match_pair.py nhưng gọi line2dup_c.dll (C API) qua ctypes
├── match_tool.py        huấn luyện model lưu ra đĩa, rồi match nhiều ảnh/thư mục
├── demo.py              3 demo giống test.cpp: circle / rotate / noise
├── test_line2dup.py     test tự động (unittest)
└── output/              template đã huấn luyện và ảnh kết quả của demo
```

## Build

Cần: Visual Studio có C++ x64, CMake ≥ 3.21, Python 3 có `numpy`,
`opencv-python` (chỉ dùng cho demo/test) và `pybind11`
(`python -m pip install pybind11`).

```bat
build.bat                                   :: mặc định OpenCV_DIR = E:/Lab/opencv/build/x64/vc16/lib
build.bat D:/opencv/build/x64/vc16/lib      :: hoặc chỉ định thư mục chứa OpenCVConfig.cmake
```

Script này sẽ:
- tự tìm Visual Studio, Python và pybind11;
- build `line2dup/_line2dup.cp311-win_amd64.pyd`;
- chép `opencv_world4110.dll` vào cùng thư mục, nên không cần sửa PATH.

Module build cho phiên bản Python nào thì chỉ import được trong phiên bản đó
(ở đây là 3.11). Sau khi sửa `line2Dup.cpp` hoặc `bindings.cpp`, chỉ cần chạy
lại `build.bat`.

## Test với 2 ảnh: template + ảnh nguồn

```bat
python match_pair.py template.png anh_nguon.jpg                       :: xoay 0..360°, tỉ lệ 1
python match_pair.py template.png anh_nguon.jpg --scale 0.8,1.2       :: thêm tỉ lệ 0.8..1.2
python match_pair.py anh_lon.png anh_nguon.jpg --select               :: kéo chuột chọn vật thể
python match_pair.py anh_lon.png anh_nguon.jpg --roi 130,110,270,270  :: hoặc nhập vùng x,y,w,h
python match_pair.py anh_lon.png anh_nguon.jpg --roi 130,110,270,270 --save models\part   :: lưu model
python match_pair.py anh_nguon.jpg --load models\part                 :: dùng model đã lưu, không train lại
```

Template được huấn luyện trong bộ nhớ; thêm `--save <thư mục>` để lưu model ra file.
`--save` luôn tạo model mới gồm một class: nếu thư mục đã có model thì `model.json` bị ghi
đè và các class cũ mất (muốn thêm class vào model có sẵn thì dùng `match_tool.py train`).
`--load <thư mục>` bỏ qua bước train: chỉ truyền ảnh nguồn, model được đọc từ thư mục
(tạo bởi `--save` của `match_pair.py`/`match_pair_c.py` hoặc `match_tool.py`). Khi đó các
tham số train (`--weak/--strong/--gray`, `--angle`, `--scale`, `--features`) bị bỏ qua vì
đã lưu sẵn trong model; `--roi/--select/--mask` báo lỗi. Model nhiều class thì mọi class
đều được tìm và kết quả có thêm cột `class`. Kết quả in ra gồm điểm,
tâm (x, y), góc và tỉ lệ. Ảnh kết quả lưu tại `output/pair/<ảnh nguồn>_result.png`:
bên trái là đặc trưng của template, bên phải là các vật thể tìm được.
Các tùy chọn khác: `--threshold`, `--angle 0` (không xoay), `--angle-step`,
`--features`, `--weak/--strong` (template ít tương phản), `--gray`, `--max`,
`--no-show`. Dùng `python match_pair.py -h` để xem đầy đủ.

### Cùng phép thử, nhưng dùng `line2dup_c.dll`

`match_pair_c.py` nhận đúng các tùy chọn trên, nhưng huấn luyện và match bằng
`../line2dup_capi/bin/line2dup_c.dll` (DLL dùng cho C#) qua `ctypes`. Không cần build
module `.pyd`, chỉ cần `numpy` và `opencv-python`. Kết quả (điểm, tâm, góc, tỉ lệ) giống
hệt `match_pair.py`; chỉ màu vẽ khác.

```bat
python match_pair_c.py template.png anh_nguon.jpg --scale 0.8,1.2
python match_pair_c.py anh_lon.png anh_nguon.jpg --roi 130,110,270,270 --save models\part
python match_pair_c.py anh_nguon.jpg --load models\part
python match_pair_c.py train --template oc.png --model models\parts --select           :: thêm class vào model
python match_pair_c.py train --template bulong.png --model models\parts --name bulong --scale 0.8,1.2
python match_pair_c.py template.png anh_nguon.jpg --dll D:\khac\line2dup_c.dll   :: hoặc biến môi trường L2D_DLL
```

`--save`/`--load` dùng chung định dạng thư mục với `match_pair.py`, `match_tool.py` và C#
(lưu bằng script này rồi load bằng script kia đều được). Lệnh `train` giống hệt
`match_tool.py train` (cùng tùy chọn, cùng cách thêm/thay class và báo lỗi khi `--T/--weak/
--strong/--gray` khác model đã có), nhưng train bằng DLL. Thêm `--repeat n`
(chạy `find` n lần, in thời gian tốt nhất) và `--threads n`. Ảnh kết quả lưu tại
`output/pair_c/<ảnh nguồn>_result.png`.

## Chạy

```bat
python test_line2dup.py               :: 13 test, mất chưa tới 1 giây
python demo.py circle                 :: case0: hình tròn ở nhiều tỉ lệ
python demo.py rotate                 :: case1: 361 góc xoay (add_template_rotate)
python demo.py noise                  :: case2: ảnh nhiễu, có xoay
python demo.py all --no-show          :: chạy cả 3 demo, không mở cửa sổ
```

Các tùy chọn của demo:
- `--threshold 85`: ngưỡng điểm tối thiểu.
- `--gray`: match trên ảnh xám.
- `--retrain`: huấn luyện lại thay vì đọc `output/`.
- `--threads 1`: giới hạn số luồng.
- `--data <thư mục>`: thư mục chứa case0/1/2.

Lần chạy đầu, demo huấn luyện rồi lưu template vào `output/<case>/`; các lần sau
chỉ đọc lại. Ảnh kết quả được lưu tại `output/<case>/result_*.png`.

## API tóm tắt

```python
import cv2, numpy as np
import line2dup                      # chạy từ thư mục python_test, hoặc thêm nó vào sys.path

det = line2dup.Detector(num_features=128, T=[4, 8], weak_threshold=30, strong_threshold=60)

# Huấn luyện. Trả về template_id, hoặc -1 nếu không đủ đặc trưng.
tid = det.add_template(train_img, "part", mask)            # mask uint8 (H, W), khác 0 = vật thể
det.add_template_rotate("part", tid, 30.0, (cx, cy))       # xoay đặc trưng: nhanh hơn trích lại

# Tạo các phiên bản xoay/scale như shapeInfo_producer trong C++
shapes = line2dup.ShapeInfoProducer(train_img, mask)
shapes.angle_range = [0, 360]; shapes.angle_step = 1
shapes.produce_infos()
for info in shapes.infos:
    det.add_template(shapes.src_of(info), "part", shapes.mask_of(info))

# Match. Chiều rộng và cao của ảnh phải là bội của det.required_multiple.
img = line2dup.pad_to_multiple(cv2.imread("test.png"), det.required_multiple)
matches = det.match(img, 90)                    # hoặc det.match(img, 90, "part", mask=roi_mask)
best = line2dup.nms_matches(det, matches, iou_threshold=0.5)
for m in best:                                  # m.x, m.y, m.similarity, m.class_id, m.template_id
    t = det.get_templates(m.class_id, m.template_id)[0]   # t.width, t.height, t.tl_x, t.xy (N, 2)
    line2dup.draw_match(img, det, m)

# Lưu / đọc (tương thích với file của chương trình C++)
det.write_classes("templ_%s.yaml");  det.read_classes(["part"], "templ_%s.yaml")
det.write("detector.yaml");          det.read("detector.yaml")       # tham số, không gồm template
line2dup.ShapeInfoProducer.save_infos(infos, "info.yaml")
```

## Dùng từ C#

Xem `../line2dup_capi`: `line2dup_c.dll` (C API) và wrapper `Line2Dup.cs`. Model do
`match_tool.py`/`ShapeModel.save` lưu ra dùng được luôn trong C#, và ngược lại.

## Lưu ý

- **Kiểu ảnh**: chỉ nhận mảng `uint8`, dạng (H, W) hoặc (H, W, C) với C ≤ 4.
  Thứ tự kênh (BGR hay RGB) không ảnh hưởng, vì mỗi pixel lấy kênh có gradient
  mạnh nhất. Mảng không liên tục (ví dụ một slice) được tự chép lại.
- **Kích thước ảnh**: với `T=[4, 8]`, chiều rộng và cao phải là bội của 16.
  `pad_to_multiple` thêm lề bằng cách lặp pixel ở mép, nên không tạo cạnh giả và
  tọa độ giữ nguyên.
- **Mỗi vật thể thường cho nhiều match**: các vị trí lân cận, góc và tỉ lệ khác
  nhau đều được trả về. Dùng `nms_matches` để giữ một kết quả cho mỗi vật thể.
- **Đa luồng**:
  - `match()` đã chạy song song bên trong và nhả GIL, nên có thể gọi từ nhiều
    luồng Python cùng lúc trên cùng một `Detector`.
  - Huấn luyện và đọc file sẽ chờ các lần match đang chạy xong rồi mới thực hiện.
  - `line2dup.set_num_threads(n)` đặt số luồng cho module này; `cv2.setNumThreads`
    không có tác dụng, vì module dùng bản OpenCV riêng (4.11), tách biệt với `cv2`.
- **Bộ nhớ**: `match()` giữ lại bộ đệm (khoảng 20 byte/pixel) để dùng cho lần gọi
  sau. `det.release_match_buffers()` giải phóng chúng.
- **Lỗi**: lỗi từ OpenCV/line2Dup được báo bằng `line2dup.Error`, là lớp con của
  `RuntimeError`. Sai kiểu dữ liệu gây `TypeError`, sai kích thước gây
  `ValueError`, thiếu file gây `FileNotFoundError`.
- **Đường dẫn file**: nên chỉ dùng ký tự ASCII, vì `cv::FileStorage` trên Windows
  không mở được đường dẫn có dấu tiếng Việt.
