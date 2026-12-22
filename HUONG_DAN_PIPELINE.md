# Hướng dẫn pipeline Pick & Place từ ảnh đến điểm thả

**Tra cứu nhanh** — Mục 1–5 hướng dẫn chạy và xử lý lỗi. Mục 6 giải thích 14 bước theo mã nguồn. Mục 7 thực hành với ảnh có sẵn. Mục 8 hướng dẫn huấn luyện và đánh giá mô hình mới.

Để kiểm tra phần nhận dạng, bắt đầu ở mục 1. Để kiểm tra camera và tọa độ, làm tiếp mục 2–3. Mục 4 mô tả giao tiếp với chương trình robot trong kho mã. Các lệnh thử dưới đây không khởi chạy chuyển động robot.

```mermaid
flowchart TD
    A[Ảnh mẫu qua main.py] --> C[Contour]
    B[Hikrobot qua BasicDemo] --> L[Line2Dup mặc định]
    B --> C
    C --> V[Kiểm tra hình học và bề mặt]
    L --> V
    V -->|Loại| I[INVALID_OBJECT và lý do]
    V -->|Đạt| H[Nắn ảnh, tiền xử lý, HOG và SVM]
    H --> F[Kết quả từng vật và tâm pixel]
    F -->|CLI| J[JSON ngoại tuyến]
    F -->|GUI| T[Lọc theo nhãn và vùng hiệu chuẩn]
    T --> X[Đổi sang mm và chọn một mục tiêu]
    X -->|CHECK| D[Hiển thị trên GUI]
    X -->|Yêu cầu qua named pipe| S[robot_sender.py]
    S <-->|TCP| R[Controller và PITCHS_AUTO]
```

## 1. Chạy thử với ảnh có sẵn

Mở PowerShell tại thư mục dự án. Nếu đã có môi trường hoạt động, bỏ qua bước cài đặt.

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { py -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chạy nhánh Contour với cấu hình vùng làm việc của camera.

```powershell
.\.venv\Scripts\python.exe -B main.py --image Image_20261208034351174.bmp --config hik_workspace.json --headless
```

Đọc `communication` trước để xác nhận chế độ `offline`, sau đó xem `statuses`, `objects[].reason` và `timings_ms`. Thêm `--save-debug .\debug_mau` vào cuối lệnh để lưu ảnh trung gian.

| Kết quả | Cách đọc và bước tiếp theo |
|---|---|
| `NO_OBJECT` | Không có ứng viên. Xem vùng ROI, độ sáng và mask hoặc kết quả khớp mẫu. |
| `INVALID_OBJECT` | Có ứng viên bị loại. Đọc `reason` trước khi chỉnh ngưỡng. |
| `UNKNOWN` | Chưa xác định được lớp. Kiểm tra ảnh mặt vật sau khi nắn, mô hình và mẫu tham chiếu. |
| `X`, `O`, `BLANK` | Đã có nhãn. GUI còn kiểm tra vị trí trước khi chọn vật. `BLANK` là vật có mặt trống. |

**Kết quả đã thử với ảnh trên** — ROI là `[0, 0, 5120, 3840]`. Các ứng viên bị loại do diện tích, chiều dài cạnh hoặc độ phủ hình chữ nhật. Vì vậy `classification_ms` bằng 0. Mục 7.2 dùng thêm một ảnh mặt vật để kiểm tra SVM.

Chạy bộ kiểm thử phần mềm để kiểm tra thêm các nhánh xử lý.

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_pipeline test_characterization
```

## 2. Kiểm tra ảnh trực tiếp từ Hikrobot

1. Kiểm tra MVS SDK và kết nối camera. Chạy `.\run_camera.cmd` để mở thiết bị số 0. Nếu có nhiều camera, chạy `.\.venv\Scripts\python.exe DemoTemplate\BasicDemo.py` rồi chọn thiết bị thủ công.
2. Vào **INSPECTION**, đặt vật trong vùng đo và nhấn **CHECK**. Xem nhãn, tâm và thời gian trong **Inference**. CHECK chỉ cập nhật giao diện. Ảnh mất gói chỉ dùng để xem trước.
3. Nhấn **F8** để lưu ảnh gốc vào `captures`. Khi so sánh với lệnh ở mục 1, chọn **Contour + SVM** trên GUI để dùng cùng phương pháp phát hiện.
4. Với **Line2Dup + SVM**, kiểm tra DLL và mẫu trong [shape_matching](shape_matching/). Nhánh này tìm tư thế trên ảnh xám 800 × 600 rồi đưa vị trí về ảnh gốc. Nhánh Contour tạo mask và tìm đường biên ngoài trong ROI.

Hai nhánh dùng chung [inference.py](inference.py). Khi đổi loại vật, kiểm tra ảnh đã nắn và nhãn trong `datasets/class1` đến `datasets/class3` trước khi huấn luyện bằng [train.py](train.py). Giữ các ảnh cùng phiên ở cùng một tập khi chia dữ liệu. Đánh giá bằng [evaluate.py](evaluate.py) trước khi thay mô hình và tệp nhãn. Xem [hướng dẫn dữ liệu và huấn luyện](CODE_GUIDE.md#3-dữ-liệu-và-huấn-luyện).

## 3. Kiểm tra tọa độ và lựa chọn mục tiêu

[nearest_target](DemoTemplate/inspection.py) thực hiện các bước sau cho mỗi khung hình.

1. Kiểm tra kích thước ảnh gốc **5120 × 3840**. Tâm `(u, v)` tính bằng pixel, trục u hướng sang phải và v hướng xuống.
2. Giữ vật có hình học hợp lệ, nhãn đã ánh xạ và tâm hữu hạn trong đa giác bao các điểm hiệu chuẩn. Nếu có crop, kiểm tra phần bù vị trí về ảnh gốc.
3. [pixel_to_robot](coordinate_transform.py) sửa méo bằng thông số camera rồi áp dụng homography để lấy `(X, Y)` theo mm. Trong các vật còn lại, chọn vật gần điểm `(400, -10)` mm nhất.

| Nhãn | ID gửi qua TCP ở chế độ đồng bộ | Điểm thả trong [PITCHS_AUTO.txt](PITCHS_AUTO.txt) |
|---|---|---|
| X | 1 | END1 |
| O | 2 | END2 |
| BLANK | 3 | END3 |

**Kiểm tra trước khi dùng tọa độ** — GUI đang đọc `Calibration/fit16_20261216/fit16_unvalidated.npz` cho `TOOL_1` và mặt phẳng Z = −164,5 mm. Thay `homography.npy` ở thư mục gốc không đổi cấu hình này. Kiểm tra lúc nạp dùng chính 16 điểm đã khớp. Hãy đối chiếu thêm các điểm độc lập ở giữa và sát biên vùng đo, ghi sai lệch X/Y và so với dung sai của ứng dụng. Kiểm tra lại sau khi đổi camera, ống kính, gá đặt hoặc chiều cao vật.

## 4. Theo dõi một chu trình TCP

**Phạm vi xác minh** — Kho mã có chương trình chuyển động `PITCHS_AUTO.txt` nhưng thiếu mã task nền `KUKA_AUTO_RX.txt` được nhắc trong README. Chưa xác minh phiên làm việc trên controller thật. Trước khi vận hành, đối chiếu task nền quản lý socket 23, biến dùng chung `sRetval`, hệ tọa độ `VOID`, tool, các điểm đã dạy, quỹ đạo và liên động. Chương trình giả định robot ở ORG và đầu hút đang tắt.

Giữ BasicDemo ở **INSPECTION**. [robot_sender.py](robot_sender.py) là cầu nối giữa named pipe `pitch-place-vision` trên PC và TCP. Địa chỉ đích mặc định ở chế độ client là `10.11.132.11:8200`. Dùng `.\.venv\Scripts\python.exe robot_sender.py --help` để xem tùy chọn mà không mở kết nối.

Luồng `--org-sync` có bước xác nhận tương ứng với `SEEN` trong bản PITCHS hiện tại.

```mermaid
sequenceDiagram
    participant R as Controller
    participant P as Sender
    participant G as BasicDemo
    R->>P: READY
    P->>G: Yêu cầu ảnh mới
    G-->>P: JSON kết quả
    alt Có mục tiêu đạt điều kiện
        P->>R: ID,X,Y,Z,Roll;
        R-->>P: I got và SEEN khớp gói tin
        P->>R: OK;
        R-->>P: I got OK;
        R-->>P: DONE sau khi về ORG
    else Không có mục tiêu hoặc trùng
        P->>R: EMPTY;
        R-->>P: I got EMPTY;
    else Dữ liệu lỗi
        P->>R: ERROR;
        Note over P: Dừng phiên
    end
```

Sender kiểm tra X trong [530, 650] mm, Y trong [−415, −225] mm, Z = −164,50 mm và Roll = −3,10°. Đây là cửa sổ thử nghiệm của `--org-sync`. Roll cố định, độc lập với `angle_deg` của vật. Nếu mục tiêu được chọn nằm ngoài cửa sổ, sender báo lỗi ngay. Nếu cùng ID cách lần gửi trước tối đa 2 mm, sender trả `EMPTY;`.

**Phân biệt chế độ** — `--cycles` chờ READY và DONE nhưng bỏ qua bước SEEN/OK. Chạy sender không tham số mặc định gửi một lần dạng `,X,Y,Z,Roll`, thiếu ID và dấu chấm phẩy. Hai chế độ này không thực hiện đủ chuỗi xác nhận trên.

## 5. Khoanh vùng khi gặp lỗi

| Hiện tượng | Kiểm tra đầu tiên |
|---|---|
| GUI thấy vật nhưng CLI loại hết | So sánh detector, cấu hình ROI và ảnh gốc cùng thời điểm. |
| Có nhãn nhưng không có tọa độ | Kiểm tra kích thước ảnh, tâm gốc và đa giác hiệu chuẩn ở mục 3. |
| XY lệch theo vị trí | Đối chiếu offset ROI, sửa méo, hồ sơ hiệu chuẩn và mặt phẳng đo. |
| Có READY nhưng thiếu kết quả | Kiểm tra tab INSPECTION, ảnh mất gói, tên pipe và phản hồi JSON. |
| Thiếu SEEN hoặc DONE | Dừng phiên, đối chiếu log hai phía, trạng thái robot và `sRetval` trước khi gửi lại. |

## 6. Lần theo một ảnh từ lúc đọc đến khi robot trả DONE

Đọc bước 1–3 trước, sau đó chọn **4A** cho Contour hoặc **4B** cho Line2Dup. Hai nhánh gặp nhau ở bước 5. Khi chạy `main.py --image`, kết thúc ở bước 10. Bước 11–14 mô tả yêu cầu tọa độ từ GUI đến controller. Mục 7 có ví dụ chạy được trong PowerShell.

### Bước 1. Nạp cấu hình, mô hình và ảnh tham chiếu

- **Đầu vào** — [hik_workspace.json](hik_workspace.json), `svm_model.yml`, [tệp nhãn](svm_model.yml.labels.json) và thư mục `datasets`.
- **Hàm xử lý** — [main.main()](main.py) → [Settings.load()](config.py) → [Classifier.__init__()](classification.py) → `load_model()` và `load_references()`.
- **Cách làm** — Đọc các trường JSON ghi đè giá trị mặc định của `Settings`. Đối chiếu thứ tự nhãn, ID trong SVM, loại mô hình C-SVC và số chiều HOG. Nếu có `.features.json`, kiểm tra cấu hình đặc trưng và danh sách mẫu. Tính HOG cho các mẫu tham chiếu dùng được, chuẩn hóa từng vector và lưu kèm ID lớp.
- **Đầu ra** — `settings` và `classifier` được tái sử dụng qua nhiều ảnh. CLI tạo `Pipeline(settings, classifier)`. GUI chọn lớp pipeline theo thuật toán.
- **Kiểm tra** — Mỗi lớp cần ít nhất một mẫu tham chiếu dùng được. Với mô hình tự huấn luyện ở đường dẫn khác, truyền cả `--model` và `--reference-dir`. Không đổi thứ tự nhãn để sửa lỗi nhận dạng.

### Bước 2. Lấy ảnh và thống nhất định dạng

| Nguồn | Đầu vào và hàm xử lý | Cách làm và đầu ra |
|---|---|---|
| Tệp ảnh | [main._run_offline()](main.py) → [read_image(path, cv2.IMREAD_COLOR)](preprocessing.py) | Đọc bytes, dùng `cv2.imdecode` để tạo ảnh BGR. Kiểm tra đường dẫn và khả năng giải mã nếu gặp `Cannot decode image`. |
| Camera CLI | [open_camera()](camera.py) → `main._run_camera()` | Mở thiết bị theo backend và chỉ số camera, gọi `read()` lấy từng khung hình. |
| Hikrobot GUI | [Work_thread()](DemoTemplate/CamOperation_class.py) → [CameraWorker.receive_rgb(), run(), read()](DemoTemplate/inspection.py) | Nhận RGB, số gói mất, mốc thời gian và số frame. Khi CHECK, lưu ảnh hoặc có yêu cầu tọa độ, gọi `read(fresh=True)`. Đổi RGB sang BGR, khôi phục vị trí vùng ảnh nếu dùng ROI của camera. |

**Điểm kiểm tra** — Mảng đưa vào `Pipeline.process()` có `dtype=uint8`, `shape=(H, W, 3)` và không rỗng. Với camera hiện tại, NumPy báo `(3840, 5120, 3)` còn kích thước theo thứ tự rộng × cao là `5120 × 3840`. Khi camera mất gói, kiểm tra `lost_packets` trong `CameraWorker.run()` trước khi tìm lỗi ở SVM.

### Bước 3. Tính vùng làm việc ROI

**Đầu vào** — Ảnh BGR và `settings.roi = (x, y, width, height)` theo tỷ lệ ảnh. [Pipeline.process()](inference.py) thực hiện các phép tính sau.

1. Tính biên trái và trên bằng `round(x * W)`, `round(y * H)`.
2. Tính biên phải và dưới bằng `round((x + width) * W)`, `round((y + height) * H)`.
3. Trừ hai cặp biên để lấy chiều rộng và cao. Nếu một chiều dưới 5 px, hàm báo lỗi.
4. Chuyển `frame, roi, debug` vào `self._detect()`. Kiểu pipeline quyết định nhánh 4A hoặc 4B.

**Đầu ra** — ROI pixel `(rx, ry, rw, rh)`. Với cấu hình Hikrobot `[0, 0, 1, 1]`, ảnh mẫu cho `(0, 0, 5120, 3840)`. Nếu bỏ `--config`, cấu hình mặc định chừa 5% mỗi mép ảnh. Đây là một nguyên nhân khiến cùng ảnh cho kết quả khác nhau.

### Bước 4A. Phát hiện vật bằng Contour

**Đầu vào** — Ảnh gốc, ROI pixel, `segmentation_width`, `polarity` và ảnh nền tùy chọn. Làm theo [Pipeline._detect()](inference.py).

1. **Cắt và thu nhỏ.** Cắt `frame[ry:ry+rh, rx:rx+rw]`. Dùng tỷ lệ `min(1, segmentation_width / rw)`. Ảnh mẫu được thu từ 5120 × 3840 xuống 960 × 720 để giảm chi phí tìm biên.
2. **Tách nền.** [binary_mask()](segmentation.py) đổi sang xám và làm mờ Gaussian 5 × 5. Khi có ảnh nền cùng kích thước, lấy trị tuyệt đối của hiệu hai ảnh đã làm mờ rồi áp ngưỡng mặc định 25. Khi không có nền, dùng Otsu. Chế độ `bright` giữ vùng sáng, `dark` đảo mask, `auto` xét trung vị bốn góc để chọn cực tính.
3. **Tìm biên ngoài.** [external_contours()](detection.py) gọi `cv2.findContours` với `RETR_EXTERNAL` để tránh đếm ký hiệu bên trong thành vật riêng. Sắp xếp theo góc trái trên và bỏ biên có diện tích dưới 1 px² trên mask.
4. **Trả điểm về ảnh gốc.** Với điểm `(u', v')` trên mask kích thước `sw × sh`, tính `u = round((u' + 0.5) * rw/sw - 0.5 + rx)`. Tính v tương tự với `rh/sh` và `ry`. Phần 0,5 căn theo tâm pixel.
5. **Định vị.** [locate()](localization.py) dùng `cv2.minAreaRect` để lấy hình chữ nhật xoay, tâm và góc cạnh dài trong khoảng [−90°, 90°). `cv2.boundingRect` cho hộp song song trục ảnh.

**Đầu ra** — Danh sách ứng viên `(contour, rect, center, angle, bbox)` theo ảnh gốc. Mở `mask.png` để kiểm tra vật có thành vùng trắng liền nhau hay bị dính vào nền. Nếu mask đã sai, hãy kiểm tra ánh sáng và cực tính trước khi chỉnh ngưỡng phân loại.

### Bước 4B. Phát hiện vật bằng Line2Dup

**Đầu vào** — Ảnh BGR tỷ lệ 4:3 và bộ khớp hình dạng trong [line_pipeline.py](line_pipeline.py).

1. `LinePipeline.__init__()` tạo hai mẫu chữ nhật `short` 238 × 200 và `long` 288 × 166 trên lưới tìm kiếm. Các mẫu mô tả đường bao ngoài. Khi chạy tách tiến trình, worker đảm nhiệm việc khớp mẫu.
2. `prepare_gray()` đưa ảnh về 800 × 600 và đổi sang xám. Nhánh `compact` giữ vị trí vùng ảnh trên cùng lưới. `_detect()` dùng `cv2.convertScaleAbs(..., alpha=2)` để tăng mức sáng trước khi tìm.
3. `find_poses()` tìm các vị trí khớp với ngưỡng 85 và `pad=64`. Mỗi kết quả chứa tâm, kích thước, góc và tỷ lệ của mẫu. Ngưỡng này dùng cho đường bao, chưa quyết định nhãn X hay O.
4. Với ảnh rộng 5120 px, hệ số đổi về ảnh gốc là `5120 / 800 = 6.4`. Tính `center_x = (pose.x + 0.5) * 6.4 - 0.5`, tương tự cho y. Trừ 16 px lề trên từng kích thước mẫu trước khi nhân `pose.scale` và hệ số ảnh. Đổi góc bằng `(90 - pose.angle) % 180 - 90`.
5. Tạo bốn đỉnh từ hình chữ nhật xoay rồi tính hộp bao. Việc kiểm tra biên ROI diễn ra ở bước 5 sau khi tìm trên toàn lưới.

**Đầu ra** — Cùng cấu trúc ứng viên như 4A. Mask debug ở nhánh này được vẽ từ các hình chữ nhật đã khớp. Nếu không có ứng viên, kiểm tra tỷ lệ ảnh, kích thước đường bao và độ tương phản của cạnh.

### Bước 5. Kiểm tra hình học từng ứng viên

[Pipeline._classify()](inference.py) chuyển `contour, rect, bbox, roi, settings` cho [verify_contour()](verification.py). Hàm trả về lý do đầu tiên không đạt theo thứ tự sau. Ngưỡng lấy từ [Settings](config.py) khi dùng cấu hình Hikrobot hiện có.

| Thứ tự | Điều kiện để đi tiếp | Mã trả về nếu sai |
|---|---|---|
| 1 | Diện tích contour từ 1.000 px² đến 35% diện tích ROI | `contour_area` |
| 2 | Cạnh ngắn ≥ 30 px và cạnh dài ≤ 4.000 px | `side_length` |
| 3 | Cạnh dài / cạnh ngắn ≤ 2 | `aspect_ratio` |
| 4 | Diện tích contour / diện tích hình chữ nhật xoay ≥ 0,84 | `rectangularity` |
| 5 | Bao lồi có diện tích dương và contour chiếm ít nhất 93% bao lồi | `solidity` |
| 6 | Hộp bao cách mỗi biên ROI ít nhất 4 px | `roi_border` |

**Đầu ra** — `None` cho phép nắn ảnh. Nếu có mã lỗi, pipeline tạo `ObjectResult(status="INVALID_OBJECT", geometry_valid=False, ...)` và chuyển sang ứng viên kế tiếp. Ví dụ, một contour 80.000 px² nằm trong hình chữ nhật xoay 100.000 px² có tỷ lệ 0,80. Nếu đã qua ba kiểm tra đầu, nó dừng ở `rectangularity`.

### Bước 6. Nắn mặt vật và kiểm tra chất lượng

**Đầu vào** — Ảnh BGR gốc cùng contour đã qua bước 5. [extract_surface()](inference.py) gọi [rectify()](rectification.py) rồi [verify_surface()](verification.py).

1. Cắt vùng bao quanh contour có thêm tối đa 2 px mỗi mép. Trừ gốc vùng cắt khỏi contour và tô kín mặt nạ của vật.
2. `surface_corners()` thử xấp xỉ contour thành tứ giác lồi. Nếu không được, lấy bốn góc của hình chữ nhật xoay. `order_box_points()` sắp xếp các góc tương ứng với ảnh đích.
3. `cv2.getPerspectiveTransform` tính phép biến đổi. `cv2.warpPerspective` nắn cả màu và mặt nạ lên cùng lưới 400 × 400. Ghép mặt nạ vào kênh alpha.
4. Chọn pixel có alpha ≥ 128. Yêu cầu vùng này phủ ít nhất 85% ảnh và có độ sáng xám trung bình trong [15, 250].

**Đầu ra** — Ảnh BGRA `(400, 400, 4)` và lý do `None` nếu đạt. `rectification_failed` là lỗi nắn ảnh. `surface_coverage` và `surface_exposure` chỉ ra lỗi độ phủ hoặc độ sáng. Với hai lỗi sau, ảnh `surface_i.png` vẫn có thể được lưu để xem vùng bị mất. Tọa độ tâm để gắp vẫn lấy từ ảnh gốc.

### Bước 7. Chuẩn hóa ảnh mặt vật

- **Đầu vào** — Ảnh đã nắn và đạt kiểm tra bề mặt.
- **Cách làm** — [preprocess()](preprocessing.py) chuyển ảnh sang xám, nhân với alpha đã chuẩn hóa để đưa vùng ngoài vật về đen. Với ảnh 16 bit, lấy 8 bit cao. Thu về 64 × 64 bằng `INTER_AREA`.
- **Đầu ra** — Mảng xám `uint8` kích thước `(64, 64)`. Mở `preprocessed_i.png` để kiểm tra nét X/O còn rõ hay bị cắt. Giữ cùng cách xử lý khi huấn luyện và suy luận.

### Bước 8. Trích xuất đặc trưng HOG

**Đầu vào** — Ảnh xám 64 × 64. [compute_hog()](feature_extraction.py) dùng `cv2.HOGDescriptor` để mô tả hướng thay đổi độ sáng.

1. Chia ảnh thành ô 8 × 8 px, mỗi ô thống kê 9 hướng gradient.
2. Ghép 2 × 2 ô thành một khối 16 × 16 px. Dịch khối 8 px mỗi lần, được 7 vị trí trên mỗi trục.
3. Gọi `HOG.compute(...).ravel()` để trải đặc trưng thành vector.

**Đầu ra** — `7 × 7 × 4 × 9 = 1.764` giá trị. Kiểm tra `hog.shape == (1764,)`. Thay kích thước ảnh, ô hoặc khối có thể làm mô hình hiện tại không còn tương thích.

### Bước 9. Đối chiếu mẫu tham chiếu và phân lớp SVM

**Đầu vào** — Vector HOG, ma trận tham chiếu và SVM đã nạp. [Classifier.classify()](classification.py) kiểm tra theo thứ tự sau.

| Thao tác | Nếu không đạt |
|---|---|
| Tính chuẩn vector, yêu cầu hữu hạn và khác 0 | `missing_reference_or_feature` |
| Chuẩn hóa vector, tính cosine với từng mẫu. Với mỗi lớp lấy `clip(1 - cosine_lớn_nhất, 0, 1)`. Khoảng cách tốt nhất phải ≤ 0,25 | `feature_distance` |
| Lấy khoảng cách lớp thứ hai trừ khoảng cách lớp tốt nhất. Chênh lệch phải ≥ 0,025 | `ambiguous_reference` |
| Gọi `model.predict(hog.reshape(1, -1))`. ID dự đoán phải trùng lớp tham chiếu gần nhất | `svm_reference_disagreement` |

**Đầu ra** — Bộ `(status, reason, distance)`. Một kiểm tra thất bại cho `UNKNOWN` dù `geometry_valid=True`. Khi đạt, tra `labels[predicted_id]` rồi `CLASS_MAP`. Với tệp nhãn hiện tại, ID SVM 0/1/2 lần lượt là X/O/BLANK. ID robot tương ứng là 1/2/3. Khoảng cách càng nhỏ thì đặc trưng càng gần mẫu, không thể đọc thành phần trăm xác suất.

### Bước 10. Tổng hợp và lưu kết quả

**Đầu vào** — Kết quả của tất cả ứng viên, kể cả ứng viên bị loại. [Pipeline._classify()](inference.py) trả về `(FrameResult, DebugImages hoặc None)`.

- `FrameResult.objects[i]` chứa `status`, `geometry_valid`, `center`, `angle_deg`, `bbox`, `reason`, `feature_distance` và `rotated_box`. `statuses` gộp các trạng thái trùng nhau. Dùng `len(objects)` để đếm ứng viên.
- `timings_ms` tách thời gian chuẩn bị ảnh, phát hiện kèm kiểm tra và phân loại. `classification_ms` tính cả tiền xử lý, HOG và đối chiếu mẫu. Giá trị 0 khi mọi ứng viên bị loại trước bước 7.
- CLI gọi [main._report()](main.py) và [draw(), save_debug()](visualization.py). GUI gọi [CameraWorker.inspect_frame() và display_result()](DemoTemplate/inspection.py) để lọc nhãn hợp lệ, sắp trái sang phải và phát kết quả cho yêu cầu đang chờ trước khi vẽ. Khi điều tra lỗi, xem `result.objects` ngay sau `pipeline.process(frame)` để thấy cả lý do bị loại.

### Bước 11. Đổi tọa độ và chọn một vật

**Đầu vào** — Danh sách vật đã nhận dạng và kích thước ảnh gốc. [nearest_target()](DemoTemplate/inspection.py) duyệt từng vật đạt điều kiện ở mục 3.

1. Kiểm tra `cv2.pointPolygonTest(CALIBRATION_HULL, uv, True)` trên **pixel gốc**. Hàm `pixel_to_robot()` tự nó không kiểm tra vùng này.
2. [pixel_to_robot(u, v)](coordinate_transform.py) dùng `cv2.undistortPoints(..., K, DIST, P=K)` để sửa méo mà vẫn giữ đơn vị pixel. Tiếp theo, `cv2.perspectiveTransform` dùng `H_UNDISTORTED` để đổi điểm đã sửa sang XY mm trên mặt phẳng hiệu chuẩn.
3. Tính khoảng cách `hypot(X - 400, Y + 10)` theo mm. Chọn bộ có khoảng cách nhỏ nhất. Vật ở đầu danh sách hiển thị có thể khác vật được chọn.

**Đầu ra** — `(distance_mm, id, x, y, (u, v))` hoặc `None`. Để tìm lỗi, ghi lần lượt tâm gốc, điểm sau sửa méo, XY và khoảng cách. Cửa sổ XY của sender được kiểm tra sau khi chọn vật. Nếu vật gần nhất vượt cửa sổ, sender không tự chuyển sang vật thứ hai.

### Bước 12. Trả kết quả từ GUI qua named pipe

**Đầu vào** — Trong chế độ `--org-sync`, sau khi nhận READY, [robot_sender.request_coordinates()](robot_sender.py) kết nối bằng `QLocalSocket`. Yêu cầu này kích hoạt việc lấy ảnh mới từ bước 2.

1. Phía [GUI](DemoTemplate/inspection.py) gắn mã phiên `token` cho yêu cầu. `CameraWorker.inspect_frame()` phát `detected` kèm token, danh sách vật và kích thước ảnh.
2. `publish_coordinates()` đối chiếu token. `coordinate_reply()` kiểm tra trang INSPECTION, worker, kích thước ảnh và gọi `nearest_target()`.
3. GUI trả một dòng JSON kết thúc bằng LF. Sender đợi kết nối tối đa 1 giây và đợi dữ liệu trong khoảng 10 giây sau khi kết nối.

**Đầu ra** — `ok` kèm ID, XY, Z và thông tin phiên khi có mục tiêu. `empty` khi không có mục tiêu hợp lệ. `error` khi trạng thái GUI hoặc dữ liệu không phù hợp. Nếu GUI có ảnh nhưng sender hết thời gian, đối chiếu token và số frame ở hai phía.

### Bước 13. Đóng gói và xác nhận TCP

**Đầu vào** — JSON đã giải mã. Xem [pack_reply(), run_org_sync(), send_target(), confirm_receipts()](robot_sender.py) và sơ đồ mục 4.

1. `pack_reply()` kiểm tra ID nguyên thuộc 1–3 và tọa độ hữu hạn. Định dạng tọa độ và Roll với hai chữ số thập phân. Bảng sau minh họa phép chuyển đổi cục bộ, đã lược trường thời gian.

   | Dữ liệu GUI | Gói ASCII |
   |---|---|
   | `{"status":"ok","id":2,"x":580,"y":-300,"z":-164.5}` | `2,580.00,-300.00,-164.50,-3.10;` |
   | `{"status":"empty"}` | `EMPTY;` |
   | `{"status":"error"}` | `ERROR;` |

2. `run_org_sync()` kiểm tra cửa sổ, Z, Roll và mục tiêu lặp như mục 4. `send_target()` gửi gói đã kiểm tra. Với `EMPTY;`, đợi phản hồi `I got EMPTY;`. Với `ERROR;`, dừng phiên.
3. Với gói mục tiêu, `confirm_receipts()` yêu cầu cả `I got <gói>` và `SEEN <gói>` khớp nguyên văn, theo bất kỳ thứ tự nào. Sau đó gửi `OK;` và đợi `I got OK;`.

**Đầu ra** — Sender chuyển sang chờ `DONE`. Nếu thiếu xác nhận, đối chiếu log hai phía và trạng thái robot trước khi xem xét gửi lại. Việc ghi thành công lên socket chưa chứng minh controller đã thực hiện chuyển động.

### Bước 14. Đọc chương trình chuyển động và kết thúc chu trình

**Đầu vào** — [PITCHS_AUTO.txt](PITCHS_AUTO.txt) đọc chuỗi từ `sRetval`. Đây là cách lần theo mã hiện có khi rà soát chương trình, chưa phải quy trình vận hành đã nghiệm thu.

1. Sau READY, chương trình chốt dữ liệu vào `data`. Với `EMPTY;`, nó xóa biến nhận và chờ 600 ms. Với mục tiêu, `UTL_splitString` tách 5 trường. Chương trình kiểm tra ID và chuỗi Z, Roll rồi gửi `SEEN`.
2. Sau `OK;`, chương trình chép X/Y vào `arPos[1]`, chọn END theo ID và gọi `process(1, END1/END2/END3)` tương ứng.
3. Trong `process(m, point_end)`, kiểm tra XY, điểm thả, trạng thái gói và chiều cao `ORG{3}`. Chuỗi điểm trong mã là `pick_up → pick_down → pick_up → end_up → end_down → end_up → ORG`. Mỗi lệnh `Moves` có `WaitForMotion`.
4. Sau khi về ORG, chương trình chỉ phát `DONE` khi `cycleOK = 1` và trạng thái `sRetval` phù hợp. Sender khi đó mới chờ READY tiếp theo.

**Điểm cần xác minh trên thiết bị** — Ba giá trị Z trong mã có vai trò khác nhau.

| Vị trí trong mã | Z (mm) | Vai trò |
|---|---:|---|
| `TOP_Z_MM` và trường Z của gói | −164,50 | Mặt phẳng dùng để ánh xạ XY và giá trị kiểm tra giao thức |
| `pick_down{3}` | −154,50 | Giá trị được gán riêng khi tạo điểm hạ xuống vật |
| `expectedDrop{3}` | −160,00 | Giá trị đối chiếu với Z của điểm END đã dạy |

Đoạn `process()` chờ 5 giây ở `pick_down`. Trong đoạn này chưa thấy lệnh bật/tắt hút hoặc kiểm tra cảm biến giữ vật. Vì vậy, `DONE` chỉ cho biết chương trình đã hoàn tất nhánh chuyển động theo điều kiện trong mã. Cần xác minh riêng việc lấy và thả vật.

## 7. Thực hành kiểm tra từng bước trên PC

### 7.1. Xuất ảnh trung gian và tìm bước dừng

Chạy từ thư mục dự án. Mỗi lần chạy tạo một thư mục con theo thời gian. Các lệnh sau đọc báo cáo mới nhất và hiển thị lý do của từng ứng viên.

```powershell
.\.venv\Scripts\python.exe -B main.py --image Image_20261208034351174.bmp --config hik_workspace.json --headless --save-debug .\debug_mau
$run = Get-ChildItem .\debug_mau -Directory | Sort-Object Name -Descending | Select-Object -First 1
$report = Get-Content -LiteralPath (Join-Path $run.FullName 'prediction.json') -Raw | ConvertFrom-Json
$report.objects | Select-Object status, reason, center, feature_distance
$report.timings_ms
```

Đọc kết quả do [save_debug()](visualization.py) ghi theo thứ tự sau.

| Tệp | Câu hỏi cần trả lời |
|---|---|
| `original.png` và `mask.png` | Vùng trắng trên mask có trùng với vật trên ảnh gốc sau khi tính tỷ lệ không? |
| `prediction.json` | Ứng viên thứ i dừng ở mã lỗi nào? Chỉ số i bắt đầu từ 0. |
| `surface_i.png` | Bốn cạnh có được nắn đúng và vùng alpha có bao phủ mặt vật không? |
| `preprocessed_i.png` | Ký hiệu còn nhìn rõ ở 64 × 64 không? |
| `valid_contours.png` và `result.png` | Hình vẽ trên ảnh gốc có khớp vị trí và nhãn trong báo cáo không? |

Với ảnh BMP mẫu, lần chạy kiểm tra cho **13 ứng viên** gồm 8 lỗi `contour_area`, 4 lỗi `rectangularity` và 1 lỗi `side_length`. Tất cả dừng ở bước 5. Việc thiếu các tệp `surface_i.png` và `preprocessed_i.png` trong trường hợp này là đúng với luồng xử lý.

### 7.2. Gọi trực tiếp các hàm Python

Dán cả khối sau vào PowerShell. Phần đầu chạy ảnh toàn khung. Phần sau dùng riêng một mặt vật đã nắn để kiểm tra bước 7–9 ngay cả khi ảnh toàn khung không có ứng viên đạt.

```powershell
@'
from pathlib import Path
import cv2
from config import Settings, DEFAULT_MODEL
from classification import Classifier
from preprocessing import read_image, preprocess
from feature_extraction import compute_hog
from inference import Pipeline

cfg = Settings.load(Path("hik_workspace.json"))
clf = Classifier(DEFAULT_MODEL, cfg)
frame = read_image(Path("Image_20261208034351174.bmp"), cv2.IMREAD_COLOR)
result, dbg = Pipeline(cfg, clf).process(frame, debug=True)
print(frame.shape, result.roi, dbg.mask.shape)
for i, obj in enumerate(result.objects):
    print(i, obj.status, obj.reason, i in dbg.surfaces, i in dbg.preprocessed)

surface = read_image(Path("datasets/class1/Image_20261208044357760_surface.png"))
gray = preprocess(surface)
hog = compute_hog(gray)
print(surface.shape, gray.shape, hog.shape, clf.classify(hog))
'@ | .\.venv\Scripts\python.exe -B -
```

**Cách đối chiếu** — Dòng đầu cho `(3840, 5120, 3) (0, 0, 5120, 3840) (720, 960)`. Hai cột Boolean sau mỗi mã lỗi cho biết có ảnh sau bước 6 và bước 7 hay chưa. Dòng cuối cho `(400, 400, 4) (64, 64) (1764,)` và nhãn `X` với lý do `None`, khoảng cách gần 0. Mẫu lấy từ chính bộ tham chiếu nên kết quả này chỉ kiểm tra đường xử lý đặc trưng. Muốn đo độ chính xác, dùng ảnh độc lập ở mục 8.

## 8. Huấn luyện và đánh giá khi thay dữ liệu

Đây là quy trình chuẩn bị mô hình trước khi chạy bước 1. Không thực hiện lại cho từng khung hình.

| Bước | Đầu vào | Hàm và cách làm | Đầu ra |
|---|---|---|---|
| 1. Chuẩn bị mẫu | Ảnh chứa vật đã biết nhãn | Dùng [segment.py](segment.py) để tách mặt vật. Kiểm tra ảnh đã nắn bằng mắt, loại ảnh cắt sai và xếp PNG theo nhãn | `datasets/class1` cho X, `class2` cho O, `class3` cho BLANK |
| 2. Chia tập | Các PNG và thông tin phiên chụp | [plan_split(), group_sessions(), choose_validation()](train.py) nhóm ảnh theo phiên, tránh chia ảnh trùng sang hai tập. Kiểm tra số mẫu train và validation từng lớp | JSON chứa đường dẫn, nhãn, phiên, mã băm và tập được gán |
| 3. Huấn luyện | Kết quả chia tập | [train()](train.py) dùng `extract_image_features()` giống bước 7–8, huấn luyện SVM tuyến tính C-SVC. `--augment` bổ sung ảnh xoay cho tập train | Mô hình `.yml`, thứ tự nhãn `.labels.json` và thông tin đặc trưng, mẫu tham chiếu `.features.json` |
| 4. Đánh giá | Ảnh toàn khung độc lập theo lớp và ảnh âm tính | [evaluate()](evaluate.py) kiểm tra trùng dữ liệu phát triển rồi gọi `Pipeline.process()` trên từng ảnh | `per_group` tổng hợp số đúng và tổng số ảnh, `frames` lưu chi tiết |

Ví dụ dưới đây tạo thư mục mới cho mỗi lần thử. Lệnh `train` tự tính lại cách chia và ghi `--output`. Giữ nguyên dữ liệu và tham số chia tập giữa hai lệnh để đối chiếu kết quả.

```powershell
$dir = (New-Item -ItemType Directory -Path ("thu_svm_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))).FullName
$py = '.\.venv\Scripts\python.exe'
& $py -B train.py split .\datasets --output "$dir\split_preview.json"
# Xem số lượng từng lớp trước khi chạy dòng huấn luyện.
& $py -B train.py train .\datasets --output "$dir\split_train.json" --model "$dir\svm.yml"
```

Khi đã có bộ ảnh kiểm thử riêng, thay `.\test_frames` bằng thư mục chứa các thư mục con `class1`, `class2`, `class3` và `negative`. Chạy trong cùng phiên PowerShell.

```powershell
& $py -B evaluate.py .\test_frames --model "$dir\svm.yml" --reference-dir .\datasets --config hik_workspace.json --output "$dir\evaluation.json"
```

Một ảnh lớp dương được tính đúng khi danh sách nhãn được chấp nhận chỉ có đúng một nhãn mong đợi. Ảnh âm tính đạt khi không có nhãn được chấp nhận. Script này dùng nhánh **Contour**. Kiểm tra riêng nhánh Line2Dup trên GUI nếu đó là chế độ triển khai.
