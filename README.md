# Computer vision cho KUKA SCARA Pick and Place

Pipeline xử lý từng contour trong vùng làm việc. Chỉ contour vượt qua kiểm tra hình học và bề mặt mới đi vào preprocessing và HOG. SVM được nạp một lần khi khởi động. Kết quả trả về theo pixel camera, gồm tâm, góc và bounding box. Calibration và giao tiếp robot có thể tiêu thụ kết quả qua API bên dưới. Project chưa chuyển đổi sang tọa độ robot hoặc gửi lệnh chuyển động.

## Chạy thử

### Mỗi chu trình lấy một ảnh mới

Hai task dùng chung biến dự án `sRetval` (string rỗng) và `done` (boolean false).
`KUKA_AUTO_RX.txt` là task nền duy nhất nhận TCP 8200. `PITCHS_AUTO.txt`
là chương trình chuyển động, giả định robot đang ở ORG, đầu hút tắt.
Không chạy cùng task cũ. Chưa biên dịch hay xác minh trên controller thật.
Phải kiểm tra liên động, quỹ đạo và các điểm đã teach trước vận hành.

PC dùng BasicDemo và `python robot_sender.py --cycles --host 10.11.132.11 --port 8200`.
Task nền chờ kết nối và tín hiệu khởi đầu từ PITCHS. Mỗi READY gọi tự động
một lần detect ảnh mới. Sau WaitForMotion tại ORG, PITCHS xóa sRetval rồi
đặt done. Task nền trả done về false và gửi DONE trước READY tiếp theo.
EMPTY chờ 500 ms và thử ảnh mới. ERROR hoặc lỗi đồng bộ dừng phiên.
Sender bỏ qua cùng ID trong bán kính 2 mm so với lần gửi cuối tới khi
không thấy vật hoặc chọn mục tiêu khác. Đây không phải theo dõi từng vật.
Sau lỗi cần dừng và kiểm tra trạng thái hai task trước khi khởi tạo lại.

### GUI DemoTemplate cho camera Hikrobot

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe DemoTemplate\BasicDemo.py --camera 0
```

GUI tự mở camera Hikrobot ở chế độ chụp liên tục. Nhấn **CHECK** để phân loại
khung hình mới và xem lớp, tọa độ tâm và thời gian xử lý trong tab **Inference**.
Dùng **Turn off** và **Turn on** trong tab **Camera** để ngắt và mở lại camera.

`BasicDemo.py` giữ camera và chia sẻ tọa độ qua named pipe trên cùng máy.
Bỏ `--camera 0` để chọn và mở thiết bị thủ công. Chọn **Hikrobot** để dùng
Contour + SVM hoặc Line2Dup + SVM. Nhấn **F8** để lưu ảnh đầy đủ vào
`captures`. Tab **CALIBRATION** dùng chung camera. Ảnh mất gói chỉ dùng
để xem trước, không dùng để đo hoặc gửi tọa độ.
Giữ GUI ở tab **INSPECTION**. Robot làm TCP server tại `10.11.132.11:8200`;
mở terminal thứ hai trên PC và chạy:

```powershell
.\.venv\Scripts\python.exe robot_sender.py --push-xy
```

PC gửi một lần theo dạng `,X,Y,Z,Roll` (dấu phẩy đầu chuỗi, không ID,
không dấu chấm phẩy hay xuống dòng), in phản hồi rồi ngắt kết nối.
X, Y, Z lấy từ BasicDemo với ba chữ số thập phân. Roll mặc định là
`-3.1` độ. Dùng `--roll 0` nếu cần góc 0. Tùy chọn `--message` gửi nguyên
chuỗi nhập vào và bỏ qua camera, chỉ dùng với server thử nghiệm.
Mặc định đích là `10.11.132.11:8200`; đổi bằng `--host` và `--port`.
Với `--no-push-xy`, PC chờ robot gửi `READY` rồi trả `ID, X, Y, Z, Roll;`.
Không cần nhấn CHECK. Nếu không có vật hoặc GUI không phản hồi, sender không
gửi chuyển động. Nhấn Ctrl+C để dừng sender mà vẫn giữ GUI chạy.

Các chương trình KUKA mẫu cũ chủ động kết nối tới PC. Để dùng chiều kết nối đó,
chạy sender với `--listen --host 10.11.132.21 --port 5002`.

Các lệnh PowerShell dưới đây dùng môi trường `.venv` của project. Nếu dùng môi trường Python khác, cài các gói từ `requirements.txt`.

```powershell
.\.venv\Scripts\python.exe main.py --image 'D:\path\frame.bmp' --headless --save-debug debug
.\.venv\Scripts\python.exe main.py --camera 0 --config workspace.json --debug --save-debug debug
.\.venv\Scripts\python.exe main.py --backend hikrobot --camera 0 --config workspace.json --debug
```

Tạo `workspace.json` theo ví dụ dưới đây trước khi dùng tùy chọn `--config`. Khi bỏ tùy chọn này, chương trình dùng giá trị trong `config.py`. Hikrobot cần MVS Runtime phù hợp kiến trúc Python và camera GigE hoặc USB. Backend tìm bindings dưới `MVCAM_COMMON_RUNENV/Samples/Python/MvImport`. Nếu dùng thư mục khác, truyền `--sdk-path 'C:\path\MvImport'`. Camera chạy ở chế độ acquisition liên tục. Với webcam hoặc Hikrobot, `--headless --frames 20` xuất một JSON mỗi frame.

`--debug` mở các cửa sổ ảnh gốc, mask ROI, contour hợp lệ, ảnh mặt nắp đã hiệu chỉnh, ảnh xám 64×64 trước HOG và ảnh kết quả. Khi chạy camera có cửa sổ, nhấn **S** với `--save-debug` để lưu ảnh hiện tại và `prediction.json`. **Q** hoặc **Esc** để thoát. Ảnh tĩnh và camera headless lưu kết quả ngay nếu truyền `--save-debug`. Chỉ số file `surface_N` và `preprocessed_N` trùng chỉ số ứng viên trong mảng `objects`.

## Cấu hình tại cell

```json
{
  "roi": [0.05, 0.05, 0.90, 0.90],
  "segmentation_width": 960,
  "polarity": "auto",
  "background_image": null,
  "background_difference": 25,
  "min_area": 1000,
  "max_area_fraction": 0.35,
  "min_side": 30,
  "max_side": 4000,
  "max_aspect_ratio": 2.0,
  "min_rectangularity": 0.84,
  "min_solidity": 0.93,
  "border_margin": 4,
  "min_surface_coverage": 0.85,
  "min_surface_mean": 15,
  "max_surface_mean": 250,
  "max_feature_distance": 0.25,
  "min_class_gap": 0.025
}
```

| Thông số | Cách hiệu chỉnh |
| --- | --- |
| `roi`, `border_margin` | ROI là `[x, y, width, height]` chuẩn hóa. Thu hẹp vào mặt bàn gắp rồi kiểm tra các vị trí sát mép. Margin tính theo pixel ảnh gốc. |
| `polarity`, `background_image`, `background_difference` | Otsu hỗ trợ tự chọn cực tính, vật sáng hoặc vật tối. Với camera cố định có thể dùng ảnh bàn trống cùng độ phân giải, vị trí và phơi sáng để lấy sai khác. Đường dẫn tương đối theo vị trí file config. |
| `segmentation_width` | Giảm chiều rộng xử lý mask để giảm tải CPU. Hình học được quy đổi về ảnh gốc trước khi lọc và warp. Vật quá nhỏ trong ảnh đã giảm kích thước có thể mất contour. |
| `min_area`, `max_area_fraction`, `min_side`, `max_side` | Đo từ ảnh ở độ cao camera vận hành. Diện tích tối thiểu tính bằng pixel², kích thước cạnh tính bằng pixel, diện tích tối đa tính theo tỷ lệ ROI. |
| `max_aspect_ratio`, `min_rectangularity`, `min_solidity` | Lần lượt là cạnh dài/cạnh ngắn, diện tích contour/diện tích hình chữ nhật xoay và diện tích contour/diện tích bao lồi. Ba mẫu có hình học khác nhau. Mức 2.0 giữ được nắp trơn hình chữ nhật trong ảnh phát triển. |
| `min_surface_coverage`, `min_surface_mean`, `max_surface_mean` | Lọc phần mặt nắp thiếu vùng hữu hiệu hoặc phơi sáng bất thường. Nắp trơn có thể ít họa tiết, nên mức độ tương phản tối thiểu không phải điều kiện bắt buộc. |
| `max_feature_distance`, `min_class_gap` | Chỉnh bằng mẫu dương và âm ở cell. Giảm khoảng cách tối đa hoặc tăng khoảng cách tối thiểu giữa hai lớp gần nhất để từ chối chặt hơn. |

## Trạng thái và tích hợp

```python
from classification import Classifier
from config import DEFAULT_MODEL, Settings
from inference import Pipeline

settings = Settings()
pipeline = Pipeline(settings, Classifier(DEFAULT_MODEL, settings))
result, debug = pipeline.process(frame_bgr)
pick_candidates = [obj for obj in result.objects if obj.status in {"X", "O", "BLANK"}]
```

- `NO_OBJECT` biểu thị không có contour ứng viên trong ROI sau khi bỏ nhiễu dưới một pixel ở mask. `objects` rỗng.
- `INVALID_OBJECT` biểu thị ứng viên không qua hình học hoặc bề mặt. Trường `reason` chỉ ra cổng bị loại.
- `UNKNOWN` biểu thị hình học và bề mặt hợp lệ nhưng không đạt cổng đặc trưng hoặc SVM không đồng ý với lớp tham chiếu. Khoảng cách đặc trưng là khoảng cách cosine tới mẫu gần nhất, không phải xác suất.
- `X`, `O`, `BLANK` là lớp được chấp nhận. Ánh xạ folder lần lượt là `class1`, `class2`, `class3`. Các lớp được đọc theo thứ tự ID trong sidecar của model.

`bbox` là `(x, y, width, height)`, gốc trên trái ảnh gốc. Góc cạnh dài tăng theo chiều kim đồng hồ, chuẩn hóa về `[-90°, 90°)`. Với vật gần vuông, cạnh dài có thể đổi do nhiễu và góc có thể nhảy xấp xỉ 90°. Góc này mô tả hình học trong ảnh. Các contour dính nhau hoặc bị che khuất có thể bị loại như một ứng viên.

## Dataset và đánh giá

Code cũ chọn contour lớn nhất toàn frame và gọi SVM ba lớp cho mọi contour khác rỗng. Cấu hình HOG cũ tương thích với model 1.764 chiều. Profile giữ ảnh xám, alpha ghép nền đen, resize 64×64, crop margin bằng 0, không CLAHE, block 16×16, stride/cell 8×8, 9 bins.

Code cũ chia ngẫu nhiên từng ảnh trong cùng lớp, rồi gọi phần giữ lại là test. Nhiều frame cùng phiên và cùng một mẫu vật có thể nằm ở hai phía. Điều này làm 100% kém đại diện cho camera mới và vật mẫu mới. `dataset_split.json` dùng timestamp và khoảng ngắt trên 120 giây. Ba nhóm có 33, 1 và 375 ảnh, nên lựa chọn giữ nguyên nhóm và đủ ba lớp cho cả hai tập thu được 375 train / 34 validation. Không có ảnh trùng byte giữa hai tập. Nếu có nhật ký chuẩn, truyền `--sessions sessions.json`, với nội dung ánh xạ đường dẫn như `"class1/ten_anh.png"` sang ID phiên.

```powershell
.\.venv\Scripts\python.exe train.py split
.\.venv\Scripts\python.exe -m unittest -v test_pipeline
.\.venv\Scripts\python.exe evaluate.py 'D:\path\independent_test' --config workspace.json --output evaluation.json
```

`evaluate.py` nhận ảnh camera **toàn khung** trong các thư mục `class1`, `class2`, `class3` (mỗi ảnh có một vật thật cần gắp) và `negative` (không có vật cần gắp). Trình đánh giá từ chối ảnh trùng byte hoặc cùng timestamp chụp với ảnh phát triển đã biết. Thu test ở phiên riêng, thêm bàn trống, người, tay, vật lạ và vật giống nắp về hình dáng. Trường hợp nhiều vật có thể kiểm tra bằng JSON từ `main.py --image` và so với vị trí/lớp kỳ vọng.

Model hiện tại dùng ảnh rectified phát triển làm mẫu tham chiếu cho cổng từ chối. Vì các ảnh này từng phục vụ quá trình phát triển, kết quả trên chúng là kiểm tra tương thích. Model mới có thể được tạo riêng khi có quyết định train lại, bằng `train.py train --model models/new.yml --augment`. Xoay 90°, 180°, 270° chỉ được thêm vào tập train. Validation khi train báo cáo accuracy SVM đóng và ma trận nhầm lẫn. Để chạy model mới, truyền `--model models/new.yml --reference-dir datasets`. Sidecar của model mới giới hạn mẫu tham chiếu vào ảnh train. Nếu thiếu mẫu tham chiếu của một lớp, classifier trả `UNKNOWN`.
## Windows PowerShell

Use the existing environment with `$py = ".\.venv\Scripts\python.exe"`. On Ubuntu,
use the existing virtual environment's Python in place of `$py`.
The Python dependencies remain in requirements.txt. Hikrobot also requires its
native MVS runtime and the Python binding directory containing
`MvCameraControl_class.py`. Commands run from the project directory.

| Task | PowerShell command |
| --- | --- |
| Default offline preview | `& $py main.py` |
| Offline JSON | `& $py main.py --image 1.bmp --headless` |
| Offline folder | `& $py main.py --image-dir .\test_frames` |
| Hikrobot acquisition only | `& $py main.py --camera 0 --backend hikrobot --sdk-path ".\MvImport" --camera-only` |
| Hikrobot Vision | `& $py main.py --camera 0 --backend hikrobot --sdk-path ".\MvImport" --debug --save-debug captures` |
| Webcam Vision | `& $py main.py --camera 0` |
| Calibration test | `& $py main.py --calibration calibration.json --calibration-test` |
| Offline dry run | `& $py main.py --image 1.bmp --calibration calibration.json --dry-run --headless` |
| TCP loopback regression | `& $py -m unittest -v test_integration.TcpMockTest` |
| All tests | `& $py -m unittest discover -v` |
| Benchmark one loaded image | `& $py main.py --image 1.bmp --benchmark 100` |

With no switches, main.py opens the workspace sample 1.bmp. Camera preview has
no model dependency in camera-only mode. In live Vision, press S to save a
debug snapshot and Q or Esc to exit. Headless camera snapshots require a
bounded frame count. Directory mode runs headless. Benchmark excludes image
decoding, visualization and TCP and reports milliseconds with sample count,
mean, P95, P99 and maximum. Camera acquisition timing includes acquisition and
conversion, and cannot establish exposure timestamp or frame queue age.

### Planar calibration JSON

Create calibration.json using actual measurements. The new loader consumes
ordered paired points and can optionally load the matrix from a separate
NumPy file. The GUI and camera_display.py use the TOOL_1 profile in
`Calibration/fit16_20261216/fit16_unvalidated.npz`. Both modes undistort
raw 5120 × 3840 centers with P=K before applying the 16-point homography.
Z is already the top plane at -164.5 mm. The four independent measurements
are absent from this file. Running coordinate_transform.py reports fit errors
and leaves the legacy homography.npy unchanged. The machine context
is unspecified, so main.py requires independent metadata.

| JSON field | Meaning |
| --- | --- |
| resolution | Width, height in original frame pixels at calibration |
| robot_frame, tool | Actual robot coordinate frame and tool identifiers |
| plane | table or box_top_50mm |
| plane_z_mm | Measured Z of that plane in the named frame |
| pixels | Four [u, v] corners in perimeter order followed by optional interior points |
| robot_xy_mm | All corresponding [X, Y] pairs in millimeters, same order |
| max_error_mm | Allowed observed Euclidean error based on pick tolerance |
| validation | Independent measurements, each with pixel and robot_xy_mm fields |
| matrix_file | Optional path to a matching floating-point .npy matrix, relative to the JSON |

Calibration test summarizes signed X/Y error, Euclidean error, mean, RMSE and
maximum. Exit status 1 indicates that the measured error exceeds tolerance.
Use multiple independent points across the usable polygon. Match camera
installation, sensor crop and lens to the calibration session. Resolution by
itself cannot establish that those have been preserved.

Dry run checks resolution, pixel bounds, independent error and the 50 mm
top plane. It outputs candidate XY and measured plane Z for accepted vision
objects. Those values do not encode a motion pose, commanded Z, robot R,
vacuum sequencing or a destination. Table-plane mapping can be evaluated by
calibration test. Mapping top-of-box pixels through a table-plane homography
requires measured camera geometry or a new top-plane calibration.

### Integration limits

Vision holds one SVM and HOG configuration per application. Custom models
require --reference-dir and a labels sidecar. Legacy default references come
from datasets and must be excluded from independent evaluation. Existing
segmentation and threshold configuration requires labeled full-frame images
to tune and verify across lighting, object rotation and position.
The TCP CLI retains the existing line commands. The loopback regression tests
do not certify the controller protocol or latency. Motion XML, state handling,
verified pick-pose geometry and class-to-bin mapping remain project inputs.
