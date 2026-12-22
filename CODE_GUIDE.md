# Hướng dẫn tiếp nhận Vision Pick & Place

Đọc `main.py` trước để hiểu đường ảnh offline. Khi cần lần theo một yêu cầu từ robot, bắt đầu ở `robot_sender.py` và `DemoTemplate/inspection.py`. Hai luồng dùng chung phần phân loại nhưng khác detector và cách hiệu chuẩn. CLI không gửi tọa độ.

## 1. Lần theo một frame

```mermaid
flowchart TD
  CLI[main.py] -->|ảnh hoặc camera.py| C[Pipeline._detect]
  H[BasicDemo.py] --> SDK[CameraOperation.Work_thread]
  SDK -->|RGB và metadata| W[CameraWorker.read]
  W -->|BGR mặc định| L[LinePipeline._detect]
  W -->|chọn Contour| C
  C --> V[Pipeline._classify]
  L --> V
  V --> A[verify_contour và extract_surface]
  A --> P[preprocess và compute_hog]
  P --> S[Classifier.classify]
  S --> F[FrameResult]
  F -->|CLI| R[_report và Calibration.dry_run]
  F -->|GUI| G[display_result và nearest_target]
  G --> X[pixel_to_robot]
  X --> Q[coordinate_reply và publish_coordinates]
  Q -->|JSON qua pipe| T[robot_sender]
  T <-->|TCP| K[Controller]
  F --> D[visualization.draw]
```

Thử trên ảnh cục bộ từ thư mục dự án, không cần SDK hay kết nối robot.

```powershell
.\.venv\Scripts\python.exe -B main.py --image Image_20261208034351174.bmp --config hik_workspace.json --headless
.\.venv\Scripts\python.exe -B -m unittest test_pipeline test_characterization
```

Ví dụ đầu chạy contour và có thể trả INVALID_OBJECT dù GUI Line2Dup thấy vật. Khi cần ảnh trung gian, dùng một thư mục đầu ra riêng với `--save-debug`. Tránh khởi chạy BasicDemo, robot_sender hoặc script SIM để thử đọc code. Một số script SIM có lệnh di chuyển ngay sau khi kết nối.

## 2. Thứ tự đọc và hợp đồng dữ liệu

|Đọc ở đâu|Hàm và đầu vào|Đầu ra hoặc tác dụng|
|---|---|---|
|main.py, config.py|parse_arguments(), Settings.load(path)|Tham số CLI và ngưỡng. Không truyền file thì dùng mặc định Settings. GUI mặc định đọc hik_workspace.json|
|camera.py|open_camera(backend, index, sdk_path)|Context cấp hàm read trả BGR hoặc None, tự đóng camera khi thoát|
|DemoTemplate/BasicDemo.py, CamOperation_class.py|enum_devices(), device_label(index, device), Work_thread|Chọn interface, mở MVS, copy ảnh SDK rồi gửi RGB, số gói mất, thời gian host và số frame|
|DemoTemplate/inspection.py, fast_roi.py|receive_rgb(...), read(fresh=True), full_frame(frame)|Chờ ảnh hợp lệ, đổi RGB sang BGR. Tùy chọn crop native phải đệm lại đúng vị trí trước đo|
|inference.py|Pipeline.process(frame, debug)|BGR uint8 H×W×3 → FrameResult và DebugImages hoặc None. ROI theo (x,y,w,h) pixel|
|segmentation.py, detection.py|binary_mask(image,...), external_contours(mask)|Ảnh xám làm mờ → mask 0/255 → contour ngoài. Pipeline khôi phục scale và offset|
|localization.py|locate(contour)|minAreaRect, tâm (u,v), góc cạnh dài theo độ và bbox. Trục u sang phải, v xuống dưới|
|line_pipeline.py|find_poses(search), _detect(frame, roi, debug)|Ảnh xám 800×600 → pose từ DLL → ứng viên theo pixel gốc. Tìm trên toàn ảnh rồi lọc biên ROI ở verify_contour|
|verification.py|verify_contour(...), verify_surface(surface, settings)|Lý do loại hoặc None. Kiểm hình học, độ phủ alpha và sáng trung bình|
|rectification.py, inference.py|rectify(image, contour), extract_surface(frame, contour, settings)|Mặt BGRA 400×400 và lý do loại khi qua extract_surface|
|preprocessing.py, feature_extraction.py|read_image(path), preprocess(image), compute_hog(gray)|Gray 64×64 sau ghép alpha nền đen → 1764 số float32|
|classification.py|Classifier(model_path, settings, reference_dir), classify(hog)|Giữ model và vector tham chiếu trong RAM. Trả nhãn, lý do, khoảng cách cosine hoặc None|
|visualization.py|draw(frame, result), save_debug(...)|Ảnh chú thích và dữ liệu chẩn đoán. Không lấy tọa độ từ ảnh hiển thị đã thu nhỏ|
|DemoTemplate/inspection.py|nearest_target(objects, size)|Chọn tâm hợp lệ trong hull gần (400, −10) mm nhất, trả khoảng cách, ID, X, Y, UV hoặc None|
|coordinate_transform.py|pixel_to_robot(u,v)|Tâm raw pixel → XY mm trên mặt H16. Hàm không tự kiểm hull|
|robot_sender.py|pack_reply(data), pack_client(data, roll)|Bytes theo hai định dạng khác nhau. Đọc mục 5 trước khi sửa|

ObjectResult lưu cả geometry_valid và status. UNKNOWN có thể có hình học hợp lệ. NO_OBJECT biểu thị danh sách rỗng, INVALID_OBJECT là ứng viên bị loại. Không suy ra độ tin cậy từ mỗi góc hoặc khoảng cách đặc trưng.

## 3. Dữ liệu và huấn luyện

1. `convertbmptopng.py` đổi định dạng theo đường dẫn cấu hình trong script. `segment.py` tách contour lớn nhất, lưu ảnh nắn vào segmented. Kiểm ảnh bằng mắt và nhãn trước khi đưa vào datasets/class1, class2, class3. Train không tự đọc segmented.
2. `train.plan_split` liệt kê ảnh. `group_sessions` dùng manifest hoặc khoảng ngắt thời gian, `choose_validation` giữ phiên và ảnh trùng byte cùng phía. Đầu ra gồm path, label, session, hash và split.
3. `train.train` đọc PNG, gọi extract_image_features giống inference, chỉ xoay bổ sung ảnh train nếu bật augment. SVM tuyến tính trả ID 0/1/2. Lưu model mới cùng labels.json và features.json. Lệnh split có thể ghi đè manifest đầu ra, nên kiểm đường dẫn trước.
4. `Classifier.load_model` kiểm loại, ID và số chiều. `load_references` chuẩn hóa vector. Nếu thiếu features.json, code quét cả thư mục tham chiếu. Model hiện tại vì thế có thể dùng cả validation làm tham chiếu. Giữ tập test độc lập.
5. `evaluate.py` chấm ảnh toàn khung theo contour. Phải replay thêm Line2Dup khi đánh giá GUI. Mapping class1/X/1, class2/O/2, class3/BLANK/3 theo thứ tự dataset, tên hiển thị, ID robot.

## 4. Hiệu chuẩn và đơn vị

- CLI dùng `Calibration.load` trong calibration.py. load_mapping kiểm ma trận pixel → mm, validate_points kiểm phép đo độc lập. dry_run kiểm kích thước, mặt phẳng box_top_50mm, sai số và polygon. File JSON cần cùng miền pixel với ảnh CLI.
- GUI dùng `Calibration/calibrate_hik.py` và `dot_grid.detect` cho lưới chấm 4×5. `Calibration/calibrate2d.py` là script chessboard cũ dùng kích thước khác. Không hoán đổi K. `check_marked.py` kiểm bộ 9 điểm cũ, `Calibration/bench.py` đo remap giả.
- `calibration_tab.solve(uv, xy)` nhận 20 cặp, fit 16, giữ 06/08/13/15 để kiểm. Tab đảo thứ tự từng hàng sau phát hiện. Lưu candidate không tự cập nhật profile chạy.
- `coordinate_transform.PROFILE` trỏ fit16_unvalidated.npz. Chưa có XY độc lập cho bốn điểm kiểm. Hàm undistortPoints dùng P=K để giữ pixel. Với [a,b,w]ᵀ = H [u',v',1]ᵀ thì X=a/w và Y=b/w. Không dùng H nghịch hay sửa méo lần hai.
- Z profile là −164,5 mm. apply_height_offset(z) cộng 50 mm theo giả định +Z lên, không được gọi trên đường gửi. Nếu H đã đo trên mặt trên thì không cộng thêm 50. Khi đổi chiều cao cần đo lại mặt phẳng và kiểm cả XY.
- Góc ảnh chiều kim đồng hồ trong [−90°,90°). Sender đang dùng Roll cố định −3,1° theo mặc định. Chưa có phép đổi từ góc ảnh sang A4. Không tự dùng trực tiếp góc ảnh.

## 5. GUI và giao tiếp

`run_camera.cmd` và `gui.py` mở BasicDemo. `camera_svm.py` và `svm.py` là tên tương thích của main và train. `PyUICBasicDemo.py` định nghĩa widget. TMiniCameraOperation, stream, welcome, pointcloud_visualizer, prep và DemoTemplate/src phục vụ chức năng phụ. `shape_matching/python_test/match_pair_c.py` nối DLL C API. Binding pybind là đường riêng.

CameraWorker.run chốt yêu cầu trước read. CHECK chỉ cập nhật giao diện. Yêu cầu pipe tạo token, inspect_frame phát detected trước khi vẽ. publish_coordinates đối chiếu token, coordinate_reply kiểm trang, worker và kích thước, trả JSON kết thúc bằng LF. Các mốc Grab, RGB→BGR + ROI, Prep, Detect + verify, HOG + SVM, XY và TCP dùng để khoanh vùng chậm. sendall kết thúc chưa chứng minh controller đã nhận.

|Chế độ|Thứ tự ở Python|
|---|---|
|push_once|Gửi một lần dạng `,X,Y,Z,R` không ID, không dấu kết thúc. Đọc phản hồi một lần|
|run_legacy_ready|Đợi token READY rồi gửi kết quả qua send_target|
|run_cycles|Đọc dòng READY, lấy ảnh, gửi `ID,X,Y,Z,R;` hoặc EMPTY;/ERROR;. Có mục tiêu thì đợi dòng DONE|
|run_org_sync|Kiểm ID, Z, Roll, cửa sổ XY, chống lặp. confirm_receipts đợi I got và SEEN khớp trước OK, sau đó đợi echo OK và DONE|
|listen_for_robot|PC làm server, serve_client xử lý từng kết nối. Push ở đây bỏ ID và có dấu kết thúc|

`robot_tcp.py` chứa công cụ echo và PING/RUN riêng. `camera_display.py` chọn X/O thủ công. Không dùng kết quả echo để kết luận chu trình gắp đúng. KUKA_AUTO_RX.txt và PITCHS_AUTO.txt hiện khác nhau về điều kiện khởi đầu, dấu kết thúc và xác nhận. TOOL_1, VOID và END1–3 cần kiểm tra với project controller thực.

## 6. Khi thay đổi thiết bị hoặc gặp lỗi

|Tình huống|Kiểm tra theo thứ tự|
|---|---|
|Đổi camera hoặc lens|Serial, SDK, pixel format, exposure, gain, trigger, Width/Height, OffsetX/Y, flip, binning, focus, ngàm và khoảng cách. Kiểm lại K, DIST, H và điểm độc lập. Không chỉ đổi FRAME_SIZE|
|Đổi vật|Kích thước pixel, độ cao mm, mặt hút, góc đối xứng, template short/long, scale, ngưỡng hình học và sáng trong Settings. Kiểm cả model, mẫu tham chiếu và ID thả|
|Sai lớp hoặc không thấy vật|Xem frame gốc và mode, mask hoặc pose, reason trong result trước display_result, mặt BGRA, ảnh 64², HOG, gap, labels và ID. Độ sáng bão hòa có thể làm mất biên|
|Sai tọa độ|Đặt breakpoint tại _detect, nearest_target và pixel_to_robot. So u,v trước và sau ROI, điểm đã sửa méo, thứ tự ghép cặp, mặt phẳng, hull, TOOL_1, VOID và lệch TCP theo góc|
|Giao tiếp lỗi|Kiểm peer, token, frame ID, JSON, chế độ client/server, cổng, dấu phẩy đầu, ID, số lẻ, LF và dấu chấm phẩy. So trace hai phía. Mất DONE thì đối soát trạng thái trước khi gửi lại|
|Ảnh cũ hoặc chậm|Đối chiếu nFrameNum, lost, flush_requested, grab_started và mode. Work_thread có nguy cơ dùng lại ảnh cũ khi gặp format lạ. Không dựa vào số frame mới để kết luận ảnh mới|
