# line2dup_capi: line2Dup dạng DLL có C API, dùng từ C#

`line2dup_c.dll` đóng gói bộ match `line2Dup` (`../shape_based_matching`) cùng phần
`ShapeModel` (huấn luyện template ở nhiều góc/tỉ lệ, `find` trả về tâm, góc, tỉ lệ, điểm)
sau một **C API thuần**: handle mờ, struct đơn giản, chuỗi UTF-8, mã lỗi. Vì vậy DLL gọi
được từ C# (.NET Framework lẫn .NET 6/8), C, LabVIEW, Python ctypes… mà không vướng ABI C++.

- Kết quả giống hệt bản Python `line2dup.ShapeModel`: đã so trên 9 cặp ảnh, mọi điểm, tọa độ,
  góc, tỉ lệ đều trùng.
- **Model dùng chung với Python**: thư mục model (`model.json` + `<class>.yaml` + ảnh) do C# lưu
  giống từng byte với Python lưu. Huấn luyện bằng `match_tool.py`/`match_pair.py` rồi dùng trong
  C#, hoặc ngược lại.
- Trong DLL, `line2Dup` vẫn link tĩnh; chỉ 30 hàm `l2d_*` được xuất ra.

```
line2dup_capi/
├── build.bat              build DLL (MSVC + Ninja) -> bin/
├── CMakeLists.txt
├── include/line2dup_c.h   C API (tài liệu đầy đủ nằm trong file này)
├── src/                   line2dup_c.cpp (C API), shape_model.cpp (bản C++ của ShapeModel), json.h
├── tests/test_capi.c      test bằng C thuần (kiểm tra header dùng được từ C)
├── csharp/
│   ├── Line2Dup.cs        wrapper C#: chép file này vào project của bạn
│   ├── Demo/              demo dòng lệnh (giống match_pair.py)
│   └── Tests/             test C# (chạy trên .NET 8 và .NET Framework 4.8)
└── bin/                   line2dup_c.dll, line2dup_c.lib, opencv_world4110.dll, test_capi.exe
```

## Build

Cần Visual Studio có C++ x64, CMake ≥ 3.21 và OpenCV (mặc định `E:/Lab/opencv/build/x64/vc16/lib`).

```bat
build.bat                                   :: hoặc: build.bat D:/opencv/build/x64/vc16/lib
bin\test_capi.exe %TEMP%                    :: test C: "all checks passed"
```

## Dùng trong project C#

1. Thêm `csharp/Line2Dup.cs` vào project. File này viết bằng C# 7.3, không cần gói NuGet nào.
2. Chép `bin/line2dup_c.dll` và `bin/opencv_world4110.dll` vào cạnh file .exe, ví dụ bằng mục
   sau trong .csproj:
   ```xml
   <None Include="path\to\bin\line2dup_c.dll;path\to\bin\opencv_world*.dll"
         Link="%(Filename)%(Extension)" CopyToOutputDirectory="PreserveNewest" />
   ```
3. Build ở chế độ **x64** (`<PlatformTarget>x64</PlatformTarget>`). DLL là 64-bit; nếu chạy ở
   32-bit, wrapper báo lỗi rõ ràng ngay từ đầu.
4. Máy chạy cần có **Microsoft Visual C++ Redistributable 2015–2022 x64**. Máy đã cài Visual
   Studio thì có sẵn.

```csharp
using Line2Dup;

using (var model = new ShapeModel())                       // T = {4, 8}, ngưỡng 30 / 60
using (var templ = ImageBuffer.Load("template.png"))
using (var scene = ImageBuffer.Load("scene.jpg"))
{
    TrainInfo info = model.Train("part", templ, new TrainOptions
    {
        AngleFirst = 0, AngleLast = 360, AngleStep = 1,   // mặc định
        ScaleFirst = 0.9, ScaleLast = 1.1, ScaleStep = 0.05,
        // Roi = new Roi(130, 110, 270, 270),             // chỉ lấy vùng vật thể
    });

    List<Pose> poses = model.Find(scene, new FindOptions { Threshold = 85 });
    foreach (Pose p in poses)    // tốt nhất trước
        Console.WriteLine($"{p.ClassId} {p.Score:0.0} tâm=({p.X:0.0},{p.Y:0.0}) góc={p.Angle} tỉ lệ={p.Scale}");
    // p.Corners: 4 góc hình chữ nhật template trong ảnh; p.ToImage(x, y): đổi tọa độ template -> ảnh

    using (var vis = model.Draw(scene, poses)) vis.Save("result.png");
    model.Save("models/part");                              // ShapeModel.Load("models/part")
}
```

### Truyền ảnh từ thư viện khác (không chép dữ liệu)

`ImageRef` trỏ thẳng vào vùng pixel 8-bit có sẵn: 1 kênh (gray), 3 kênh (BGR) hoặc 4 kênh (BGRA).

```csharp
// System.Drawing.Bitmap (Format24bppRgb nằm trong bộ nhớ theo thứ tự BGR)
var d = bmp.LockBits(new Rectangle(0, 0, bmp.Width, bmp.Height), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
try { poses = model.Find(new ImageRef(d.Scan0, d.Width, d.Height, d.Stride, 3)); }
finally { bmp.UnlockBits(d); }

// Emgu CV Mat (depth 8U)
poses = model.Find(new ImageRef(mat.DataPointer, mat.Width, mat.Height, mat.Step, mat.NumberOfChannels));

// OpenCvSharp Mat
poses = model.Find(new ImageRef(mat.Data, mat.Width, mat.Height, (int)mat.Step(), mat.Channels()));

// mảng byte[] liền (mỗi hàng width * channels byte)
poses = model.Find(pixels, width, height, channels);
```

Vùng nhớ chỉ cần còn sống trong lúc hàm chạy: model tự chép những gì nó cần giữ lại.

## Demo và test

```bat
cd csharp\Demo
dotnet run -c Release -- template.png anh_nguon.jpg                     :: giống match_pair.py
dotnet run -c Release -- big.png anh.jpg --roi 130,110,270,270 --scale 0.8,1.2 --save models\part
dotnet run -c Release -- --model ..\..\..\python_test\output\try\models\part anh1.png anh2.png
dotnet run -c Release -- train --template oc.png --model models\parts --roi 10,10,120,80
dotnet run -c Release -- train --template bulong.png --model models\parts --name bulong --scale 0.8,1.2
dotnet run -c Release -- --model models\parts anh1.png                 :: tìm mọi class trong model
dotnet run -c Release -- -h                                             :: mọi tùy chọn

cd ..\Tests
dotnet run -c Release -f net8.0          :: hoặc -f net48 (.NET Framework 4.8)
```

Demo in kết quả theo đúng định dạng của `match_pair.py`, và lưu ảnh `output/<ảnh>_result.png`,
`output/<ảnh>_template.png`.

`Demo train` hoạt động giống `match_tool.py train`: nếu thư mục `--model` đã có model thì nạp
vào và thêm class (tên mặc định là tên file template, đặt khác bằng `--name`; trùng tên thì thay
thế), chưa có thì tạo model mới, rồi lưu lại. `--T`, `--weak`, `--strong`, `--gray` chỉ chọn được
khi tạo model mới; nếu khác cấu hình của model đã có thì báo lỗi. Ngoài các tùy chọn train
thường, có thêm `--mask` và `--extract-each`. Nếu train lỗi (ví dụ `NoFeatures`) thì thư mục
model không bị thay đổi. Khác với `train`, `--save` ở dạng đầu luôn tạo model mới (class cũ
trong thư mục bị mất).

## Lưu ý

- **Đa luồng**: trên cùng một `ShapeModel`, nhiều luồng có thể gọi `Find`/`Draw`/`Preview`/`Save`
  song song. `Train`/`RemoveClass` sẽ chờ các lệnh đó xong rồi mới chạy. `Library.NumThreads`
  đặt số luồng OpenCV mà DLL dùng bên trong.
- **Lỗi**: mọi lỗi từ DLL đều thành `Line2DupException`, có `Code` cho biết loại lỗi: `Argument`,
  `File`, `Format`, `NoFeatures`, `OpenCV`. Đối số sai phía C# (null, mảng quá ngắn, class không
  có) gây `ArgumentException`.
- **Mask / alpha khi huấn luyện** phải bao luôn cả **mép** vật thể (nới rộng vài pixel), vì đặc
  trưng nằm ở mép. Mask ôm sát mép sẽ cho lỗi `NoFeatures`. Python cũng như vậy.
- **Chỉ số class** (`Pose.ClassIndex`) dịch xuống khi một class phía trước bị xóa. Huấn luyện lại
  một class đã có thì giữ nguyên chỉ số. Nên dùng `Pose.ClassId` (tên).
- **Huấn luyện lại thất bại** thì class cũ cũng mất (giống Python).
- **Đường dẫn** có dấu tiếng Việt vẫn dùng được (UTF-8), cho cả ảnh lẫn thư mục model.
- **Ảnh** phải là 8-bit. `ImageBuffer.Load` tự hạ ảnh 16-bit xuống 8-bit.
- **Đổi API**: nếu sửa struct hoặc hàm trong `line2dup_c.h`, phải sửa `Line2Dup.cs` theo và tăng
  `L2D_API_VERSION`. Wrapper kiểm tra phiên bản API và kích thước struct khi tạo model, nên DLL
  không khớp sẽ báo lỗi ngay chứ không chạy sai.
- Sửa `line2Dup.cpp` hay `shape_model.cpp` mà không đổi `line2dup_c.h` thì chỉ cần build lại DLL
  rồi chép đè. Chương trình C# không phải build lại.
- `shape_model.cpp` là bản chuyển từ `python_test/line2dup/model.py`. Khi sửa thuật toán ở một
  bên thì sửa cả bên kia, để model và kết quả vẫn dùng chung được.
