from pathlib import Path

import cv2

INPUT_FOLDER = Path(r"C:\Users\OS\MVS\Data")
OUTPUT_FOLDER = Path(r"D:\pitch_&_place\datasets")


def convert_bmp_to_png(input_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Đổi một ảnh BMP sang PNG và trả đường dẫn đã lưu."""
    source = Path(input_path)
    if source.suffix.lower() != ".bmp":
        raise ValueError(f"Expected a .bmp file: {source}")

    if output_path is not None:
        destination = Path(output_path)
    else:
        destination = source.with_suffix(".png")
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read BMP image: {source}")
    if not cv2.imwrite(str(destination), image):
        raise OSError(f"Could not write PNG image: {destination}")

    return destination


def convert_bmp_folder(input_folder: str | Path, output_folder: str | Path) -> list[Path]:
    """Đổi các ảnh BMP trong thư mục theo thứ tự tên."""
    source_folder = Path(input_folder)
    if not source_folder.is_dir():
        raise NotADirectoryError(f"Input folder does not exist: {source_folder}")

    bmp_files = sorted(
        path for path in source_folder.iterdir() if path.is_file() and path.suffix.lower() == ".bmp"
    )
    if not bmp_files:
        raise FileNotFoundError(f"No BMP images found in: {source_folder}")

    destination_folder = Path(output_folder)
    destination_folder.mkdir(parents=True, exist_ok=True)
    converted = []
    for source in bmp_files:
        output = destination_folder / source.with_suffix(".png").name
        converted.append(convert_bmp_to_png(source, output))
    return converted


if __name__ == "__main__":
    converted_files = convert_bmp_folder(INPUT_FOLDER, OUTPUT_FOLDER)
    print(f"Converted {len(converted_files)} BMP image(s) to {OUTPUT_FOLDER}")
