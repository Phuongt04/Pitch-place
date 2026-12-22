"""Mở giao diện HIK từ tên lệnh cũ của dự án."""

import runpy

if __name__ == "__main__":
    runpy.run_module("DemoTemplate.BasicDemo", run_name="__main__")
