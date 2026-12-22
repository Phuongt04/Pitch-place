import time
import tkinter as tk
from tkinter import filedialog, Scale, Frame, Label, Button, Scrollbar, Canvas
import cv2
import numpy as np
from PIL import Image, ImageTk

# Application window for image processing using OpenCV


class ImageProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing Application")

        # Set the window to fit the screen size
        self.setup_window_size()

        # Store the original and current processed image
        self.original_image = None
        self.current_image = None
        self.is_grayscale = False
        self.history_stack = []

        # Create main container
        self.main_container = Frame(self.root)
        self.main_container.pack(fill=tk.BOTH, expand=True)

        # Create a frame with scrollbar for image display
        self.create_scrollable_image_frame()

        # Create bottom frame for controls with scrollbar
        self.create_scrollable_controls_frame()

        # Create frames for each processing operation's controls
        self.create_control_frames()

    @staticmethod
    def _log_timing(operation: str, steps: list[tuple[str, float]]) -> None:
        """In thời gian từng bước (giây) ra console."""
        parts = [f"{name}: {dt:.4f}s" for name, dt in steps]
        total = sum(dt for _, dt in steps)
        print(f"[{operation}] " + " | ".join(parts) + f" | tổng: {total:.4f}s")

    def setup_window_size(self):
        # Get screen dimensions
        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()

        # Set window size to 90% of screen dimensions
        window_width = int(self.screen_width * 0.9)
        window_height = int(self.screen_height * 0.9)

        # Position the window in the center of the screen
        x_position = int((self.screen_width - window_width) / 2)
        y_position = int((self.screen_height - window_height) / 2)

        # Set the window size and position
        self.root.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")

        # Allow window to be resizable
        self.root.resizable(True, True)

    def create_scrollable_image_frame(self):
        # Create a frame to hold the canvas and scrollbar
        self.image_container = Frame(self.main_container)
        self.image_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Create canvas for scrollable content
        self.image_canvas = Canvas(self.image_container)
        self.image_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Add vertical scrollbar
        self.image_v_scroll = Scrollbar(
            self.image_container, orient=tk.VERTICAL, command=self.image_canvas.yview
        )
        self.image_v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.image_canvas.configure(yscrollcommand=self.image_v_scroll.set)

        # Add horizontal scrollbar
        self.image_h_scroll = Scrollbar(
            self.image_container, orient=tk.HORIZONTAL, command=self.image_canvas.xview
        )
        self.image_h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.image_canvas.configure(xscrollcommand=self.image_h_scroll.set)

        # Create a frame inside the canvas to hold the image
        self.image_frame = Frame(self.image_canvas)
        self.image_canvas_window = self.image_canvas.create_window(
            (0, 0), window=self.image_frame, anchor="nw"
        )

        # Configure canvas to resize with window
        self.image_canvas.bind("<Configure>", self.resize_image_canvas)

    def resize_image_canvas(self, event=None):
        if hasattr(self, "image_frame"):
            self.image_canvas.configure(scrollregion=self.image_canvas.bbox("all"))

    def create_scrollable_controls_frame(self):
        # Create a frame for the controls
        self.controls_container = Frame(self.main_container)
        self.controls_container.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=5)

        # Create a frame for basic controls
        self.basic_controls = Frame(self.controls_container)
        self.basic_controls.pack(pady=3, fill=tk.X)

        # Create a button to open an image file
        self.open_button = Button(self.basic_controls, text="Open Image", command=self.open_image)
        self.open_button.pack(side=tk.LEFT, padx=5)

        # Create a button to convert to grayscale
        self.grayscale_button = Button(
            self.basic_controls,
            text="Convert to Grayscale",
            command=self.convert_to_grayscale,
        )
        self.grayscale_button.pack(side=tk.LEFT, padx=5)

        # Create a button to reset to original image
        self.reset_button = Button(
            self.basic_controls, text="Reset to Original", command=self.reset_image
        )
        self.reset_button.pack(side=tk.LEFT, padx=5)

        # Create a button to go back to previous processed image
        self.back_button = Button(self.basic_controls, text="Back", command=self.back_to_previous)
        self.back_button.pack(side=tk.LEFT, padx=5)

        # Create a button to save the image
        self.save_button = Button(self.basic_controls, text="Save Image", command=self.save_image)
        self.save_button.pack(side=tk.LEFT, padx=5)

        # Create canvas and frame for scrollable controls
        self.controls_canvas_container = Frame(self.controls_container)
        self.controls_canvas_container.pack(fill=tk.X, expand=False, pady=5)

        self.controls_canvas = Canvas(
            self.controls_canvas_container, height=int(self.screen_height * 0.3)
        )
        self.controls_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.controls_vscroll = Scrollbar(
            self.controls_canvas_container,
            orient=tk.VERTICAL,
            command=self.controls_canvas.yview,
        )
        self.controls_vscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.controls_canvas.configure(yscrollcommand=self.controls_vscroll.set)

        self.controls_hscroll = Scrollbar(
            self.controls_canvas_container,
            orient=tk.HORIZONTAL,
            command=self.controls_canvas.xview,
        )
        self.controls_hscroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.controls_canvas.configure(xscrollcommand=self.controls_hscroll.set)

        # Create bottom frame inside canvas
        self.bottom_frame = Frame(self.controls_canvas)
        self.controls_canvas_window = self.controls_canvas.create_window(
            (0, 0), window=self.bottom_frame, anchor="nw"
        )

        # Configure the canvas to resize with the window
        self.bottom_frame.bind(
            "<Configure>",
            lambda e: self.controls_canvas.configure(scrollregion=self.controls_canvas.bbox("all")),
        )

    def create_control_frames(self):
        # Calculate available width
        frame_width = int(self.screen_width * 0.8)  # 80% of screen width

        # Configure scale dimensions based on screen size
        scale_length = int(frame_width / 8)  # Make sliders smaller
        scale_width = 8  # Smaller slider width

        # Create row frames to hold processing controls horizontally
        self.row0 = Frame(self.bottom_frame)
        self.row0.pack(pady=3, fill=tk.X)

        # Resize (OpenCV)
        self.resize_frame = Frame(self.row0, relief=tk.RIDGE, borderwidth=2)
        self.resize_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.resize_frame, text="Resize (INTER_AREA / INTER_LINEAR)").pack()
        self.resize_w = Scale(
            self.resize_frame,
            from_=32,
            to=4096,
            orient=tk.HORIZONTAL,
            label="Width (px)",
            length=scale_length,
            width=scale_width,
        )
        self.resize_w.set(320)
        self.resize_w.pack(fill=tk.X)
        self.resize_h = Scale(
            self.resize_frame,
            from_=32,
            to=4096,
            orient=tk.HORIZONTAL,
            label="Height (px)",
            length=scale_length,
            width=scale_width,
        )
        self.resize_h.set(320)
        self.resize_h.pack(fill=tk.X)
        Button(self.resize_frame, text="Apply", command=self.apply_resize).pack(pady=5)

        self.row1 = Frame(self.bottom_frame)
        self.row1.pack(pady=3, fill=tk.X)

        self.row2 = Frame(self.bottom_frame)
        self.row2.pack(pady=3, fill=tk.X)

        # Otsu's thresholding (no sliders needed, it's automatic)
        self.otsu_frame = Frame(self.row1, relief=tk.RIDGE, borderwidth=2)
        self.otsu_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.otsu_frame, text="Otsu's Thresholding").pack()
        Button(self.otsu_frame, text="Apply", command=self.apply_otsu).pack(pady=5)

        # Canny edge detection
        self.canny_frame = Frame(self.row1, relief=tk.RIDGE, borderwidth=2)
        self.canny_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.canny_frame, text="Canny Edge Detection").pack()

        self.canny_low = Scale(
            self.canny_frame,
            from_=0,
            to=255,
            orient=tk.HORIZONTAL,
            label="Low Threshold",
            length=scale_length,
            width=scale_width,
        )
        self.canny_low.set(100)
        self.canny_low.pack(fill=tk.X)

        self.canny_high = Scale(
            self.canny_frame,
            from_=0,
            to=255,
            orient=tk.HORIZONTAL,
            label="High Threshold",
            length=scale_length,
            width=scale_width,
        )
        self.canny_high.set(200)
        self.canny_high.pack(fill=tk.X)

        Button(self.canny_frame, text="Apply", command=self.apply_canny).pack(pady=5)

        # Gaussian blur
        self.gaussian_frame = Frame(self.row1, relief=tk.RIDGE, borderwidth=2)
        self.gaussian_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.gaussian_frame, text="Gaussian Blur").pack()

        self.gaussian_kernel = Scale(
            self.gaussian_frame,
            from_=1,
            to=25,
            resolution=2,
            orient=tk.HORIZONTAL,
            label="Kernel Size",
            length=scale_length,
            width=scale_width,
        )
        self.gaussian_kernel.set(5)
        self.gaussian_kernel.pack(fill=tk.X)

        Button(self.gaussian_frame, text="Apply", command=self.apply_blur).pack(pady=5)

        # Median blur
        self.median_frame = Frame(self.row2, relief=tk.RIDGE, borderwidth=2)
        self.median_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.median_frame, text="Median Blur").pack()

        self.median_kernel = Scale(
            self.median_frame,
            from_=1,
            to=25,
            resolution=2,
            orient=tk.HORIZONTAL,
            label="Kernel Size",
            length=scale_length,
            width=scale_width,
        )
        self.median_kernel.set(5)
        self.median_kernel.pack(fill=tk.X)

        Button(self.median_frame, text="Apply", command=self.apply_median_blur).pack(pady=5)

        # CLAHE filter
        self.clahe_frame = Frame(self.row2, relief=tk.RIDGE, borderwidth=2)
        self.clahe_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.clahe_frame, text="CLAHE Filter").pack()

        self.clahe_clip_limit = Scale(
            self.clahe_frame,
            from_=1,
            to=25,
            resolution=2,
            orient=tk.HORIZONTAL,
            label="Clip Limit",
            length=scale_length,
            width=scale_width,
        )
        self.clahe_clip_limit.set(10)
        self.clahe_clip_limit.pack(fill=tk.X)

        Button(self.clahe_frame, text="Apply", command=self.apply_clahe).pack(pady=5)

        # Adaptive thresholding
        self.adaptive_frame = Frame(self.row2, relief=tk.RIDGE, borderwidth=2)
        self.adaptive_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.adaptive_frame, text="Adaptive Thresholding").pack()

        # Adaptive method selection
        Label(self.adaptive_frame, text="Adaptive Method:").pack(anchor="w")
        self.adaptive_method = tk.StringVar(value="ADAPTIVE_THRESH_GAUSSIAN_C")
        self.adaptive_method_menu = tk.OptionMenu(
            self.adaptive_frame,
            self.adaptive_method,
            "ADAPTIVE_THRESH_MEAN_C",
            "ADAPTIVE_THRESH_GAUSSIAN_C",
        )
        self.adaptive_method_menu.pack(fill=tk.X)

        # Threshold type selection
        Label(self.adaptive_frame, text="Threshold Type:").pack(anchor="w")
        self.adaptive_threshold_type = tk.StringVar(value="THRESH_BINARY")
        self.adaptive_threshold_type_menu = tk.OptionMenu(
            self.adaptive_frame,
            self.adaptive_threshold_type,
            "THRESH_BINARY",
            "THRESH_BINARY_INV",
        )
        self.adaptive_threshold_type_menu.pack(fill=tk.X)

        self.adaptive_block_size = Scale(
            self.adaptive_frame,
            from_=3,
            to=25,
            resolution=2,
            orient=tk.HORIZONTAL,
            label="Block Size",
            length=scale_length,
            width=scale_width,
        )
        self.adaptive_block_size.set(11)
        self.adaptive_block_size.pack(fill=tk.X)

        self.adaptive_c = Scale(
            self.adaptive_frame,
            from_=1,
            to=25,
            resolution=2,
            orient=tk.HORIZONTAL,
            label="C",
            length=scale_length,
            width=scale_width,
        )
        self.adaptive_c.set(2)
        self.adaptive_c.pack(fill=tk.X)

        Button(self.adaptive_frame, text="Apply", command=self.apply_adaptive_threshold).pack(pady=5)

        # Thresholding
        self.threshold_frame = Frame(self.row2, relief=tk.RIDGE, borderwidth=2)
        self.threshold_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.threshold_frame, text="Thresholding").pack()

        self.threshold_type = tk.StringVar(value="THRESH_BINARY")
        self.threshold_type_menu = tk.OptionMenu(
            self.threshold_frame,
            self.threshold_type,
            "THRESH_BINARY",
            "THRESH_BINARY_INV",
            "THRESH_TRUNC",
            "THRESH_TOZERO",
            "THRESH_TOZERO_INV",
        )
        self.threshold_type_menu.pack(fill=tk.X)

        self.threshold_value = Scale(
            self.threshold_frame,
            from_=0,
            to=255,
            orient=tk.HORIZONTAL,
            label="Threshold Value",
            length=scale_length,
            width=scale_width,
        )
        self.threshold_value.set(127)
        self.threshold_value.pack(fill=tk.X)

        Button(self.threshold_frame, text="Apply", command=self.apply_threshold).pack(pady=5)

        # Open morphological operations
        self.morphological_frame = Frame(self.row2, relief=tk.RIDGE, borderwidth=2)
        self.morphological_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.morphological_frame, text="Morphological Operations").pack()

        # Erosion
        self.erosion_frame = Frame(self.morphological_frame, relief=tk.RIDGE, borderwidth=2)
        self.erosion_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.erosion_frame, text="Erosion").pack()

        self.erosion_kernel = Scale(
            self.erosion_frame,
            from_=1,
            to=25,
            resolution=2,
            orient=tk.HORIZONTAL,
            label="Kernel Size",
            length=scale_length,
            width=scale_width,
        )
        self.erosion_kernel.set(3)
        self.erosion_kernel.pack(fill=tk.X)

        Button(self.erosion_frame, text="Apply", command=self.apply_erosion).pack(pady=5)

        # Dilation
        self.dilation_frame = Frame(self.morphological_frame, relief=tk.RIDGE, borderwidth=2)
        self.dilation_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.dilation_frame, text="Dilation").pack()

        self.dilation_kernel = Scale(
            self.dilation_frame,
            from_=1,
            to=25,
            resolution=2,
            orient=tk.HORIZONTAL,
            label="Kernel Size",
            length=scale_length,
            width=scale_width,
        )
        self.dilation_kernel.set(3)
        self.dilation_kernel.pack(fill=tk.X)

        Button(self.dilation_frame, text="Apply", command=self.apply_dilation).pack(pady=5)

        # Bilateral filter
        self.bilateral_frame = Frame(self.row2, relief=tk.RIDGE, borderwidth=2)
        self.bilateral_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.bilateral_frame, text="Bilateral Filter").pack()

        self.bilateral_diameter = Scale(
            self.bilateral_frame,
            from_=1,
            to=25,
            orient=tk.HORIZONTAL,
            label="Diameter",
            length=scale_length,
            width=scale_width,
        )
        self.bilateral_diameter.set(9)
        self.bilateral_diameter.pack(fill=tk.X)

        self.bilateral_sigma_color = Scale(
            self.bilateral_frame,
            from_=10,
            to=250,
            orient=tk.HORIZONTAL,
            label="Sigma Color",
            length=scale_length,
            width=scale_width,
        )
        self.bilateral_sigma_color.set(75)
        self.bilateral_sigma_color.pack(fill=tk.X)

        self.bilateral_sigma_space = Scale(
            self.bilateral_frame,
            from_=10,
            to=250,
            orient=tk.HORIZONTAL,
            label="Sigma Space",
            length=scale_length,
            width=scale_width,
        )
        self.bilateral_sigma_space.set(75)
        self.bilateral_sigma_space.pack(fill=tk.X)

        Button(self.bilateral_frame, text="Apply", command=self.apply_bilateral_blur).pack(pady=5)

        # Sharpening
        self.sharpen_frame = Frame(self.row2, relief=tk.RIDGE, borderwidth=2)
        self.sharpen_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        Label(self.sharpen_frame, text="Sharpening").pack()

        self.sharpen_strength = Scale(
            self.sharpen_frame,
            from_=0,
            to=20,
            orient=tk.HORIZONTAL,
            label="Strength",
            length=scale_length,
            width=scale_width,
        )
        self.sharpen_strength.set(9)
        self.sharpen_strength.pack(fill=tk.X)

        Button(self.sharpen_frame, text="Apply", command=self.apply_sharpening).pack(pady=5)

    def open_image(self):
        # Open a file dialog to select an image file
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        if file_path:
            t0 = time.perf_counter()
            self.original_image = cv2.imread(file_path)
            t1 = time.perf_counter()
            if self.original_image is None:
                self._log_timing("Mở ảnh", [("imread (lỗi)", t1 - t0)])
                return
            self.current_image = self.original_image.copy()
            self.is_grayscale = False
            self.history_stack = []

            # Convert the image to RGB format for display
            image_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            t2 = time.perf_counter()
            self.display_image(image_rgb)
            t3 = time.perf_counter()

            h, w = self.original_image.shape[:2]
            self.resize_w.set(w)
            self.resize_h.set(h)

            self._log_timing(
                "Mở ảnh",
                [
                    ("imread", t1 - t0),
                    ("BGR→RGB", t2 - t1),
                    ("hiển thị", t3 - t2),
                ],
            )

            # Update scrollbars
            self.resize_image_canvas()

    def push_history(self):
        if self.current_image is None:
            return
        self.history_stack.append((self.current_image.copy(), self.is_grayscale))
        # Keep history bounded to avoid excessive memory usage
        if len(self.history_stack) > 30:
            self.history_stack.pop(0)

    def back_to_previous(self):
        if not self.history_stack:
            return

        self.current_image, self.is_grayscale = self.history_stack.pop()
        if self.is_grayscale:
            display_image = cv2.cvtColor(self.current_image, cv2.COLOR_GRAY2RGB)
        else:
            display_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        self.display_image(display_image)

    def convert_to_grayscale(self):
        if self.current_image is not None:
            t0 = time.perf_counter()
            if not self.is_grayscale:
                self.push_history()
                self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                self.is_grayscale = True
                # Convert back to RGB for display (grayscale needs 3 channels for PIL)
                display_image = cv2.cvtColor(self.current_image, cv2.COLOR_GRAY2RGB)
                t1 = time.perf_counter()
                self.display_image(display_image)
                t2 = time.perf_counter()
                self._log_timing(
                    "Grayscale",
                    [("BGR→Gray→RGB hiển thị", t1 - t0), ("hiển thị", t2 - t1)],
                )
            else:
                # Already grayscale, just display it
                display_image = cv2.cvtColor(self.current_image, cv2.COLOR_GRAY2RGB)
                t1 = time.perf_counter()
                self.display_image(display_image)
                t2 = time.perf_counter()
                self._log_timing("Grayscale", [("Gray→RGB", t1 - t0), ("hiển thị", t2 - t1)])

    def reset_image(self):
        if self.original_image is not None:
            t0 = time.perf_counter()
            if self.current_image is not None:
                self.push_history()
            self.current_image = self.original_image.copy()
            self.is_grayscale = False
            image_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            t1 = time.perf_counter()
            self.display_image(image_rgb)
            t2 = time.perf_counter()
            h, w = self.original_image.shape[:2]
            self.resize_w.set(w)
            self.resize_h.set(h)
            self._log_timing(
                "Reset",
                [("copy + BGR→RGB", t1 - t0), ("hiển thị", t2 - t1)],
            )

    def ensure_grayscale(self):
        """Convert image to grayscale if it's not already."""
        if self.current_image is None:
            return None

        if not self.is_grayscale:
            gray_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
            return gray_image
        return self.current_image

    def display_image(self, image):
        # Convert numpy array to PIL Image
        h, w = image.shape[:2]
        pil_image = Image.fromarray(image)

        # Calculate the maximum size based on screen dimensions
        max_height = int(self.screen_height * 0.5)  # 50% of screen height for image
        max_width = int(self.screen_width * 0.8)  # 80% of screen width for image

        # Resize if image is too large
        if h > max_height or w > max_width:
            scale = min(max_height / h, max_width / w)
            new_size = (int(w * scale), int(h * scale))
            pil_image = pil_image.resize(new_size, Image.LANCZOS)

        # Create a PhotoImage object from the PIL Image
        photo = ImageTk.PhotoImage(image=pil_image)

        # Clear existing image frame contents
        for widget in self.image_frame.winfo_children():
            widget.destroy()

        # Create a label to display the image
        self.image_label = tk.Label(self.image_frame, image=photo)
        self.image_label.image = photo
        self.image_label.pack()

        # Update scrollregion after the image is added
        self.image_canvas.update_idletasks()
        self.image_canvas.configure(scrollregion=self.image_canvas.bbox("all"))

    def apply_resize(self):
        """Thu/phóng ảnh hiện tại theo kích thước (px) đã chọn."""
        if self.current_image is None:
            return
        self.push_history()
        tw = max(1, int(self.resize_w.get()))
        th = max(1, int(self.resize_h.get()))
        steps: list[tuple[str, float]] = []
        t0 = time.perf_counter()
        h, w = self.current_image.shape[:2]
        if tw * th < w * h:
            inter = cv2.INTER_AREA
            method = "AREA"
        else:
            inter = cv2.INTER_LINEAR
            method = "LINEAR"
        resized = cv2.resize(self.current_image, (tw, th), interpolation=inter)
        steps.append((f"cv2.resize → {tw}×{th} ({method})", time.perf_counter() - t0))
        t1 = time.perf_counter()
        self.current_image = resized
        if len(resized.shape) == 2:
            self.is_grayscale = True
            display_image = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        else:
            self.is_grayscale = False
            display_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        steps.append(("chuẩn bị RGB hiển thị", time.perf_counter() - t1))
        t2 = time.perf_counter()
        self.current_image = display_image
        self.display_image(display_image)
        steps.append(("hiển thị", time.perf_counter() - t2))
        self._log_timing("Resize", steps)

    def apply_otsu(self):
        if self.current_image is None:
            return

        self.push_history()
        t0 = time.perf_counter()
        gray = self.ensure_grayscale()
        t1 = time.perf_counter()
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t2 = time.perf_counter()
        self.current_image = thresh
        self.is_grayscale = True
        display_image = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
        t3 = time.perf_counter()
        self.display_image(display_image)
        t4 = time.perf_counter()
        self._log_timing(
            "Otsu",
            [
                ("lấy ảnh xám", t1 - t0),
                ("threshold Otsu", t2 - t1),
                ("GRAY2RGB + gán", t3 - t2),
                ("hiển thị", t4 - t3),
            ],
        )

    def apply_canny(self):
        if self.current_image is None:
            return

        self.push_history()
        t0 = time.perf_counter()
        gray = self.ensure_grayscale()
        t1 = time.perf_counter()
        low = self.canny_low.get()
        high = self.canny_high.get()
        edges = cv2.Canny(gray, low, high)
        # Canny chỉ ra 0 hoặc 255; đếm pixel 255 (thời gian gộp vào bước Canny bên dưới)
        n255 = int(cv2.countNonZero(edges))
        t2 = time.perf_counter()
        print(f"[Canny] tổng pixel 255: {n255}")
        self.current_image = edges
        self.is_grayscale = True
        display_image = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        t3 = time.perf_counter()
        self.display_image(display_image)
        t4 = time.perf_counter()
        self._log_timing(
            "Canny",
            [
                ("lấy ảnh xám", t1 - t0),
                ("Canny + đếm pixel 255", t2 - t1),
                ("GRAY2RGB + gán", t3 - t2),
                ("hiển thị", t4 - t3),
            ],
        )

    def apply_blur(self):
        if self.current_image is None:
            return

        self.push_history()
        kernel_size = self.gaussian_kernel.get()
        if kernel_size % 2 == 0:
            kernel_size += 1

        t0 = time.perf_counter()
        blurred = cv2.GaussianBlur(self.current_image, (kernel_size, kernel_size), 0)
        t1 = time.perf_counter()
        self.current_image = blurred
        if self.is_grayscale:
            display_image = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
        else:
            display_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
        t2 = time.perf_counter()
        self.display_image(display_image)
        t3 = time.perf_counter()
        self._log_timing(
            "Gaussian blur",
            [
                (f"GaussianBlur k={kernel_size}", t1 - t0),
                ("BGR/RGB hiển thị", t2 - t1),
                ("hiển thị", t3 - t2),
            ],
        )

    def apply_median_blur(self):
        if self.current_image is None:
            return

        self.push_history()
        kernel_size = self.median_kernel.get()
        if kernel_size % 2 == 0:
            kernel_size += 1

        t0 = time.perf_counter()
        blurred = cv2.medianBlur(self.current_image, kernel_size)
        t1 = time.perf_counter()
        self.current_image = blurred
        if self.is_grayscale:
            display_image = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
        else:
            display_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
        t2 = time.perf_counter()
        self.display_image(display_image)
        t3 = time.perf_counter()
        self._log_timing(
            "Median blur",
            [
                (f"medianBlur k={kernel_size}", t1 - t0),
                ("BGR/RGB hiển thị", t2 - t1),
                ("hiển thị", t3 - t2),
            ],
        )

    def apply_clahe(self):
        if self.current_image is None:
            return

        self.push_history()
        clip_limit = self.clahe_clip_limit.get()
        # clip_limit = 1.5
        # t0 = time.perf_counter()
        # gray = self.ensure_grayscale()
        # t1 = time.perf_counter()
        # clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(4, 4))
        # clahe_image = clahe.apply(gray)
        # t2 = time.perf_counter()
        # self.current_image = clahe_image
        # self.is_grayscale = True
        # display_image = cv2.cvtColor(clahe_image, cv2.COLOR_GRAY2RGB)
        # t3 = time.perf_counter()
        # self.display_image(display_image)
        # t4 = time.perf_counter()
        # self._log_timing(
        #     "CLAHE",
        #     [
        #         ("lấy ảnh xám", t1 - t0),
        #         ("createCLAHE + apply", t2 - t1),
        #         ("GRAY2RGB + gán", t3 - t2),
        #         ("hiển thị", t4 - t3),
        #     ],
        # )
        """CLAHE trên kênh độ sáng L (LAB), giữ màu."""
        t0 = time.perf_counter()
        lab = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2LAB)

        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l2 = clahe.apply(l_ch)
        display_image = cv2.cvtColor(cv2.merge((l2, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
        t1 = time.perf_counter()
        self.current_image = display_image
        self.display_image(display_image)
        t2 = time.perf_counter()
        self._log_timing(
            "CLAHE",
            [("CLAHE", t1 - t0)],
        )

    def apply_adaptive_threshold(self):
        if self.current_image is None:
            return

        self.push_history()
        method_str = self.adaptive_method.get()
        threshold_type_str = self.adaptive_threshold_type.get()
        block_size = self.adaptive_block_size.get()
        c = self.adaptive_c.get()

        if method_str == "ADAPTIVE_THRESH_GAUSSIAN_C":
            adaptive_method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        else:
            adaptive_method = cv2.ADAPTIVE_THRESH_MEAN_C

        if threshold_type_str == "THRESH_BINARY":
            threshold_type = cv2.THRESH_BINARY
        else:
            threshold_type = cv2.THRESH_BINARY_INV

        if block_size % 2 == 0:
            block_size += 1

        t0 = time.perf_counter()
        gray = self.ensure_grayscale()
        t1 = time.perf_counter()
        thresh = cv2.adaptiveThreshold(gray, 255, adaptive_method, threshold_type, block_size, c)
        t2 = time.perf_counter()
        self.current_image = thresh
        self.is_grayscale = True
        display_image = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
        t3 = time.perf_counter()
        self.display_image(display_image)
        t4 = time.perf_counter()
        self._log_timing(
            "Adaptive threshold",
            [
                ("lấy ảnh xám", t1 - t0),
                ("adaptiveThreshold", t2 - t1),
                ("GRAY2RGB + gán", t3 - t2),
                ("hiển thị", t4 - t3),
            ],
        )

    def apply_threshold(self):
        if self.current_image is None:
            return

        self.push_history()
        threshold_type_str = self.threshold_type.get()
        threshold_value = self.threshold_value.get()

        if threshold_type_str == "THRESH_BINARY":
            threshold_type = cv2.THRESH_BINARY
        elif threshold_type_str == "THRESH_BINARY_INV":
            threshold_type = cv2.THRESH_BINARY_INV
        elif threshold_type_str == "THRESH_TRUNC":
            threshold_type = cv2.THRESH_TRUNC
        elif threshold_type_str == "THRESH_TOZERO":
            threshold_type = cv2.THRESH_TOZERO
        elif threshold_type_str == "THRESH_TOZERO_INV":
            threshold_type = cv2.THRESH_TOZERO_INV

        t0 = time.perf_counter()
        gray = self.ensure_grayscale()
        t1 = time.perf_counter()
        _, thresh = cv2.threshold(gray, threshold_value, 255, threshold_type)
        t2 = time.perf_counter()
        self.current_image = thresh
        self.is_grayscale = True
        display_image = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
        t3 = time.perf_counter()
        self.display_image(display_image)
        t4 = time.perf_counter()
        self._log_timing(
            "Threshold",
            [
                ("lấy ảnh xám", t1 - t0),
                ("threshold", t2 - t1),
                ("GRAY2RGB + gán", t3 - t2),
                ("hiển thị", t4 - t3),
            ],
        )

    def apply_erosion(self):
        if self.current_image is None:
            return

        self.push_history()
        kernel_size = self.erosion_kernel.get()
        kernel = np.ones((kernel_size, kernel_size), np.uint8)

        t0 = time.perf_counter()
        eroded = cv2.erode(self.current_image, kernel, iterations=1)
        t1 = time.perf_counter()
        self.current_image = eroded
        if self.is_grayscale:
            display_image = cv2.cvtColor(eroded, cv2.COLOR_GRAY2RGB)
        else:
            display_image = cv2.cvtColor(eroded, cv2.COLOR_BGR2RGB)
        t2 = time.perf_counter()
        self.display_image(display_image)
        t3 = time.perf_counter()
        self._log_timing(
            "Erosion",
            [
                (f"erode k={kernel_size}", t1 - t0),
                ("BGR/RGB hiển thị", t2 - t1),
                ("hiển thị", t3 - t2),
            ],
        )

    def apply_dilation(self):
        if self.current_image is None:
            return

        self.push_history()
        kernel_size = self.dilation_kernel.get()
        kernel = np.ones((kernel_size, kernel_size), np.uint8)

        t0 = time.perf_counter()
        dilated = cv2.dilate(self.current_image, kernel, iterations=1)
        t1 = time.perf_counter()
        self.current_image = dilated
        if self.is_grayscale:
            display_image = cv2.cvtColor(dilated, cv2.COLOR_GRAY2RGB)
        else:
            display_image = cv2.cvtColor(dilated, cv2.COLOR_BGR2RGB)
        t2 = time.perf_counter()
        self.display_image(display_image)
        t3 = time.perf_counter()
        self._log_timing(
            "Dilation",
            [
                (f"dilate k={kernel_size}", t1 - t0),
                ("BGR/RGB hiển thị", t2 - t1),
                ("hiển thị", t3 - t2),
            ],
        )

    def apply_bilateral_blur(self):
        if self.current_image is None:
            return

        self.push_history()
        d = self.bilateral_diameter.get()
        sigma_color = self.bilateral_sigma_color.get()
        sigma_space = self.bilateral_sigma_space.get()

        t0 = time.perf_counter()
        blurred = cv2.bilateralFilter(self.current_image, d, sigma_color, sigma_space)
        t1 = time.perf_counter()
        self.current_image = blurred
        if self.is_grayscale:
            display_image = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
        else:
            display_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
        t2 = time.perf_counter()
        self.display_image(display_image)
        t3 = time.perf_counter()
        self._log_timing(
            "Bilateral",
            [
                ("bilateralFilter", t1 - t0),
                ("BGR/RGB hiển thị", t2 - t1),
                ("hiển thị", t3 - t2),
            ],
        )

    def apply_sharpening(self):
        if self.current_image is None:
            return

        self.push_history()
        strength = self.sharpen_strength.get()
        kernel = np.array([[-1, -1, -1], [-1, strength, -1], [-1, -1, -1]])

        t0 = time.perf_counter()
        sharpened = cv2.filter2D(self.current_image, -1, kernel)
        t1 = time.perf_counter()
        self.current_image = sharpened
        if self.is_grayscale:
            display_image = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)
        else:
            display_image = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
        t2 = time.perf_counter()
        self.display_image(display_image)
        t3 = time.perf_counter()
        self._log_timing(
            "Sharpen",
            [
                ("filter2D", t1 - t0),
                ("BGR/RGB hiển thị", t2 - t1),
                ("hiển thị", t3 - t2),
            ],
        )

    def apply_edge_detection(self):
        # This is redundant with Canny, so we can remove it or keep it for backward compatibility
        self.apply_canny()

    def save_image(self):
        if self.current_image is None:
            return

        t0 = time.perf_counter()
        cv2.imwrite(r"processed_image.png", self.current_image)
        t1 = time.perf_counter()
        self._log_timing("Lưu ảnh", [("imwrite processed_image.png", t1 - t0)])


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessingApp(root)
    root.mainloop()
