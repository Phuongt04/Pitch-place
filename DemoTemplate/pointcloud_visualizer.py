#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import cv2
import open3d as o3d

from python_base.PointCloud.PointCloud import convertToPointCloudOptimized


class LivePointCloudVisualizer:
    """Keeps OpenCV/Open3D windows alive and updates them per frame."""

    def __init__(
        self,
        visualizer: str = "both",
        opencv_wait_ms: int = 1,
        max_display_points: int = 40000,
        update_every: int = 2,
        point_size: float = 3.0,
    ):
        self.visualizer = visualizer
        self.opencv_wait_ms = opencv_wait_ms
        # Lower max_display_points / higher update_every => smoother drag
        self.max_display_points = max(1000, int(max_display_points))
        self.update_every = max(1, int(update_every))
        self.point_size = float(point_size)
        self._pcd = None
        self._o3d_vis = None
        self._o3d_window_ready = False
        self._o3d_geometry_added = False
        self._o3d_view_reset = False
        self._frame_counter = 0

    def _ensure_open3d_window(self, frame_number: int) -> None:
        if self._o3d_window_ready:
            return
        self._o3d_vis = _create_open3d_visualizer(frame_number, point_size=self.point_size)
        self._pcd = o3d.geometry.PointCloud()
        self._o3d_window_ready = True
        self._o3d_geometry_added = False
        self._o3d_view_reset = False

    def update(self, sensor_data, device_type: str, frame_number: int) -> bool:
        point_cloud = build_point_cloud(sensor_data, device_type)
        points = get_valid_points(point_cloud)

        if self.visualizer in ("opencv", "both"):
            if not visualize_opencv(sensor_data, point_cloud, frame_number, wait_ms=self.opencv_wait_ms):
                return False

        if self.visualizer in ("open3d", "both"):
            if points.size == 0:
                print("Frame {}: no valid points to visualize with Open3D.".format(frame_number))
            else:
                self._ensure_open3d_window(frame_number)
                self._frame_counter += 1
                should_refresh = (not self._o3d_geometry_added) or (
                    self._frame_counter % self.update_every == 0
                )

                if should_refresh:
                    display_points = _subsample_points(points, self.max_display_points)
                    first_add = not self._o3d_geometry_added
                    _update_open3d(
                        self._o3d_vis,
                        self._pcd,
                        display_points,
                        geometry_added=self._o3d_geometry_added,
                        reset_view=first_add or not self._o3d_view_reset,
                    )
                    self._o3d_geometry_added = True
                    self._o3d_view_reset = True
                else:
                    # Keep interaction responsive between geometry updates
                    _poll_open3d(self._o3d_vis)

        return True

    def close(self) -> None:
        cv2.destroyAllWindows()
        if self._o3d_vis is not None:
            self._o3d_vis.destroy_window()
            self._o3d_vis = None
            self._pcd = None
            self._o3d_window_ready = False
            self._o3d_geometry_added = False
            self._o3d_view_reset = False
            self._frame_counter = 0


def build_point_cloud(sensor_data, device_type: str) -> np.ndarray:
    """Convert sensor depth data to a (H, W, 3) point cloud in millimeters."""
    is_stereo = device_type == "Visionary-S"
    return convertToPointCloudOptimized(
        sensor_data.depthmap.distance,
        sensor_data.depthmap.confidence,
        sensor_data.cameraParams,
        is_stereo,
    )


def get_valid_points(point_cloud: np.ndarray) -> np.ndarray:
    """Return Nx3 array of valid (non-zero) points."""
    flat = point_cloud.reshape(-1, 3)
    valid = np.any(flat != 0, axis=1)
    return flat[valid]


def _depth_to_colormap(sensor_data, height: int, width: int):
    """
    Build depth colormap for display and keep the original metric depth map.

    Returns:
        colormap_bgr (H, W, 3) uint8
        depth_raw (H, W) float32  — original distance values (0 = invalid)
    """
    depth = np.array(sensor_data.depthmap.distance, dtype=np.float32).reshape(height, width)
    valid = depth > 0
    if not np.any(valid):
        empty_vis = np.zeros((height, width, 3), dtype=np.uint8)
        return empty_vis, depth.copy()

    depth_min = depth[valid].min()
    depth_max = depth[valid].max()
    depth_norm = np.zeros_like(depth, dtype=np.uint8)
    if depth_max > depth_min:
        depth_norm[valid] = ((depth[valid] - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
    else:
        depth_norm[valid] = 128
    colormap_bgr = cv2.applyColorMap(depth_norm, cv2.COLORMAP_HOT)
    return colormap_bgr, depth.copy()


def depth_to_colormap(sensor_data, height: int = None, width: int = None):
    """Public wrapper: returns (colormap_bgr, depth_raw)."""
    if height is None:
        height = sensor_data.cameraParams.height
    if width is None:
        width = sensor_data.cameraParams.width
    return _depth_to_colormap(sensor_data, height, width)


def _intensity_image(sensor_data, height: int, width: int) -> np.ndarray:
    intensity = np.array(sensor_data.depthmap.intensity, dtype=np.float32).reshape(height, width)
    valid = intensity > 0
    if not np.any(valid):
        return np.zeros((height, width, 3), dtype=np.uint8)

    intensity_min = intensity[valid].min()
    intensity_max = intensity[valid].max()
    gray = np.zeros((height, width), dtype=np.uint8)
    gray[valid] = ((intensity[valid] - intensity_min) / (intensity_max - intensity_min) * 255).astype(
        np.uint8
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _point_cloud_projection(
    points: np.ndarray, width: int = 640, height: int = 480, plane: str = "xz"
) -> np.ndarray:
    """Project valid 3D points onto X-Y, X-Z, or Y-Z plane."""
    canvas, raw_points_map = project_point_cloud(points, plane=plane, width=width, height=height)
    return canvas, raw_points_map


def project_point_cloud(
    points: np.ndarray, plane: str = "xz", width: int = 640, height: int = 480
) -> (np.ndarray, np.ndarray):
    """
    Project Nx3 points onto a 2D plane.
    plane: xy | xz | yz (also accepts X-Y, x-z, ...)
    Color is mapped from the remaining axis.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if points.size == 0:
        return canvas, None

    plane_key = plane.lower().replace("-", "")
    axis_map = {
        "xy": (0, 1, 2),  # u=x, v=y, color=z
        "xz": (0, 2, 1),  # u=x, v=z, color=y
        "yz": (1, 2, 0),  # u=y, v=z, color=x
    }
    if plane_key not in axis_map:
        plane_key = "xz"

    u_idx, v_idx, c_idx = axis_map[plane_key]
    u = points[:, u_idx]
    v = points[:, v_idx]
    c = points[:, c_idx]

    # Hai cột đầu biểu diễn mặt phẳng chiếu, cột cuối dùng để tô màu.
    coordinates = (u.reshape(-1, 1), v.reshape(-1, 1), c.reshape(-1, 1))
    raw_points_map = np.concatenate(coordinates, axis=1)

    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()
    if u_max == u_min or v_max == v_min:
        return canvas, raw_points_map

    u_px = ((u - u_min) / (u_max - u_min) * (width - 1)).astype(np.int32)
    v_px = ((v - v_min) / (v_max - v_min) * (height - 1)).astype(np.int32)

    c_min, c_max = c.min(), c.max()
    if c_max > c_min:
        c_norm = ((c - c_min) / (c_max - c_min) * 255).astype(np.uint8)
    else:
        c_norm = np.full(len(c), 128, dtype=np.uint8)

    colors = cv2.applyColorMap(c_norm.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    canvas[height - 1 - v_px, u_px] = colors
    return canvas, raw_points_map


def visualize_opencv(sensor_data, point_cloud: np.ndarray, frame_number: int, wait_ms: int = 0) -> bool:
    """
    Show depth, intensity, and X-Z projection with OpenCV.
    Returns False when the user presses 'q' or ESC.
    """
    height = sensor_data.cameraParams.height
    width = sensor_data.cameraParams.width
    valid_points = get_valid_points(point_cloud)

    depth_vis, _depth_raw = _depth_to_colormap(sensor_data, height, width)
    intensity_vis = _intensity_image(sensor_data, height, width)
    projection_vis, _ = _point_cloud_projection(valid_points)

    info = "Frame {} | valid points: {} | q/ESC=quit".format(frame_number, len(valid_points))
    for img in (depth_vis, intensity_vis, projection_vis):
        cv2.putText(img, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.imshow("Depth (OpenCV)", depth_vis)
    cv2.imshow("Intensity (OpenCV)", intensity_vis)
    cv2.imshow("Point Cloud X-Z Projection (OpenCV)", projection_vis)

    key = cv2.waitKey(wait_ms) & 0xFF
    if key in (ord("q"), 27):
        return False
    return True


def _colorize_by_depth(points: np.ndarray) -> np.ndarray:
    """Colorize all points by Z range; never leave them black by default."""
    z = points[:, 2]
    colors = np.full((len(points), 3), 0.7, dtype=np.float64)
    if len(points) == 0:
        return colors

    z_min = float(z.min())
    z_max = float(z.max())
    if z_max <= z_min:
        return colors

    z_norm = (z - z_min) / (z_max - z_min)
    turbo = cv2.applyColorMap((z_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
    # OpenCV BGR -> Open3D RGB, float in [0, 1]
    colors = turbo.reshape(-1, 3)[:, ::-1].astype(np.float64) / 255.0
    return colors


def _create_open3d_visualizer(frame_number: int, point_size: float = 3.0):
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name="Point Cloud (Open3D) - Live",
        width=960,
        height=720,
    )
    render_opt = vis.get_render_option()
    render_opt.point_size = float(point_size)
    # Light gray background so a dark cloud is still visible
    render_opt.background_color = np.array([0.85, 0.85, 0.88])
    print("Open3D live viewer ready at frame {}.".format(frame_number))
    return vis


def _subsample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    """Uniformly subsample points for smoother Open3D interaction."""
    if max_points <= 0 or len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
    return points[idx]


def _prepare_open3d_points(points: np.ndarray) -> np.ndarray:
    """
    Convert mm -> meters for Open3D camera defaults.
    Shape stays (N, 3).
    """
    return points.astype(np.float64) * 0.001


def _poll_open3d(vis, times: int = 3) -> None:
    for _ in range(max(1, times)):
        vis.poll_events()
        vis.update_renderer()


def _update_open3d(
    vis, pcd, points: np.ndarray, geometry_added: bool = False, reset_view: bool = False
) -> None:
    pts_m = _prepare_open3d_points(points)
    pcd.points = o3d.utility.Vector3dVector(pts_m)
    pcd.colors = o3d.utility.Vector3dVector(_colorize_by_depth(pts_m))

    if not geometry_added:
        # Add only AFTER points exist so bounding box / camera are valid
        vis.add_geometry(pcd, reset_bounding_box=True)
        reset_view = True
    else:
        vis.update_geometry(pcd)

    if reset_view:
        vis.reset_view_point(True)

    _poll_open3d(vis, times=2)


def visualize_open3d(point_cloud: np.ndarray, frame_number: int) -> None:
    """Show an interactive 3D point cloud viewer with Open3D."""
    points = get_valid_points(point_cloud)
    if points.size == 0:
        print("Frame {}: no valid points to visualize with Open3D.".format(frame_number))
        return

    pcd = o3d.geometry.PointCloud()
    pts_m = _prepare_open3d_points(points)
    pcd.points = o3d.utility.Vector3dVector(pts_m)
    pcd.colors = o3d.utility.Vector3dVector(_colorize_by_depth(pts_m))

    vis = _create_open3d_visualizer(frame_number)
    vis.add_geometry(pcd, reset_bounding_box=True)
    vis.reset_view_point(True)
    vis.run()
    vis.destroy_window()


def visualize_frame(
    sensor_data, device_type: str, frame_number: int, visualizer: str = "both", wait_ms: int = 0
) -> bool:
    """
    Visualize one frame using OpenCV, Open3D, or both.
    Returns False if the user requests to stop.
    """
    point_cloud = build_point_cloud(sensor_data, device_type)

    if visualizer in ("opencv", "both"):
        if not visualize_opencv(sensor_data, point_cloud, frame_number, wait_ms=wait_ms):
            cv2.destroyAllWindows()
            return False

    if visualizer in ("open3d", "both"):
        if visualizer == "both":
            cv2.destroyAllWindows()
        visualize_open3d(point_cloud, frame_number)

    if visualizer == "opencv":
        cv2.destroyAllWindows()

    return True


def close_visualizer() -> None:
    cv2.destroyAllWindows()


def create_live_visualizer(
    visualizer: str = "both",
    opencv_wait_ms: int = 1,
    max_display_points: int = 40000,
    update_every: int = 2,
    point_size: float = 3.0,
) -> LivePointCloudVisualizer:
    return LivePointCloudVisualizer(
        visualizer=visualizer,
        opencv_wait_ms=opencv_wait_ms,
        max_display_points=max_display_points,
        update_every=update_every,
        point_size=point_size,
    )
