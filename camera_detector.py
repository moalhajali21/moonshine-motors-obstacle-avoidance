import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Optional AprilTag 41h12 support (install with: pip install pupil-apriltags)
try:
    from pupil_apriltags import Detector as AprilTagDetector
except ImportError:
    AprilTagDetector = None

CONFIG_FILE = "vision_config.json"


class VisionMode(str, Enum):
    TRACK_OBSTACLES = "TRACK_OBSTACLES"
    START_FLAG = "START_FLAG"
    PIT_APRILTAG = "PIT_APRILTAG"


DEFAULT_CONFIG = {
    # --- HSV Obstacle Thresholds (tuned for Yellow, Orange, Red, and Blue cars) ---
    "h_min": 0,
    "h_max": 179,
    "s_min": 95,
    "s_max": 255,
    "v_min": 70,        # Keep <= 120 so Blue and Red cars aren't dropped in shadow
    "v_max": 255,
    # Exclude green hue band so the Green Start Flag never registers as an obstacle
    "exclude_green_h_min": 42,
    "exclude_green_h_max": 88,

    # --- Contour & Shape Filtering ---
    "min_area": 500,          # ~2000-2800 px^2 expected for bus at 36"
    "min_aspect_ratio": 0.50, # Rejects flat 27.1mm x 68.2mm TPU spare tires (ratio ~0.40)
    "max_aspect_ratio": 2.20,
    "wheel_pad_pct": 0.20,    # Pad each horizontal side 20% to cover white plastic wheels

    # --- Camera Intrinsics & Adjustable Mount Geometry ---
    "frame_w": 640,
    "frame_h": 480,
    "hfov_deg": 60.0,
    "vfov_deg": 47.0,
    "focal_px_override": 0.0, # 0.0 = derive from FOV (~552 px); press 'c' at 36" to lock measured value
    "camera_height_mm": 35.0, # Update once moved to printed + swivel mount
    "camera_tilt_deg": 0.0,   # Positive = pitched downward; 0.0 = level ahead
    "roi_top_pct": 25,        # Adjustable crop above track horizon
    "focus_absolute": -1,     # -1 = leave auto; >= 0 = lock motorized focus via v4l2-ctl

    # --- Physical Vehicle & Track Constants ---
    "car_height_mm": 96.0,
    "car_width_mm": 112.6,
    "car_length_mm": 114.8,
    "chassis_width_in": 11.0, # Update from your CAD STL outer width
    "track_lane_corridor_in": 20.0, # 2" + 16" quadrant + 2" straightaway width
    "stop_dist_in": 10.0,
    "avoid_dist_in": 36.0,

    # --- Lane Fallback Splits (used when no white track divider is visible) ---
    "left_split_pct": 35,
    "right_split_pct": 65,

    # --- White Divider Detection (low saturation, high brightness) ---
    "white_s_max": 55,
    "white_v_min": 185,
    "white_min_area": 300,

    # --- Start Flag Mode Thresholds ---
    "flag_min_area": 1500,
    "flag_clear_frames": 6,   # Consecutive frames without green flag to confirm race start
}


@dataclass
class ObstacleDetection:
    raw_bbox: Tuple[int, int, int, int]    # Colored fabric core (x, y, w, h)
    padded_bbox: Tuple[int, int, int, int] # Includes white wheel clearance
    center: Tuple[int, int]
    area: float
    confidence: float
    dist_in: float
    lateral_offset: float                  # -1.0 (far left) to +1.0 (far right)
    zone: str                              # "LEFT", "CENTER", "RIGHT"
    lane_rel_line: str                     # "LEFT_OF_LINE", "RIGHT_OF_LINE", "ON_LINE", "NO_LINE"


@dataclass
class VisionResult:
    mode: str
    action: str                            # e.g., CLEAR, STEER_LEFT, STEER_RIGHT, STOP, GO, WAIT_FLAG
    steering_offset: float                 # Continuous -1.0 (steer left) to +1.0 (steer right)
    obstacles: List[ObstacleDetection]
    white_line_x: Optional[int]            # Detected white divider X coordinate near bottom of ROI
    flag_present: Optional[bool] = None
    apriltag_id: Optional[int] = None      # Assigned pit box ID (1, 2, or 3)
    fps: float = 0.0

    def to_telemetry_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "action": self.action,
            "steering_offset": round(self.steering_offset, 3),
            "obstacle_count": len(self.obstacles),
            "primary": asdict(self.obstacles[0]) if self.obstacles else None,
            "white_line_x": self.white_line_x,
            "flag_present": self.flag_present,
            "apriltag_id": self.apriltag_id,
            "fps": round(self.fps, 1),
        }


class CameraObstacleDetector:
    """Multi-mode OpenCV vision pipeline for Moonshine Motors (Pi 400 / Pi 4B)."""

    def __init__(self, config: Optional[dict] = None):
        self.config = DEFAULT_CONFIG.copy()
        if config:
            self.config.update(config)

        # Two-stage morphology: small open kills pixel speckle, larger close bridges stripes/windows
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        self._line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9))

        self._flag_gone_streak = 0
        self._at_detector = None
        if AprilTagDetector is not None:
            self._at_detector = AprilTagDetector(
                families="tagStandard41h12",
                nthreads=2,
                quad_decimate=1.5,
                refine_edges=1,
            )

    @property
    def focal_length_y(self) -> float:
        override = float(self.config.get("focal_px_override", 0.0))
        if override > 50.0:
            return override
        h = float(self.config["frame_h"])
        vfov = float(self.config["vfov_deg"])
        return (h / 2.0) / math.tan(math.radians(vfov / 2.0))

    @property
    def horizon_y(self) -> int:
        """Estimated horizon pixel row from camera tilt (positive tilt = downward)."""
        h = float(self.config["frame_h"])
        tilt = float(self.config["camera_tilt_deg"])
        y = (h / 2.0) - self.focal_length_y * math.tan(math.radians(tilt))
        return int(np.clip(y, 0, h - 1))

    def calibrate_focal_from_height(self, pixel_height: int, known_dist_in: float) -> float:
        """Compute and store measured focal length in pixels from a live car reading."""
        known_dist_mm = known_dist_in * 25.4
        car_h_mm = float(self.config["car_height_mm"])
        fy = (pixel_height * known_dist_mm) / car_h_mm
        self.config["focal_px_override"] = round(fy, 2)
        return self.config["focal_px_override"]

    def _build_obstacle_mask(self, hsv_roi: np.ndarray) -> np.ndarray:
        h_min, h_max = int(self.config["h_min"]), int(self.config["h_max"])
        s_min, s_max = int(self.config["s_min"]), int(self.config["s_max"])
        v_min, v_max = int(self.config["v_min"]), int(self.config["v_max"])

        if h_min <= h_max:
            mask = cv2.inRange(hsv_roi, (h_min, s_min, v_min), (h_max, s_max, v_max))
        else:
            m1 = cv2.inRange(hsv_roi, (0, s_min, v_min), (h_max, s_max, v_max))
            m2 = cv2.inRange(hsv_roi, (h_min, s_min, v_min), (179, s_max, v_max))
            mask = cv2.bitwise_or(m1, m2)

        # Exclude the Green Start Flag hue band so it doesn't trigger false obstacle alerts
        g_min = int(self.config["exclude_green_h_min"])
        g_max = int(self.config["exclude_green_h_max"])
        if 0 <= g_min < g_max <= 179:
            green_mask = cv2.inRange(hsv_roi, (g_min, 60, 40), (g_max, 255, 255))
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(green_mask))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close_kernel, iterations=2)
        return mask

    def _detect_white_divider_x(self, hsv_roi: np.ndarray, roi_h: int) -> Optional[int]:
        """Find the painted white straightaway lane divider in the lower track ROI."""
        s_max = int(self.config["white_s_max"])
        v_min = int(self.config["white_v_min"])
        white_mask = cv2.inRange(hsv_roi, (0, 0, v_min), (179, s_max, 255))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._line_kernel, iterations=1)

        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_x = None
        best_score = 0.0
        min_area = float(self.config["white_min_area"])

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            # Lane divider should be elongated vertically/diagonally and extend into the lower ROI
            if h < roi_h * 0.25 or (w > h * 1.4):
                continue
            score = area * (h / max(float(w), 1.0))
            if score > best_score:
                best_score = score
                best_x = x + w // 2
        return best_x

    def process_frame(
        self, frame: np.ndarray, mode: VisionMode = VisionMode.TRACK_OBSTACLES
    ) -> Tuple[VisionResult, np.ndarray]:
        if mode == VisionMode.START_FLAG:
            return self._process_start_flag(frame)
        if mode == VisionMode.PIT_APRILTAG:
            return self._process_apriltag(frame)
        return self._process_obstacles(frame)

    def _process_obstacles(self, frame: np.ndarray) -> Tuple[VisionResult, np.ndarray]:
        frame_h, frame_w = frame.shape[:2]
        roi_y = int(frame_h * (self.config["roi_top_pct"] / 100.0))
        left_x = int(frame_w * (self.config["left_split_pct"] / 100.0))
        right_x = int(frame_w * (self.config["right_split_pct"] / 100.0))

        roi = frame[roi_y:frame_h, 0:frame_w]
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv_roi = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        roi_mask = self._build_obstacle_mask(hsv_roi)
        white_line_x = self._detect_white_divider_x(hsv_roi, roi.shape[0])

        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[ObstacleDetection] = []

        min_area = float(self.config["min_area"])
        min_ar = float(self.config["min_aspect_ratio"])
        max_ar = float(self.config["max_aspect_ratio"])
        wheel_pad = float(self.config["wheel_pad_pct"])
        car_h_mm = float(self.config["car_height_mm"])
        fy = self.focal_length_y

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = h / max(float(w), 1.0)
            if aspect_ratio < min_ar or aspect_ratio > max_ar:
                continue

            full_y = y + roi_y
            pad_px = int(round(w * wheel_pad))
            px1 = max(0, x - pad_px)
            px2 = min(frame_w - 1, x + w + pad_px)
            pw = max(1, px2 - px1)

            cx = px1 + pw // 2
            cy = full_y + h // 2

            # Monocular distance using height (96mm stays consistent across yaw angles)
            dist_mm = (fy * car_h_mm) / max(float(h), 1.0)
            dist_in = round(dist_mm / 25.4, 1)

            hull_area = max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
            solidity = min(area / hull_area, 1.0)
            extent = min(area / max(float(w * h), 1.0), 1.0)
            confidence = round(0.6 * solidity + 0.4 * extent, 2)

            lateral_offset = round((cx - (frame_w / 2.0)) / (frame_w / 2.0), 3)

            if cx < left_x:
                zone = "LEFT"
            elif cx > right_x:
                zone = "RIGHT"
            else:
                zone = "CENTER"

            if white_line_x is None:
                lane_rel = "NO_LINE"
            elif px2 < white_line_x:
                lane_rel = "LEFT_OF_LINE"
            elif px1 > white_line_x:
                lane_rel = "RIGHT_OF_LINE"
            else:
                lane_rel = "ON_LINE"

            detections.append(
                ObstacleDetection(
                    raw_bbox=(x, full_y, w, h),
                    padded_bbox=(px1, full_y, pw, h),
                    center=(cx, cy),
                    area=area,
                    confidence=confidence,
                    dist_in=dist_in,
                    lateral_offset=lateral_offset,
                    zone=zone,
                    lane_rel_line=lane_rel,
                )
            )

        # Closest obstacle first (smallest estimated distance)
        detections.sort(key=lambda d: d.dist_in)
        action, steer = self._decide_avoidance(detections, white_line_x, frame_w)

        full_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        full_mask[roi_y:frame_h, 0:frame_w] = roi_mask

        return (
            VisionResult(
                mode=VisionMode.TRACK_OBSTACLES.value,
                action=action,
                steering_offset=steer,
                obstacles=detections,
                white_line_x=white_line_x,
            ),
            full_mask,
        )

    def _decide_avoidance(
        self,
        detections: List[ObstacleDetection],
        white_line_x: Optional[int],
        frame_w: int,
    ) -> Tuple[str, float]:
        if not detections:
            return "CLEAR", 0.0

        primary = detections[0]
        if primary.dist_in > float(self.config["avoid_dist_in"]):
            return "TRACKING_FAR", 0.0

        if primary.dist_in <= float(self.config["stop_dist_in"]):
            return "STOP_PROXIMITY", 0.0

        # Scale steering intensity smoothly as obstacle gets closer (0.35 -> 1.0)
        urgency = np.clip(
            (float(self.config["avoid_dist_in"]) - primary.dist_in)
            / max(float(self.config["avoid_dist_in"]) - float(self.config["stop_dist_in"]), 1.0),
            0.35,
            1.0,
        )

        # Prefer lane-divider geometry when the white line is visible
        if white_line_x is not None and primary.lane_rel_line in ("LEFT_OF_LINE", "RIGHT_OF_LINE"):
            if primary.lane_rel_line == "LEFT_OF_LINE":
                return "SHIFT_RIGHT_LANE", float(urgency)
            return "SHIFT_LEFT_LANE", float(-urgency)

        # Desk / fallback mode using lateral zone
        if primary.zone == "LEFT":
            return "STEER_RIGHT", float(urgency)
        if primary.zone == "RIGHT":
            return "STEER_LEFT", float(-urgency)
        return (
            ("STEER_RIGHT", float(urgency))
            if primary.center[0] < (frame_w // 2)
            else ("STEER_LEFT", float(-urgency))
        )

    def _process_start_flag(self, frame: np.ndarray) -> Tuple[VisionResult, np.ndarray]:
        """Watch for the Green Start Flag to lift out of the frame to trigger race start."""
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        g_min = int(self.config["exclude_green_h_min"])
        g_max = int(self.config["exclude_green_h_max"])
        mask = cv2.inRange(hsv, (g_min, 80, 50), (g_max, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel, iterations=2)

        green_area = float(cv2.countNonZero(mask))
        flag_present = green_area >= float(self.config["flag_min_area"])

        if flag_present:
            self._flag_gone_streak = 0
            action = "WAIT_GREEN_FLAG"
        else:
            self._flag_gone_streak += 1
            action = (
                "RACE_START_GO"
                if self._flag_gone_streak >= int(self.config["flag_clear_frames"])
                else "VERIFYING_FLAG_LIFT"
            )

        return (
            VisionResult(
                mode=VisionMode.START_FLAG.value,
                action=action,
                steering_offset=0.0,
                obstacles=[],
                white_line_x=None,
                flag_present=flag_present,
            ),
            mask,
        )

    def _process_apriltag(self, frame: np.ndarray) -> Tuple[VisionResult, np.ndarray]:
        """Decode AprilTag tagStandard41h12 (IDs 1-3) for Pit Box assignment."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tag_id = None
        action = "SEARCHING_TAG"

        if self._at_detector is None:
            action = "INSTALL_PUPIL_APRILTAGS"
        else:
            tags = self._at_detector.detect(gray)
            for tag in tags:
                if tag.tag_id in (1, 2, 3):
                    tag_id = int(tag.tag_id)
                    action = f"ASSIGNED_PIT_BOX_{tag_id}"
                    break

        return (
            VisionResult(
                mode=VisionMode.PIT_APRILTAG.value,
                action=action,
                steering_offset=0.0,
                obstacles=[],
                white_line_x=None,
                apriltag_id=tag_id,
            ),
            gray,
        )

    def draw_overlay(self, frame: np.ndarray, result: VisionResult) -> np.ndarray:
        out = frame.copy()
        frame_h, frame_w = out.shape[:2]
        roi_y = int(frame_h * (self.config["roi_top_pct"] / 100.0))
        left_x = int(frame_w * (self.config["left_split_pct"] / 100.0))
        right_x = int(frame_w * (self.config["right_split_pct"] / 100.0))
        hor_y = self.horizon_y

        # Horizon line & ROI boundary
        cv2.line(out, (0, hor_y), (frame_w, hor_y), (90, 90, 90), 1)
        cv2.line(out, (0, roi_y), (frame_w, roi_y), (255, 200, 0), 1)
        cv2.putText(
            out,
            f"ROI ({self.config['roi_top_pct']}%) | H:{self.config['camera_height_mm']:.0f}mm T:{self.config['camera_tilt_deg']:.0f}deg",
            (8, max(roi_y - 6, 52)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 200, 0),
            1,
            cv2.LINE_AA,
        )

        if result.mode == VisionMode.TRACK_OBSTACLES.value:
            # Draw white divider line if detected, else draw fallback lane guides
            if result.white_line_x is not None:
                cv2.line(out, (result.white_line_x, roi_y), (result.white_line_x, frame_h), (255, 255, 255), 2)
                cv2.putText(
                    out, "DIVIDER", (result.white_line_x + 4, frame_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
                )
            else:
                cv2.line(out, (left_x, roi_y), (left_x, frame_h), (110, 110, 110), 1)
                cv2.line(out, (right_x, roi_y), (right_x, frame_h), (110, 110, 110), 1)

            for idx, det in enumerate(result.obstacles):
                rx, ry, rw, rh = det.raw_bbox
                px, py, pw, ph = det.padded_bbox
                is_primary = idx == 0
                box_color = (0, 0, 255) if is_primary else (0, 165, 255)

                # Thin inner box = colored fabric core; Thick outer box = full wheel-to-wheel clearance
                cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 1)
                cv2.rectangle(out, (px, py), (px + pw, py + ph), box_color, 3 if is_primary else 2)
                cv2.circle(out, det.center, 4, box_color, -1)

                lane_tag = det.lane_rel_line if det.lane_rel_line != "NO_LINE" else det.zone
                label = f"{det.dist_in:.1f}in | {int(det.confidence*100)}% | {lane_tag}"
                cv2.putText(
                    out, label, (px, max(py - 8, roi_y + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, box_color, 2, cv2.LINE_AA
                )

        # Top HUD banner
        banner = out.copy()
        cv2.rectangle(banner, (0, 0), (frame_w, 42), (20, 20, 20), -1)
        cv2.addWeighted(banner, 0.72, out, 0.28, 0, out)

        ok_actions = ("CLEAR", "TRACKING_FAR", "RACE_START_GO")
        cmd_color = (0, 230, 0) if result.action in ok_actions else (0, 80, 255)
        cv2.putText(
            out, f"[{result.mode[:5]}] {result.action} ({result.steering_offset:+.2f})",
            (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, cmd_color, 2, cv2.LINE_AA
        )
        cv2.putText(
            out, f"f:{self.focal_length_y:.0f} | FPS:{result.fps:.1f}",
            (frame_w - 175, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA
        )
        return out


def lock_camera_focus(cam_arg: str, focus_val: int) -> None:
    """Lock motorized focus on Arducam IMX219 USB via v4l2-ctl to prevent hunting."""
    if focus_val < 0:
        return
    dev = f"/dev/video{cam_arg}" if cam_arg.isdigit() else cam_arg
    try:
        subprocess.run(
            ["v4l2-ctl", "-d", dev, "-c", "focus_automatic_continuous=0", "-c", f"focus_absolute={focus_val}"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Locked motorized focus on {dev} to {focus_val}")
    except Exception as exc:
        print(f"Note: Could not lock focus via v4l2-ctl ({exc}). Check 'v4l2-ctl -d {dev} --list-ctrls'.")


def load_config(path: str) -> dict:
    cfg = DEFAULT_CONFIG.copy()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user_data = json.load(f)
        cfg.update(user_data)
        print(f"Loaded config from {path}")
        if cfg["v_min"] > 140:
            print(
                f"WARNING: v_min={cfg['v_min']} is high. It works on the yellow bus, "
                "but will likely miss the blue and red competition cars. Try lowering v_min to 65-95."
            )
    return cfg


def save_config(path: str, config: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to {path}")


def setup_trackbars(window_name: str, config: dict) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 420, 380)
    cv2.createTrackbar("H min", window_name, int(config["h_min"]), 179, lambda _: None)
    cv2.createTrackbar("H max", window_name, int(config["h_max"]), 179, lambda _: None)
    cv2.createTrackbar("S min", window_name, int(config["s_min"]), 255, lambda _: None)
    cv2.createTrackbar("S max", window_name, int(config["s_max"]), 255, lambda _: None)
    cv2.createTrackbar("V min", window_name, int(config["v_min"]), 255, lambda _: None)
    cv2.createTrackbar("V max", window_name, int(config["v_max"]), 255, lambda _: None)
    cv2.createTrackbar("Min Area", window_name, int(config["min_area"]), 15000, lambda _: None)
    cv2.createTrackbar("ROI Top %", window_name, int(config["roi_top_pct"]), 75, lambda _: None)


def read_trackbars(window_name: str, config: dict) -> None:
    config["h_min"] = cv2.getTrackbarPos("H min", window_name)
    config["h_max"] = cv2.getTrackbarPos("H max", window_name)
    config["s_min"] = cv2.getTrackbarPos("S min", window_name)
    config["s_max"] = cv2.getTrackbarPos("S max", window_name)
    config["v_min"] = cv2.getTrackbarPos("V min", window_name)
    config["v_max"] = cv2.getTrackbarPos("V max", window_name)
    config["min_area"] = max(cv2.getTrackbarPos("Min Area", window_name), 100)
    config["roi_top_pct"] = cv2.getTrackbarPos("ROI Top %", window_name)


def open_camera(cam_arg: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    source = int(cam_arg) if cam_arg.isdigit() else cam_arg
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera '{cam_arg}'. Check ls -l /dev/v4l/by-id/")
    return cap


def main() -> None:
    parser = argparse.ArgumentParser(description="Moonshine Motors Draft 2 Vision Pipeline")
    parser.add_argument("--cam", default="0", help="Camera index or /dev/v4l/by-id/... path")
    parser.add_argument("--tune", action="store_true", help="Open live HSV/ROI calibration sliders")
    parser.add_argument("--focus", type=int, default=None, help="Lock motorized focus value (v4l2-ctl)")
    parser.add_argument("--cal-dist", type=float, default=36.0, help="Known distance (in) when pressing 'c'")
    args = parser.parse_args()

    config = load_config(CONFIG_FILE)
    if args.focus is not None:
        config["focus_absolute"] = args.focus

    cap = open_camera(args.cam, int(config["frame_w"]), int(config["frame_h"]), fps=30)
    lock_camera_focus(args.cam, int(config["focus_absolute"]))

    detector = CameraObstacleDetector(config)
    mode = VisionMode.TRACK_OBSTACLES

    tuner_win = "HSV Tuner"
    if args.tune:
        setup_trackbars(tuner_win, detector.config)

    show_mask = args.tune
    prev_time = time.time()
    print(
        "Hotkeys: [1] Obstacles | [2] Start Flag | [3] AprilTag | "
        "[c] Calibrate f_px at --cal-dist | [m] Mask | [s] Save | [q] Quit"
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            if args.tune:
                read_trackbars(tuner_win, detector.config)

            result, mask = detector.process_frame(frame, mode=mode)

            now = time.time()
            result.fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            overlay = detector.draw_overlay(frame, result)
            cv2.imshow("Arducam Vision Pipeline (Draft 2)", overlay)

            if show_mask:
                cv2.imshow("Mask / Debug", mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("1"):
                mode = VisionMode.TRACK_OBSTACLES
            elif key == ord("2"):
                mode = VisionMode.START_FLAG
            elif key == ord("3"):
                mode = VisionMode.PIT_APRILTAG
            elif key == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow("Mask / Debug")
            elif key == ord("c"):
                if result.obstacles:
                    raw_h = result.obstacles[0].raw_bbox[3]
                    new_fy = detector.calibrate_focal_from_height(raw_h, args.cal_dist)
                    print(f"Calibrated focal_px_override={new_fy} from raw_h={raw_h}px at {args.cal_dist}in")
                    save_config(CONFIG_FILE, detector.config)
                else:
                    print("No obstacle detected to calibrate against.")
            elif key == ord("s"):
                save_config(CONFIG_FILE, detector.config)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
