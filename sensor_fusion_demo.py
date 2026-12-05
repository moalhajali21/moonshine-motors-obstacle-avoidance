import argparse
import csv
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np

# Reuse your tested Draft 2 vision pipeline directly
from camera_detector import (
    CONFIG_FILE,
    CameraObstacleDetector,
    VisionMode,
    VisionResult,
    load_config,
    lock_camera_focus,
    open_camera,
)

# Optional hardware imports (allows running with --no-tof or --no-sonar if a sensor is unplugged)
try:
    import board
    import adafruit_vl53l1x
except ImportError:
    board = None
    adafruit_vl53l1x = None

try:
    from gpiozero import DistanceSensor
except ImportError:
    DistanceSensor = None


@dataclass
class RangeReading:
    dist_in: Optional[float]
    raw_cm: Optional[float]
    timestamp: float
    healthy: bool
    status: str = "OK"

    def is_fresh(self, max_age_s: float = 0.5) -> bool:
        return self.healthy and self.dist_in is not None and (time.time() - self.timestamp) <= max_age_s


class TOFReader:
    """Non-blocking background reader for the TOF400C (VL53L1X) over I2C."""

    def __init__(self, distance_mode: int = 2, timing_budget_ms: int = 50, median_window: int = 3):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples = deque(maxlen=max(1, median_window))
        self._reading = RangeReading(None, None, 0.0, False, "DISABLED")
        self._vl53 = None

        if board is None or adafruit_vl53l1x is None:
            self._reading.status = "LIB_MISSING"
            return

        try:
            i2c = board.I2C()
            self._vl53 = adafruit_vl53l1x.VL53L1X(i2c)
            self._vl53.distance_mode = distance_mode      # 2 = Long (up to ~360 cm)
            self._vl53.timing_budget = timing_budget_ms   # 50 ms (~20 Hz)
            self._vl53.start_ranging()
            self._reading = RangeReading(None, None, time.time(), True, "INIT")
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
            print("TOF400C (VL53L1X) started in background thread.")
        except Exception as exc:
            self._reading = RangeReading(None, None, 0.0, False, f"ERR:{exc}")
            print(f"WARNING: TOF400C unavailable ({exc}). Running without laser sensor.")

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._vl53.data_ready:
                    dist_cm = self._vl53.distance
                    self._vl53.clear_interrupt()
                    now = time.time()
                    if dist_cm is not None and 2.0 <= dist_cm <= 400.0:
                        self._samples.append(float(dist_cm))
                        med_cm = statistics.median(self._samples)
                        with self._lock:
                            self._reading = RangeReading(
                                dist_in=round(med_cm / 2.54, 1),
                                raw_cm=round(med_cm, 1),
                                timestamp=now,
                                healthy=True,
                                status="OK",
                            )
                    else:
                        with self._lock:
                            self._reading = RangeReading(None, None, now, True, "OUT_OF_RANGE")
            except Exception as exc:
                with self._lock:
                    self._reading = RangeReading(None, None, time.time(), False, f"I2C_ERR")
                time.sleep(0.1)
                continue
            time.sleep(0.015)

    def get_reading(self) -> RangeReading:
        with self._lock:
            return self._reading

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._vl53 is not None:
            try:
                self._vl53.stop_ranging()
            except Exception:
                pass


class UltrasonicReader:
    """Non-blocking wrapper around gpiozero.DistanceSensor for 3.3V HC-SR04P."""

    def __init__(self, trigger_pin: int = 23, echo_pin: int = 24, max_dist_m: float = 4.0, label: str = "FRONT"):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reading = RangeReading(None, None, 0.0, False, "DISABLED")
        self._sensor = None
        self._max_dist_m = max_dist_m
        self.label = label

        if DistanceSensor is None:
            self._reading.status = "LIB_MISSING"
            return

        try:
            # queue_len=5 & partial=True give snappy smoothing without startup stall
            self._sensor = DistanceSensor(
                echo=echo_pin,
                trigger=trigger_pin,
                max_distance=max_dist_m,
                queue_len=5,
                partial=True,
            )
            self._reading = RangeReading(None, None, time.time(), True, "INIT")
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
            print(f"HC-SR04P [{label}] started on TRIG=GPIO{trigger_pin}, ECHO=GPIO{echo_pin}.")
        except Exception as exc:
            self._reading = RangeReading(None, None, 0.0, False, f"ERR:{exc}")
            print(f"WARNING: HC-SR04P [{label}] unavailable ({exc}).")

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                dist_m = float(self._sensor.distance)
                now = time.time()
                if dist_m >= (self._max_dist_m * 0.98):
                    with self._lock:
                        self._reading = RangeReading(None, None, now, True, "MAX_RANGE")
                else:
                    dist_cm = dist_m * 100.0
                    with self._lock:
                        self._reading = RangeReading(
                            dist_in=round(dist_cm / 2.54, 1),
                            raw_cm=round(dist_cm, 1),
                            timestamp=now,
                            healthy=True,
                            status="OK",
                        )
            except Exception:
                with self._lock:
                    self._reading = RangeReading(None, None, time.time(), False, "GPIO_ERR")
            time.sleep(0.06)

    def get_reading(self) -> RangeReading:
        with self._lock:
            return self._reading

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._sensor is not None:
            try:
                self._sensor.close()
            except Exception:
                pass


@dataclass
class FusedTelemetry:
    action: str
    steering_offset: float
    fused_dist_in: Optional[float]
    source: str
    cam_dist_in: Optional[float]
    tof_dist_in: Optional[float]
    sonar_dist_in: Optional[float]
    side_sonar_in: Optional[float]
    plush_absorption_flag: bool
    avoidance_elapsed_s: float
    er8_triggered: bool


class SensorFusionEngine:
    """Combines Arducam vision, TOF400C laser, and HC-SR04P sonar into one avoidance decision."""

    def __init__(self, stop_dist_in: float = 10.0, avoid_dist_in: float = 36.0, wall_warn_in: float = 18.0):
        self.stop_dist_in = stop_dist_in
        self.avoid_dist_in = avoid_dist_in
        self.wall_warn_in = wall_warn_in
        self._avoid_start_time: Optional[float] = None

    def fuse(
        self,
        vision: VisionResult,
        tof: RangeReading,
        sonar: RangeReading,
        side_sonar: Optional[RangeReading] = None,
    ) -> FusedTelemetry:
        tof_in = tof.dist_in if tof.is_fresh() else None
        sonar_in = sonar.dist_in if sonar.is_fresh() else None
        side_in = side_sonar.dist_in if (side_sonar and side_sonar.is_fresh()) else None

        primary = vision.obstacles[0] if vision.obstacles else None
        cam_in = primary.dist_in if primary else None

        # Detect classic plush/angled-surface sonar miss (laser sees target <= 36", sonar misses it)
        plush_flag = bool(
            tof_in is not None
            and tof_in <= self.avoid_dist_in
            and (sonar_in is None or sonar_in > tof_in + 10.0)
        )

        # Pass through non-obstacle modes unchanged (START_FLAG / PIT_APRILTAG)
        if vision.mode != VisionMode.TRACK_OBSTACLES.value:
            self._avoid_start_time = None
            return FusedTelemetry(
                action=vision.action,
                steering_offset=vision.steering_offset,
                fused_dist_in=tof_in,
                source=vision.mode,
                cam_dist_in=None,
                tof_dist_in=tof_in,
                sonar_dist_in=sonar_in,
                side_sonar_in=side_in,
                plush_absorption_flag=plush_flag,
                avoidance_elapsed_s=0.0,
                er8_triggered=False,
            )

        # 1. Select fused forward distance
        fused_in: Optional[float] = None
        source = "NONE"

        if primary is not None:
            near_center = abs(primary.lateral_offset) <= 0.40
            if near_center and tof_in is not None and tof_in <= (self.avoid_dist_in + 6.0):
                fused_in = tof_in
                if sonar_in is not None and abs(sonar_in - tof_in) <= 6.0:
                    source = "CAM+TOF+SONAR"
                else:
                    source = "CAM+TOF"
            else:
                fused_in = cam_in
                source = "CAM_ONLY"
        else:
            # Camera sees no colored car -> rangefinders watch for gray walls or dark hazards
            candidates = []
            if tof_in is not None and tof_in <= self.wall_warn_in:
                candidates.append((tof_in, "TOF_WALL"))
            if sonar_in is not None and sonar_in <= self.wall_warn_in:
                candidates.append((sonar_in, "SONAR_WALL"))
            if candidates:
                fused_in, source = min(candidates, key=lambda pair: pair[0])

        # 2. Hard proximity failsafe (any forward rangefinder <= stop_dist_in)
        rf_readings = [d for d in (tof_in, sonar_in) if d is not None]
        min_rf = min(rf_readings) if rf_readings else None

        action = vision.action
        steer = vision.steering_offset

        if min_rf is not None and min_rf <= self.stop_dist_in:
            fused_in = min_rf
            source = "PROXIMITY_STOP"
            action = "STOP_PROXIMITY"
            steer = 0.0
        elif primary is not None and fused_in is not None:
            # Re-evaluate urgency using the fused (laser-verified) distance
            if fused_in > self.avoid_dist_in:
                action = "TRACKING_FAR"
                steer = 0.0
            elif fused_in <= self.stop_dist_in:
                action = "STOP_PROXIMITY"
                steer = 0.0
            else:
                urgency = float(
                    np.clip(
                        (self.avoid_dist_in - fused_in)
                        / max(self.avoid_dist_in - self.stop_dist_in, 1.0),
                        0.35,
                        1.0,
                    )
                )
                # Keep camera's chosen direction, scale magnitude by fused distance
                sign = 1.0 if steer >= 0 else -1.0
                if action in ("CLEAR", "TRACKING_FAR"):
                    action = "STEER_RIGHT" if primary.lateral_offset < 0 else "STEER_LEFT"
                    sign = 1.0 if action == "STEER_RIGHT" else -1.0
                steer = round(sign * urgency, 3)
        elif fused_in is not None and source in ("TOF_WALL", "SONAR_WALL"):
            action = "WALL_AHEAD_AVOID"
            steer = -0.65  # Default leftward turn for counter-clockwise oval track

        # 3. Optional side-wall ultrasonic guard (prevents steering into a close side wall)
        if side_in is not None and side_in <= 6.0 and steer > 0:
            action = f"{action}_SIDE_GUARD"
            steer = round(steer * 0.3, 3)

        # 4. Track ER 8 (36" trigger) & ER 9 (<10s recovery timer)
        er8_triggered = fused_in is not None and fused_in <= self.avoid_dist_in
        avoiding = action not in ("CLEAR", "TRACKING_FAR")
        if avoiding:
            if self._avoid_start_time is None:
                self._avoid_start_time = time.time()
            elapsed = time.time() - self._avoid_start_time
        else:
            self._avoid_start_time = None
            elapsed = 0.0

        return FusedTelemetry(
            action=action,
            steering_offset=steer,
            fused_dist_in=fused_in,
            source=source,
            cam_dist_in=cam_in,
            tof_dist_in=tof_in,
            sonar_dist_in=sonar_in,
            side_sonar_in=side_in,
            plush_absorption_flag=plush_flag,
            avoidance_elapsed_s=round(elapsed, 1),
            er8_triggered=er8_triggered,
        )


def _fmt_dist(val: Optional[float], fallback: str = "--") -> str:
    return f"{val:5.1f}in" if val is not None else f"{fallback:>7}"


def _draw_bar(img: np.ndarray, x: int, y: int, w: int, h: int, dist_in: Optional[float], max_in: float = 48.0) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), -1)
    if dist_in is None:
        return
    ratio = float(np.clip(dist_in / max_in, 0.0, 1.0))
    fill_w = int(w * ratio)
    if dist_in <= 10.0:
        color = (0, 50, 255)      # Red: stop zone
    elif dist_in <= 36.0:
        color = (0, 200, 255)     # Yellow/amber: ER 8 active avoidance zone
    else:
        color = (0, 220, 0)       # Green: clear
    cv2.rectangle(img, (x, y), (x + fill_w, y + h), color, -1)
    # 36-inch ER 8 tick mark
    tick_x = x + int(w * (36.0 / max_in))
    cv2.line(img, (tick_x, y - 2), (tick_x, y + h + 2), (255, 255, 255), 1)


def draw_fusion_hud(
    frame: np.ndarray,
    fused: FusedTelemetry,
    tof: RangeReading,
    sonar: RangeReading,
    logging_active: bool,
) -> np.ndarray:
    """Draw bottom sensor-fusion telemetry panel onto the annotated camera frame."""
    out = frame
    h, w = out.shape[:2]
    panel_h = 92
    y0 = h - panel_h

    overlay = out.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    cv2.line(out, (0, y0), (w, y0), (90, 90, 90), 1)

    # Row 1: Raw vs Fused distance readouts
    cam_txt = _fmt_dist(fused.cam_dist_in)
    tof_txt = _fmt_dist(fused.tof_dist_in, tof.status[:7])
    son_txt = _fmt_dist(fused.sonar_dist_in, sonar.status[:7])
    fus_txt = _fmt_dist(fused.fused_dist_in)

    cv2.putText(out, f"CAM: {cam_txt}", (10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"TOF: {tof_txt}", (145, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 180, 0), 1, cv2.LINE_AA)
    cv2.putText(out, f"SONAR: {son_txt}", (285, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 140, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"FUSED: {fus_txt}", (455, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

    # Row 2: Visual 0-48" rangefinder bar gauges with white 36" ER 8 marker
    cv2.putText(out, "TOF 0-48\"", (10, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
    _draw_bar(out, 85, y0 + 38, 175, 11, fused.tof_dist_in)

    cv2.putText(out, "SON 0-48\"", (280, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
    _draw_bar(out, 355, y0 + 38, 175, 11, fused.sonar_dist_in)

    # Row 3: Source, ER 8 / ER 9 timer, plush diagnostic, and CSV log status
    er8_str = "ER8:36in ACTIVE" if fused.er8_triggered else "ER8:CLEAR"
    er8_col = (0, 180, 255) if fused.er8_triggered else (0, 220, 0)
    cv2.putText(out, f"SRC:{fused.source} | {er8_str}", (10, y0 + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.45, er8_col, 1, cv2.LINE_AA)

    if fused.avoidance_elapsed_s > 0.0:
        t_col = (0, 230, 0) if fused.avoidance_elapsed_s < 10.0 else (0, 40, 255)
        cv2.putText(
            out, f"ER9:{fused.avoidance_elapsed_s:.1f}s/10s", (295, y0 + 76),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, t_col, 1, cv2.LINE_AA
        )
    elif fused.plush_absorption_flag:
        cv2.putText(
            out, "PLUSH/ANGLE: TOF>SONAR", (290, y0 + 76),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1, cv2.LINE_AA
        )

    if logging_active:
        cv2.circle(out, (w - 88, y0 + 71), 5, (0, 0, 255), -1)
        cv2.putText(out, "REC CSV", (w - 78, y0 + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    if fused.side_sonar_in is not None:
        cv2.putText(
            out, f"SIDE:{fused.side_sonar_in:.1f}in", (w - 102, y0 + 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 255, 180), 1, cv2.LINE_AA
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Moonshine Motors Live Sensor Fusion Demo")
    parser.add_argument("--cam", default="0", help="Camera index or /dev/v4l/by-id/... path")
    parser.add_argument("--focus", type=int, default=None, help="Optional v4l2 motorized focus lock")
    parser.add_argument("--no-tof", action="store_true", help="Disable TOF400C laser sensor")
    parser.add_argument("--no-sonar", action="store_true", help="Disable front HC-SR04P ultrasonic sensor")
    parser.add_argument("--side-sonar", action="store_true", help="Enable 2nd HC-SR04P on TRIG=27, ECHO=22")
    args = parser.parse_args()

    config = load_config(CONFIG_FILE)
    if args.focus is not None:
        config["focus_absolute"] = args.focus

    cap = open_camera(args.cam, int(config["frame_w"]), int(config["frame_h"]), fps=30)
    lock_camera_focus(args.cam, int(config["focus_absolute"]))

    detector = CameraObstacleDetector(config)
    fusion = SensorFusionEngine(
        stop_dist_in=float(config.get("stop_dist_in", 10.0)),
        avoid_dist_in=float(config.get("avoid_dist_in", 36.0)),
    )

    tof_reader = None if args.no_tof else TOFReader(distance_mode=2, timing_budget_ms=50)
    sonar_reader = None if args.no_sonar else UltrasonicReader(trigger_pin=23, echo_pin=24, label="FRONT")
    side_reader = UltrasonicReader(trigger_pin=27, echo_pin=22, label="SIDE") if args.side_sonar else None

    mode = VisionMode.TRACK_OBSTACLES
    show_mask = False
    csv_file = None
    csv_writer = None
    prev_time = time.time()

    print(
        "Sensor Fusion Demo running!\n"
        "Hotkeys: [1] Obstacles | [2] Start Flag | [3] AprilTag | "
        "[l] Toggle CSV Benchmark Log | [m] Toggle Mask | [q] Quit"
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            vision_res, mask = detector.process_frame(frame, mode=mode)

            now = time.time()
            vision_res.fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            tof_rd = tof_reader.get_reading() if tof_reader else RangeReading(None, None, 0.0, False, "OFF")
            son_rd = sonar_reader.get_reading() if sonar_reader else RangeReading(None, None, 0.0, False, "OFF")
            side_rd = side_reader.get_reading() if side_reader else None

            fused = fusion.fuse(vision_res, tof_rd, son_rd, side_rd)

            # Update top HUD banner with the fused action & steering command
            vision_res.action = fused.action
            vision_res.steering_offset = fused.steering_offset

            annotated = detector.draw_overlay(frame, vision_res)
            annotated = draw_fusion_hud(annotated, fused, tof_rd, son_rd, logging_active=(csv_writer is not None))

            if csv_writer is not None:
                csv_writer.writerow([
                    f"{now:.3f}",
                    fused.cam_dist_in if fused.cam_dist_in is not None else "",
                    fused.tof_dist_in if fused.tof_dist_in is not None else "",
                    fused.sonar_dist_in if fused.sonar_dist_in is not None else "",
                    fused.fused_dist_in if fused.fused_dist_in is not None else "",
                    fused.source,
                    fused.action,
                    fused.steering_offset,
                    int(fused.plush_absorption_flag),
                    f"{vision_res.fps:.1f}",
                ])

            cv2.imshow("Moonshine Motors - Sensor Fusion Demo", annotated)
            if show_mask:
                cv2.imshow("Debug Mask", mask)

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
                    cv2.destroyWindow("Debug Mask")
            elif key == ord("l"):
                if csv_writer is None:
                    fname = f"fusion_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    csv_file = open(fname, "w", newline="", encoding="utf-8")
                    csv_writer = csv.writer(csv_file)
                    csv_writer.writerow([
                        "timestamp", "cam_in", "tof_in", "sonar_in", "fused_in",
                        "source", "action", "steering_offset", "plush_flag", "fps",
                    ])
                    print(f"Started CSV logging -> {fname}")
                else:
                    csv_file.close()
                    csv_file = None
                    csv_writer = None
                    print("Stopped CSV logging.")
    finally:
        if csv_file is not None:
            csv_file.close()
        if tof_reader is not None:
            tof_reader.close()
        if sonar_reader is not None:
            sonar_reader.close()
        if side_reader is not None:
            side_reader.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
