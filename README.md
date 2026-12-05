# Moonshine Motors (Team 08) — Obstacle Avoidance System
**IEEE SoutheastCon 2027 Hardware Competition | University of Kentucky ECE Senior Design**  
Sub-Project Lead: Moe Alhajali

## Overview
First-semester prototype code for the autonomous racing robot's Obstacle Avoidance System, built and tested on a Raspberry Pi 400 testbed (compatible with the competition Raspberry Pi 4B).

## Files
- **`camera_detector.py`** — OpenCV HSV color-segmentation pipeline, live calibration trackbars (`vision_config.json`), monocular distance estimation, white lane-divider tracking, and steering decision logic.
- **`sensor_fusion_demo.py`** — Multi-threaded sensor fusion and HUD script combining the Arducam 8MP USB camera with the TOF400C (VL53L1X) laser ToF sensor and 3.3V HC-SR04P ultrasonic sensor, plus optional CSV logging.
- **`vision_config.json`** — Saved HSV thresholds, ROI crop, and calibrated camera focal length.

## Hardware Used
- Raspberry Pi 400 (bench) / Raspberry Pi 4B (robot)
- Arducam 8MP IMX219 UVC USB Camera
- TOF400C (VL53L1X) Laser Time-of-Flight Sensor (I2C, 3.3V)
- HC-SR04P Ultrasonic Sensor (3.3V native, GPIO 23/24)
