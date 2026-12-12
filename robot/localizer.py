#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot Landmark Localizer & Distance Sensor Safety Monitor
---------------------------------------------------------
Provides:
1. Ultrasonic distance monitoring via HC-SR04 on Raspberry Pi
   - Pin 38 (Physical) -> BCM GPIO 20 (TRIG)
   - Pin 40 (Physical) -> BCM GPIO 21 (ECHO)
   - Pin 39 (Physical) -> GND
   - 3-sample median noise filtering and microsecond perf_counter precision.
2. QR/Landmark position verification linked to RobotCamera OV5647 feed.
3. Multi-tier Emergency Safe State engine (SAFE_NORMAL, OBSTACLE_WARNING, EMERGENCY_SAFE_STOP).
"""

import time
import threading

# Try importing RPi.GPIO
HAS_GPIO = False
try:
    import RPi.GPIO as GPIO
    HAS_GPIO = True
except ImportError:
    HAS_GPIO = False

# Import robot_camera if available for QR landmark integration
try:
    from robot.camera import robot_camera
    HAS_CAMERA_MODULE = True
except ImportError:
    HAS_CAMERA_MODULE = False
    robot_camera = None

# ==========================================
# HC-SR04 PIN DEFINITIONS
# ==========================================
# Raspberry Pi 40-Pin Header:
# - Physical Pin 38 = BCM GPIO 20 (TRIG)
# - Physical Pin 40 = BCM GPIO 21 (ECHO)
# - Physical Pin 39 = GND
# - Physical Pin 2 / 4 = 5V VCC
TRIG_PIN = 20  # Physical Pin 38
ECHO_PIN = 21  # Physical Pin 40


class DistanceSensor:
    """
    HC-SR04 Ultrasonic Distance Sensor Driver with Hardware and Simulation modes.
    Includes median filtering and timeout safeguards.
    """
    def __init__(self, trig_pin=TRIG_PIN, echo_pin=ECHO_PIN):
        self.trig_pin = trig_pin
        self.echo_pin = echo_pin
        self.simulated_distance_cm = 150.0  # Safe default distance
        self.last_valid_distance = 150.0
        self.hardware_active = False

        if HAS_GPIO:
            try:
                GPIO.setmode(GPIO.BCM)
                GPIO.setwarnings(False)
                GPIO.setup(self.trig_pin, GPIO.OUT)
                GPIO.setup(self.echo_pin, GPIO.IN)
                GPIO.output(self.trig_pin, False)
                time.sleep(0.05)  # Sensor settle time
                self.hardware_active = True
                print(f"[HC-SR04] ✅ Cảm biến khoảng cách siêu âm sẵn sàng (Trig: Pin38/GPIO{self.trig_pin}, Echo: Pin40/GPIO{self.echo_pin})")
            except Exception as e:
                print(f"[HC-SR04 WARNING] GPIO Setup failed: {e}. Chạy chế độ mô phỏng.")
                self.hardware_active = False

    def _single_ping_cm(self):
        """Measures single pulse roundtrip time using high-precision perf_counter."""
        if not self.hardware_active or not HAS_GPIO:
            return self.simulated_distance_cm

        try:
            # Ensure trigger is low for 2ms
            GPIO.output(self.trig_pin, False)
            time.sleep(0.002)

            # Send 10µs trigger pulse
            GPIO.output(self.trig_pin, True)
            time.sleep(0.00001)
            GPIO.output(self.trig_pin, False)

            timeout_start = time.perf_counter()
            pulse_start = timeout_start

            # Wait for Echo to go HIGH (max wait 30ms)
            while GPIO.input(self.echo_pin) == 0:
                pulse_start = time.perf_counter()
                if pulse_start - timeout_start > 0.030:
                    return self.last_valid_distance

            timeout_echo = time.perf_counter()
            pulse_end = timeout_echo

            # Wait for Echo to go LOW (max wait 35ms)
            while GPIO.input(self.echo_pin) == 1:
                pulse_end = time.perf_counter()
                if pulse_end - timeout_echo > 0.035:
                    return self.last_valid_distance

            duration = pulse_end - pulse_start
            # Speed of sound: 34300 cm/s => distance = duration * 34300 / 2 = duration * 17150
            dist = duration * 17150.0

            # Filter valid range: 2cm to 400cm
            if 2.0 <= dist <= 400.0:
                self.last_valid_distance = round(dist, 1)
                return self.last_valid_distance
            return self.last_valid_distance
        except Exception:
            return self.last_valid_distance

    def read_distance_cm(self):
        """
        Takes 3 quick readings and returns median value to suppress electrical spikes.
        """
        if not self.hardware_active:
            return round(self.simulated_distance_cm, 1)

        readings = []
        for _ in range(3):
            d = self._single_ping_cm()
            if d is not None:
                readings.append(d)
            time.sleep(0.005)

        if readings:
            readings.sort()
            median_dist = readings[len(readings) // 2]
            return round(median_dist, 1)
        return round(self.last_valid_distance, 1)

    def set_simulated_distance(self, distance_cm):
        self.simulated_distance_cm = float(distance_cm)
        self.last_valid_distance = float(distance_cm)


class LandmarkLocalizer:
    """
    Manages QR landmark ground-truth scanning.
    Automatically detects landmarks via camera or on-path checkpoints.
    """
    def __init__(self):
        self.last_scanned_landmark = "WP_BASE"
        self.landmark_history = []
        self.lock = threading.Lock()

    def record_landmark(self, node_id, source="CAMERA_QR"):
        """Records a verified landmark detection."""
        with self.lock:
            self.last_scanned_landmark = node_id
            timestamp = time.strftime("%H:%M:%S")
            record = {
                "node_id": node_id,
                "timestamp": timestamp,
                "source": source,
                "verified": True
            }
            # Keep history to last 30
            self.landmark_history.append(record)
            if len(self.landmark_history) > 30:
                self.landmark_history.pop(0)
            return record

    def scan_qr_landmark(self, current_node_id):
        """Called at waypoints during path navigation."""
        return self.record_landmark(current_node_id, source="CHECKPOINT")


class SafetyMonitor:
    """
    Continuous Safety Supervisor Engine.
    Monitors HC-SR04 distance and Camera QR landmarks in real time.
    """
    def __init__(self, min_safe_distance_cm=20.0, warning_distance_cm=35.0):
        self.min_safe_dist = float(min_safe_distance_cm)
        self.warning_dist = float(warning_distance_cm)

        self.sensor = DistanceSensor(TRIG_PIN, ECHO_PIN)
        self.localizer = LandmarkLocalizer()
        self.lock = threading.Lock()

        self.safety_state = "SAFE_NORMAL"  # 'SAFE_NORMAL', 'OBSTACLE_WARNING', 'EMERGENCY_SAFE_STOP'
        self.current_distance_cm = 150.0
        self.last_check_time = time.time()
        self.is_monitoring = True

        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def _monitor_loop(self):
        while self.is_monitoring:
            dist = self.sensor.read_distance_cm()

            # Check if Camera detected any QR landmark in real time
            if HAS_CAMERA_MODULE and robot_camera:
                cam_status = robot_camera.get_status()
                qr_code = cam_status.get("detected_qr")
                if qr_code and qr_code != self.localizer.last_scanned_landmark:
                    self.localizer.record_landmark(qr_code, source="CAMERA_OV5647")

            with self.lock:
                self.current_distance_cm = dist
                self.last_check_time = time.time()

                if dist < self.min_safe_dist:
                    self.safety_state = "EMERGENCY_SAFE_STOP"
                elif dist < self.warning_dist:
                    self.safety_state = "OBSTACLE_WARNING"
                else:
                    self.safety_state = "SAFE_NORMAL"

            time.sleep(0.08)  # ~12Hz monitoring loop

    def get_status(self):
        with self.lock:
            return {
                "safety_state": self.safety_state,
                "distance_cm": round(self.current_distance_cm, 1),
                "min_safe_dist_cm": self.min_safe_dist,
                "warning_dist_cm": self.warning_dist,
                "is_safe": self.safety_state != "EMERGENCY_SAFE_STOP",
                "last_landmark": self.localizer.last_scanned_landmark,
                "hardware_active": self.sensor.hardware_active,
                "trig_pin": TRIG_PIN,
                "echo_pin": ECHO_PIN
            }

    def is_obstacle_detected(self):
        with self.lock:
            return self.safety_state == "EMERGENCY_SAFE_STOP"

    def simulate_obstacle(self, distance_cm=10.0):
        self.sensor.set_simulated_distance(distance_cm)
        with self.lock:
            self.current_distance_cm = float(distance_cm)
            if distance_cm < self.min_safe_dist:
                self.safety_state = "EMERGENCY_SAFE_STOP"
            elif distance_cm < self.warning_dist:
                self.safety_state = "OBSTACLE_WARNING"
            else:
                self.safety_state = "SAFE_NORMAL"

    def clear_obstacle(self):
        self.sensor.set_simulated_distance(150.0)
        with self.lock:
            self.current_distance_cm = 150.0
            self.safety_state = "SAFE_NORMAL"


# Global singleton safety monitor
safety_monitor = SafetyMonitor()
