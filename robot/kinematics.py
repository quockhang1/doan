#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot Kinematics, Calibration & Real-World Motion Controller
------------------------------------------------------------
Calculates physical wheel motion for yard testing (~3m x 3m yard space):
- Linear Dead Reckoning: Distance d = v * t  =>  t = d / v
- Angular Turns: Time for 90-degree turn (differential drive)
- Converts A* Waypoint Path into executable physical instructions:
  (Turn Angle -> Wait -> Drive Distance -> Wait -> Next Leg)
- Supports one-click physical calibration (Test 1.0m, Test 90 deg turn)
- Placeholder for QR localization verification when camera is integrated later.
"""

import os
import sys
import time
import math
import json
import threading

# Calibration config file path
CALIBRATION_FILE = os.path.join(os.path.dirname(__file__), "calibration.json")

# Default calibration profile for standard DC gear motors on 4-wheel robot
DEFAULT_CALIBRATION = {
    "linear_speed_mps": 0.35,      # 0.35 meters/second at 40% PWM (35 cm/s)
    "turn_90_duration_s": 0.85,    # 0.85 seconds to turn 90 degrees at 40% PWM
    "drive_pwm": 45,               # Motor PWM duty cycle for straight driving (%)
    "turn_pwm": 45,                # Motor PWM duty cycle for turning (%)
    "left_motor_trim": 1.05,       # Left wheels trim multiplier
    "right_motor_trim": 0.78,      # Right wheels trim multiplier (compensates leftward drift)
    "stop_settle_delay_s": 0.35,   # Inertia damping delay after each move
    "yard_width_m": 1.2,           # Physical yard width in meters
    "yard_height_m": 1.2,          # Physical yard height in meters
    "qr_camera_enabled": False,    # Camera QR verification (reserved for future upgrade)
}

class RobotKinematics:
    def __init__(self, motor_controller=None):
        self.config = dict(DEFAULT_CALIBRATION)
        self.load_calibration()
        self.motor_controller = motor_controller
        self.lock = threading.Lock()
        self.is_moving = False
        self.stop_requested = False
        self.current_action_step = 0
        self.total_action_steps = 0
        self.current_action_name = "IDLE"
        self.execution_thread = None

    def load_calibration(self):
        """Loads saved calibration parameters from disk if present."""
        if os.path.exists(CALIBRATION_FILE):
            try:
                with open(CALIBRATION_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.config.update(data)
            except Exception as e:
                print(f"[KINEMATICS] Failed to load calibration file: {e}")

    def save_calibration(self, new_config=None):
        """Persists updated calibration parameters to disk."""
        if new_config:
            self.config.update(new_config)
        try:
            with open(CALIBRATION_FILE, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"[KINEMATICS] Failed to save calibration: {e}")
            return False

    def calculate_heading_deg(self, x1, y1, x2, y2):
        """
        Calculates compass heading angle in degrees from (x1, y1) to (x2, y2):
        - 0°   : North (+Y)
        - 90°  : East  (+X)
        - 180° : South (-Y)
        - 270° : West  (-X)
        """
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            return 0.0

        angle_rad = math.atan2(dx, dy)
        angle_deg = math.degrees(angle_rad)
        return (angle_deg + 360.0) % 360.0

    def calculate_turn_diff(self, current_heading, target_heading):
        """
        Calculates shortest turn delta in degrees:
        - Positive (+) => Turn Right (Clockwise)
        - Negative (-) => Turn Left (Counter-Clockwise)
        """
        diff = (target_heading - current_heading) % 360.0
        if diff > 180.0:
            diff -= 360.0
        elif diff < -180.0:
            diff += 360.0
        return diff

    def calculate_straight_time(self, distance_m, speed_mps=None):
        """t = d / v"""
        v = speed_mps or self.config["linear_speed_mps"]
        if v <= 0:
            v = 0.35
        return round(distance_m / v, 2)

    def calculate_turn_time(self, turn_deg, turn_90_duration=None):
        """t_turn = (|deg| / 90.0) * t_90"""
        t90 = turn_90_duration or self.config["turn_90_duration_s"]
        return round((abs(turn_deg) / 90.0) * t90, 2)

    def plan_physical_actions(self, path_coords, initial_heading_deg=0.0):
        """
        Converts list of A* waypoints [{node_id, name, x, y}] into real motor action sequence.
        """
        if not path_coords or len(path_coords) < 2:
            return []

        actions = []
        current_heading = float(initial_heading_deg)
        step_idx = 1

        for i in range(len(path_coords) - 1):
            n_from = path_coords[i]
            n_to = path_coords[i + 1]

            x1, y1 = n_from["x"], n_from["y"]
            x2, y2 = n_to["x"], n_to["y"]

            dist_m = round(math.sqrt((x2 - x1)**2 + (y2 - y1)**2), 2)
            # Bỏ qua cạnh trùng tọa độ (ví dụ WP_BASE <-> WP_KHO_D có dist = 0.0m) để tránh xoay ảo
            if dist_m < 0.01:
                continue
            leg_heading = self.calculate_heading_deg(x1, y1, x2, y2)
            turn_deg = self.calculate_turn_diff(current_heading, leg_heading)

            # 1. Turn action (if needed)
            if abs(turn_deg) > 5.0:  # Threshold for turning
                turn_dur = self.calculate_turn_time(turn_deg)
                if turn_deg > 0:
                    turn_type = "TURN_RIGHT"
                    turn_desc = f"Rẽ PHẢI {abs(round(turn_deg))}° để hướng về {n_to['name']} (Chạy motor: {turn_dur}s)"
                else:
                    turn_type = "TURN_LEFT"
                    turn_desc = f"Rẽ TRÁI {abs(round(turn_deg))}° để hướng về {n_to['name']} (Chạy motor: {turn_dur}s)"

                actions.append({
                    "step": step_idx,
                    "action_type": turn_type,
                    "angle_deg": round(turn_deg, 1),
                    "duration_s": turn_dur,
                    "speed_pwm": self.config["turn_pwm"],
                    "description": turn_desc,
                    "from_node": n_from["node_id"],
                    "to_node": n_to["node_id"]
                })
                step_idx += 1
                current_heading = leg_heading

            # 2. Drive straight action
            drive_dur = self.calculate_straight_time(dist_m)
            actions.append({
                "step": step_idx,
                "action_type": "DRIVE_FORWARD",
                "distance_m": dist_m,
                "duration_s": drive_dur,
                "speed_mps": self.config["linear_speed_mps"],
                "speed_pwm": self.config["drive_pwm"],
                "description": f"Đi thẳng {dist_m}m tới {n_to['name']} (v={self.config['linear_speed_mps']} m/s, thời gian: {drive_dur}s)",
                "from_node": n_from["node_id"],
                "to_node": n_to["node_id"]
            })
            step_idx += 1

            # 3. Checkpoint node verification (QR Camera placeholder)
            actions.append({
                "step": step_idx,
                "action_type": "WAYPOINT_CHECKPOINT",
                "node_id": n_to["node_id"],
                "node_name": n_to["name"],
                "duration_s": self.config["stop_settle_delay_s"],
                "description": f"Đến mốc {n_to['name']} ({n_to['node_id']}) - Ghi nhận Odometry [Camera QR: CHỜ GẮN]"
            })
            step_idx += 1

        return actions

    # --- Physical Motor Execution Helpers ---

    def test_drive_1m(self, callback_telemetry=None):
        """Physical test: drives straight for exactly 1.0 meter using calibrated speed."""
        duration = self.calculate_straight_time(1.0)
        return self._execute_single_motor_action(
            "DRIVE_FORWARD",
            duration,
            self.config["drive_pwm"],
            f"Kiểm thử chạy thẳng 1.0 mét ({duration}s)",
            callback_telemetry
        )

    def test_turn_90(self, direction="RIGHT", callback_telemetry=None):
        """Physical test: turns 90 degrees left or right using calibrated duration."""
        duration = self.config["turn_90_duration_s"]
        action = "TURN_RIGHT" if direction.upper() == "RIGHT" else "TURN_LEFT"
        return self._execute_single_motor_action(
            action,
            duration,
            self.config["turn_pwm"],
            f"Kiểm thử quay 90° {direction} ({duration}s)",
            callback_telemetry
        )

    def _execute_single_motor_action(self, action_type, duration_s, speed_pwm, desc, callback=None):
        """Executes a single calibrated motor action safely."""
        with self.lock:
            if self.is_moving:
                return {"success": False, "error": "Robot đang bận thực hiện tác vụ khác"}
            self.is_moving = True
            self.stop_requested = False

        def worker():
            try:
                print(f"[KINEMATICS TEST] Start: {desc}")
                if self.motor_controller:
                    if action_type == "DRIVE_FORWARD":
                        self.motor_controller("forward", speed_pwm)
                    elif action_type == "TURN_LEFT":
                        self.motor_controller("left", speed_pwm)
                    elif action_type == "TURN_RIGHT":
                        self.motor_controller("right", speed_pwm)

                # Wait with abort check
                start_t = time.time()
                while time.time() - start_t < duration_s:
                    if self.stop_requested:
                        break
                    time.sleep(0.02)

            finally:
                if self.motor_controller:
                    self.motor_controller("stop", 0)
                time.sleep(self.config["stop_settle_delay_s"])
                with self.lock:
                    self.is_moving = False
                print(f"[KINEMATICS TEST] Done: {desc}")
                if callback:
                    callback()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        return {"success": True, "action": action_type, "duration_s": duration_s, "message": f"Bắt đầu: {desc}"}

    def execute_route_actions(self, actions_list, on_step_callback=None, on_finish_callback=None, on_progress_callback=None, get_heading_fn=None):
        """
        Executes a sequence of planned actions step-by-step on the real robot,
        emitting smooth progress callbacks (0.0 -> 1.0) for real-time 2D map tracking.
        """
        with self.lock:
            if self.is_moving:
                return {"success": False, "error": "Robot đang bận di chuyển"}
            self.is_moving = True
            self.stop_requested = False
            self.total_action_steps = len(actions_list)
            self.current_action_step = 0

        def run_all():
            try:
                for idx, act in enumerate(actions_list):
                    if self.stop_requested:
                        print("[KINEMATICS] Hành trình bị hủy bởi người dùng.")
                        break

                    with self.lock:
                        self.current_action_step = idx + 1
                        self.current_action_name = act.get("description", act["action_type"])

                    if on_step_callback:
                        on_step_callback(act, idx + 1, len(actions_list))

                    act_type = act["action_type"]
                    dur = max(0.0, float(act.get("duration_s", 0.5)))
                    pwm = act.get("speed_pwm", self.config["drive_pwm"])
                    start_heading = float(get_heading_fn()) if callable(get_heading_fn) else 0.0

                    if act_type == "DRIVE_FORWARD":
                        if self.motor_controller:
                            self.motor_controller("forward", pwm)
                        # Drive with active HC-SR04 obstacle avoidance + smooth map interpolation
                        elapsed_drive = 0.0
                        last_tick = time.time()
                        last_prog_emit = 0.0
                        if on_progress_callback:
                            on_progress_callback(act, 0.0, start_heading)

                        while elapsed_drive < dur and not self.stop_requested:
                            now = time.time()
                            dt = now - last_tick
                            last_tick = now
                            elapsed_drive += dt

                            if on_progress_callback and (now - last_prog_emit >= 0.08):
                                frac = min(1.0, elapsed_drive / dur) if dur > 0 else 1.0
                                on_progress_callback(act, frac, start_heading)
                                last_prog_emit = now

                            # Check ultrasonic distance
                            try:
                                from robot.localizer import safety_monitor
                                safety = safety_monitor.get_status()
                                if not safety["is_safe"]:
                                    print(f"[KINEMATICS SAFETY] ⚠️ PHÁT HIỆN VẬT CẢN Ở {safety['distance_cm']}cm (HC-SR04 Pin38/Pin40)! DỪNG KHẨN CẤP.")
                                    if self.motor_controller:
                                        self.motor_controller("stop", 0)
                                    with self.lock:
                                        self.current_action_name = f"DỪNG TRÁNH VẬT CẢN ({safety['distance_cm']}cm)"

                                    # Wait until obstacle clears or timeout 8s
                                    t_wait = time.time()
                                    cleared = False
                                    while time.time() - t_wait < 8.0 and not self.stop_requested:
                                        time.sleep(0.1)
                                        if safety_monitor.get_status()["is_safe"]:
                                            cleared = True
                                            print("[KINEMATICS SAFETY] ✅ Đường đi đã thông thoáng. Tiếp tục di chuyển!")
                                            time.sleep(0.4)
                                            break

                                    if not cleared or self.stop_requested:
                                        print("[KINEMATICS SAFETY] 🛑 Hủy chặng do vật cản không được dời đi.")
                                        self.stop_requested = True
                                        break

                                    # Resume forward motor
                                    if self.motor_controller and not self.stop_requested:
                                        self.motor_controller("forward", pwm)
                                    last_tick = time.time()
                            except Exception:
                                pass

                            time.sleep(0.02)

                        if on_progress_callback and not self.stop_requested:
                            on_progress_callback(act, 1.0, start_heading)

                        if self.motor_controller:
                            self.motor_controller("stop", 0)
                        time.sleep(self.config["stop_settle_delay_s"])

                    elif act_type in ("TURN_LEFT", "TURN_RIGHT"):
                        cmd = "left" if act_type == "TURN_LEFT" else "right"
                        if self.motor_controller:
                            self.motor_controller(cmd, pwm)
                        t_start = time.time()
                        last_prog_emit = 0.0
                        while (time.time() - t_start) < dur and not self.stop_requested:
                            now = time.time()
                            if on_progress_callback and (now - last_prog_emit >= 0.08):
                                frac = min(1.0, (now - t_start) / dur) if dur > 0 else 1.0
                                on_progress_callback(act, frac, start_heading)
                                last_prog_emit = now
                            time.sleep(0.02)
                        if on_progress_callback and not self.stop_requested:
                            on_progress_callback(act, 1.0, start_heading)
                        if self.motor_controller:
                            self.motor_controller("stop", 0)
                        time.sleep(self.config["stop_settle_delay_s"])

                    elif act_type == "WAYPOINT_CHECKPOINT":
                        # Camera QR landmark scanning & Odometry sync
                        node_id = act.get("node_id")
                        detected = False
                        try:
                            from robot.camera import robot_camera
                            cam_status = robot_camera.get_status()
                            qr_code = cam_status.get("detected_qr")
                            if qr_code:
                                print(f"[CAMERA QR CHECKPOINT] 📸 Quét được mã QR mốc: {qr_code} tại nút {node_id}")
                                detected = True
                        except Exception:
                            pass

                        if not detected:
                            print(f"[ODOMETRY] Đã đến nút {node_id} theo ước lượng vận tốc/thời gian.")
                        time.sleep(dur)

                    elif act_type == "STATION_DWELL":
                        node_id = act.get("node_id")
                        print(f"[STATION DWELL] 📦 Dừng tại trạm {node_id} ({dur}s) để bốc/dỡ hàng...")
                        if self.motor_controller:
                            self.motor_controller("stop", 0)
                        time.sleep(dur)

            finally:
                if self.motor_controller:
                    self.motor_controller("stop", 0)
                with self.lock:
                    self.is_moving = False
                    self.current_action_name = "IDLE"
                if on_finish_callback:
                    on_finish_callback(not self.stop_requested)

        self.execution_thread = threading.Thread(target=run_all, daemon=True)
        self.execution_thread.start()
        return {"success": True, "total_steps": len(actions_list), "message": "Bắt đầu thực thi hành trình vật lý trên xe!"}

    def emergency_stop(self):
        """Immediately halts all motors and aborts running action sequence."""
        with self.lock:
            self.stop_requested = True
            self.is_moving = False
            self.current_action_name = "EMERGENCY_STOP"
        if self.motor_controller:
            self.motor_controller("stop", 0)
        print("[KINEMATICS EMERGENCY STOP] ĐÃ NGẮT TOÀN BỘ ĐỘNG CƠ KHẨN CẤP!")
        return {"success": True, "message": "Đã ngắt khẩn cấp động cơ robot!"}

    def get_status(self):
        with self.lock:
            return {
                "is_moving": self.is_moving,
                "current_step": self.current_action_step,
                "total_steps": self.total_action_steps,
                "current_action": self.current_action_name,
                "config": dict(self.config)
            }

# Global singleton
kinematics_engine = RobotKinematics()
