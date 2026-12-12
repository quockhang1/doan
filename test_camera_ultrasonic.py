#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit and Integration Tests for OV5647 Camera Streamer & HC-SR04 Ultrasonic Integration
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import app
from robot.camera import robot_camera
from robot.localizer import safety_monitor
from robot.kinematics import kinematics_engine

class TestCameraAndUltrasonic(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_01_camera_frame_and_status(self):
        """Verify camera snapshot returns valid JPEG and status API returns backend."""
        res_frame = self.client.get("/api/camera/frame")
        self.assertEqual(res_frame.status_code, 200)
        self.assertEqual(res_frame.mimetype, "image/jpeg")
        self.assertGreater(len(res_frame.data), 100)

        res_status = self.client.get("/api/camera/status")
        self.assertEqual(res_status.status_code, 200)
        data = res_status.get_json()
        self.assertEqual(data["status"], "success")
        self.assertIn("backend", data["data"])

    def test_02_ultrasonic_pinout_and_sensor_api(self):
        """Verify HC-SR04 pins (Pin 38 / GPIO 20 & Pin 40 / GPIO 21) in sensor status."""
        res = self.client.get("/api/sensors")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        s = data["data"]
        self.assertEqual(s["trig_pin"], 20)  # Pin 38
        self.assertEqual(s["echo_pin"], 21)  # Pin 40
        self.assertIn("distance_cm", s)
        self.assertIn("camera", s)

    def test_03_obstacle_trigger_and_clear(self):
        """Verify simulating obstacle triggers EMERGENCY_SAFE_STOP and clear restores SAFE_NORMAL."""
        # Trigger obstacle at 10cm (< 20cm safe threshold)
        res_obs = self.client.post("/api/sensors/simulate_obstacle", json={"distance_cm": 10.0})
        self.assertEqual(res_obs.status_code, 200)
        s_obs = safety_monitor.get_status()
        self.assertEqual(s_obs["safety_state"], "EMERGENCY_SAFE_STOP")
        self.assertFalse(s_obs["is_safe"])

        # Clear obstacle
        res_clear = self.client.post("/api/sensors/simulate_obstacle", json={"distance_cm": 150.0})
        self.assertEqual(res_clear.status_code, 200)
        s_clear = safety_monitor.get_status()
        self.assertEqual(s_clear["safety_state"], "SAFE_NORMAL")
        self.assertTrue(s_clear["is_safe"])

if __name__ == "__main__":
    unittest.main()
