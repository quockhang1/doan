#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit Tests for Robot Localizer & Safety Monitor (robot/localizer.py)
----------------------------------------------------------------------
Tests distance reading thresholds, emergency safe stop triggering, and QR landmark scanning.
"""

import os
import sys
import time
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.localizer import safety_monitor

class TestRobotLocalizer(unittest.TestCase):

    def test_normal_safe_state(self):
        safety_monitor.clear_obstacle()
        time.sleep(0.2)
        status = safety_monitor.get_status()
        self.assertTrue(status['is_safe'])
        self.assertEqual(status['safety_state'], 'SAFE_NORMAL')

    def test_emergency_safe_stop_trigger(self):
        safety_monitor.simulate_obstacle(10.0) # 10cm < 15cm threshold
        time.sleep(0.25)
        status = safety_monitor.get_status()
        self.assertFalse(status['is_safe'])
        self.assertEqual(status['safety_state'], 'EMERGENCY_SAFE_STOP')

        # Clear obstacle
        safety_monitor.clear_obstacle()
        time.sleep(0.25)
        status_cleared = safety_monitor.get_status()
        self.assertTrue(status_cleared['is_safe'])

    def test_landmark_scanning(self):
        rec = safety_monitor.localizer.scan_qr_landmark("WP_GATE_A")
        self.assertEqual(rec['node_id'], "WP_GATE_A")
        self.assertTrue(rec['verified'])

if __name__ == "__main__":
    unittest.main()
