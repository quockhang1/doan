#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit Tests for 3-Servo Robotic Arm Driver (robot/arm_driver.py)
---------------------------------------------------------------
Verifies:
- 3-Servo Channel Mapping: CH0=elbow (Vuon Dai), CH1=shoulder (Chieu Cao), CH2=gripper (Mo Kep)
- Strict CH0 <-> CH1 isolation (moving CH1 stops CH0 and leaves CH0 untouched at its angle)
- Continuous gentle clamp hold on CH2 (gripper) when closed
- Default 0 deg state & manual-only mode.
"""

import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.arm_driver import arm_driver


class TestRoboticArm(unittest.TestCase):

    def test_3servo_channel_mapping_and_zero_home(self):
        self.assertEqual(arm_driver.servo_channels["elbow"], 0)
        self.assertEqual(arm_driver.servo_channels["shoulder"], 1)
        self.assertEqual(arm_driver.servo_channels["gripper"], 2)
        self.assertNotIn("base", arm_driver.servo_channels)
        self.assertFalse(arm_driver.auto_grasp_enabled)

        angles = arm_driver.reset_home(seconds=0.05)
        self.assertEqual(angles["elbow"], 0)
        self.assertEqual(angles["shoulder"], 0)
        self.assertEqual(angles["gripper"], 90)

    def test_ch0_ch1_strict_isolation(self):
        arm_driver.set_servo_angle("elbow", 40)
        arm_driver.jog_servo("elbow", 1, speed_deg_per_sec=40)
        self.assertEqual(arm_driver.active_jogs["elbow"]["direction"], 1)
        elbow_before = arm_driver.angles["elbow"]

        # Control CH1 (shoulder) -> CH0 (elbow) MUST immediately stop and stay rigidly at its exact angle!
        arm_driver.set_servo_angle("shoulder", 55)
        self.assertEqual(arm_driver.active_jogs["elbow"]["direction"], 0)
        self.assertEqual(arm_driver.angles["elbow"], elbow_before)
        self.assertTrue(arm_driver.elbow.is_active())
        self.assertEqual(arm_driver.angles["shoulder"], 55)

    def test_ch2_continuous_gentle_clamp_hold(self):
        # CH2 gripper: left(0 deg)=102 OPEN, center=90 deg, right(180 deg)=512 CLOSED
        self.assertFalse(arm_driver.gripper.reverse)
        self.assertEqual(arm_driver._angle_to_pca_ticks(0, "gripper"), 102)
        self.assertEqual(arm_driver._angle_to_pca_ticks(180, "gripper"), 512)

        arm_driver.set_servo_angle("gripper", 75)
        st = arm_driver.get_status()
        self.assertTrue(st["gripper_clamp_holding"])
        self.assertTrue(st["motors_active"]["gripper"])

        # Relaxing CH0 & CH1 while keep_gripper_clamp=True MUST keep CH2 holding!
        arm_driver.set_active(False, None, keep_gripper_clamp=True)
        st2 = arm_driver.get_status()
        self.assertFalse(st2["motors_active"]["elbow"])
        self.assertFalse(st2["motors_active"]["shoulder"])
        self.assertTrue(st2["motors_active"]["gripper"])
        self.assertTrue(st2["gripper_clamp_holding"])

        # Opening gripper back to 0° disables clamp hold
        arm_driver.set_servo_angle("gripper", 0)
        self.assertFalse(arm_driver.get_status()["gripper_clamp_holding"])

    def test_manual_mode_and_forced_pickup(self):
        self.assertFalse(arm_driver.execute_pickup_sequence(force=False))
        self.assertTrue(arm_driver.execute_pickup_sequence(force=True))
        st = arm_driver.get_status()
        self.assertEqual(st["angles"]["elbow"], 0)
        self.assertEqual(st["angles"]["shoulder"], 0)
        self.assertEqual(st["angles"]["gripper"], 0)


if __name__ == "__main__":
    unittest.main()
