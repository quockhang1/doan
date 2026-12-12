#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit Tests for Mission Manager (backend/mission_manager.py)
------------------------------------------------------------
Tests mission creation, active mission retrieval, and mission cancellation.
"""

import os
import sys
import time
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database import seed_initial_data, get_all_items
from backend.mission_manager import mission_manager

class TestMissionManager(unittest.TestCase):

    def setUp(self):
        seed_initial_data()
        self.items = get_all_items()
        self.assertGreater(len(self.items), 0)

    def test_create_and_cancel_mission(self):
        item = self.items[0]
        res = mission_manager.create_pickup_mission(
            item_id=item['id'],
            warehouse_code=item['warehouse_code'],
            goal_wp="WP_RACK_A1",
            start_wp="WP_BASE"
        )
        self.assertTrue(res['success'])
        self.assertIsNotNone(res['mission_id'])

        telemetry_data = mission_manager.get_telemetry()
        self.assertIsNotNone(telemetry_data['active_mission'])

        # Test cancellation
        cancel_res = mission_manager.cancel_active_mission()
        self.assertTrue(cancel_res['success'])

if __name__ == "__main__":
    unittest.main()
