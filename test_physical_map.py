#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit and Integration Tests for Real-World Metric Yard Map (~3m x 3m),
Kinematics Dead-Reckoning Motion & Physical Testing Hub.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.pathfinding import build_default_warehouse_graph
from robot.kinematics import kinematics_engine, RobotKinematics
from app import app

class TestPhysicalMapAndKinematics(unittest.TestCase):
    def setUp(self):
        self.graph = build_default_warehouse_graph()
        self.client = app.test_client()

    def test_01_metric_nodes_and_coordinates(self):
        """Verify metric nodes are positioned properly within 3.0m x 3.0m yard."""
        self.assertIn("WP_KHO_A", self.graph.nodes)
        self.assertIn("WP_KHO_B", self.graph.nodes)
        self.assertIn("WP_KHO_C", self.graph.nodes)
        self.assertIn("WP_KHO_D", self.graph.nodes)
        self.assertIn("WP_BASE", self.graph.nodes)
        self.assertIn("WP_CENTER", self.graph.nodes)

        # Check coordinates in meters
        kho_a = self.graph.nodes["WP_KHO_A"]
        self.assertEqual((kho_a.x, kho_a.y), (0.5, 2.5))

        kho_b = self.graph.nodes["WP_KHO_B"]
        self.assertEqual((kho_b.x, kho_b.y), (2.5, 2.5))

        kho_c = self.graph.nodes["WP_KHO_C"]
        self.assertEqual((kho_c.x, kho_c.y), (2.5, 0.5))

        kho_d = self.graph.nodes["WP_KHO_D"]
        self.assertEqual((kho_d.x, kho_d.y), (0.5, 0.5))

        center = self.graph.nodes["WP_CENTER"]
        self.assertEqual((center.x, center.y), (1.5, 1.5))

    def test_02_corridor_distances_are_1_to_2_meters(self):
        """Verify segment distances match the 1.0m grid (Kho A to B = 2.0m, Base to Kho A = 2.0m)."""
        # A to B route
        res_ab = self.graph.a_star_search("WP_KHO_A", "WP_KHO_B")
        self.assertTrue(res_ab["success"])
        self.assertEqual(res_ab["total_distance_m"], 2.0)
        self.assertEqual(res_ab["path_ids"], ["WP_KHO_A", "WP_NORTH", "WP_KHO_B"])

        # Base to Kho A route
        res_base_a = self.graph.a_star_search("WP_BASE", "WP_KHO_A")
        self.assertTrue(res_base_a["success"])
        self.assertEqual(res_base_a["total_distance_m"], 2.0)
        self.assertEqual(res_base_a["path_ids"], ["WP_BASE", "WP_WEST", "WP_KHO_A"])

        # Kho B to Kho C route
        res_bc = self.graph.a_star_search("WP_KHO_B", "WP_KHO_C")
        self.assertTrue(res_bc["success"])
        self.assertEqual(res_bc["total_distance_m"], 2.0)
        self.assertEqual(res_bc["path_ids"], ["WP_KHO_B", "WP_EAST", "WP_KHO_C"])

    def test_03_kinematics_time_and_angle_calculations(self):
        """Verify kinematic equations t = d / v and delta theta."""
        engine = RobotKinematics()
        engine.config["linear_speed_mps"] = 0.35
        engine.config["turn_90_duration_s"] = 0.85

        # Distance: 1.0m => 1.0 / 0.35 = 2.86s
        t_1m = engine.calculate_straight_time(1.0)
        self.assertEqual(t_1m, 2.86)

        # Distance: 2.0m => 2.0 / 0.35 = 5.71s
        t_2m = engine.calculate_straight_time(2.0)
        self.assertEqual(t_2m, 5.71)

        # Turn: 90 deg => 0.85s
        t_turn90 = engine.calculate_turn_time(90)
        self.assertEqual(t_turn90, 0.85)

        # Headings:
        # (0.5, 0.5) to (0.5, 1.5) is North => 0 deg
        h_north = engine.calculate_heading_deg(0.5, 0.5, 0.5, 1.5)
        self.assertEqual(h_north, 0.0)

        # (0.5, 1.5) to (1.5, 1.5) is East => 90 deg
        h_east = engine.calculate_heading_deg(0.5, 1.5, 1.5, 1.5)
        self.assertEqual(h_east, 90.0)

        # Turn diff from North (0°) to East (90°) => +90° (Turn Right)
        diff_r = engine.calculate_turn_diff(0.0, 90.0)
        self.assertEqual(diff_r, 90.0)

        # Turn diff from East (90°) to North (0°) => -90° (Turn Left)
        diff_l = engine.calculate_turn_diff(90.0, 0.0)
        self.assertEqual(diff_l, -90.0)

    def test_04_action_plan_decomposition(self):
        """Verify decomposition of A* path into physical motor steps."""
        res = self.graph.a_star_search("WP_BASE", "WP_KHO_C", initial_heading_deg=0.0)
        self.assertTrue(res["success"])
        self.assertIn("physical_actions", res)
        actions = res["physical_actions"]
        self.assertGreaterEqual(len(actions), 3)

        # First action should be a turn right 90° from North to East
        self.assertEqual(actions[0]["action_type"], "TURN_RIGHT")
        self.assertEqual(actions[0]["angle_deg"], 90.0)

        # Second action should be driving 1.0m
        self.assertEqual(actions[1]["action_type"], "DRIVE_FORWARD")
        self.assertEqual(actions[1]["distance_m"], 1.0)

    def test_05_flask_rest_apis(self):
        """Verify API endpoints for map waypoints, route planning, and calibration."""
        # 1. Waypoints
        res_wp = self.client.get("/api/map/waypoints")
        self.assertEqual(res_wp.status_code, 200)
        data_wp = res_wp.get_json()
        self.assertIn("WP_KHO_A", data_wp["nodes"])

        # 2. Route planning with metric actions
        res_rt = self.client.get("/api/map/route?start=WP_KHO_A&goal=WP_KHO_B")
        self.assertEqual(res_rt.status_code, 200)
        data_rt = res_rt.get_json()
        self.assertTrue(data_rt["success"])
        self.assertEqual(data_rt["total_distance_m"], 2.0)
        self.assertIn("physical_actions", data_rt)

        # 3. Kinematics config
        res_cfg = self.client.get("/api/kinematics/config")
        self.assertEqual(res_cfg.status_code, 200)
        self.assertEqual(res_cfg.get_json()["status"], "success")

        # 4. Calibration update
        res_cal = self.client.post("/api/kinematics/calibrate", json={
            "linear_speed_mps": 0.40,
            "turn_90_duration_s": 0.90,
            "drive_pwm": 45
        })
        self.assertEqual(res_cal.status_code, 200)
        self.assertEqual(res_cal.get_json()["config"]["linear_speed_mps"], 0.40)

        # 5. Emergency stop
        res_stop = self.client.post("/api/kinematics/emergency_stop")
        self.assertEqual(res_stop.status_code, 200)
        self.assertTrue(res_stop.get_json()["success"])

    def test_06_multi_station_tour_and_custom_products(self):
        """Verify multi-station tour planning and custom product management."""
        # 1. Multi-station route planning
        multi_res = self.graph.plan_multi_station_route(
            ["WP_BASE", "WP_KHO_A", "WP_KHO_B", "WP_BASE"],
            initial_heading_deg=0.0
        )
        self.assertTrue(multi_res["success"])
        self.assertGreater(multi_res["total_distance_m"], 0)
        # Should have dwell stops at intermediate stations
        dwell_actions = [a for a in multi_res["physical_actions"] if a["action_type"] == "STATION_DWELL"]
        self.assertEqual(len(dwell_actions), 2)  # Dwell at KHO_A and KHO_B

        # 2. REST API multi_route
        res_api = self.client.post("/api/map/multi_route", json={
            "stations": ["WP_BASE", "WP_KHO_A", "WP_KHO_B"]
        })
        self.assertEqual(res_api.status_code, 200)
        self.assertTrue(res_api.get_json()["success"])

        # 3. Add custom product
        res_add = self.client.post("/api/items", json={
            "name": "Cảm Biến IMU Real Test",
            "code": "SP-IMU-TEST",
            "warehouse_code": "A",
            "pickup_location_id": "WP_RACK_A1",
            "quantity": 5
        })
        self.assertEqual(res_add.status_code, 200)
        item_id = res_add.get_json()["item_id"]

        # 4. Delete item
        res_del = self.client.delete(f"/api/items/{item_id}")
        self.assertEqual(res_del.status_code, 200)

        # 5. Clean database
        res_clean = self.client.post("/api/database/clean")
        self.assertEqual(res_clean.status_code, 200)

if __name__ == "__main__":
    unittest.main()

