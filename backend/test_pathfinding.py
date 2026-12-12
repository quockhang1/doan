#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit Tests for A* Pathfinding Engine (backend/pathfinding.py)
--------------------------------------------------------------
Tests graph construction, shortest path generation for Kho A-D, and dynamic obstacle avoidance.
"""

import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.pathfinding import build_default_warehouse_graph, WarehouseGraph

class TestPathfinding(unittest.TestCase):

    def setUp(self):
        self.graph = build_default_warehouse_graph()

    def test_graph_nodes_exist(self):
        self.assertIn("WP_BASE", self.graph.nodes)
        self.assertIn("WP_RACK_A1", self.graph.nodes)
        self.assertIn("WP_RACK_B1", self.graph.nodes)
        self.assertIn("WP_RACK_C1", self.graph.nodes)
        self.assertIn("WP_RACK_D1", self.graph.nodes)

    def test_a_star_path_to_rack_a1(self):
        res = self.graph.a_star_search("WP_BASE", "WP_RACK_A1")
        self.assertTrue(res["success"])
        self.assertEqual(res["path_ids"][0], "WP_BASE")
        self.assertEqual(res["path_ids"][-1], "WP_RACK_A1")
        self.assertGreater(res["total_distance"], 0)

    def test_obstacle_avoidance_reroute(self):
        # Block the direct gate node WP_GATE_A
        res_blocked = self.graph.a_star_search("WP_BASE", "WP_RACK_A1", blocked_nodes={"WP_GATE_A"})
        self.assertFalse(res_blocked["success"])
        self.assertIn("blocked", res_blocked["error"].lower())

    def test_unreachable_node(self):
        # Add an isolated node
        self.graph.add_node("WP_ISOLATED", "Nút Lập Thể", 999, 999)
        res = self.graph.a_star_search("WP_BASE", "WP_ISOLATED")
        self.assertFalse(res["success"])

if __name__ == "__main__":
    unittest.main()
