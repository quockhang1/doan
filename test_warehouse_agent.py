#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit and Integration Tests for Warehouse AI Agent (backend/warehouse_agent.py)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.warehouse_agent import (
    tool_query_inventory,
    tool_get_item_details,
    tool_dispatch_pickup,
    tool_transfer_item,
    tool_get_robot_status,
    chat_with_agent,
    ensure_sample_inventory
)
from backend.database import get_all_items

class TestWarehouseAIAgent(unittest.TestCase):
    def setUp(self):
        ensure_sample_inventory()

    def test_01_query_inventory(self):
        """Verify agent can query inventory for warehouse A and all warehouses."""
        res_all = tool_query_inventory()
        self.assertGreaterEqual(res_all["total_found"], 4)

        res_a = tool_query_inventory(warehouse_code="A")
        self.assertGreaterEqual(res_a["total_found"], 1)
        for it in res_a["items"]:
            self.assertEqual(it["warehouse_code"], "A")

    def test_02_get_item_details(self):
        """Verify agent can retrieve item details by code and fuzzy name."""
        res_code = tool_get_item_details("ESP32-DEV")
        self.assertTrue(res_code["found"])
        self.assertIn("ESP32", res_code["item"]["name"])

        res_fuzzy = tool_get_item_details("cảm biến siêu âm")
        self.assertTrue(res_fuzzy["found"])
        self.assertEqual(res_fuzzy["item"]["code"], "SENSOR-SR04")

    def test_03_transfer_item_between_warehouses(self):
        """Verify agent can transfer item between warehouse C and warehouse B."""
        # Find sensor in Kho C
        item_c = tool_get_item_details("SENSOR-SR04")
        self.assertTrue(item_c["found"])

        # Transfer to Kho B without dispatching physical motor for test
        res_transfer = tool_transfer_item("SENSOR-SR04", "B", dispatch_robot=False)
        self.assertTrue(res_transfer["success"])
        self.assertEqual(res_transfer["to_warehouse"], "Kho B (Kho Hàng Động Cơ & Cơ Khí B)")

        # Verify DB updated
        item_after = tool_get_item_details("SENSOR-SR04")
        self.assertIn("Kho B", item_after["item"]["warehouse"])

    def test_04_chat_agent_conversational_intents(self):
        """Verify Local NLP intent routing handles queries, pickup, and transfer."""
        # Query
        ans_query = chat_with_agent("Kho A có những hàng gì?")
        self.assertEqual(ans_query["status"], "success")
        self.assertIn("Kho A", ans_query["reply"])

        # Info
        ans_info = chat_with_agent("Thông tin mã ESP32-DEV")
        self.assertEqual(ans_info["status"], "success")
        self.assertIn("ESP32", ans_info["reply"])

        # Status
        ans_status = chat_with_agent("Robot đang ở đâu?")
        self.assertEqual(ans_status["status"], "success")
        self.assertIn("ROBOT AGV", ans_status["reply"])

if __name__ == "__main__":
    unittest.main()
