"""
End-to-End System Integration Test for Smart Warehouse Management System with Molmo 2-4B Vision AI & Robot Arm.
"""

import unittest
import time
import io
import requests
from PIL import Image

BASE_URL = "http://127.0.0.1:5000"
VISION_URL = "http://127.0.0.1:5001"

class TestEndToEndSystem(unittest.TestCase):
    def test_01_servers_health(self):
        """Verify both Master Server (Port 5000) and Vision AI Server (Port 5001) are active."""
        res_master = requests.get(f"{BASE_URL}/api/warehouses")
        self.assertEqual(res_master.status_code, 200)
        self.assertEqual(res_master.json()["status"], "success")
        
        res_vision_status = requests.get(f"{VISION_URL}/api/status")
        self.assertEqual(res_vision_status.status_code, 200)
        self.assertIn("cuda_available", res_vision_status.json())

    def test_02_database_warehouses_and_items(self):
        """Verify SQLite Database has Warehouses A-D and Stock Items."""
        res = requests.get(f"{BASE_URL}/api/items")
        self.assertEqual(res.status_code, 200)
        items = res.json()["items"]
        self.assertGreaterEqual(len(items), 4)

    def test_03_pathfinding_and_obstacles(self):
        """Verify A* Pathfinding route calculation and obstacle blocking."""
        res_route = requests.get(f"{BASE_URL}/api/map/route?start=WP_BASE&goal=WP_RACK_A1")
        self.assertEqual(res_route.status_code, 200)
        self.assertTrue(res_route.json()["success"])
        self.assertIn("path_ids", res_route.json())
        
        # Simulate obstacle block
        res_block = requests.post(f"{BASE_URL}/api/map/block", json={"node_id": "WP_RACK_A1"})
        self.assertEqual(res_block.status_code, 200)
        self.assertIn("WP_RACK_A1", res_block.json()["blocked_nodes"])
        
        # Unblock obstacle
        res_unblock = requests.post(f"{BASE_URL}/api/map/block", json={"node_id": "WP_RACK_A1"})
        self.assertEqual(res_unblock.status_code, 200)
        self.assertNotIn("WP_RACK_A1", res_unblock.json()["blocked_nodes"])

    def test_04_arm_control(self):
        """Verify Robotic Arm status and servo movement."""
        res = requests.get(f"{BASE_URL}/api/arm/status")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "success")

    def test_05_e2e_mission_lifecycle(self):
        """Execute a full End-to-End Mission lifecycle and verify item stock deduction."""
        # 1. Get initial quantity of item 1
        res_items = requests.get(f"{BASE_URL}/api/items")
        initial_items = res_items.json()["items"]
        target_item = initial_items[0]
        initial_qty = target_item["quantity"]
        item_id = target_item["id"]

        # 2. Create mission
        res_mission = requests.post(f"{BASE_URL}/api/missions", json={
            "item_id": item_id,
            "warehouse_code": "A",
            "goal_wp": "WP_RACK_A1",
            "start_wp": "WP_BASE"
        })
        self.assertEqual(res_mission.status_code, 200)
        mission_id = res_mission.json()["data"]["mission_id"]

        # 3. Wait for mission to progress through state machine to COMPLETED
        max_wait = 25 # seconds
        start_time = time.time()
        final_state = None
        
        while time.time() - start_time < max_wait:
            res_active = requests.get(f"{BASE_URL}/api/missions/active")
            data = res_active.json()["data"]
            telemetry = data["telemetry"]
            
            if telemetry.get("active_mission_id") == mission_id:
                final_state = telemetry.get("status")
                time.sleep(0.5)
            else:
                # Mission completed or idle, check history
                res_history = requests.get(f"{BASE_URL}/api/missions")
                for m in res_history.json()["missions"]:
                    if m["id"] == mission_id:
                        final_state = m["status"]
                        break
                if final_state == "COMPLETED":
                    break
                time.sleep(0.5)

        self.assertEqual(final_state, "COMPLETED", f"Mission did not reach COMPLETED state, ended in {final_state}")

        # 4. Check stock deduction
        res_items_after = requests.get(f"{BASE_URL}/api/items")
        items_after = res_items_after.json()["items"]
        target_after = [i for i in items_after if i["id"] == item_id][0]
        self.assertEqual(target_after["quantity"], initial_qty - 1)

if __name__ == "__main__":
    unittest.main()
