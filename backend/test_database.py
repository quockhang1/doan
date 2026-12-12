#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit Tests for Database Layer (backend/database.py)
---------------------------------------------------
Tests database initialization, initial seeding for Warehouses A-D, CRUD operations, and inventory logging.
"""

import os
import sys
import unittest

# Ensure parent directory is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database import (
    seed_initial_data,
    get_all_warehouses,
    get_warehouse_by_code,
    get_racks_by_warehouse,
    get_items_by_rack,
    get_all_items,
    add_warehouse,
    add_rack,
    add_item,
    log_pickup_action,
    get_inventory_logs
)

class TestDatabaseLayer(unittest.TestCase):

    def setUp(self):
        seed_initial_data()

    def test_warehouses_seeded(self):
        warehouses = get_all_warehouses()
        codes = [w['code'] for w in warehouses]
        self.assertIn('A', codes)
        self.assertIn('B', codes)
        self.assertIn('C', codes)
        self.assertIn('D', codes)
        self.assertGreaterEqual(len(warehouses), 4)

    def test_warehouse_by_code(self):
        wh_a = get_warehouse_by_code('A')
        self.assertIsNotNone(wh_a)
        self.assertEqual(wh_a['code'], 'A')

    def test_racks_and_items(self):
        wh_a = get_warehouse_by_code('A')
        racks = get_racks_by_warehouse(wh_a['id'])
        self.assertGreaterEqual(len(racks), 1)

        items = get_items_by_rack(racks[0]['id'])
        self.assertGreaterEqual(len(items), 1)

    def test_pickup_and_inventory_log(self):
        all_items = get_all_items()
        self.assertGreater(len(all_items), 0)
        
        target_item = all_items[0]
        initial_qty = target_item['quantity']
        
        success = log_pickup_action(target_item['id'], qty=2, note="Test robot pickup")
        self.assertTrue(success)

        updated_items = get_all_items()
        updated_item = next(i for i in updated_items if i['id'] == target_item['id'])
        self.assertEqual(updated_item['quantity'], initial_qty - 2)

        logs = get_inventory_logs(limit=10)
        self.assertGreater(len(logs), 0)
        self.assertEqual(logs[0]['action_type'], 'PICK')

if __name__ == "__main__":
    unittest.main()
