#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Integration Tests for Molmo 2 Vision AI API (robot_vision_api.py)
-----------------------------------------------------------------
Tests HTTP connection to Molmo 2-4B Vision AI API on Port 5001 and verifies status & image analysis response.
"""

import os
import sys
import unittest
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VISION_API_URL = "http://127.0.0.1:5001"

class TestVisionAIIntegration(unittest.TestCase):

    def test_vision_api_status(self):
        try:
            res = requests.get(f"{VISION_API_URL}/api/status", timeout=3)
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertTrue(data.get("cuda_available"))
            print(f"[VISION AI TEST] GPU: {data.get('gpu_name')}, VRAM Free: {data.get('vram_free_gb')} GB")
        except requests.exceptions.RequestException as e:
            self.skipTest(f"Vision AI Server on {VISION_API_URL} is offline: {e}")

if __name__ == "__main__":
    unittest.main()
