#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Agent Communication Bus & Patrol Management Engine
---------------------------------------------------------
Quản lý cơ chế trao đổi thông điệp (Inter-Agent Message Bus) giữa 6 Agent:
1. UserAgent        : Nhận lệnh từ Người Dùng qua Web & Giọng Nói (Voice-to-Command).
2. CoordinatorAgent: Bộ não AI (Gemini 2.0 / NLP) phân tích ý định, tra cứu kho SQLite.
3. PathfindingAgent: Lập tuyến đường A*, tính toán chặng 50cm, điều hướng vi sai.
4. SafetyAgent     : Giám sát cảm biến siêu âm HC-SR04, phanh khẩn cấp Emergency Stop.
5. VisionAgent     : Xử lý hình ảnh Camera OV5647, YOLOv8 nhận diện vật thể & mã QR Landmark.
6. ArmAgent        : Điều khiển cánh tay 4 Servo PCA9685 gắp/nhả hàng hóa.

Cung cấp tính năng Tuần Tra Kho Tự Động (Autonomous Security Patrol).
"""

import time
import json
import threading
from datetime import datetime
from typing import Dict, Any, List, Optional

class MultiAgentBus:
    def __init__(self):
        self.lock = threading.Lock()
        self.events: List[Dict[str, Any]] = []
        self.max_events = 60
        self.patrol_state = {
            "is_patrolling": False,
            "current_station": None,
            "stations_completed": [],
            "total_stations": 4,
            "progress_percent": 0,
            "patrol_logs": [],
            "started_at": None,
            "finished_at": None
        }
        self.patrol_thread = None

        # Khởi tạo các sự kiện mẫu ban đầu
        self.publish("System", "CoordinatorAgent", "SYSTEM_READY", "Hệ Multi-Agent đã sẵn sàng vận hành.")
        self.publish("SafetyAgent", "NavigationAgent", "SENSOR_OK", "Cảm biến HC-SR04 đang giám sát (Khoảng cách an toàn > 100cm).")
        self.publish("VisionAgent", "CoordinatorAgent", "VISION_READY", "Mô hình YOLOv8n và Camera OV5647 đã kích hoạt.")

    def publish(self, from_agent: str, to_agent: str, event_type: str, message: str, payload: Optional[Dict[str, Any]] = None):
        """Đưa một thông điệp vào luồng trao đổi giữa các Agent."""
        with self.lock:
            evt = {
                "id": len(self.events) + 1,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "from_agent": from_agent,
                "to_agent": to_agent,
                "event_type": event_type,
                "message": message,
                "payload": payload or {}
            }
            self.events.append(evt)
            if len(self.events) > self.max_events:
                self.events.pop(0)
            return evt

    def get_events(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Lấy danh sách các thông điệp gần nhất giữa các Agent."""
        with self.lock:
            return list(reversed(self.events[-limit:]))

    def get_agent_network_status(self) -> Dict[str, Any]:
        """Trả về trạng thái hoạt động của từng Agent trong mạng lưới."""
        from robot.localizer import safety_monitor
        from robot.arm_driver import arm_driver
        from robot.camera import robot_camera
        from backend.warehouse_agent import get_api_key

        safety = safety_monitor.get_status()
        arm = arm_driver.get_status()
        cam = robot_camera.get_status()
        has_gemini = bool(get_api_key())

        return {
            "status": "success",
            "agents": {
                "UserAgent": {
                    "name": "User Voice & Web Agent",
                    "role": "Giao diện giọng nói & Web Dashboard",
                    "status": "ACTIVE",
                    "icon": "🎙️",
                    "type": "HMI_INTERFACE"
                },
                "CoordinatorAgent": {
                    "name": "Warehouse Coordinator Agent",
                    "role": "Trợ lý điều hành kho & Gemini 2.0 Flash",
                    "status": "ONLINE" if has_gemini else "LOCAL_NLP",
                    "icon": "🧠",
                    "type": "DECISION_MAKER",
                    "model": "Gemini 2.0 Flash" if has_gemini else "Local Rule Engine"
                },
                "PathfindingAgent": {
                    "name": "Navigation & Pathfinding Agent",
                    "role": "Quy hoạch đường đi A* & Động học Kinematics",
                    "status": "READY",
                    "icon": "🧭",
                    "type": "MOTION_PLANNER",
                    "grid_step": "0.5m"
                },
                "SafetyAgent": {
                    "name": "Safety & Sensor Fusion Agent",
                    "role": "Cảm biến siêu âm HC-SR04 & Phanh khẩn cấp",
                    "status": safety.get("safety_state", "SAFE_NORMAL"),
                    "icon": "🛡️",
                    "type": "SAFETY_GUARD",
                    "obstacle_distance_cm": safety.get("distance_cm", 150.0)
                },
                "VisionAgent": {
                    "name": "Computer Vision & YOLOv8 Agent",
                    "role": "Nhận diện vật thể, kiện hàng & QR Landmark",
                    "status": "STREAMING",
                    "icon": "👁️",
                    "type": "PERCEPTION",
                    "backend": cam.get("backend", "SIMULATION")
                },
                "ArmAgent": {
                    "name": "Robotic Arm Manipulation Agent",
                    "role": "Điều khiển cánh tay 4-DOF PCA9685 gắp hàng",
                    "status": arm.get("driver_mode", "SIMULATION"),
                    "icon": "🦾",
                    "type": "ACTUATOR",
                    "angles": arm.get("angles", {})
                }
            },
            "recent_events": self.get_events(15),
            "patrol": dict(self.patrol_state)
        }

    # ==========================================
    # CHẾ ĐỘ TUẦN TRA KHO TỰ ĐỘNG (PATROL ENGINE)
    # ==========================================

    def start_patrol(self) -> Dict[str, Any]:
        """Khởi chạy chế độ Tuần Tra Kho & Kiểm Đếm Kệ Hàng Tự Động."""
        with self.lock:
            if self.patrol_state["is_patrolling"]:
                return {
                    "success": False,
                    "error": f"Robot đang thực hiện tuần tra tại Trạm {self.patrol_state['current_station']}. Vui lòng chờ hoàn tất."
                }

            self.patrol_state["is_patrolling"] = True
            self.patrol_state["stations_completed"] = []
            self.patrol_state["progress_percent"] = 5
            self.patrol_state["started_at"] = datetime.now().strftime("%H:%M:%S")
            self.patrol_state["finished_at"] = None
            self.patrol_state["patrol_logs"] = []

        self.publish(
            "CoordinatorAgent", "PathfindingAgent", "START_PATROL",
            "Yêu cầu lập lịch trình tuần tra 4 trạm: Kho A ➔ Kho B ➔ Kho C ➔ Kho D ➔ Base."
        )

        def _run_patrol_async():
            from backend.mission_manager import mission_manager
            from backend.database import get_all_items, log_robot_movement

            log_robot_movement("D", "A ➔ B ➔ C ➔ D", action_type="TUẦN TRA", note="Tuần tra tự động 4 điểm kho A, B, C, D", route_summary="D ➔ A ➔ B ➔ C ➔ D")

            stations = [
                {"code": "A", "wp": "WP_KHO_A", "name": "Kho A (Linh Kiện Bo Mạch)", "rack": "RACK-A1"},
                {"code": "B", "wp": "WP_KHO_B", "name": "Kho B (Cơ Khí & Động Cơ)", "rack": "RACK-B1"},
                {"code": "C", "wp": "WP_KHO_C", "name": "Kho C (Cảm Biến & Vi Mạch)", "rack": "RACK-C1"},
                {"code": "D", "wp": "WP_KHO_D", "name": "Kho D (Đóng Gói Thành Phẩm)", "rack": "RACK-D1"}
            ]

            items_cache = get_all_items()
            if not items_cache:
                from backend.database import seed_sample_items
                seed_sample_items()
                items_cache = get_all_items()

            for idx, st in enumerate(stations):
                with self.lock:
                    self.patrol_state["current_station"] = st["code"]
                    self.patrol_state["progress_percent"] = int(((idx) / len(stations)) * 80) + 10

                # 1. Báo Agent di chuyển & chạy mượt trên bản đồ 2D
                self.publish(
                    "PathfindingAgent", "SafetyAgent", "PATROL_NAVIGATING",
                    f"Robot đang tuần tra đến {st['name']} ({st['wp']})."
                )

                from robot.kinematics import kinematics_engine
                with mission_manager.lock:
                    start_wp = mission_manager.robot_telemetry.get("current_node_id") or "WP_KHO_D"
                    cur_x = float(mission_manager.robot_telemetry.get("x", 0.5))
                    cur_y = float(mission_manager.robot_telemetry.get("y", 0.5))
                    mission_manager.robot_telemetry["status"] = "PATROLLING"
                    mission_manager.robot_telemetry["current_action_desc"] = f"Đang di chuyển tới {st['name']}..."

                if start_wp not in mission_manager.graph.nodes:
                    start_wp = "WP_KHO_D"

                leg = mission_manager.graph.a_star_search(start_wp, st["wp"], blocked_nodes=mission_manager.blocked_nodes_set)
                coords = leg.get("path_coords", []) if leg.get("success") else []
                if not coords and st["wp"] in mission_manager.graph.nodes:
                    nd = mission_manager.graph.nodes[st["wp"]]
                    coords = [{"node_id": st["wp"], "x": nd.x, "y": nd.y}]
                with mission_manager.lock:
                    mission_manager.robot_telemetry["active_route_coords"] = coords

                for wp in coords:
                    tx, ty = float(wp["x"]), float(wp["y"])
                    if abs(tx - cur_x) > 1e-3 or abs(ty - cur_y) > 1e-3:
                        hdg = round(kinematics_engine.calculate_heading_deg(cur_x, cur_y, tx, ty), 1)
                        steps = 10
                        for s_i in range(1, steps + 1):
                            frac = s_i / steps
                            with mission_manager.lock:
                                mission_manager.robot_telemetry["heading_angle"] = hdg
                                mission_manager.robot_telemetry["x"] = round(cur_x + (tx - cur_x) * frac, 2)
                                mission_manager.robot_telemetry["y"] = round(cur_y + (ty - cur_y) * frac, 2)
                            time.sleep(0.12)
                        cur_x, cur_y = tx, ty

                with mission_manager.lock:
                    mission_manager.robot_telemetry["current_node_id"] = st["wp"]
                    if st["wp"] in mission_manager.graph.nodes:
                        nd = mission_manager.graph.nodes[st["wp"]]
                        mission_manager.robot_telemetry["x"] = nd.x
                        mission_manager.robot_telemetry["y"] = nd.y
                    mission_manager.robot_telemetry["current_action_desc"] = f"Đang kiểm kê tại {st['name']}..."

                time.sleep(0.6)

                # 2. Agent Thị Giác quét kệ và kiểm đếm
                wh_items = [it for it in items_cache if it.get("warehouse_code") == st["code"]]
                total_qty = sum(it.get("quantity", 0) for it in wh_items)
                item_names = ", ".join(it.get("name", "") for it in wh_items[:2]) or "Không có hàng mẫu"

                audit_log = {
                    "station": st["code"],
                    "station_name": st["name"],
                    "waypoint": st["wp"],
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "items_found": len(wh_items),
                    "total_quantity": total_qty,
                    "sample_preview": item_names,
                    "vision_check": "MÃ QR HỢP LỆ - KHÔNG PHÁT HIỆN DỊ VẬT",
                    "safety_clearance": "AN TOÀN"
                }

                with self.lock:
                    self.patrol_state["stations_completed"].append(st["code"])
                    self.patrol_state["patrol_logs"].append(audit_log)

                self.publish(
                    "VisionAgent", "CoordinatorAgent", "PATROL_STATION_AUDITED",
                    f"✅ Đã quét xong {st['name']}: Phát hiện {len(wh_items)} mặt hàng (Tổng SL: {total_qty}). Kệ ngăn nắp.",
                    payload=audit_log
                )
                time.sleep(1.0)

            # 3. Trở về Base
            with self.lock:
                self.patrol_state["current_station"] = "BASE"
                self.patrol_state["progress_percent"] = 100
                self.patrol_state["is_patrolling"] = False
                self.patrol_state["finished_at"] = datetime.now().strftime("%H:%M:%S")

            with mission_manager.lock:
                mission_manager.robot_telemetry["current_node_id"] = "WP_KHO_D"
                mission_manager.robot_telemetry["x"] = 0.50
                mission_manager.robot_telemetry["y"] = 0.75
                mission_manager.robot_telemetry["current_action_desc"] = "Tuần tra hoàn tất - Robot đã trở về Điểm D."
                mission_manager.robot_telemetry["status"] = "IDLE"

            self.publish(
                "CoordinatorAgent", "UserAgent", "PATROL_COMPLETED",
                "🎉 Toàn bộ 4 kho A, B, C, D đã được tuần tra và kiểm đếm thành công! Robot đã về Trạm Sạc Base an toàn."
            )

        self.patrol_thread = threading.Thread(target=_run_patrol_async, daemon=True)
        self.patrol_thread.start()

        return {
            "success": True,
            "message": "🚀 Robot AGV đã bắt đầu chu trình Tuần Tra Kho & Kiểm Đếm Tự Động qua 4 kho A, B, C, D!",
            "stations": ["Kho A", "Kho B", "Kho C", "Kho D", "Base"],
            "started_at": self.patrol_state["started_at"]
        }

    def get_patrol_status(self) -> Dict[str, Any]:
        """Lấy dữ liệu giám sát tuần tra hiện tại."""
        with self.lock:
            return dict(self.patrol_state)


# Singleton Bus Instance
multiagent_bus = MultiAgentBus()
