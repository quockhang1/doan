#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A* Pathfinding Algorithm & Metric Waypoint Graph Engine for Smart Warehouse Map
--------------------------------------------------------------------------------
Calculates optimal shortest path in real METRIC coordinates (meters) for yard testing (~3m x 3m yard space).
Computes exact physical distances, turns, and motion time for dead-reckoning execution.
"""

import os
import sys
import math
import heapq

try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot.kinematics import kinematics_engine

class Node:
    def __init__(self, node_id, name, x_m, y_m, warehouse_code=None, node_type="INTERSECTION", description=""):
        self.node_id = node_id
        self.name = name
        self.x = float(x_m)       # Coordinate X in meters (0.0 to 3.0m)
        self.y = float(y_m)       # Coordinate Y in meters (0.0 to 3.0m)
        self.warehouse_code = warehouse_code
        self.node_type = node_type  # 'BASE', 'INTERSECTION', 'RACK_PICKUP'
        self.description = description

    def to_dict(self):
        return {
            "node_id": self.node_id,
            "name": self.name,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "warehouse_code": self.warehouse_code,
            "node_type": self.node_type,
            "description": self.description
        }

class Edge:
    def __init__(self, from_id, to_id, distance_m=None, is_blocked=False):
        self.from_id = from_id
        self.to_id = to_id
        self.distance = distance_m
        self.is_blocked = is_blocked

class WarehouseGraph:
    def __init__(self, yard_width_m=3.0, yard_height_m=3.0):
        self.nodes = {}       # node_id -> Node
        self.adj = {}         # node_id -> list of (neighbor_id, distance, is_blocked)
        self.yard_width_m = yard_width_m
        self.yard_height_m = yard_height_m

    def add_node(self, node_id, name, x_m, y_m, warehouse_code=None, node_type="INTERSECTION", description=""):
        node = Node(node_id, name, x_m, y_m, warehouse_code, node_type, description)
        self.nodes[node_id] = node
        if node_id not in self.adj:
            self.adj[node_id] = []
        return node

    def add_edge(self, from_id, to_id, distance_m=None, is_blocked=False):
        if from_id not in self.nodes or to_id not in self.nodes:
            raise ValueError(f"Nodes {from_id} or {to_id} do not exist in graph")

        if distance_m is None:
            n1 = self.nodes[from_id]
            n2 = self.nodes[to_id]
            distance_m = math.sqrt((n1.x - n2.x)**2 + (n1.y - n2.y)**2)

        distance_m = round(distance_m, 2)

        # Bidirectional edge
        self.adj[from_id].append({"to": to_id, "distance": distance_m, "is_blocked": is_blocked})
        self.adj[to_id].append({"to": from_id, "distance": distance_m, "is_blocked": is_blocked})

    def heuristic(self, node1_id, node2_id):
        n1 = self.nodes[node1_id]
        n2 = self.nodes[node2_id]
        return math.sqrt((n1.x - n2.x)**2 + (n1.y - n2.y)**2)

    def a_star_search(self, start_id, goal_id, blocked_nodes=None, initial_heading_deg=0.0):
        """
        Executes A* algorithm to find shortest path from start_id to goal_id.
        Returns path coordinates, metric distance (meters), and physical action sequence for the real robot.
        """
        if start_id not in self.nodes or goal_id not in self.nodes:
            return {"success": False, "error": f"Nút xuất phát ({start_id}) hoặc nút đích ({goal_id}) không tồn tại trong bản đồ"}

        if blocked_nodes is None:
            blocked_nodes = set()

        if start_id in blocked_nodes or goal_id in blocked_nodes:
            return {"success": False, "error": "Nút xuất phát hoặc nút đích đang bị chặn bởi vật cản"}

        # Priority queue storing tuples: (f_score, current_node_id)
        open_set = []
        heapq.heappush(open_set, (0.0, start_id))

        came_from = {}
        g_score = {node_id: float('inf') for node_id in self.nodes}
        g_score[start_id] = 0.0

        f_score = {node_id: float('inf') for node_id in self.nodes}
        f_score[start_id] = self.heuristic(start_id, goal_id)

        while open_set:
            current_f, current = heapq.heappop(open_set)

            if current == goal_id:
                # Reconstruct path
                path = []
                curr = goal_id
                while curr in came_from:
                    path.append(curr)
                    curr = came_from[curr]
                path.append(start_id)
                path.reverse()

                path_coords = [
                    {
                        "node_id": nid,
                        "name": self.nodes[nid].name,
                        "x": self.nodes[nid].x,
                        "y": self.nodes[nid].y,
                        "type": self.nodes[nid].node_type,
                        "warehouse_code": self.nodes[nid].warehouse_code
                    }
                    for nid in path
                ]

                # Decompose into physical wheel actions
                physical_actions = kinematics_engine.plan_physical_actions(path_coords, initial_heading_deg)

                # Calculate estimated time and counts
                total_duration_s = sum(act.get("duration_s", 0) for act in physical_actions)
                turn_actions = [a for a in physical_actions if "TURN" in a["action_type"]]
                drive_actions = [a for a in physical_actions if a["action_type"] == "DRIVE_FORWARD"]

                return {
                    "success": True,
                    "path_ids": path,
                    "path_coords": path_coords,
                    "total_distance_m": round(g_score[goal_id], 2),
                    "total_distance_px": round(g_score[goal_id] * 200, 1), # Compatibility scale
                    "node_count": len(path),
                    "estimated_time_s": round(total_duration_s, 1),
                    "turn_count": len(turn_actions),
                    "straight_count": len(drive_actions),
                    "physical_actions": physical_actions,
                    "speed_mps": kinematics_engine.config["linear_speed_mps"],
                    "turn_90_duration_s": kinematics_engine.config["turn_90_duration_s"]
                }

            for neighbor in self.adj[current]:
                neighbor_id = neighbor["to"]
                edge_dist = neighbor["distance"]
                is_blocked = neighbor["is_blocked"]

                if neighbor_id in blocked_nodes or is_blocked:
                    continue

                tentative_g = g_score[current] + edge_dist

                if tentative_g < g_score[neighbor_id]:
                    came_from[neighbor_id] = current
                    g_score[neighbor_id] = tentative_g
                    f_score[neighbor_id] = tentative_g + self.heuristic(neighbor_id, goal_id)
                    heapq.heappush(open_set, (f_score[neighbor_id], neighbor_id))

        return {"success": False, "error": "Không tìm thấy đường đi khả dụng (đường bị chặn bởi vật cản)"}

    def plan_multi_station_route(self, stations, blocked_nodes=None, initial_heading_deg=0.0):
        """
        Plans a sequential tour visiting a list of stations [S1, S2, S3, ...].
        Chains A* search across legs, seamlessly stitching coordinates, distance, and physical actions.
        Adds station dwell time (2.0s) at each intermediate stop for pickup/dropoff!
        """
        if not stations or len(stations) < 2:
            return {"success": False, "error": "Cần ít nhất 2 trạm để lập lộ trình."}

        combined_path_ids = []
        combined_path_coords = []
        combined_actions = []
        total_dist = 0.0
        total_time = 0.0
        turn_cnt = 0
        straight_cnt = 0
        current_heading = float(initial_heading_deg)
        step_counter = 1

        for i in range(len(stations) - 1):
            s_from = stations[i]
            s_to = stations[i + 1]

            if s_from not in self.nodes or s_to not in self.nodes:
                return {"success": False, "error": f"Trạm {s_from} hoặc {s_to} không tồn tại trên bản đồ."}

            leg_res = self.a_star_search(s_from, s_to, blocked_nodes=blocked_nodes, initial_heading_deg=current_heading)
            if not leg_res["success"]:
                return {"success": False, "error": f"Chặng từ {s_from} ➔ {s_to} bị chặn: {leg_res.get('error')}"}

            total_dist += leg_res["total_distance_m"]
            total_time += leg_res["estimated_time_s"]
            turn_cnt += leg_res["turn_count"]
            straight_cnt += leg_res["straight_count"]

            # Merge path ids & coords
            if not combined_path_ids:
                combined_path_ids.extend(leg_res["path_ids"])
                combined_path_coords.extend(leg_res["path_coords"])
            else:
                combined_path_ids.extend(leg_res["path_ids"][1:])
                combined_path_coords.extend(leg_res["path_coords"][1:])

            # Append actions with re-numbered steps
            for act in leg_res.get("physical_actions", []):
                act_copy = dict(act)
                act_copy["step"] = step_counter
                combined_actions.append(act_copy)
                step_counter += 1

            # Update heading for next leg
            coords = leg_res["path_coords"]
            if len(coords) >= 2:
                current_heading = kinematics_engine.calculate_heading_deg(
                    coords[-2]["x"], coords[-2]["y"], coords[-1]["x"], coords[-1]["y"]
                )

            # If intermediate station, add dwell action
            if i < len(stations) - 2:
                to_node = self.nodes[s_to]
                combined_actions.append({
                    "step": step_counter,
                    "action_type": "STATION_DWELL",
                    "duration_s": 2.0,
                    "description": f"Dừng tại trạm {to_node.name} ({s_to}) - Bốc/dỡ hàng (2.0s)",
                    "node_id": s_to
                })
                step_counter += 1
                total_time += 2.0

        return {
            "success": True,
            "stations": stations,
            "path_ids": combined_path_ids,
            "path_coords": combined_path_coords,
            "total_distance_m": round(total_dist, 2),
            "estimated_time_s": round(total_time, 1),
            "turn_count": turn_cnt,
            "straight_count": straight_cnt,
            "physical_actions": combined_actions,
            "node_count": len(combined_path_ids)
        }

def build_default_warehouse_graph():
    """
    Builds the standardized 3m x 3m yard test map:
    - Area: 3.0m x 3.0m
    - Core Grid: 2.0m x 2.0m with 1.0m segments between all intersections!
    - Kho A: (0.5m, 2.5m) [Top-Left]
    - Kho B: (2.5m, 2.5m) [Top-Right]
    - Kho C: (2.5m, 0.5m) [Bottom-Right]
    - Kho D / Base: (0.5m, 0.5m) [Bottom-Left]
    """
    graph = WarehouseGraph(yard_width_m=3.0, yard_height_m=3.0)

    # 1. Base & Intersections
    graph.add_node("WP_BASE", "Trạm Sạc / Xuất Phát", 0.5, 0.5, None, "BASE", "Điểm xuất phát trạm sạc")
    graph.add_node("WP_CENTER", "Ngã Tư Trung Tâm", 1.5, 1.5, None, "INTERSECTION", "Ngã tư trung tâm sân test (1.5m, 1.5m)")
    graph.add_node("WP_WEST", "Ngã Ba Tây (Hành Lang Trái)", 0.5, 1.5, None, "INTERSECTION", "Ngã ba trục Tây cách Base 1.0m")
    graph.add_node("WP_EAST", "Ngã Ba Đông (Hành Lang Phải)", 2.5, 1.5, None, "INTERSECTION", "Ngã ba trục Đông cách Kho C 1.0m")
    graph.add_node("WP_NORTH", "Ngã Ba Bắc (Hành Lang Trên)", 1.5, 2.5, None, "INTERSECTION", "Ngã ba trục Bắc nối Kho A và B")
    graph.add_node("WP_SOUTH", "Ngã Ba Nam (Hành Lang Dưới)", 1.5, 0.5, None, "INTERSECTION", "Ngã ba trục Nam nối Kho D và C")

    # 2. Warehouses A, B, C, D Main Waypoints
    graph.add_node("WP_KHO_A", "Kho A - Linh Kiện", 0.5, 2.5, "A", "RACK_PICKUP", "Vị trí gắp Kho A (0.5m, 2.5m)")
    graph.add_node("WP_KHO_B", "Kho B - Cơ Khí", 2.5, 2.5, "B", "RACK_PICKUP", "Vị trí gắp Kho B (2.5m, 2.5m)")
    graph.add_node("WP_KHO_C", "Kho C - Cảm Biến", 2.5, 0.5, "C", "RACK_PICKUP", "Vị trí gắp Kho C (2.5m, 0.5m)")
    graph.add_node("WP_KHO_D", "Kho D - Thành Phẩm", 0.5, 0.5, "D", "RACK_PICKUP", "Vị trí gắp Kho D (0.5m, 0.5m)")

    # 3. Rack Aliases for DB Compatibility (WP_RACK_A1..A3, etc.)
    # Primary racks at the warehouse coordinates:
    graph.add_node("WP_RACK_A1", "Kệ Hàng A1", 0.5, 2.5, "A", "RACK_PICKUP", "Kệ chính Kho A")
    graph.add_node("WP_RACK_A2", "Kệ Hàng A2", 0.7, 2.7, "A", "RACK_PICKUP", "Kệ phụ A2")
    graph.add_node("WP_RACK_A3", "Kệ Hàng A3", 0.3, 2.7, "A", "RACK_PICKUP", "Kệ phụ A3")

    graph.add_node("WP_RACK_B1", "Kệ Hàng B1", 2.5, 2.5, "B", "RACK_PICKUP", "Kệ chính Kho B")
    graph.add_node("WP_RACK_B2", "Kệ Hàng B2", 2.7, 2.7, "B", "RACK_PICKUP", "Kệ phụ B2")
    graph.add_node("WP_RACK_B3", "Kệ Hàng B3", 2.3, 2.7, "B", "RACK_PICKUP", "Kệ phụ B3")

    graph.add_node("WP_RACK_C1", "Kệ Hàng C1", 2.5, 0.5, "C", "RACK_PICKUP", "Kệ chính Kho C")
    graph.add_node("WP_RACK_C2", "Kệ Hàng C2", 2.7, 0.3, "C", "RACK_PICKUP", "Kệ phụ C2")
    graph.add_node("WP_RACK_C3", "Kệ Hàng C3", 2.3, 0.3, "C", "RACK_PICKUP", "Kệ phụ C3")

    graph.add_node("WP_RACK_D1", "Kệ Hàng D1", 0.5, 0.5, "D", "RACK_PICKUP", "Kệ chính Kho D")
    graph.add_node("WP_RACK_D2", "Kệ Hàng D2", 0.7, 0.3, "D", "RACK_PICKUP", "Kệ phụ D2")
    graph.add_node("WP_RACK_D3", "Kệ Hàng D3", 0.3, 0.3, "D", "RACK_PICKUP", "Kệ phụ D3")

    # Connect sub-racks to their warehouse centers
    for wh, cx, cy in [("A", 0.5, 2.5), ("B", 2.5, 2.5), ("C", 2.5, 0.5), ("D", 0.5, 0.5)]:
        graph.add_edge(f"WP_KHO_{wh}", f"WP_RACK_{wh}1", 0.0)
        graph.add_edge(f"WP_KHO_{wh}", f"WP_RACK_{wh}2")
        graph.add_edge(f"WP_KHO_{wh}", f"WP_RACK_{wh}3")

    # ==========================================
    # 4. CONNECT CORE 1-METER EDGES
    # ==========================================
    # Trục Tây (Dọc trái): Base (0.5, 0.5) <-> West (0.5, 1.5) <-> Kho A (0.5, 2.5) [Mỗi chặng 1.0m]
    graph.add_edge("WP_BASE", "WP_WEST", 1.0)
    graph.add_edge("WP_WEST", "WP_KHO_A", 1.0)

    # Trục Bắc (Ngang trên): Kho A (0.5, 2.5) <-> North (1.5, 2.5) <-> Kho B (2.5, 2.5) [Mỗi chặng 1.0m]
    graph.add_edge("WP_KHO_A", "WP_NORTH", 1.0)
    graph.add_edge("WP_NORTH", "WP_KHO_B", 1.0)

    # Trục Đông (Dọc phải): Kho B (2.5, 2.5) <-> East (2.5, 1.5) <-> Kho C (2.5, 0.5) [Mỗi chặng 1.0m]
    graph.add_edge("WP_KHO_B", "WP_EAST", 1.0)
    graph.add_edge("WP_EAST", "WP_KHO_C", 1.0)

    # Trục Nam (Ngang dưới): Kho C (2.5, 0.5) <-> South (1.5, 0.5) <-> Base/Kho D (0.5, 0.5) [Mỗi chặng 1.0m]
    graph.add_edge("WP_KHO_C", "WP_SOUTH", 1.0)
    graph.add_edge("WP_SOUTH", "WP_BASE", 1.0)

    # Ngã tư Trung Tâm (Dấu cộng cắt ngang):
    # Center (1.5, 1.5) nối 4 phía: West, North, East, South [Mỗi chặng 1.0m]
    graph.add_edge("WP_WEST", "WP_CENTER", 1.0)
    graph.add_edge("WP_CENTER", "WP_EAST", 1.0)
    graph.add_edge("WP_SOUTH", "WP_CENTER", 1.0)
    graph.add_edge("WP_CENTER", "WP_NORTH", 1.0)

    # Link WP_KHO_D directly with WP_BASE (they share base position)
    graph.add_edge("WP_BASE", "WP_KHO_D", 0.0)

    return graph

if __name__ == "__main__":
    g = build_default_warehouse_graph()
    print("--- TEST A* TỪ KHO A ĐẾN KHO B ---")
    res = g.a_star_search("WP_KHO_A", "WP_KHO_B")
    print(f"Tổng khoảng cách: {res['total_distance_m']} mét")
    print(f"Thời gian dự kiến: {res['estimated_time_s']} giây")
    print(f"Số khúc cua: {res['turn_count']}, Số đoạn thẳng: {res['straight_count']}")
    for act in res["physical_actions"]:
        print(f" - [Bước {act['step']}] {act['description']}")

    print("\n--- TEST A* TỪ BASE ĐẾN KHO C ---")
    res2 = g.a_star_search("WP_BASE", "WP_KHO_C")
    print(f"Tổng khoảng cách: {res2['total_distance_m']} mét")
    print(f"Lộ trình: {' -> '.join(res2['path_ids'])}")
    for act in res2["physical_actions"]:
        print(f" - [Bước {act['step']}] {act['description']}")
