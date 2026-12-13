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

            # Update heading for next leg (skip zero-distance alias nodes like WP_BASE <-> WP_KHO_D)
            coords = leg_res["path_coords"]
            for k in range(len(coords) - 1, 0, -1):
                dx = coords[k]["x"] - coords[k - 1]["x"]
                dy = coords[k]["y"] - coords[k - 1]["y"]
                if abs(dx) > 1e-3 or abs(dy) > 1e-3:
                    current_heading = kinematics_engine.calculate_heading_deg(
                        coords[k - 1]["x"], coords[k - 1]["y"], coords[k]["x"], coords[k]["y"]
                    )
                    break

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
    Builds the asymmetric 4-point warehouse graph on a 3.0m x 3.0m yard
    so every edge has a distinct physical length and A* shortest-path choices
    are immediately obvious:
      - Điểm A: (0.55m, 2.20m)
      - Điểm B: (1.70m, 2.55m)
      - Điểm C: (2.55m, 1.05m)
      - Điểm D: (0.50m, 0.75m)
    Exact Euclidean edge lengths:
      - A <-> B : 1.20 m
      - D <-> A : 1.45 m
      - B <-> C : 1.72 m
      - C <-> D : 2.07 m
    Example A* shortest paths:
      - A -> C: A -> B -> C (2.92 m) vs A -> D -> C (3.52 m)
      - D -> B: D -> A -> B (2.65 m) vs D -> C -> B (3.79 m)
    """
    graph = WarehouseGraph(yard_width_m=3.0, yard_height_m=3.0)

    # 1. Main 4 staggered warehouse points: A, B, C, D
    coords = {
        "A": (0.55, 2.20, "Kho A"),
        "B": (1.70, 2.55, "Kho B"),
        "C": (2.55, 1.05, "Kho C"),
        "D": (0.50, 0.75, "Kho D"),
    }

    graph.add_node("WP_KHO_A", "Điểm A", coords["A"][0], coords["A"][1], "A", "RACK_PICKUP", "Điểm kho A")
    graph.add_node("WP_KHO_B", "Điểm B", coords["B"][0], coords["B"][1], "B", "RACK_PICKUP", "Điểm kho B")
    graph.add_node("WP_KHO_C", "Điểm C", coords["C"][0], coords["C"][1], "C", "RACK_PICKUP", "Điểm kho C")
    graph.add_node("WP_KHO_D", "Điểm D", coords["D"][0], coords["D"][1], "D", "RACK_PICKUP", "Điểm kho D")

    # Base alias at Điểm D for compatibility
    graph.add_node("WP_BASE", "Điểm D", coords["D"][0], coords["D"][1], "D", "BASE", "Vị trí xuất phát tại Điểm D")
    graph.add_edge("WP_BASE", "WP_KHO_D", 0.0)

    # 2. Rack aliases at their warehouse coordinates for DB compatibility
    for wh, (cx, cy, label) in coords.items():
        for idx in (1, 2, 3):
            rack_id = f"WP_RACK_{wh}{idx}"
            graph.add_node(rack_id, f"Kệ {wh}{idx}", cx, cy, wh, "RACK_PICKUP", f"Kệ {wh}{idx} tại {label}")
            graph.add_edge(f"WP_KHO_{wh}", rack_id, 0.0)

    # 3. Connect 4 asymmetric loop edges (auto-computed exact Euclidean lengths)
    graph.add_edge("WP_KHO_A", "WP_KHO_B")  # 1.20 m
    graph.add_edge("WP_KHO_B", "WP_KHO_C")  # 1.72 m
    graph.add_edge("WP_KHO_C", "WP_KHO_D")  # 2.07 m
    graph.add_edge("WP_KHO_D", "WP_KHO_A")  # 1.45 m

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
