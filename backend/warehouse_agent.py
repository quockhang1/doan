#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart Warehouse AI Chatbot Agent
---------------------------------
Free AI Chatbot Agent powered by Google Gemini 2.0 Flash (with Local NLP Fallback).
Capabilities:
1. Biết toàn bộ kho có gì ở kệ nào (Tra cứu Kho A, B, C, D, Kệ RACK-A1..D3, số lượng tồn kho).
2. Tra cứu thông tin chi tiết mọi mã hàng (SKU, vị trí mốc waypoint, lịch sử).
3. Kêu Robot tự động đi lấy hàng (tạo và kích hoạt A* pickup mission).
4. Kêu Robot chuyển hàng từ kho này sang kho khác, tự động cập nhật Database.
5. Kiểm tra vị trí và trạng thái robot thời gian thực.
"""

import os
import re
import json
import requests
from typing import Dict, Any, List, Optional
from datetime import datetime

from backend.database import (
    get_all_warehouses,
    get_warehouse_by_code,
    get_racks_by_warehouse,
    get_all_items,
    get_items_by_rack,
    log_pickup_action,
    log_robot_movement,
    get_db_connection
)
from backend.mission_manager import mission_manager
from backend.multiagent_bus import multiagent_bus

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "agent_config.json")
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent"

# ==========================================
# 1. AGENT CONFIGURATION (API KEY)
# ==========================================

def get_api_key() -> str:
    """Gets Gemini API key from environment or config file."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("gemini_api_key", "").strip()
        except Exception:
            pass
    return ""

def set_api_key(api_key: str) -> bool:
    """Saves Gemini API key to config file."""
    try:
        data = {}
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        data["gemini_api_key"] = api_key.strip()
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"[AGENT] Error saving API key: {e}")
        return False


# ==========================================
# 2. SEED SAMPLE ITEMS (If Database Empty)
# ==========================================

def ensure_sample_inventory():
    """Ensures there are sample items in warehouses A, B, C, D for immediate testing."""
    items = get_all_items()
    if len(items) > 0:
        return

    conn = get_db_connection()
    cursor = conn.cursor()

    # Get warehouse and rack IDs
    racks = cursor.execute("SELECT r.id, r.code, w.code as wh_code FROM racks r JOIN warehouses w ON r.warehouse_id = w.id").fetchall()
    rack_map = {f"{r['wh_code']}_{r['code']}": r['id'] for r in racks}

    sample_items = [
        ("ESP32-DEV", "Bo Mạch Điều Khiển ESP32-WROOM", "EK-ESP32-01", 25, "WP_KHO_A", rack_map.get("A_RACK-A1", 1)),
        ("RES-KIT", "Bộ Điện Trở Dán Đa Năng", "EK-RES-02", 50, "WP_RACK_A2", rack_map.get("A_RACK-A2", 2)),
        ("STEPPER-N17", "Động Cơ Bước NEMA 17 42mm", "MC-NEMA17-01", 14, "WP_KHO_B", rack_map.get("B_RACK-B1", 4)),
        ("BEARING-608", "Vòng Bi Bạc Đạn 608ZZ", "MC-BRG-02", 30, "WP_RACK_B2", rack_map.get("B_RACK-B2", 5)),
        ("SENSOR-SR04", "Cảm Biến Khoảng Cách Siêu Âm HC-SR04", "SN-SR04-01", 40, "WP_KHO_C", rack_map.get("C_RACK-C1", 7)),
        ("SENSOR-OV5647", "Mô-đun Camera CSI OV5647 5MP", "SN-CAM-02", 18, "WP_RACK_C2", rack_map.get("C_RACK-C2", 8)),
        ("BOX-GIFT01", "Kiện Hàng Đóng Gói Hoàn Thiện #01", "PK-GIFT-01", 10, "WP_KHO_D", rack_map.get("D_RACK-D1", 10)),
        ("BOX-ROBOT02", "Hộp Sản Phẩm Robot Kho Mini Hoàn Chỉnh", "PK-RBT-02", 6, "WP_RACK_D2", rack_map.get("D_RACK-D2", 11)),
    ]

    for code, name, sku, qty, wp, r_id in sample_items:
        cursor.execute("""
            INSERT OR IGNORE INTO items (rack_id, code, name, sku, quantity, pickup_location_id, status)
            VALUES (?, ?, ?, ?, ?, ?, 'IN_STOCK')
        """, (r_id, code, name, sku, qty, wp))

    conn.commit()
    conn.close()
    print("[AGENT] ✅ Đã khởi tạo các mặt hàng mẫu sẵn sàng cho Agent thử nghiệm!")


# ==========================================
# 3. AGENT TOOLS / CAPABILITIES
# ==========================================

def tool_query_inventory(warehouse_code: Optional[str] = None, keyword: Optional[str] = None) -> Dict[str, Any]:
    """Tra cứu danh sách hàng tồn kho theo kho hoặc từ khóa."""
    items = get_all_items()
    filtered = []
    
    wh_code_clean = warehouse_code.upper().strip() if warehouse_code else None

    for item in items:
        # Filter warehouse
        if wh_code_clean and item.get("warehouse_code") != wh_code_clean:
            continue
        # Filter keyword
        if keyword:
            kw = keyword.lower().strip()
            item_text = f"{item.get('name', '')} {item.get('code', '')} {item.get('sku', '')} {item.get('rack_name', '')}".lower()
            if kw not in item_text:
                continue
        filtered.append({
            "id": item["id"],
            "code": item["code"],
            "name": item["name"],
            "sku": item.get("sku", ""),
            "quantity": item["quantity"],
            "status": item["status"],
            "warehouse_code": item.get("warehouse_code"),
            "warehouse_name": item.get("warehouse_name"),
            "rack_code": item.get("rack_code"),
            "rack_name": item.get("rack_name"),
            "pickup_location_id": item.get("pickup_location_id")
        })

    return {
        "total_found": len(filtered),
        "warehouse_filter": wh_code_clean or "TẤT CẢ",
        "keyword_filter": keyword or "KHÔNG",
        "items": filtered
    }

def tool_get_item_details(item_query: str) -> Dict[str, Any]:
    """Tìm kiếm chi tiết 1 sản phẩm theo tên hoặc mã hàng."""
    items = get_all_items()
    query = str(item_query).lower().strip()

    exact_match = None
    fuzzy_match = None
    best_score = 0

    # Tokenize query for flexible Vietnamese matching
    q_tokens = [t for t in re.split(r"[\s\-_,]+", query) if len(t) >= 2]

    for item in items:
        code_l = item["code"].lower()
        name_l = item["name"].lower()
        sku_l = (item.get("sku") or "").lower()
        full_text = f"{code_l} {name_l} {sku_l}"

        if code_l == query or str(item["id"]) == query:
            exact_match = item
            break
        if query in name_l or query in code_l:
            exact_match = item
            break

        # Token matching score
        score = sum(1 for t in q_tokens if t in full_text)
        if score > best_score:
            best_score = score
            fuzzy_match = item

    target = exact_match or (fuzzy_match if best_score > 0 else None)
    if not target:
        return {"found": False, "error": f"Không tìm thấy sản phẩm nào khớp với '{item_query}'."}

    return {
        "found": True,
        "item": {
            "id": target["id"],
            "code": target["code"],
            "name": target["name"],
            "sku": target.get("sku", "Chưa có"),
            "quantity": target["quantity"],
            "status": target["status"],
            "warehouse": f"Kho {target.get('warehouse_code')} ({target.get('warehouse_name')})",
            "rack": f"{target.get('rack_name')} ({target.get('rack_code')})",
            "waypoint": target.get("pickup_location_id"),
            "created_at": target.get("created_at")
        }
    }

def tool_dispatch_pickup(item_query: str, quantity: int = 1) -> Dict[str, Any]:
    """Kêu Robot AGV di chuyển đến vị trí kệ hàng để lấy hàng."""
    details = tool_get_item_details(item_query)
    if not details.get("found"):
        return {"success": False, "error": details.get("error")}

    item = details["item"]
    if item["quantity"] <= 0:
        return {"success": False, "error": f"Sản phẩm '{item['name']}' đã HẾT HÀNG trong kho (Số lượng: 0)."}

    # Lấy thông tin kho và waypoint
    wh_code = item["warehouse"].split()[1] if "Kho " in item["warehouse"] else "A"
    goal_wp = item.get("waypoint") or f"WP_KHO_{wh_code}"

    # Gọi mission manager để khởi động robot chạy A*
    res = mission_manager.create_pickup_mission(
        item_id=item["id"],
        warehouse_code=wh_code,
        goal_wp=goal_wp
    )

    if not res.get("success"):
        return {"success": False, "error": res.get("error")}

    return {
        "success": True,
        "action": "PICKUP_DISPATCHED",
        "mission_id": res.get("mission_id"),
        "mission_code": res.get("mission_code"),
        "item_name": item["name"],
        "item_code": item["code"],
        "target_warehouse": f"Kho {wh_code}",
        "target_rack": item["rack"],
        "goal_waypoint": goal_wp,
        "total_distance_m": res.get("total_distance_m"),
        "path_ids": res.get("path_ids"),
        "message": f"🚀 Đã điều động Robot AGV lên đường lấy {quantity} '{item['name']}' tại {item['rack']} (Kho {wh_code})! Tổng quãng đường: {res.get('total_distance_m')} mét."
    }

def tool_transfer_item(item_query: str, target_warehouse: str, target_rack: Optional[str] = None, dispatch_robot: bool = True) -> Dict[str, Any]:
    """Chuyển mặt hàng sang kho khác, cập nhật DB và có thể điều động robot."""
    details = tool_get_item_details(item_query)
    if not details.get("found"):
        return {"success": False, "error": details.get("error")}

    item = details["item"]
    target_wh_code = target_warehouse.upper().strip()

    conn = get_db_connection()
    cursor = conn.cursor()

    # Tìm kho đích
    target_wh = cursor.execute("SELECT * FROM warehouses WHERE code = ?", (target_wh_code,)).fetchone()
    if not target_wh:
        conn.close()
        return {"success": False, "error": f"Kho đích '{target_wh_code}' không tồn tại trong hệ thống. Chỉ có Kho A, B, C, D."}

    target_wh_id = target_wh["id"]

    # Tìm kệ đích trong kho
    if target_rack:
        target_r = cursor.execute(
            "SELECT * FROM racks WHERE warehouse_id = ? AND (code = ? OR name LIKE ?)",
            (target_wh_id, target_rack.upper(), f"%{target_rack}%")
        ).fetchone()
    else:
        target_r = cursor.execute(
            "SELECT * FROM racks WHERE warehouse_id = ? ORDER BY id ASC LIMIT 1",
            (target_wh_id,)
        ).fetchone()

    if not target_r:
        # Tạo kệ mặc định
        def_rack_code = f"RACK-{target_wh_code}1"
        cursor.execute(
            "INSERT INTO racks (warehouse_id, code, name, x_coord, y_coord, description) VALUES (?, ?, ?, 100, 150, ?)",
            (target_wh_id, def_rack_code, f"Kệ Hàng {target_wh_code}1", f"Kệ chính Kho {target_wh_code}")
        )
        target_rack_id = cursor.lastrowid
        rack_code_used = def_rack_code
        rack_name_used = f"Kệ Hàng {target_wh_code}1"
    else:
        target_rack_id = target_r["id"]
        rack_code_used = target_r["code"]
        rack_name_used = target_r["name"]

    new_waypoint = f"WP_KHO_{target_wh_code}"

    # Cập nhật sản phẩm
    cursor.execute("""
        UPDATE items 
        SET rack_id = ?, pickup_location_id = ?
        WHERE id = ?
    """, (target_rack_id, new_waypoint, item["id"]))

    # Ghi log chuyển kho
    note_msg = f"Chuyển từ {item['warehouse']} sang Kho {target_wh_code} ({rack_name_used})"
    cursor.execute("""
        INSERT INTO inventory_logs (item_id, warehouse_id, action_type, quantity_changed, note)
        VALUES (?, ?, 'TRANSFER', ?, ?)
    """, (item["id"], target_wh_id, item["quantity"], note_msg))

    conn.commit()
    conn.close()

    robot_dispatched_msg = ""
    if dispatch_robot:
        # Điều động robot chạy tới lấy và giao
        res_m = mission_manager.create_pickup_mission(
            item_id=item["id"],
            warehouse_code=target_wh_code,
            goal_wp=new_waypoint
        )
        if res_m.get("success"):
            robot_dispatched_msg = f" 🤖 Robot AGV đã nhận lệnh chuyển hàng thực tế sang Kho {target_wh_code} (Mã nhiệm vụ: {res_m.get('mission_code')})!"

    return {
        "success": True,
        "action": "ITEM_TRANSFERRED",
        "item_name": item["name"],
        "item_code": item["code"],
        "from": item["warehouse"],
        "to_warehouse": f"Kho {target_wh_code} ({target_wh['name']})",
        "to_rack": f"{rack_name_used} ({rack_code_used})",
        "message": f"✅ Đã chuyển thành công sản phẩm '{item['name']}' sang Kho {target_wh_code} ({rack_name_used}) trong cơ sở dữ liệu!{robot_dispatched_msg}"
    }

def tool_get_robot_status() -> Dict[str, Any]:
    """Lấy tọa độ, trạng thái và mốc waypoint hiện tại của Robot AGV."""
    telem = mission_manager.get_telemetry()
    return {
        "status": "success",
        "telemetry": telem.get("telemetry", {}),
        "active_mission": telem.get("active_mission")
    }

def tool_start_patrol() -> Dict[str, Any]:
    """Kích hoạt chu trình Tuần Tra Kho & Kiểm Đếm Kệ Hàng Tự Động."""
    return multiagent_bus.start_patrol()


def _node_label_vn(node_id: Optional[str]) -> str:
    if not node_id:
        return "Điểm D"
    up = str(node_id).upper()
    if "_A" in up or "RACK_A" in up:
        return "Điểm A"
    if "_B" in up or "RACK_B" in up:
        return "Điểm B"
    if "_C" in up or "RACK_C" in up:
        return "Điểm C"
    if "_D" in up or "RACK_D" in up or up == "WP_BASE":
        return "Điểm D"
    return str(node_id)


def _node_code_letter(node_id: Optional[str]) -> str:
    if not node_id:
        return "D"
    up = str(node_id).upper()
    if "_A" in up or "RACK_A" in up:
        return "A"
    if "_B" in up or "RACK_B" in up:
        return "B"
    if "_C" in up or "RACK_C" in up:
        return "C"
    return "D"


def tool_navigate_to_warehouse(target_warehouse: str, start_warehouse: Optional[str] = None) -> Dict[str, Any]:
    """Điều khiển xe robot chạy thẳng đến điểm kho A, B, C hoặc D (hỗ trợ chỉ định cả điểm xuất phát)."""
    from robot.kinematics import kinematics_engine

    wh = str(target_warehouse or "").strip().upper().replace("KHO", "").replace("ĐIỂM", "").replace("DIEM", "").strip()
    if wh not in ("A", "B", "C", "D"):
        return {"success": False, "error": f"Chỉ hỗ trợ 4 điểm kho A, B, C, D (không có '{target_warehouse}')."}

    goal_wp = f"WP_KHO_{wh}"
    start_wp = None
    if start_warehouse:
        sw = str(start_warehouse).strip().upper().replace("KHO", "").replace("ĐIỂM", "").replace("DIEM", "").strip()
        if sw in ("A", "B", "C", "D"):
            start_wp = f"WP_KHO_{sw}"

    with mission_manager.lock:
        if not start_wp:
            start_wp = mission_manager.robot_telemetry.get("current_node_id") or "WP_KHO_D"
        cur_heading = float(mission_manager.robot_telemetry.get("heading_angle", 0.0))

    if start_wp not in mission_manager.graph.nodes:
        start_wp = "WP_KHO_D"

    route_res = mission_manager.graph.a_star_search(
        start_wp,
        goal_wp,
        blocked_nodes=mission_manager.blocked_nodes_set,
        initial_heading_deg=cur_heading
    )
    if not route_res.get("success"):
        return {"success": False, "error": route_res.get("error", "Không tìm được đường đi.")}

    actions = route_res.get("physical_actions", [])
    path_coords = route_res.get("path_coords", [])
    path_letters = []
    for p in path_coords:
        ltr = _node_code_letter(p.get("node_id"))
        if not path_letters or path_letters[-1] != ltr:
            path_letters.append(ltr)
    route_str = " ➔ ".join(path_letters) if path_letters else f"{_node_code_letter(start_wp)} ➔ {wh}"

    # Đặt tọa độ xuất phát + lưu đường xanh lên telemetry để Bản Đồ vẽ ngay lập tức
    start_node = mission_manager.graph.nodes[start_wp]
    with mission_manager.lock:
        mission_manager.robot_telemetry["current_node_id"] = start_wp
        mission_manager.robot_telemetry["x"] = start_node.x
        mission_manager.robot_telemetry["y"] = start_node.y
        mission_manager.robot_telemetry["active_route_coords"] = path_coords

    if not actions:
        return {
            "success": True,
            "target_warehouse": wh,
            "total_distance_m": 0.0,
            "path_coords": path_coords,
            "message": f"Xe robot hiện đã đang ở Điểm {wh}."
        }

    # Ghi lịch sử di chuyển vào database
    log_robot_movement(
        _node_code_letter(start_wp),
        wh,
        action_type="CHẠY AI",
        distance_m=route_res.get("total_distance_m", 0.0),
        note="Điều khiển qua Trợ Lý AI",
        route_summary=route_str
    )

    def on_step(act, cur, tot):
        with mission_manager.lock:
            mission_manager.robot_telemetry["status"] = "NAVIGATING"
            mission_manager.robot_telemetry["current_action_desc"] = f"[{cur}/{tot}] {act.get('description', '')}"
            if act.get("action_type") == "WAYPOINT_CHECKPOINT" and act.get("node_id") in mission_manager.graph.nodes:
                nd = mission_manager.graph.nodes[act["node_id"]]
                mission_manager.robot_telemetry["current_node_id"] = act["node_id"]
                mission_manager.robot_telemetry["x"] = nd.x
                mission_manager.robot_telemetry["y"] = nd.y

    def on_progress(act, frac, start_heading):
        act_type = act.get("action_type", "")
        with mission_manager.lock:
            if act_type in ("TURN_RIGHT", "TURN_LEFT") and "angle_deg" in act:
                mission_manager.robot_telemetry["heading_angle"] = round((start_heading + act["angle_deg"] * frac) % 360.0, 1)
            elif act_type == "DRIVE_FORWARD":
                f_id = act.get("from_node")
                t_id = act.get("to_node")
                if f_id in mission_manager.graph.nodes and t_id in mission_manager.graph.nodes:
                    nf = mission_manager.graph.nodes[f_id]
                    nt = mission_manager.graph.nodes[t_id]
                    if abs(nt.x - nf.x) > 1e-3 or abs(nt.y - nf.y) > 1e-3:
                        mission_manager.robot_telemetry["heading_angle"] = round(
                            kinematics_engine.calculate_heading_deg(nf.x, nf.y, nt.x, nt.y), 1
                        )
                    mission_manager.robot_telemetry["x"] = round(nf.x + (nt.x - nf.x) * frac, 2)
                    mission_manager.robot_telemetry["y"] = round(nf.y + (nt.y - nf.y) * frac, 2)
                    if frac >= 0.99:
                        mission_manager.robot_telemetry["current_node_id"] = t_id

    def on_finish(ok):
        with mission_manager.lock:
            mission_manager.robot_telemetry["status"] = "IDLE"
            mission_manager.robot_telemetry["current_action_desc"] = f"Đã đến Điểm {wh}" if ok else "Đã dừng"
            if ok and goal_wp in mission_manager.graph.nodes:
                nd = mission_manager.graph.nodes[goal_wp]
                mission_manager.robot_telemetry["current_node_id"] = goal_wp
                mission_manager.robot_telemetry["x"] = nd.x
                mission_manager.robot_telemetry["y"] = nd.y

    exec_res = kinematics_engine.execute_route_actions(
        actions,
        on_step_callback=on_step,
        on_finish_callback=on_finish,
        on_progress_callback=on_progress,
        get_heading_fn=lambda: mission_manager.robot_telemetry.get("heading_angle", 0.0)
    )
    if not exec_res.get("success"):
        return {"success": False, "error": exec_res.get("error", "Robot đang bận.")}

    return {
        "success": True,
        "target_warehouse": wh,
        "goal_waypoint": goal_wp,
        "path_coords": path_coords,
        "total_distance_m": route_res.get("total_distance_m", 0.0),
        "estimated_time_s": route_res.get("estimated_time_s", 0.0),
        "message": f"Đã điều xe chạy tuyến {route_str} — quãng đường {route_res.get('total_distance_m', 0)}m, dự kiến {route_res.get('estimated_time_s', 0)}s."
    }


def tool_navigate_multi_stations(stations: List[str], start_from_first: bool = False) -> Dict[str, Any]:
    """Điều khiển xe robot chạy liên tiếp nhiều chặng (2 điểm trở lên) qua A, B, C, D."""
    from robot.kinematics import kinematics_engine

    cleaned: List[str] = []
    for raw_s in (stations or []):
        c = str(raw_s or "").strip().upper().replace("KHO", "").replace("ĐIỂM", "").replace("DIEM", "").replace("TRẠM", "").replace("TRAM", "").strip()
        if c in ("A", "B", "C", "D"):
            if not cleaned or cleaned[-1] != c:
                cleaned.append(c)

    if not cleaned:
        return {"success": False, "error": "Chưa có điểm kho hợp lệ (chỉ hỗ trợ A, B, C, D)."}

    with mission_manager.lock:
        cur_node = mission_manager.robot_telemetry.get("current_node_id") or "WP_KHO_D"
        cur_heading = float(mission_manager.robot_telemetry.get("heading_angle", 0.0))

    cur_letter = _node_code_letter(cur_node)
    if not start_from_first:
        if cleaned[0] != cur_letter:
            cleaned.insert(0, cur_letter)

    if len(cleaned) < 2:
        return {
            "success": True,
            "stations": cleaned,
            "total_distance_m": 0.0,
            "message": f"Xe robot hiện đã đang ở Điểm {cleaned[0]}."
        }

    wp_list = [f"WP_KHO_{c}" for c in cleaned]
    route_res = mission_manager.graph.plan_multi_station_route(
        wp_list,
        blocked_nodes=mission_manager.blocked_nodes_set,
        initial_heading_deg=cur_heading
    )
    if not route_res.get("success"):
        return {"success": False, "error": route_res.get("error", "Không lập được tuyến nhiều chặng.")}

    actions = route_res.get("physical_actions", [])
    path_coords = route_res.get("path_coords", [])
    path_letters = []
    for p in path_coords:
        ltr = _node_code_letter(p.get("node_id"))
        if not path_letters or path_letters[-1] != ltr:
            path_letters.append(ltr)
    route_str = " ➔ ".join(path_letters) if path_letters else " ➔ ".join(cleaned)

    start_wp = wp_list[0]
    goal_wp = wp_list[-1]
    start_node = mission_manager.graph.nodes[start_wp]
    with mission_manager.lock:
        mission_manager.robot_telemetry["current_node_id"] = start_wp
        mission_manager.robot_telemetry["x"] = start_node.x
        mission_manager.robot_telemetry["y"] = start_node.y
        mission_manager.robot_telemetry["active_route_coords"] = path_coords

    log_robot_movement(
        cleaned[0],
        cleaned[-1],
        action_type="CHẠY AI",
        distance_m=route_res.get("total_distance_m", 0.0),
        note=f"Chạy nhiều chặng qua AI ({len(cleaned) - 1} chặng)",
        route_summary=route_str
    )

    def on_step(act, cur, tot):
        with mission_manager.lock:
            mission_manager.robot_telemetry["status"] = "NAVIGATING"
            mission_manager.robot_telemetry["current_action_desc"] = f"[{cur}/{tot}] {act.get('description', '')}"
            if act.get("action_type") in ("WAYPOINT_CHECKPOINT", "STATION_DWELL") and act.get("node_id") in mission_manager.graph.nodes:
                nd = mission_manager.graph.nodes[act["node_id"]]
                mission_manager.robot_telemetry["current_node_id"] = act["node_id"]
                mission_manager.robot_telemetry["x"] = nd.x
                mission_manager.robot_telemetry["y"] = nd.y

    def on_progress(act, frac, start_heading):
        act_type = act.get("action_type", "")
        with mission_manager.lock:
            if act_type in ("TURN_RIGHT", "TURN_LEFT") and "angle_deg" in act:
                mission_manager.robot_telemetry["heading_angle"] = round((start_heading + act["angle_deg"] * frac) % 360.0, 1)
            elif act_type == "DRIVE_FORWARD":
                f_id = act.get("from_node")
                t_id = act.get("to_node")
                if f_id in mission_manager.graph.nodes and t_id in mission_manager.graph.nodes:
                    nf = mission_manager.graph.nodes[f_id]
                    nt = mission_manager.graph.nodes[t_id]
                    if abs(nt.x - nf.x) > 1e-3 or abs(nt.y - nf.y) > 1e-3:
                        mission_manager.robot_telemetry["heading_angle"] = round(
                            kinematics_engine.calculate_heading_deg(nf.x, nf.y, nt.x, nt.y), 1
                        )
                    mission_manager.robot_telemetry["x"] = round(nf.x + (nt.x - nf.x) * frac, 2)
                    mission_manager.robot_telemetry["y"] = round(nf.y + (nt.y - nf.y) * frac, 2)
                    if frac >= 0.99:
                        mission_manager.robot_telemetry["current_node_id"] = t_id

    def on_finish(ok):
        with mission_manager.lock:
            mission_manager.robot_telemetry["status"] = "IDLE"
            mission_manager.robot_telemetry["current_action_desc"] = f"Đã hoàn tất tuyến {route_str}" if ok else "Đã dừng"
            if ok and goal_wp in mission_manager.graph.nodes:
                nd = mission_manager.graph.nodes[goal_wp]
                mission_manager.robot_telemetry["current_node_id"] = goal_wp
                mission_manager.robot_telemetry["x"] = nd.x
                mission_manager.robot_telemetry["y"] = nd.y

    exec_res = kinematics_engine.execute_route_actions(
        actions,
        on_step_callback=on_step,
        on_finish_callback=on_finish,
        on_progress_callback=on_progress,
        get_heading_fn=lambda: mission_manager.robot_telemetry.get("heading_angle", 0.0)
    )
    if not exec_res.get("success"):
        return {"success": False, "error": exec_res.get("error", "Robot đang bận.")}

    return {
        "success": True,
        "stations": cleaned,
        "path_coords": path_coords,
        "total_distance_m": route_res.get("total_distance_m", 0.0),
        "estimated_time_s": route_res.get("estimated_time_s", 0.0),
        "message": f"Đã điều xe chạy tuyến {route_str} — tổng quãng đường {route_res.get('total_distance_m', 0)}m, dự kiến {route_res.get('estimated_time_s', 0)}s."
    }


def format_tool_result_vietnamese(func_name: str, tool_result: Any) -> str:
    """Chuyển mọi kết quả tool sang tiếng Việt rõ ràng, không bao giờ in JSON thô."""
    if not isinstance(tool_result, dict):
        return str(tool_result)

    if tool_result.get("message"):
        return str(tool_result["message"])

    if tool_result.get("error"):
        return f"Không thể thực hiện: {tool_result['error']}"

    if func_name == "get_robot_status":
        telem = tool_result.get("telemetry", {})
        cur_label = _node_label_vn(telem.get("current_node_id"))
        x = float(telem.get("x", 0.5))
        y = float(telem.get("y", 0.5))
        heading = float(telem.get("heading_angle", 0.0))
        status = telem.get("status", "IDLE")
        desc = telem.get("current_action_desc", "Sẵn sàng")
        return (
            f"**Trạng thái Robot hiện tại:**\n"
            f"• Vị trí: **{cur_label}** (X = {x:.2f}m, Y = {y:.2f}m)\n"
            f"• Góc hướng: **{heading:.0f}°**\n"
            f"• Trạng thái: **{status}** — {desc}"
        )

    if func_name == "query_warehouse_inventory":
        items = tool_result.get("items", [])
        wh_f = tool_result.get("warehouse_filter", "TẤT CẢ")
        if not items:
            return f"Hiện không có mặt hàng nào tại kho {wh_f}."
        lines = [f"**Danh sách hàng tồn ({len(items)} mặt hàng):**"]
        for it in items[:15]:
            lines.append(f"• **{it.get('code')}** — {it.get('name')} | Kho {it.get('warehouse_code')} | SL: **{it.get('quantity')}**")
        return "\n".join(lines)

    if func_name == "get_item_details":
        if not tool_result.get("found"):
            return tool_result.get("error", "Không tìm thấy sản phẩm phù hợp.")
        it = tool_result.get("item", {})
        return (
            f"**Thông tin sản phẩm {it.get('code')}:**\n"
            f"• Tên: {it.get('name')}\n"
            f"• Kho: {it.get('warehouse')} | Kệ: {it.get('rack')}\n"
            f"• Số lượng: **{it.get('quantity')}** | Trạng thái: {it.get('status')}"
        )

    return "Đã thực hiện xong yêu cầu."


# ==========================================
# 4. GEMINI FUNCTION DECLARATIONS
# ==========================================

GEMINI_TOOLS_SCHEMA = [
    {
        "function_declarations": [
            {
                "name": "query_warehouse_inventory",
                "description": "Tra cứu xem trong kho có những mặt hàng gì, số lượng tồn kho bao nhiêu, nằm ở kệ nào hay kho A, B, C, D nào.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "warehouse_code": {
                            "type": "STRING",
                            "description": "Mã kho muốn lọc: 'A', 'B', 'C', hoặc 'D'. Nếu muốn xem tất cả thì để trống."
                        },
                        "keyword": {
                            "type": "STRING",
                            "description": "Từ khóa tìm kiếm theo tên hoặc mã hàng (ví dụ: 'cảm biến', 'ESP32', 'động cơ')."
                        }
                    }
                }
            },
            {
                "name": "get_item_details",
                "description": "Tra cứu thông tin chi tiết một mặt hàng cụ thể gồm mã SKU, số lượng, kệ hàng, vị trí mốc lấy hàng.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "item_query": {
                            "type": "STRING",
                            "description": "Mã sản phẩm hoặc tên sản phẩm cần xem thông tin."
                        }
                    },
                    "required": ["item_query"]
                }
            },
            {
                "name": "dispatch_robot_pickup",
                "description": "Kêu Robot AGV tự động di chuyển đến kệ hàng trong kho để gắp và lấy hàng hóa chỉ định.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "item_query": {
                            "type": "STRING",
                            "description": "Tên sản phẩm hoặc mã sản phẩm cần lấy (ví dụ: 'ESP32', 'cảm biến siêu âm', 'STEPPER-N17')."
                        },
                        "quantity": {
                            "type": "INTEGER",
                            "description": "Số lượng muốn lấy (mặc định 1)."
                        }
                    },
                    "required": ["item_query"]
                }
            },
            {
                "name": "transfer_item_warehouse",
                "description": "Chuyển một mặt hàng từ kho hiện tại sang một kho khác (hoặc kệ khác), cập nhật cơ sở dữ liệu kho và tự động điều robot di chuyển.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "item_query": {
                            "type": "STRING",
                            "description": "Tên hoặc mã sản phẩm cần chuyển (ví dụ: 'ESP32', 'cảm biến siêu âm')."
                        },
                        "target_warehouse": {
                            "type": "STRING",
                            "description": "Mã kho đích muốn chuyển tới: 'A', 'B', 'C', hoặc 'D'."
                        },
                        "target_rack": {
                            "type": "STRING",
                            "description": "Mã kệ đích muốn xếp vào (ví dụ: 'RACK-B1', 'RACK-C2'). Để trống nếu muốn hệ thống tự chọn kệ đầu tiên."
                        },
                        "dispatch_robot": {
                            "type": "BOOLEAN",
                            "description": "Có cho Robot di chuyển chuyển hàng trên sân sa bàn hay không (mặc định True)."
                        }
                    },
                    "required": ["item_query", "target_warehouse"]
                }
            },
            {
                "name": "get_robot_status",
                "description": "Xem vị trí hiện tại của Robot AGV, tọa độ X/Y, mốc waypoint đang đứng, trạng thái di chuyển hoặc gắp hàng.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "navigate_to_warehouse",
                "description": "Điều khiển xe robot chạy 1 chặng đến 1 điểm kho A, B, C hoặc D (có thể kèm điểm xuất phát nếu nói 'từ kho X qua kho Y'). Nếu người dùng muốn đi qua từ 2 điểm đích trở lên (ví dụ 'qua kho D rồi qua tiếp kho C'), hãy dùng 'navigate_multi_stations'.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target_warehouse": {
                            "type": "STRING",
                            "description": "Điểm kho đích: 'A', 'B', 'C' hoặc 'D'."
                        },
                        "start_warehouse": {
                            "type": "STRING",
                            "description": "Điểm kho xuất phát (tùy chọn): 'A', 'B', 'C' hoặc 'D'. Bỏ trống nếu đi từ vị trí hiện tại."
                        }
                    },
                    "required": ["target_warehouse"]
                }
            },
            {
                "name": "navigate_multi_stations",
                "description": "Điều khiển xe robot chạy liên tiếp qua nhiều chặng (2 điểm đích trở lên), ví dụ: 'cho xe qua kho D rồi lại qua tiếp kho C', 'từ kho A sang B rồi qua C'.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "stations": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Danh sách theo thứ tự các điểm kho A, B, C, D cần đi qua (ví dụ ['D', 'C'] hoặc ['A', 'B', 'C'])."
                        },
                        "start_from_first": {
                            "type": "BOOLEAN",
                            "description": "Đặt true nếu người dùng nói rõ điểm xuất phát đầu tiên ('từ kho A qua D rồi C'); đặt false nếu xe đi từ vị trí hiện tại qua các điểm trong danh sách ('qua kho D rồi qua tiếp kho C')."
                        }
                    },
                    "required": ["stations"]
                }
            },
            {
                "name": "start_warehouse_patrol",
                "description": "Khởi động chế độ Tuần Tra Kho & Kiểm Đếm Kệ Hàng Tự Động. Robot sẽ lần lượt di chuyển qua Kho A, B, C, D để quét mã QR và kiểm kê số lượng.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            }
        ]
    }
]

SYSTEM_INSTRUCTION = """
Bạn là Trợ Lý AI Điều Hành Kho cho hệ thống Robot AGV.
Nhiệm vụ của bạn:
1. Trả lời ngắn gọn, rõ ràng, thân thiện bằng Tiếng Việt (không in mã JSON thô).
2. Khi người dùng yêu cầu chạy xe qua NHIỀU chặng / nhiều điểm liên tiếp (ví dụ: 'cho xe qua kho D rồi lại qua tiếp kho C', 'đi từ A qua B rồi sang C') -> BẮT BUỘC gọi hàm 'navigate_multi_stations' với danh sách đủ các điểm theo đúng thứ tự.
3. Khi người dùng yêu cầu chạy xe 1 chặng đến 1 điểm ('chạy xe đến kho C', 'từ kho A qua kho D') -> Hãy gọi hàm 'navigate_to_warehouse'.
4. Khi người dùng yêu cầu 'lấy hàng', 'gắp hàng' -> Hãy gọi hàm 'dispatch_robot_pickup'.
5. Khi người dùng yêu cầu 'chuyển hàng [tên hàng] sang kho khác' -> Hãy gọi hàm 'transfer_item_warehouse'.
6. Khi người dùng hỏi 'kho có gì', 'kiểm tra kho', 'tìm hàng' -> Hãy gọi hàm 'query_warehouse_inventory'.
7. Khi người dùng hỏi vị trí xe, robot ở đâu -> Hãy gọi hàm 'get_robot_status'.
8. Khi người dùng yêu cầu tuần tra kho -> Hãy gọi hàm 'start_warehouse_patrol'.
"""

# ==========================================
# 5. LOCAL INTENT NLP & CONVERSATIONAL ENGINE
# ==========================================

def _extract_nav_sequence(msg_lower: str):
    """Tách danh sách điểm A/B/C/D theo thứ tự từ câu lệnh tiếng Việt."""
    all_points = re.findall(
        r'(?:kho|điểm|diem|trạm|tram|từ|tu|đến|tới|qua|sang|về|den|toi|ve|rồi|roi|tiếp|tiep|và|va|,)\s*(?:kho|điểm|diem|trạm|tram)?\s*([a-d])\b',
        msg_lower
    )
    seq: List[str] = []
    for p in all_points:
        up = p.upper()
        if not seq or seq[-1] != up:
            seq.append(up)
    has_explicit_from = bool(
        seq and re.search(r'(?:từ|tu)\s+(?:kho|điểm|diem|trạm|tram)?\s*' + seq[0].lower() + r'\b', msg_lower)
    )
    return seq, has_explicit_from


def handle_local_nlp(user_message: str) -> str:
    """
    Bộ não AI Thông Minh Cục Bộ (Zero-API-Key Intelligent Conversational Engine).
    Xử lý:
    1. Chuyển hàng giữa các kho (Transfer) kể cả khi viết tắt/lỗi dính chữ (vd: 'lay cho toi ESP32o kho A qua kho B')
    2. Lấy hàng / gắp hàng (Pickup) & kích hoạt A* Pathfinding
    3. Tuần tra an ninh & kiểm kê 4 trạm tự động (Patrol)
    4. Tra cứu tồn kho & vị trí kệ hàng chi tiết
    5. Giám sát vị trí & trạng thái xe AGV
    6. Trò chuyện & giải đáp kiến thức học thuật chuyên sâu (A*, Multi-Agent, Kinematics, YOLOv8, phần cứng)
    """
    raw = user_message.strip()
    msg = raw.lower()

    # -------------------------------------------------------------
    # 0. Ý ĐỊNH CHẠY XE 1 CHẶNG HOẶC NHIỀU CHẶNG QUA CÁC ĐIỂM A, B, C, D
    # Ví dụ: 'cho xe qua kho D rồi lại qua tiếp kho C', 'từ kho A qua B rồi C', 'chạy xe đến kho C'
    # -------------------------------------------------------------
    seq, has_explicit_from = _extract_nav_sequence(msg)
    has_drive_verb = re.search(r'\b(chạy|đi|di chuyển|cho xe|kêu xe|xe|chay|di|di chuyen)\b', msg)
    has_item_verb = re.search(r'\b(chuyển hàng|dời|lấy|gắp|mang|chở|bốc|chuyen hang|doi|lay|gap|mang)\b', msg)
    if seq and has_drive_verb and not has_item_verb:
        if len(seq) >= 2 and (not has_explicit_from or len(seq) >= 3):
            res = tool_navigate_multi_stations(seq, start_from_first=has_explicit_from)
            return format_tool_result_vietnamese("navigate_multi_stations", res)
        elif len(seq) == 2 and has_explicit_from:
            res = tool_navigate_to_warehouse(seq[1], start_warehouse=seq[0])
            return format_tool_result_vietnamese("navigate_to_warehouse", res)
        else:
            res = tool_navigate_to_warehouse(seq[0])
            return format_tool_result_vietnamese("navigate_to_warehouse", res)

    # -------------------------------------------------------------
    # 1. Ý ĐỊNH CHUYỂN HÀNG GIỮA CÁC KHO (TRANSFER ITEM)
    # Ví dụ: 'lay cho toi ESP32o kho A qua kho B', 'chuyển ESP32 sang kho B',
    #        'dời cảm biến siêu âm từ kho C qua kho D', 'mang RES-KIT về kho A'
    # -------------------------------------------------------------
    transfer_target = re.search(r'(?:sang|qua|đến|vào|tới|ve|den|vao|toi)\s+(?:kho\s*)?([a-d])\b', msg)
    has_transfer_verb = re.search(r'\b(chuyển|dời|move|transfer|đưa|mang|lấy|gắp|vận chuyển|chở|bốc|lay|gap|chuyen|doi|dua|mang)\b', msg)

    if transfer_target and has_transfer_verb:
        target_wh = transfer_target.group(1).upper()
        # Làm sạch chuỗi để tách chính xác tên hoặc mã sản phẩm
        cleaned = re.sub(r'(?:sang|qua|đến|vào|tới|ve|den|vao|toi)\s+(?:kho\s*)?[a-d]\b.*', '', msg)
        cleaned = re.sub(r'^(?:hãy|vui lòng|làm ơn|hay|vui long|lam on)?\s*(?:chuyển|dời|move|transfer|đưa|mang|lấy|gắp|vận chuyển|chở|bốc|lay|gap|chuyen|doi|dua|mang)\s+(?:cho\s+tôi|cho\s+toi|giúp\s+tôi|giup\s+toi|hộ\s+tôi|ho\s+toi|giúp|giup|hộ|ho)?\s*', '', cleaned)
        cleaned = re.sub(r'(?:từ|ở|tại|\bo\b|tu|tai)\s+(?:kho\s*)?[a-d]\b.*', '', cleaned)
        # Bắt trường hợp dính chữ như 'esp32o kho a'
        cleaned = re.sub(r'o\s+kho\s+[a-d]\b.*', '', cleaned)
        cleaned = re.sub(r'^(?:hàng|mã|sản phẩm|món|kiện|bo mạch|cảm biến|động cơ|hang|ma|san pham|mon|kien|bo mach|cam bien|dong co)\s+', '', cleaned.strip())
        item_query = cleaned.strip()

        if item_query:
            res = tool_transfer_item(item_query, target_wh, dispatch_robot=True)
            if res.get("success"):
                return (
                    f"🔄 **[AI Coordinator - Chuyển Hàng Thành Công]**\n\n"
                    f"{res.get('message')}\n\n"
                    f"📦 **Sản phẩm:** {res.get('item_name')}\n"
                    f"🚩 **Nguồn:** {res.get('from')}\n"
                    f"🏁 **Đích:** Kho {res.get('to_warehouse')} ({res.get('to_rack')})\n\n"
                    f"🤖 *Robot AGV đã nhận lệnh di chuyển trên sa bàn để lấy hàng và bàn giao sang Kho {res.get('to_warehouse')}.*"
                )
            else:
                return f"⚠️ **Không thể chuyển hàng:** {res.get('error')}\n💡 *Gợi ý: Bạn có thể hỏi 'Kho có gì?' để kiểm tra lại tên mã hàng.*"

    # -------------------------------------------------------------
    # 2. Ý ĐỊNH LẤY HÀNG / GẮP HÀNG (PICKUP ITEM)
    # Ví dụ: 'lấy cho tôi bo mạch ESP32', 'gắp hàng RES-KIT', 'lấy 1 cảm biến siêu âm'
    # -------------------------------------------------------------
    pickup_match = re.search(r'\b(lấy|gắp|pick|fetch|lay|gap)\b', msg)
    if pickup_match and not any(k in msg for k in ["sang", "qua", "chuyển", "dời", "đến kho", "vào kho"]):
        cleaned = re.sub(r'^(?:hãy|vui lòng|làm ơn|hay|vui long|lam on)?\s*(?:lấy|gắp|pick|fetch|lay|gap)\s+(?:cho\s+tôi|cho\s+toi|giúp\s+tôi|giup\s+toi|hộ\s+tôi|ho\s+toi|giúp|giup|hộ|ho)?\s*', '', msg)
        cleaned = re.sub(r'^(?:hàng|mã|sản phẩm|món|kiện|bo mạch|cảm biến|động cơ|1|2|3|cái|hộp|con|hang|ma|san pham)\s+', '', cleaned.strip())
        cleaned = re.sub(r'\s+(?:mang\s+về\s+base|về\s+base|về\s+trạm|ra\s+đây)$', '', cleaned.strip())
        item_query = cleaned.strip()

        if item_query:
            res = tool_dispatch_pickup(item_query, 1)
            if res.get("success"):
                return (
                    f"🤖 **[AI Coordinator - Đã Điều Phối Lấy Hàng]**\n\n"
                    f"{res.get('message')}\n\n"
                    f"📍 **Vị trí lấy:** Kệ `{res.get('target_rack')}` (Kho {res.get('target_warehouse')})\n"
                    f"🛣️ **Lộ trình A* tối ưu:** {' ➔ '.join(res.get('path_ids', []))}\n"
                    f"📏 **Tổng cự ly di chuyển:** {res.get('total_distance_m')} mét\n\n"
                    f"🦾 *Cánh tay 4 Servo PCA9685 sẽ tự động kích hoạt gắp hàng khi xe tới mốc Waypoint!*"
                )
            else:
                return f"⚠️ **Không tìm thấy sản phẩm:** {res.get('error')}\n💡 *Hãy thử gõ: 'Kho A có gì?' hoặc 'Xem danh sách hàng' để chọn đúng món nhé.*"

    # -------------------------------------------------------------
    # 3. Ý ĐỊNH TUẦN TRA KHO TỰ ĐỘNG (AUTONOMOUS PATROL)
    # -------------------------------------------------------------
    if any(k in msg for k in ["tuần tra", "patrol", "tuan tra", "kiểm tra kho", "an ninh", "quét kho", "đi một vòng", "kiem tra 4 tram"]):
        res = tool_start_patrol()
        if res.get("success"):
            return (
                f"🛡️ **[Multi-Agent - Chế Độ Tuần Tra Kho & Kiểm Đếm Kệ Hàng]**\n\n"
                f"{res.get('message')}\n\n"
                f"📍 **Lịch trình 4 Trạm:** {' ➔ '.join(res.get('stations', []))}\n"
                f"⏰ **Bắt đầu lúc:** {res.get('started_at')}\n\n"
                f"🔍 *SafetyAgent (HC-SR04) đang giám sát an toàn hành lang, VisionAgent (OV5647/YOLOv8) sẽ quét mã QR đối soát tồn kho từng trạm.*"
            )
        else:
            return f"⚠️ **Không thể khởi động tuần tra:** {res.get('error')}"

    # -------------------------------------------------------------
    # 4. Ý ĐỊNH KIỂM TRA VỊ TRÍ & TRẠNG THÁI ROBOT AGV
    # -------------------------------------------------------------
    if any(k in msg for k in ["ở đâu", "o dau", "vị trí", "vi tri", "trạng thái", "trang thai", "tọa độ", "toa do"]) and any(k in msg for k in ["robot", "xe", "agv"]):
        st = tool_get_robot_status()
        telem = st.get("telemetry", {})
        cur_node = telem.get("current_node_id", "WP_BASE")
        action = telem.get("current_action_desc", "IDLE")
        status = telem.get("status", "Sẵn sàng")
        return (
            f"🤖 **BÁO CÁO TRẠNG THÁI ROBOT AGV:**\n\n"
            f"• **Điểm mốc hiện tại:** `{cur_node}`\n"
            f"• **Tọa độ thực tế:** X = **{telem.get('x', 0.5):.2f}m**, Y = **{telem.get('y', 0.5):.2f}m**\n"
            f"• **Góc hướng đầu xe:** **{telem.get('heading_angle', 0.0):.1f}°**\n"
            f"• **Chế độ vận hành:** `{status}`\n"
            f"• **Hành vi hiện tại:** {action}\n"
            f"• **Nhiệm vụ đang chạy:** `{telem.get('active_mission_id') or 'Không có (Đang chờ)'}`"
        )

    # -------------------------------------------------------------
    # 5. DỪNG XE KHẨN CẤP (EMERGENCY STOP)
    # -------------------------------------------------------------
    if any(k in msg for k in ["dừng xe", "dừng lại", "phanh", "khẩn cấp", "emergency stop", "dung xe", "dung lai"]):
        mission_manager.emergency_stop()
        return "🛑 **[KHẨN CẤP]** Đã ngắt toàn bộ động cơ và dừng Robot ngay lập tức! Hệ thống đã chuyển sang chế độ AN TOÀN."

    # -------------------------------------------------------------
    # 6. Ý ĐỊNH HỎI KHO A, B, C, D CÓ GÌ (INVENTORY QUERY)
    # -------------------------------------------------------------
    wh_m = re.search(r'\bkho\s+([a-d])\b', msg)
    is_wh_query = any(k in msg for k in ["có gì", "còn gì", "chứa gì", "danh sách", "tồn kho", "co gi", "con gi", "chua gi", "danh sach", "ton kho", "xem kho", "kiem tra kho"])
    if wh_m and (is_wh_query or len(msg.split()) <= 4):
        target_wh = wh_m.group(1).upper()
        res = tool_query_inventory(warehouse_code=target_wh)
        items = res.get("items", [])
        if not items:
            return f"📦 **Kho {target_wh} hiện đang trống** hoặc chưa có mặt hàng nào được gán vào đây."
        
        reply = [f"📋 **DANH SÁCH HÀNG TỒN TẠI KHO {target_wh} ({len(items)} mặt hàng):**\n"]
        for it in items:
            reply.append(f"• **[{it['code']}]** {it['name']}\n  ↳ Kệ: `{it['rack_code']}` | SL tồn: **{it['quantity']}** ({it['status']}) | Tọa độ: `{it.get('pickup_location_id', 'N/A')}`")
        reply.append(f"\n💡 *Bạn có thể ra lệnh: 'Lấy cho tôi {items[0]['code']}' hoặc 'Lấy {items[0]['code']} ở Kho {target_wh} qua Kho B'.*")
        return "\n".join(reply)

    # Hỏi tồn kho tổng thể
    if any(k in msg for k in ["kho có gì", "trong kho có gì", "toàn bộ hàng", "danh sách tồn kho", "tổng kho", "kho co gi"]):
        res = tool_query_inventory()
        items = res.get("items", [])
        reply = [f"📋 **BÁO CÁO TỒN KHO TOÀN BỘ HỆ THỐNG ({len(items)} mặt hàng):**\n"]
        for it in items:
            reply.append(f"• **[{it['code']}]** {it['name']} — Kho **{it['warehouse_code']}** ({it['rack_code']}) | SL: **{it['quantity']}**")
        reply.append("\n👉 *Gợi ý lệnh: 'Lấy [Mã hàng]', 'Chuyển [Mã hàng] sang kho khác', 'Bắt đầu tuần tra kho'.*")
        return "\n".join(reply)

    # -------------------------------------------------------------
    # 7. Ý ĐỊNH XEM CHI TIẾT 1 MẶT HÀNG (ITEM DETAILS)
    # -------------------------------------------------------------
    info_match = re.search(r"(?:thông tin|chi tiết|tìm|kiểm tra|xem|tra cứu)\s+(?:mã|sản phẩm|hàng)?\s*(.+)", msg)
    if info_match:
        query = info_match.group(1).strip()
        res = tool_get_item_details(query)
        if res.get("found"):
            it = res["item"]
            return (
                f"🔍 **THÔNG TIN CHI TIẾT SẢN PHẨM:**\n\n"
                f"• **Tên hàng:** {it['name']}\n"
                f"• **Mã sản phẩm:** `{it['code']}`\n"
                f"• **Mã SKU định danh:** `{it['sku']}`\n"
                f"• **Vị trí lưu kho:** **{it['warehouse']}** (Kệ `{it['rack']}`)\n"
                f"• **Mốc Waypoint Robot lấy hàng:** `{it['waypoint']}`\n"
                f"• **Số lượng hiện có:** **{it['quantity']}** đơn vị ({it['status']})\n\n"
                f"👉 *Bạn có muốn điều Robot lấy món này không? Hãy nói: 'Lấy hàng {it['code']}' hoặc 'Chuyển {it['code']} qua kho B'.*"
            )

    # -------------------------------------------------------------
    # 8. BỘ NÃO TRÒ CHUYỆN & GIẢI ĐÁP KIẾN THỨC HỌC THUẬT (CHAT NHƯ GEMINI)
    # Trả lời thông minh về đề tài tốt nghiệp, nguyên lý A*, Multi-Agent, phần cứng, robot...
    # -------------------------------------------------------------
    if any(k in msg for k in ["bạn là ai", "bạn tên gì", "ai tạo ra", "đề tài", "khóa luận", "tốt nghiệp", "iuh", "tác giả", "ban la ai"]):
        return (
            "🎓 **Xin chào! Tôi là Trợ Lý AI Điều Hành Hệ Multi-Agent Kho Mini & Robot Tự Hành.**\n\n"
            "Tôi là hạt nhân điều phối trong Đề tài Tốt nghiệp Kỹ sư Điện tử - Tự Động Hóa tại **Đại Học Công Nghiệp TP.HCM (IUH)**:\n"
            "• **Đề tài:** *Xây Dựng Hệ Multi-Agent Trợ Lý Vận Hành Kho Mini Và Robot Đơn Giản*.\n"
            "• **Sinh viên thực hiện:** Trịnh Lê Quốc Tuấn & Nguyễn Quốc Khang.\n"
            "• **Giảng viên hướng dẫn:** ThS. Nguyễn Văn Duy.\n\n"
            "Tôi kết nối trực tiếp với 5 Agent vệ tinh (UserAgent, PathfindingAgent, SafetyAgent, VisionAgent, ArmAgent) để vận hành kho hàng thông minh 100% tự động!"
        )

    if any(k in msg for k in ["a*", "a star", "thuật toán", "đường đi", "tìm đường", "pathfinding", "ngắn nhất"]):
        return (
            "🧭 **NGUYÊN LÝ THUẬT TOÁN A* TRONG HỆ THỐNG:**\n\n"
            "Hệ thống sử dụng thuật toán **A* (A-Star Search)** trên đồ thị Metric Yard sa bàn kích thước **3.0m x 3.0m**:\n"
            "• **Hàm đánh giá tối ưu:** $f(n) = g(n) + h(n)$\n"
            "  - $g(n)$: Chi phí thực tế đã đi từ điểm xuất phát (Trạm sạc Base) đến nút $n$.\n"
            "  - $h(n)$: Chi phí ước lượng khoảng cách Euclid từ nút $n$ đến kệ kho đích: $h(n) = \\sqrt{(x_n - x_{goal})^2 + (y_n - y_{goal})^2}$.\n"
            "• **Chia chặng di chuyển:** Toàn bộ hành lang được module hóa thành các chặng **50cm (0.5m)** để điều khiển vi sai dead-reckoning chính xác, phối hợp cùng Landmark QR để hiệu chỉnh sai số tích lũy."
        )

    if any(k in msg for k in ["multi-agent", "multi agent", "6 agent", "kiến trúc agent", "các agent"]):
        return (
            "🛰️ **HỆ THỐNG GỒM 6 AGENT PHỐI HỢP NỘI BỘ (INTER-AGENT BUS):**\n\n"
            "1. 🎙️ **UserVoiceAgent**: Thu âm giọng nói Tiếng Việt (Web Speech API) & phát âm TTS phản hồi.\n"
            "2. 🧠 **CoordinatorAgent**: Bộ não AI phân tích ngữ nghĩa, tra cứu SQLite, phân bổ nhiệm vụ.\n"
            "3. 🧭 **PathfindingAgent**: Quy hoạch đường đi A* chặng 50cm, tính toán góc xoay & vận tốc.\n"
            "4. 🛡️ **SafetyAgent**: Đọc cảm biến siêu âm HC-SR04 tần số cao, phanh khẩn cấp < 20cm.\n"
            "5. 👁️ **VisionAgent**: Camera OV5647 CSI + YOLOv8n nhận diện 80 lớp đồ vật & giải mã QR Landmark.\n"
            "6. 🦾 **ArmAgent**: Điều khiển vi mạch PCA9685 I2C với 4 Servo chu trình 5 bước gắp/nhả kiện hàng."
        )

    if any(k in msg for k in ["cảm biến", "siêu âm", "sr04", "an toàn", "vật cản"]):
        return (
            "🛡️ **CƠ CHẾ AN TOÀN SENSOR FUSION & HC-SR04:**\n\n"
            "Cảm biến siêu âm **HC-SR04** được đặt tại mặt trước xe AGV để bảo vệ an toàn chủ động:\n"
            "• Phát xung sóng âm 40kHz từ chân Trig và đo thời gian phản hồi tại chân Echo.\n"
            "• Công thức cự ly: $d = \\frac{t \\times 340}{2} \\text{ (m)}$.\n"
            "• **Vùng cảnh báo:** Khi cự ly **< 20cm**, SafetyAgent gửi thông điệp `EMERGENCY_STOP` lên Bus, ngắt lập tức mạch cầu H TB6612FNG để chống va chạm 100%!"
        )

    if any(k in msg for k in ["chào", "hello", "hi", "hey", "chao"]):
        return (
            "👋 **Chào bạn! Tôi là Trợ Lý AI Vận Hành Kho.**\n\n"
            "Tôi đã sẵn sàng hỗ trợ bạn điều khiển robot và quản lý kho hàng. Bạn có thể:\n"
            "• Nói hoặc gõ: *'Lấy ESP32 ở kho A qua kho B'*\n"
            "• Hỏi: *'Kho C có những cảm biến gì?'*\n"
            "• Ra lệnh: *'Bắt đầu tuần tra kho'* hoặc *'Robot đang ở đâu?'*\n\n"
            "💬 *Tôi có thể trả lời mọi câu hỏi về kỹ thuật hoặc thao tác kho bãi!*"
        )

    if any(k in msg for k in ["cảm ơn", "cam on", "thanks", "thank you", "tuyệt vời", "hay quá", "good"]):
        return "😊 Rất vui được hỗ trợ bạn! Hãy cho tôi biết nếu bạn cần lấy thêm hàng hóa, dời kệ hay tuần tra kho nhé!"

    # -------------------------------------------------------------
    # 9. PHẢN HỒI THÔNG MINH CHO MỌI CÂU HỎI CHUNG KHÁC
    # -------------------------------------------------------------
    return (
        f"🤖 **Tôi đã hiểu câu hỏi của bạn: \"{user_message}\"**\n\n"
        "Hiện tại tôi đang ở chế độ **Local Semantic Engine** (xử lý trực tiếp trên hệ thống mà không cần mạng Internet).\n\n"
        "📦 **Bạn có thể thử các lệnh thao tác kho siêu nhanh:**\n"
        "• 🔄 **Chuyển kho:** *'Lấy ESP32 ở kho A qua kho B'*, *'Chuyển RES-KIT sang kho C'*\n"
        "• 🚀 **Lấy hàng:** *'Lấy cho tôi bo mạch ESP32'*, *'Gắp cảm biến siêu âm'*\n"
        "• 🔍 **Tra cứu:** *'Kho A có gì?'*, *'Thông tin mã SENSOR-SR04'*\n"
        "• 🛡️ **Tuần tra an ninh:** *'Bắt đầu tuần tra kho'* (xe sẽ tự duyệt 4 trạm A-B-C-D)\n"
        "• 🧭 **Kiểm tra xe:** *'Robot đang ở đâu?'*\n\n"
        "⚡ **Mẹo:** Dán mã **Google Gemini API Key miễn phí** ở thanh cài đặt để kích hoạt trí tuệ nhân tạo toàn diện của tôi như ChatGPT/Gemini nhé!"
    )



# ==========================================
# 6. MAIN AGENT CHAT ENTRYPOINT
# ==========================================

def execute_tool_call(func_name: str, args: Dict[str, Any]) -> Any:
    """Dispatch function calls triggered by Gemini."""
    if func_name == "query_warehouse_inventory":
        return tool_query_inventory(args.get("warehouse_code"), args.get("keyword"))
    elif func_name == "get_item_details":
        return tool_get_item_details(args.get("item_query"))
    elif func_name == "dispatch_robot_pickup":
        return tool_dispatch_pickup(args.get("item_query"), args.get("quantity", 1))
    elif func_name == "transfer_item_warehouse":
        return tool_transfer_item(
            args.get("item_query"),
            args.get("target_warehouse"),
            args.get("target_rack"),
            args.get("dispatch_robot", True)
        )
    elif func_name == "get_robot_status":
        return tool_get_robot_status()
    elif func_name == "navigate_to_warehouse":
        return tool_navigate_to_warehouse(args.get("target_warehouse", "A"), args.get("start_warehouse"))
    elif func_name == "navigate_multi_stations":
        return tool_navigate_multi_stations(args.get("stations", []), bool(args.get("start_from_first", False)))
    elif func_name == "start_warehouse_patrol":
        return tool_start_patrol()
    else:
        return {"error": f"Hàm không xác định: {func_name}"}


def chat_with_agent(user_message: str, history: Optional[List[Dict[str, Any]]] = None, api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Main entry point: Chat with Gemini Agent with function calling.
    Falls back gracefully to Local NLP if no key or error.
    """
    ensure_sample_inventory()
    multiagent_bus.publish("UserAgent", "CoordinatorAgent", "USER_PROMPT", user_message)

    key_to_use = (api_key or get_api_key()).strip()
    if not key_to_use:
        # Fallback to local NLP
        reply_text = handle_local_nlp(user_message)
        return {
            "status": "success",
            "provider": "LOCAL_NLP",
            "reply": reply_text,
            "has_key": False
        }

    contents = []
    # Build history
    if history:
        for turn in history[-6:]:  # Keep last 6 turns for context
            role = "user" if turn.get("sender") == "user" else "model"
            contents.append({
                "role": role,
                "parts": [{"text": str(turn.get("text", ""))}]
            })

    contents.append({
        "role": "user",
        "parts": [{"text": user_message}]
    })

    payload = {
        "contents": contents,
        "tools": GEMINI_TOOLS_SCHEMA,
        "system_instruction": {
            "parts": [{"text": SYSTEM_INSTRUCTION}]
        },
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1024
        }
    }

    # Try supported Gemini models in sequence
    for model_name in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key_to_use}"
        try:
            resp = requests.post(url, json=payload, timeout=8)
            if resp.status_code != 200:
                print(f"[AGENT] Model {model_name} HTTP {resp.status_code}, trying next or fallback...")
                continue

            res_json = resp.json()
            candidates = res_json.get("candidates", [])
            if not candidates:
                continue

            first_cand = candidates[0]
            model_content = first_cand.get("content", {})
            content_parts = model_content.get("parts", [])

            # Check if model wants to call a function
            function_calls = [p.get("functionCall") for p in content_parts if "functionCall" in p]

            if function_calls:
                # Execute tool call
                f_call = function_calls[0]
                f_name = f_call.get("name")
                f_args = f_call.get("args", {})
                print(f"[AGENT] ⚙️ Gemini {model_name} gọi hàm: {f_name}({f_args})")

                # Tự động nâng cấp nếu người dùng nói rõ nhiều chặng nhưng model gọi nhầm navigate_to_warehouse (1 chặng)
                if f_name == "navigate_to_warehouse":
                    seq_chk, exp_from = _extract_nav_sequence(user_message.lower())
                    if len(seq_chk) >= 2 and (not exp_from or len(seq_chk) >= 3):
                        f_name = "navigate_multi_stations"
                        f_args = {"stations": seq_chk, "start_from_first": exp_from}
                        print(f"[AGENT] 🔄 Nâng cấp sang chạy nhiều chặng: {f_args}")

                tool_result = execute_tool_call(f_name, f_args)

                # Send tool result back to Gemini with proper schema
                # Role MUST be 'user' with functionResponse part
                follow_up_contents = list(contents)
                follow_up_contents.append(model_content)
                follow_up_contents.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": f_name,
                            "response": {"result": tool_result}
                        }
                    }]
                })

                follow_up_payload = {
                    "contents": follow_up_contents,
                    "tools": GEMINI_TOOLS_SCHEMA,
                    "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
                    "generationConfig": {"temperature": 0.3}
                }

                try:
                    resp2 = requests.post(url, json=follow_up_payload, timeout=8)
                    if resp2.status_code == 200:
                        cands2 = resp2.json().get("candidates", [])
                        if cands2:
                            final_text = cands2[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                            if final_text:
                                return {
                                    "status": "success",
                                    "provider": f"GEMINI_{model_name.upper().replace('-', '_')}",
                                    "reply": final_text,
                                    "tool_called": f_name,
                                    "tool_data": tool_result,
                                    "has_key": True
                                }
                except Exception as ex2:
                    print(f"[AGENT] Follow-up error: {ex2}")

                # If follow up failed, return clean Vietnamese summary (NEVER raw JSON)
                reply_tool = format_tool_result_vietnamese(f_name, tool_result)
                return {
                    "status": "success",
                    "provider": "GEMINI_TOOL_DIRECT",
                    "reply": reply_tool,
                    "tool_called": f_name,
                    "tool_data": tool_result,
                    "has_key": True
                }

            # Regular text reply without function call
            text_reply = ""
            for p in content_parts:
                if "text" in p:
                    text_reply += p["text"]

            if text_reply:
                return {
                    "status": "success",
                    "provider": f"GEMINI_{model_name.upper().replace('-', '_')}",
                    "reply": text_reply,
                    "has_key": True
                }

        except Exception as e:
            print(f"[AGENT] Error calling {model_name}: {e}")
            continue

    # Graceful fallback to Local NLP
    print("[AGENT] Falling back to Local NLP Engine.")
    return {
        "status": "success",
        "provider": "LOCAL_NLP",
        "reply": handle_local_nlp(user_message),
        "has_key": bool(key_to_use)
    }

