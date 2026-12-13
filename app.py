#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart Warehouse Management System & Robot Control Master Application
--------------------------------------------------------------------
Integrates:
- Warehouse A-D, Rack & Inventory Management REST APIs (SQLite)
- A* Shortest Pathfinding & 2D Map Renderer Engine
- Mission Planner & Real-Time Navigation Lifecycle Machine
- Molmo 2-4B Vision AI Integration & Live Camera Feed
- PCA9685 4-Servo Robotic Arm Driver & Pickup Sequence Controller
- Landmark QR Scanner, Distance Sensors & Emergency Safe State Engine
- Raspberry Pi Robot Motor Driver (TB6612FNG + Watchdog)
- OLED QR Code Display
- Cyberpunk Web Management Dashboard
"""

import os
import sys
import io
import time
import socket
import threading
import requests
from PIL import Image, ImageDraw, ImageFont
import qrcode
from flask import Flask, render_template, render_template_string, redirect, url_for, request, jsonify, send_from_directory, send_file, Response

# Import database layer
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
    delete_item,
    clear_dummy_data,
    log_pickup_action,
    log_robot_movement,
    get_inventory_logs,
    get_all_missions_from_db
)

# Import A* pathfinding, Mission Manager, Safety Monitor, Arm Driver & Camera
from backend.pathfinding import build_default_warehouse_graph
from backend.mission_manager import mission_manager
from robot.localizer import safety_monitor
from robot.arm_driver import arm_driver
from robot.kinematics import kinematics_engine
from robot.camera import robot_camera
from backend.warehouse_agent import chat_with_agent, get_api_key, set_api_key, tool_transfer_item
from backend.multiagent_bus import multiagent_bus

VISION_API_URL = "http://127.0.0.1:5001/api/analyze"

# Initialize Database & Graph on Startup
seed_initial_data()
graph = build_default_warehouse_graph()

# ==========================================
# 1. GPIO PIN DEFINITIONS & MOTOR SETUP
# ==========================================
try:
    import RPi.GPIO as GPIO
    HAS_GPIO = True
except ImportError:
    HAS_GPIO = False
    print("[WARNING] RPi.GPIO not found. Running in simulation mode.")

try:
    from luma.core.interface.serial import i2c
    from luma.oled.device import ssd1306
    HAS_OLED = True
except ImportError:
    HAS_OLED = False
    print("[WARNING] luma.oled not found. OLED display disabled.")

LPWMA = 12
LAIN1 = 5
LAIN2 = 6

LPWMB = 13
LBIN1 = 19
LBIN2 = 26

LSTBY = 16

RPWMA = 18
RAIN1 = 17
RAIN2 = 22

RPWMB = 27
RBIN1 = 24
RBIN2 = 25
RSTBY = 23

pins = [
    LPWMA, LAIN1, LAIN2,
    LPWMB, LBIN1, LBIN2, LSTBY,
    RPWMA, RAIN1, RAIN2,
    RPWMB, RBIN1, RBIN2, RSTBY
]

pwm_LA = pwm_LB = pwm_RA = pwm_RB = None

def init_gpio():
    global pwm_LA, pwm_LB, pwm_RA, pwm_RB
    if not HAS_GPIO:
        return

    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)

    for pin in pins:
        GPIO.setup(pin, GPIO.OUT)

    pwm_LA = GPIO.PWM(LPWMA, 1000)
    pwm_LB = GPIO.PWM(LPWMB, 1000)
    pwm_RA = GPIO.PWM(RPWMA, 1000)
    pwm_RB = GPIO.PWM(RPWMB, 1000)

    pwm_LA.start(0)
    pwm_LB.start(0)
    pwm_RA.start(0)
    pwm_RB.start(0)

    GPIO.output(LSTBY, GPIO.HIGH)
    GPIO.output(RSTBY, GPIO.HIGH)

def set_speed(value):
    if not HAS_GPIO:
        return
    pwm_LA.ChangeDutyCycle(value)
    pwm_LB.ChangeDutyCycle(value)
    pwm_RA.ChangeDutyCycle(value)
    pwm_RB.ChangeDutyCycle(value)

def set_left(direction):
    if not HAS_GPIO:
        return
    if direction == 1:
        GPIO.output(LAIN1, GPIO.HIGH)
        GPIO.output(LAIN2, GPIO.LOW)
        GPIO.output(LBIN1, GPIO.HIGH)
        GPIO.output(LBIN2, GPIO.LOW)
    elif direction == -1:
        GPIO.output(LAIN1, GPIO.LOW)
        GPIO.output(LAIN2, GPIO.HIGH)
        GPIO.output(LBIN1, GPIO.LOW)
        GPIO.output(LBIN2, GPIO.HIGH)
    else:
        GPIO.output(LAIN1, GPIO.LOW)
        GPIO.output(LAIN2, GPIO.LOW)
        GPIO.output(LBIN1, GPIO.LOW)
        GPIO.output(LBIN2, GPIO.LOW)

def set_right(direction):
    if not HAS_GPIO:
        return
    if direction == 1:
        GPIO.output(RAIN1, GPIO.HIGH)
        GPIO.output(RAIN2, GPIO.LOW)
        GPIO.output(RBIN1, GPIO.HIGH)
        GPIO.output(RBIN2, GPIO.LOW)
    elif direction == -1:
        GPIO.output(RAIN1, GPIO.LOW)
        GPIO.output(RAIN2, GPIO.HIGH)
        GPIO.output(RBIN1, GPIO.LOW)
        GPIO.output(RBIN2, GPIO.HIGH)
    else:
        GPIO.output(RAIN1, GPIO.LOW)
        GPIO.output(RAIN2, GPIO.LOW)
        GPIO.output(RBIN1, GPIO.LOW)
        GPIO.output(RBIN2, GPIO.LOW)

def motor_forward(speed=40):
    set_left(1); set_right(1); set_speed(speed)

def motor_backward(speed=40):
    set_left(-1); set_right(-1); set_speed(speed)

def motor_left(speed=40):
    set_left(-1); set_right(1); set_speed(speed)

def motor_right(speed=40):
    set_left(1); set_right(-1); set_speed(speed)

def motor_stop():
    set_speed(0); set_left(0); set_right(0)

def cleanup_gpio():
    if not HAS_GPIO:
        return
    motor_stop()
    if pwm_LA: pwm_LA.stop()
    if pwm_LB: pwm_LB.stop()
    if pwm_RA: pwm_RA.stop()
    if pwm_RB: pwm_RB.stop()
    GPIO.output(LSTBY, GPIO.LOW)
    GPIO.output(RSTBY, GPIO.LOW)
    GPIO.cleanup()

# ==========================================
# 2. WATCHDOG TIMER & STATE MANAGEMENT
# ==========================================
last_cmd_time = time.time()
current_state = "STOP"
current_speed = 40
state_lock = threading.Lock()

def update_command(cmd, speed=40):
    global last_cmd_time, current_state, current_speed
    with state_lock:
        last_cmd_time = time.time()
        current_speed = speed
        current_state = cmd.upper()

        if cmd in ("w", "forward"):
            motor_forward(speed)
        elif cmd in ("s", "backward"):
            motor_backward(speed)
        elif cmd in ("a", "left"):
            motor_left(speed)
        elif cmd in ("d", "right"):
            motor_right(speed)
        else:
            motor_stop()
            current_state = "STOP"

# Wire kinematics engine with physical motor controller
kinematics_engine.motor_controller = update_command

def watchdog_loop():
    global current_state
    while True:
        time.sleep(0.04)
        with state_lock:
            # Tight 0.35s manual watchdog so wheels stop crisp on release
            if current_state != "STOP" and not kinematics_engine.is_moving and (time.time() - last_cmd_time > 0.35):
                motor_stop()
                current_state = "STOP"

# ==========================================
# 3. GET LOCAL IP ADDRESS & OLED DISPLAY
# ==========================================
def get_ip_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

oled_device = None

def init_oled():
    global oled_device
    if not HAS_OLED:
        return None
    try:
        serial = i2c(port=1, address=0x3C)
        oled_device = ssd1306(serial)
        return oled_device
    except Exception as e:
        print(f"[OLED Warning] Initialization failed: {e}")
        oled_device = None
        return None

def show_qr_code(ip_address, port=5000):
    url = f"http://{ip_address}:{port}"
    print("--------------------------------------------------")
    print(f"[SMART WAREHOUSE SERVER] Control URL: {url}")
    print("--------------------------------------------------")

    if oled_device is None:
        return

    try:
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=2,
            border=1
        )
        qr.add_data(url)
        qr.make(fit=True)

        # Phóng to mã QR tối đa 64x64 kín chiều cao màn hình 128x64
        # Dùng NEAREST để các ô vuông module sắc nét 100%, không bị mờ nhòe viền
        qr_img = qr.make_image(fill_color="black", back_color="white").convert("1")
        qr_img = qr_img.resize((64, 64), Image.Resampling.NEAREST)

        # Căn giữa hoàn toàn: x = (128 - 64) // 2 = 32, y = 0
        # Hai bên trái phải để màu đen (0) giúp QR code nổi bật tối đa, không cần chữ rườm rà
        canvas_img = Image.new("1", (128, 64), 0)
        canvas_img.paste(qr_img, (32, 0))

        oled_device.display(canvas_img)
    except Exception as e:
        print(f"[OLED Error] Failed to display QR: {e}")

# ==========================================
# 4. FLASK APPLICATION & REST APIS
# ==========================================
app = Flask(__name__, static_folder="static", template_folder="templates")

@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory("static", filename)

# --- WAREHOUSE MANAGEMENT REST APIS ---

@app.route("/api/warehouses", methods=["GET"])
def api_get_warehouses():
    return jsonify({"status": "success", "data": get_all_warehouses()})

@app.route("/api/warehouses/<code>", methods=["GET"])
def api_get_warehouse(code):
    wh = get_warehouse_by_code(code.upper())
    if not wh:
        return jsonify({"status": "error", "message": f"Kho {code} không tồn tại"}), 404
    racks = get_racks_by_warehouse(wh["id"])
    return jsonify({"status": "success", "warehouse": wh, "racks": racks})

@app.route("/api/racks/<int:rack_id>/items", methods=["GET"])
def api_get_rack_items(rack_id):
    return jsonify({"status": "success", "items": get_items_by_rack(rack_id)})

@app.route("/api/items", methods=["GET", "POST"])
def api_items():
    if request.method == "POST":
        data = request.json or {}
        name = data.get("name", "").strip()
        code = data.get("code", "").strip()
        wh_code = data.get("warehouse_code", "A").strip().upper()
        pickup_wp = data.get("pickup_location_id", f"WP_KHO_{wh_code}").strip()
        qty = int(data.get("quantity", 1))

        if not name or not code:
            return jsonify({"status": "error", "message": "Vui lòng nhập Tên sản phẩm và Mã sản phẩm"}), 400

        wh = get_warehouse_by_code(wh_code)
        if not wh:
            return jsonify({"status": "error", "message": f"Kho {wh_code} không tồn tại"}), 400
        racks = get_racks_by_warehouse(wh["id"])
        rack_id = racks[0]["id"] if racks else 1

        try:
            item_id = add_item(rack_id, code, name, sku=f"SKU-{code}", quantity=qty, pickup_location_id=pickup_wp)
            return jsonify({"status": "success", "message": f"Đã thêm sản phẩm '{name}' ({code}) thành công!", "item_id": item_id})
        except Exception as e:
            return jsonify({"status": "error", "message": f"Lỗi tạo sản phẩm (có thể mã đã tồn tại): {e}"}), 400

    return jsonify({"status": "success", "items": get_all_items()})

@app.route("/api/items/<int:item_id>", methods=["DELETE"])
def api_delete_item(item_id):
    delete_item(item_id)
    return jsonify({"status": "success", "message": f"Đã xóa sản phẩm #{item_id} khỏi kho"})

@app.route("/api/database/clean", methods=["POST"])
def api_clean_dummy_data():
    clear_dummy_data()
    return jsonify({"status": "success", "message": "Đã dọn dẹp sạch toàn bộ dữ liệu mẫu / nhiệm vụ ảo!"})

@app.route("/api/database/restore_samples", methods=["POST"])
def api_restore_samples():
    from backend.database import seed_sample_items, get_all_items
    seed_sample_items()
    items = get_all_items()
    return jsonify({
        "status": "success",
        "message": "Đã nạp lại 8 linh kiện mẫu thực tế vào các kho A, B, C, D!",
        "count": len(items)
    })


@app.route("/api/items/<int:item_id>/pickup", methods=["POST"])
def api_pickup_item(item_id):
    data = request.json or {}
    qty = data.get("quantity", 1)
    note = data.get("note", "Lấy hàng qua Web Admin")
    success = log_pickup_action(item_id, qty, note)
    if success:
        return jsonify({"status": "success", "message": f"Đã cập nhật gắp {qty} sản phẩm thành công"})
    return jsonify({"status": "error", "message": "Sản phẩm không tồn tại"}), 400

@app.route("/api/logs", methods=["GET"])
def api_get_logs():
    return jsonify({"status": "success", "logs": get_inventory_logs()})

@app.route("/api/map/multi_route", methods=["POST"])
def api_get_multi_route():
    data = request.json or {}
    stations = data.get("stations", [])
    heading = float(data.get("heading", mission_manager.robot_telemetry.get("heading_angle", 0.0)))
    res = graph.plan_multi_station_route(stations, blocked_nodes=mission_manager.blocked_nodes_set, initial_heading_deg=heading)
    return jsonify(res)

# --- MAP & A* PATHFINDING REST APIS ---

@app.route("/api/map/waypoints", methods=["GET"])
def api_get_map_waypoints():
    nodes_dict = {nid: node.to_dict() for nid, node in graph.nodes.items()}
    edges_list = []
    for from_id, neighbors in graph.adj.items():
        for nbr in neighbors:
            edges_list.append({
                "from_id": from_id,
                "to_id": nbr["to"],
                "distance": round(nbr["distance"], 2),
                "is_blocked": nbr["is_blocked"]
            })
    return jsonify({
        "status": "success",
        "nodes": nodes_dict,
        "edges": edges_list,
        "blocked_nodes": list(mission_manager.blocked_nodes_set)
    })

@app.route("/api/map/route", methods=["GET"])
def api_get_route():
    start_id = request.args.get("start", "WP_BASE")
    goal_id = request.args.get("goal", "WP_KHO_A")
    heading = float(request.args.get("heading", mission_manager.robot_telemetry.get("heading_angle", 0.0)))
    
    result = graph.a_star_search(start_id, goal_id, blocked_nodes=mission_manager.blocked_nodes_set, initial_heading_deg=heading)
    return jsonify(result)

@app.route("/api/map/block", methods=["POST"])
def api_toggle_block_node():
    data = request.json or {}
    node_id = data.get("node_id")
    if not node_id or node_id not in graph.nodes:
        return jsonify({"status": "error", "message": "Nút không tồn tại"}), 400

    if node_id in mission_manager.blocked_nodes_set:
        mission_manager.blocked_nodes_set.remove(node_id)
        msg = f"Đã bỏ chặn nút {node_id}"
    else:
        mission_manager.blocked_nodes_set.add(node_id)
        msg = f"Đã đánh dấu chướng ngại vật tại nút {node_id}"

    return jsonify({"status": "success", "message": msg, "blocked_nodes": list(mission_manager.blocked_nodes_set)})

# --- KINEMATICS & REAL YARD TEST REST APIS ---

@app.route("/api/kinematics/config", methods=["GET"])
def api_kinematics_config():
    return jsonify({
        "status": "success",
        "config": kinematics_engine.config,
        "runtime": kinematics_engine.get_status()
    })

@app.route("/api/kinematics/calibrate", methods=["POST"])
def api_kinematics_calibrate():
    data = request.json or {}
    kinematics_engine.save_calibration(data)
    # Refresh graph if speeds updated
    return jsonify({
        "status": "success",
        "message": "Đã lưu cài đặt hiệu chuẩn vận tốc và góc quay thành công!",
        "config": kinematics_engine.config
    })

@app.route("/api/kinematics/test_move", methods=["POST"])
def api_kinematics_test_move():
    data = request.json or {}
    move_type = data.get("type", "straight_1m")
    if move_type == "straight_1m":
        res = kinematics_engine.test_drive_1m()
        return jsonify(res)
    elif move_type == "turn_90":
        direction = data.get("direction", "RIGHT")
        delta = 90.0 if direction.upper() == "RIGHT" else -90.0
        def on_turn_done():
            with mission_manager.lock:
                mission_manager.robot_telemetry["heading_angle"] = (mission_manager.robot_telemetry["heading_angle"] + delta) % 360.0
        res = kinematics_engine.test_turn_90(direction, callback_telemetry=on_turn_done)
        return jsonify(res)
    return jsonify({"success": False, "error": "Loại kiểm thử không hợp lệ"}), 400

@app.route("/api/kinematics/execute_route", methods=["POST"])
def api_kinematics_execute_route():
    data = request.json or {}
    actions = data.get("actions", [])
    if not actions:
        start = data.get("start", "WP_BASE")
        goal = data.get("goal", "WP_KHO_A")
        res = graph.a_star_search(start, goal, blocked_nodes=mission_manager.blocked_nodes_set)
        if not res["success"]:
            return jsonify({"status": "error", "message": res["error"]}), 400
        actions = res["physical_actions"]

    # Đồng bộ vị trí bắt đầu + lưu tuyến đường màu xanh lên telemetry + ghi lịch sử di chuyển
    route_coords = []
    route_letters = []
    total_dist_m = 0.0
    def _node_ltr(nid):
        u = str(nid or "").upper()
        for c in ("A", "B", "C", "D"):
            if f"_{c}" in u or f"RACK_{c}" in u:
                return c
        return "D"

    for act in actions:
        if act.get("action_type") == "DRIVE_FORWARD":
            total_dist_m += float(act.get("distance_m", 0.0) or 0.0)
            for key in ("from_node", "to_node"):
                nid = act.get(key)
                if nid in graph.nodes:
                    nd = graph.nodes[nid]
                    if not route_coords or route_coords[-1]["node_id"] != nid:
                        route_coords.append({"node_id": nid, "name": nd.name, "x": nd.x, "y": nd.y})
                    ltr = _node_ltr(nid)
                    if not route_letters or route_letters[-1] != ltr:
                        route_letters.append(ltr)

    first_from = next((a.get("from_node") for a in actions if a.get("from_node") in graph.nodes), None)
    if first_from:
        sn = graph.nodes[first_from]
        with mission_manager.lock:
            mission_manager.robot_telemetry["current_node_id"] = first_from
            mission_manager.robot_telemetry["x"] = sn.x
            mission_manager.robot_telemetry["y"] = sn.y
            mission_manager.robot_telemetry["status"] = "NAVIGATING"
            if route_coords:
                mission_manager.robot_telemetry["active_route_coords"] = route_coords

    if len(route_letters) >= 2:
        has_dwell = any(a.get("action_type") == "STATION_DWELL" for a in actions)
        log_robot_movement(
            route_letters[0],
            route_letters[-1],
            action_type="NHIỀU TRẠM" if has_dwell else "DI CHUYỂN",
            distance_m=round(total_dist_m, 2),
            note="Chạy trên bản đồ",
            route_summary=" ➔ ".join(route_letters)
        )

    def on_step(act, cur, tot):
        with mission_manager.lock:
            act_type = act.get("action_type", "")
            mission_manager.robot_telemetry["status"] = "NAVIGATING"
            mission_manager.robot_telemetry["current_action_desc"] = f"[{cur}/{tot}] {act.get('description', '')}"
            if act_type == "WAYPOINT_CHECKPOINT" and act.get("node_id") in graph.nodes:
                node = graph.nodes[act["node_id"]]
                mission_manager.robot_telemetry["current_node_id"] = act["node_id"]
                mission_manager.robot_telemetry["x"] = node.x
                mission_manager.robot_telemetry["y"] = node.y
            elif act_type == "STATION_DWELL" and act.get("node_id") in graph.nodes:
                node = graph.nodes[act["node_id"]]
                mission_manager.robot_telemetry["current_node_id"] = act["node_id"]
                mission_manager.robot_telemetry["x"] = node.x
                mission_manager.robot_telemetry["y"] = node.y

    def on_progress(act, frac, start_heading):
        act_type = act.get("action_type", "")
        with mission_manager.lock:
            if act_type in ("TURN_RIGHT", "TURN_LEFT") and "angle_deg" in act:
                mission_manager.robot_telemetry["heading_angle"] = round((start_heading + act["angle_deg"] * frac) % 360.0, 1)
            elif act_type == "DRIVE_FORWARD":
                from_id = act.get("from_node")
                to_id = act.get("to_node")
                if from_id in graph.nodes and to_id in graph.nodes:
                    nf = graph.nodes[from_id]
                    nt = graph.nodes[to_id]
                    if abs(nt.x - nf.x) > 1e-3 or abs(nt.y - nf.y) > 1e-3:
                        mission_manager.robot_telemetry["heading_angle"] = round(
                            kinematics_engine.calculate_heading_deg(nf.x, nf.y, nt.x, nt.y), 1
                        )
                    mission_manager.robot_telemetry["x"] = round(nf.x + (nt.x - nf.x) * frac, 2)
                    mission_manager.robot_telemetry["y"] = round(nf.y + (nt.y - nf.y) * frac, 2)
                    if frac >= 0.99:
                        mission_manager.robot_telemetry["current_node_id"] = to_id

    def on_finish(ok):
        with mission_manager.lock:
            mission_manager.robot_telemetry["status"] = "IDLE"
            mission_manager.robot_telemetry["current_action_desc"] = "Hoàn tất lộ trình" if ok else "Đã dừng"

    res = kinematics_engine.execute_route_actions(
        actions,
        on_step_callback=on_step,
        on_finish_callback=on_finish,
        on_progress_callback=on_progress,
        get_heading_fn=lambda: mission_manager.robot_telemetry.get("heading_angle", 0.0)
    )
    return jsonify(res)

@app.route("/api/kinematics/emergency_stop", methods=["POST"])
def api_kinematics_emergency_stop():
    global auto_grip_abort
    auto_grip_abort = True
    update_command("stop", 0)
    arm_driver.stop_servo(None)
    res = kinematics_engine.emergency_stop()
    return jsonify(res)

# --- MISSION PLANNER REST APIS ---

@app.route("/api/missions", methods=["GET", "POST"])
def api_missions():
    if request.method == "POST":
        data = request.json or {}
        item_id = data.get("item_id")
        warehouse_code = data.get("warehouse_code", "A")
        goal_wp = data.get("goal_wp")
        start_wp = data.get("start_wp")

        if not item_id:
            return jsonify({"status": "error", "message": "Cần chọn Sản phẩm"}), 400

        res = mission_manager.create_pickup_mission(
            item_id=item_id,
            warehouse_code=warehouse_code,
            goal_wp=goal_wp,
            start_wp=start_wp
        )
        if res["success"]:
            return jsonify({"status": "success", "data": res})
        return jsonify({"status": "error", "message": res["error"]}), 400

    missions = get_all_missions_from_db()
    return jsonify({"status": "success", "missions": missions})

@app.route("/api/missions/active", methods=["GET"])
def api_active_mission():
    data = mission_manager.get_telemetry()
    return jsonify({"status": "success", "data": data})

@app.route("/api/missions/cancel", methods=["POST"])
def api_cancel_mission():
    res = mission_manager.cancel_active_mission()
    if res["success"]:
        return jsonify({"status": "success", "message": res["message"]})
    return jsonify({"status": "error", "message": res["error"]}), 400

# --- SENSORS & SAFETY REST APIS ---

@app.route("/api/sensors", methods=["GET"])
def api_get_sensors():
    status_data = safety_monitor.get_status()
    status_data["history"] = safety_monitor.localizer.landmark_history[-10:]
    status_data["camera"] = robot_camera.get_status()
    return jsonify({"status": "success", "data": status_data})

@app.route("/api/sensors/simulate_obstacle", methods=["POST"])
def api_simulate_obstacle():
    data = request.json or {}
    dist = data.get("distance_cm", 10.0)
    if dist < 20.0:
        safety_monitor.simulate_obstacle(dist)
        msg = f"⚠️ Giả lập chướng ngại vật khoảng cách {dist}cm (Trigger Emergency Safe Stop!)"
    else:
        safety_monitor.clear_obstacle()
        msg = f"✅ Đã xóa chướng ngại vật giả lập. Khoảng cách an toàn: {dist}cm"
    return jsonify({"status": "success", "message": msg, "sensor": safety_monitor.get_status()})

# --- VISION AI & CAMERA REST APIS (OV5647 CSI CAMERA) ---

@app.route("/api/camera/stream", methods=["GET"])
@app.route("/video_feed", methods=["GET"])
def api_camera_stream():
    """Live MJPEG video stream from OV5647 CSI Camera on Raspberry Pi."""
    return Response(
        robot_camera.generate_mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/api/camera/frame", methods=["GET"])
def api_get_camera_frame():
    """Returns single snapshot JPEG frame from camera."""
    frame_bytes = robot_camera.get_frame_bytes()
    return send_file(io.BytesIO(frame_bytes), mimetype="image/jpeg")

@app.route("/api/camera/ai_stream", methods=["GET"])
def api_camera_ai_stream():
    """Live MJPEG stream with real-time YOLOv8 object bounding boxes."""
    return Response(
        robot_camera.generate_ai_mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/api/camera/ai_frame", methods=["GET"])
def api_get_camera_ai_frame():
    """Returns latest YOLO-annotated snapshot JPEG."""
    frame_bytes = robot_camera.get_ai_frame_bytes()
    return send_file(io.BytesIO(frame_bytes), mimetype="image/jpeg")

@app.route("/api/ai/detect", methods=["GET", "POST"])
def api_ai_detect():
    """GET returns latest live YOLOv8 detections; POST scans current frame immediately or updates settings."""
    from robot.yolo_detector import yolo_detector
    if request.method == "POST":
        data = request.json or {}
        if "live" in data:
            robot_camera.set_yolo_live(bool(data["live"]))
        conf = data.get("conf")
        if conf is not None:
            yolo_detector.set_confidence(float(conf))
        if data.get("scan_now", True):
            res = robot_camera.scan_objects_now(conf_threshold=conf)
            return jsonify({"status": "success", **res})
        st = yolo_detector.get_status()
        return jsonify({"status": "success", **st})

    cam_st = robot_camera.get_status()
    yolo_st = cam_st.get("yolo", {})
    dets = yolo_st.get("detections", [])
    return jsonify({
        "status": "success",
        "ready": yolo_st.get("ready", False),
        "backend": yolo_st.get("backend", "UNINITIALIZED"),
        "inference_ms": yolo_st.get("last_inference_ms", 0.0),
        "conf_threshold": yolo_st.get("conf_threshold", 0.35),
        "count": len(dets),
        "detections": dets,
        "summary": yolo_detector.summarize_vietnamese(dets),
        "detected_qr": cam_st.get("detected_qr"),
        "init_error": yolo_st.get("init_error"),
    })

@app.route("/api/camera/status", methods=["GET"])
def api_camera_status():
    """Returns camera hardware status and latest detected QR code."""
    return jsonify({"status": "success", "data": robot_camera.get_status()})

@app.route("/api/camera/stop", methods=["POST", "GET"])
def api_camera_stop():
    """Immediately stops camera hardware when user leaves the camera view or switches tab."""
    robot_camera.force_stop()
    return jsonify({"status": "success", "message": "Đã tắt camera."})

@app.route("/api/ai/analyze_current_frame", methods=["POST"])
def api_ai_analyze_current():
    data = request.json or {}
    conf = data.get("conf")
    res = robot_camera.scan_objects_now(conf_threshold=conf)
    cam_status = robot_camera.get_status()
    qr = cam_status.get("detected_qr")
    resp = res.get("summary", "Không phát hiện vật thể.")
    if qr:
        resp += f"\n• Mã QR phát hiện: {qr}"
    if res.get("init_error") and not res.get("success"):
        resp = f"Lỗi nạp YOLOv8: {res['init_error']}"
    return jsonify({
        "status": "success",
        "response": resp,
        "detections": res.get("detections", []),
        "count": res.get("count", 0),
        "backend": res.get("backend"),
        "inference_ms": res.get("inference_ms", 0.0),
    })

# --- PCA9685 4-SERVO ARM REST APIS (PHASE 6 - HOLD-TO-MOVE SUPPORT) ---

@app.route("/api/arm/status", methods=["GET"])
def api_get_arm_status():
    return jsonify({"status": "success", "data": arm_driver.get_status()})

@app.route("/api/arm/servo", methods=["POST"])
def api_set_servo():
    data = request.json or {}
    servo_name = data.get("servo_name", "shoulder")
    angle = data.get("angle", 0)
    seconds = float(data.get("seconds", 0.0) or 0.0)
    seconds = max(0.0, min(5.0, seconds))
    try:
        new_angle = arm_driver.set_servo_angle(servo_name, angle, seconds=seconds)
        return jsonify({"status": "success", "servo": servo_name, "angle": new_angle, "angles": arm_driver.get_status()["angles"]})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/api/arm/step", methods=["POST"])
def api_step_servo():
    """Fine step (+/-3°, +/-10°) to grip tightly without stalling or bumping mechanical stops."""
    data = request.get_json(silent=True) or {}
    servo_name = data.get("servo_name", "shoulder")
    try:
        delta = float(data.get("delta", 0))
        res = arm_driver.step_servo(servo_name, delta)
        return jsonify({"status": "success", **res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/api/arm/set_max_here", methods=["POST"])
def api_set_arm_max_here():
    """1-click save current joint angle as safe max_deg anti-jam limit."""
    data = request.get_json(silent=True) or {}
    servo_name = data.get("servo_name", "shoulder")
    try:
        updated = arm_driver.lock_current_as_max(servo_name)
        return jsonify({"status": "success", "servo": servo_name, "config": updated, "all_config": arm_driver.get_status()["config"]})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

_last_arm_jog_seq = 0

@app.route("/api/arm/jog", methods=["GET", "POST"])
def api_jog_servo():
    """
    Hold-to-move endpoint for each of the 3 robotic arm joints (with sequence guard against late Wi-Fi packets).
    """
    global _last_arm_jog_seq
    data = (request.get_json(silent=True) or {}) if request.method == "POST" else request.args
    servo_name = str(data.get("servo", "elbow")).lower().strip()
    try:
        direction = int(data.get("dir", 0))
    except ValueError:
        direction = 0
    try:
        speed = float(data.get("speed", 45))
    except ValueError:
        speed = 45.0
    try:
        seq = int(data.get("seq", 0))
    except ValueError:
        seq = 0

    if seq > 0:
        if seq < _last_arm_jog_seq and direction != 0:
            return jsonify({"status": "ignored_stale", "seq": seq})
        if seq > _last_arm_jog_seq:
            _last_arm_jog_seq = seq

    try:
        if direction != 0:
            robot_camera.pause_ai(0.6)
        res = arm_driver.jog_servo(servo_name, direction, speed)
        return jsonify({"status": "ok", **res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/api/arm/stop", methods=["GET", "POST"])
def api_stop_servo():
    data = (request.get_json(silent=True) or {}) if request.method == "POST" else request.args
    servo_name = data.get("servo")
    if servo_name:
        servo_name = str(servo_name).lower().strip()
    angles = arm_driver.stop_servo(servo_name if servo_name else None)
    return jsonify({"status": "ok", "stopped": servo_name or "all", "angles": angles})

@app.route("/api/arm/home", methods=["POST"])
def api_home_arm():
    data = request.get_json(silent=True) or {}
    seconds = float(data.get("seconds", 0.75) or 0.75)
    angles = arm_driver.reset_home(seconds=max(0.0, min(4.0, seconds)))
    return jsonify({"status": "success", "message": "Đã đưa cả 3 servo (CH0..CH2) về 0° êm ái!", "angles": angles})

@app.route("/api/arm/active", methods=["POST"])
def api_arm_active():
    """Activate / deactivate PWM (supports keep_gripper_clamp=True to relax CH0/CH1 while keeping CH2 clamped)."""
    data = request.get_json(silent=True) or {}
    active = bool(data.get("active", False))
    servo_name = data.get("servo") or None
    keep_grip = bool(data.get("keep_gripper_clamp", False))
    st = arm_driver.set_active(active=active, servo_name=servo_name, keep_gripper_clamp=keep_grip)
    return jsonify({"status": "success", "active": active, "data": st})

@app.route("/api/arm/gripper_hold", methods=["POST"])
def api_arm_gripper_hold():
    """Engages continuous gentle clamping force (+grip_hold_ticks) on CH2 Gripper."""
    st = arm_driver.engage_gripper_hold()
    return jsonify({"status": "success", "data": st})

@app.route("/api/arm/config", methods=["GET", "POST"])
def api_arm_config():
    """View or update per-joint mpi3d calibration (min/max toff, min_deg/max_deg, adjust, reverse)."""
    if request.method == "GET":
        return jsonify({"status": "success", "config": arm_driver.get_status()["config"]})
    data = request.get_json(silent=True) or {}
    try:
        if "servo" in data:
            updated = arm_driver.update_joint_config(data["servo"], data)
            return jsonify({"status": "success", "servo": data["servo"], "config": updated, "all_config": arm_driver.get_status()["config"]})
        # Bulk update dict: { "shoulder": {...}, "base": {...}, ... }
        for k, v in data.items():
            if isinstance(v, dict):
                arm_driver.update_joint_config(k, v)
        return jsonify({"status": "success", "all_config": arm_driver.get_status()["config"]})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/api/arm/reinit", methods=["POST"])
def api_reinit_arm():
    ok = arm_driver.reinit_hardware()
    return jsonify({"status": "success" if ok else "warning", "data": arm_driver.get_status()})

auto_grip_state = {
    "running": False,
    "stage": "IDLE",
    "message": "Sẵn sàng.",
    "success": None,
}
auto_grip_abort = False
auto_grip_lock = threading.Lock()


def _set_auto_grip_state(running=None, stage=None, message=None, success=None):
    with auto_grip_lock:
        if running is not None:
            auto_grip_state["running"] = running
        if stage is not None:
            auto_grip_state["stage"] = stage
        if message is not None:
            auto_grip_state["message"] = message
        if success is not None:
            auto_grip_state["success"] = success


def _auto_grip_box_worker():
    """Closed-loop vision-guided alignment & gripping sequence for detected boxes."""
    global auto_grip_abort
    from robot.yolo_detector import yolo_detector

    auto_grip_abort = False
    _set_auto_grip_state(running=True, stage="SEARCHING", message="Đang quan sát tìm hộp hàng...", success=None)
    acquired_cam = False
    if not robot_camera.is_running:
        robot_camera.acquire_viewer()
        acquired_cam = True
    # Pause background YOLO loop so it never contends with auto-grip on Pi CPU/lock
    robot_camera.pause_ai(25.0)
    try:
        yolo_detector.ensure_loaded()
        time.sleep(0.20)

        def grab_best_box():
            frame = None
            with robot_camera.lock:
                if robot_camera.last_raw_np is not None:
                    frame = robot_camera.last_raw_np.copy()
            if frame is None:
                return None, 640, 480
            fh, fw = frame.shape[:2]
            dets = yolo_detector.detect(frame)
            return (dets[0] if dets else None), fw, fh

        # Phase 1: Horizontal alignment (turn gently until box is centered)
        target = None
        fw, fh = 640, 480
        for _ in range(5):
            if auto_grip_abort:
                _set_auto_grip_state(running=False, stage="ABORTED", message="Đã dừng thao tác gắp hộp.", success=False)
                return
            target, fw, fh = grab_best_box()
            if target is None:
                dist_cm = safety_monitor.get_status().get("distance_cm", 999)
                if dist_cm is not None and dist_cm <= 22:
                    target = {"dx_norm": 0.0, "area_ratio": 0.45, "center": [fw // 2, int(fh * 0.65)]}
                    break
                update_command("stop", 0)
                _set_auto_grip_state(running=False, stage="NOT_FOUND", message="Chưa thấy hộp hàng nào trước camera để gắp.", success=False)
                return

            dx = float(target.get("dx_norm", 0.0))
            if abs(dx) <= 0.16:
                break

            turn_cmd = "left" if dx < 0 else "right"
            dir_vi = "trái" if dx < 0 else "phải"
            pulse_s = max(0.08, min(0.20, abs(dx) * 0.28))
            _set_auto_grip_state(stage="ALIGNING", message=f"Đang xoay nhẹ sang {dir_vi} để căn giữa hộp...")
            update_command(turn_cmd, 38)
            time.sleep(pulse_s)
            update_command("stop", 0)
            time.sleep(0.25)

        # Phase 2: Approach gently if box is still far
        for _ in range(3):
            if auto_grip_abort:
                update_command("stop", 0)
                _set_auto_grip_state(running=False, stage="ABORTED", message="Đã dừng thao tác gắp hộp.", success=False)
                return
            target, fw, fh = grab_best_box()
            if target is None:
                break
            area_ratio = float(target.get("area_ratio", 0.15))
            dist_cm = safety_monitor.get_status().get("distance_cm", 999)
            if area_ratio >= 0.09 or (dist_cm is not None and dist_cm <= 18):
                break
            _set_auto_grip_state(stage="APPROACHING", message="Đang tiến nhẹ lại gần hộp hàng...")
            update_command("forward", 35)
            time.sleep(0.18)
            update_command("stop", 0)
            time.sleep(0.25)

        update_command("stop", 0)
        if auto_grip_abort:
            _set_auto_grip_state(running=False, stage="ABORTED", message="Đã dừng thao tác gắp hộp.", success=False)
            return

        area_ratio = float(target.get("area_ratio", 0.20)) if target else 0.20
        cy_px = target["center"][1] if (target and "center" in target) else int(fh * 0.60)
        cy_norm = max(0.0, min(1.0, cy_px / max(1.0, float(fh))))

        reach_deg = int(round(max(45, min(90, 88 - (area_ratio * 130.0)))))
        height_deg = int(round(max(15, min(65, 52 - (cy_norm * 32.0)))))
        lift_deg = min(85, height_deg + 30)

        # Phase 3: Open gripper -> reach & position -> clamp with continuous hold -> lift
        _set_auto_grip_state(stage="OPENING", message="Đang mở mỏ kẹp và đưa cánh tay tới hộp...")
        arm_driver.set_servo_angle("gripper", 0, seconds=0.35)
        if auto_grip_abort:
            _set_auto_grip_state(running=False, stage="ABORTED", message="Đã dừng thao tác gắp hộp.", success=False)
            return
        arm_driver.set_servo_angle("shoulder", height_deg, seconds=0.55)
        if auto_grip_abort:
            _set_auto_grip_state(running=False, stage="ABORTED", message="Đã dừng thao tác gắp hộp.", success=False)
            return
        arm_driver.set_servo_angle("elbow", reach_deg, seconds=0.60)
        if auto_grip_abort:
            _set_auto_grip_state(running=False, stage="ABORTED", message="Đã dừng thao tác gắp hộp.", success=False)
            return

        _set_auto_grip_state(stage="GRIPPING", message="Đang kẹp chặt hộp hàng...")
        arm_driver.set_servo_angle("gripper", 85, seconds=0.50)
        arm_driver.engage_gripper_hold()
        time.sleep(0.25)
        if auto_grip_abort:
            _set_auto_grip_state(running=False, stage="ABORTED", message="Đã dừng thao tác gắp hộp.", success=False)
            return

        _set_auto_grip_state(stage="LIFTING", message="Đang nhấc hộp hàng lên an toàn...")
        arm_driver.set_servo_angle("shoulder", lift_deg, seconds=0.60)
        time.sleep(0.20)

        _set_auto_grip_state(running=False, stage="DONE", message="Đã căn chỉnh, kẹp chắc và nhấc hộp hàng thành công!", success=True)
    except Exception as e:
        update_command("stop", 0)
        _set_auto_grip_state(running=False, stage="ERROR", message=f"Không thể hoàn thành thao tác gắp: {e}", success=False)
    finally:
        update_command("stop", 0)
        robot_camera._ai_pause_until = 0.0
        if acquired_cam:
            robot_camera.release_viewer()
        with auto_grip_lock:
            if auto_grip_state["running"]:
                auto_grip_state["running"] = False


@app.route("/api/arm/auto_grip_box", methods=["POST"])
def api_arm_auto_grip_box():
    """Starts vision-guided box alignment and gripping sequence."""
    with auto_grip_lock:
        if auto_grip_state["running"]:
            return jsonify({"status": "success", "running": True, "message": "Cánh tay đang thực hiện căn chỉnh và gắp hộp."})
    t = threading.Thread(target=_auto_grip_box_worker, daemon=True)
    t.start()
    return jsonify({"status": "success", "running": True, "message": "Đang bắt đầu căn chỉnh và gắp hộp hàng."})


@app.route("/api/arm/auto_grip_stop", methods=["POST"])
def api_arm_auto_grip_stop():
    """Immediately cancels active auto-grip sequence and stops motors/arm."""
    global auto_grip_abort
    auto_grip_abort = True
    update_command("stop", 0)
    arm_driver.stop_servo(None)
    _set_auto_grip_state(running=False, stage="STOPPED", message="Đã dừng tự động gắp hộp.", success=False)
    return jsonify({"status": "success", "running": False, "message": "Đã dừng tự động gắp hộp."})


@app.route("/api/arm/auto_grip_status", methods=["GET"])
def api_arm_auto_grip_status():
    with auto_grip_lock:
        return jsonify({"status": "success", **auto_grip_state})


@app.route("/api/arm/pickup_sequence", methods=["POST"])
def api_execute_arm_pickup():
    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", False))
    if not force and not arm_driver.auto_grasp_enabled:
        return jsonify({
            "status": "manual_mode",
            "message": "🦾 Hiện đang ở chế độ ĐIỀU KHIỂN THỦ CÔNG (chưa bật tự gắp — chỉ tự gắp khi kết hợp Camera + OpenAI Vision)."
        })
    def run_async():
        arm_driver.execute_pickup_sequence(force=True)
    
    t = threading.Thread(target=run_async, daemon=True)
    t.start()
    return jsonify({"status": "success", "message": "🤖 Đang khởi chạy chuỗi gắp tự động 5 bước (Camera/OpenAI)!"})

# --- MOTOR CONTROL ENDPOINTS ---

_last_drive_seq = 0

@app.route("/control", methods=["GET"])
def control():
    global _last_drive_seq
    cmd = request.args.get("cmd", "stop").lower()
    try:
        speed = int(request.args.get("speed", 40))
        speed = max(10, min(100, speed))
    except ValueError:
        speed = 40
    try:
        seq = int(request.args.get("seq", 0))
    except ValueError:
        seq = 0

    if seq > 0:
        if seq < _last_drive_seq and cmd != "stop":
            return jsonify({"status": "ignored_stale", "seq": seq, "robot_state": current_state})
        if seq > _last_drive_seq:
            _last_drive_seq = seq

    if cmd != "stop":
        robot_camera.pause_ai(0.6)
    update_command(cmd, speed)
    return jsonify({
        "status": "ok",
        "command": cmd,
        "speed": speed,
        "robot_state": current_state
    })

@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "state": current_state,
        "speed": current_speed,
        "gpio_available": HAS_GPIO,
        "oled_available": HAS_OLED
    })

# --- WAREHOUSE AI AGENT CHATBOT APIS ---

@app.route("/api/agent/chat", methods=["POST"])
def api_agent_chat():
    """Receives chat message and runs Gemini 2.0 Flash Agent (or Local NLP)."""
    data = request.json or {}
    msg = data.get("message", "").strip()
    history = data.get("history", [])
    api_key = data.get("api_key")
    if not msg:
        return jsonify({"status": "error", "message": "Tin nhắn không được để trống"}), 400
    res = chat_with_agent(msg, history, api_key)
    return jsonify(res)

@app.route("/api/agent/config", methods=["GET", "POST"])
def api_agent_config():
    """Retrieves or sets Gemini API key configuration."""
    if request.method == "POST":
        data = request.json or {}
        key = data.get("gemini_api_key", "").strip()
        ok = set_api_key(key)
        return jsonify({"status": "success" if ok else "error", "has_key": bool(get_api_key())})
    k = get_api_key()
    preview = f"{k[:7]}...{k[-6:]}" if len(k) > 13 else ("***" if k else "")
    return jsonify({"status": "success", "has_key": bool(k), "key_preview": preview})

@app.route("/api/items/transfer", methods=["POST"])
def api_transfer_item():
    """Moves an item between warehouses/racks and optionally dispatches robot."""
    data = request.json or {}
    item_id = data.get("item_id")
    to_wh = data.get("target_warehouse")
    to_rack = data.get("target_rack")
    dispatch = data.get("dispatch_robot", True)
    if not item_id or not to_wh:
        return jsonify({"status": "error", "message": "Thiếu thông tin mặt hàng hoặc kho đích"}), 400
    res = tool_transfer_item(str(item_id), to_wh, to_rack, dispatch_robot=dispatch)
    return jsonify(res)

# --- MULTI-AGENT SYSTEM & PATROL REST APIS ---

@app.route("/api/agents/network", methods=["GET"])
def api_agents_network():
    """Returns real-time status of all 6 agents in the Multi-Agent Network."""
    return jsonify(multiagent_bus.get_agent_network_status())

@app.route("/api/agents/events", methods=["GET"])
def api_agents_events():
    """Returns recent inter-agent communication messages."""
    limit = int(request.args.get("limit", 25))
    return jsonify({"status": "success", "events": multiagent_bus.get_events(limit)})

@app.route("/api/patrol/start", methods=["POST"])
def api_patrol_start():
    """Triggers autonomous warehouse patrol across warehouses A, B, C, D."""
    res = multiagent_bus.start_patrol()
    if res.get("success"):
        return jsonify(res)
    return jsonify(res), 400

@app.route("/api/patrol/status", methods=["GET"])
def api_patrol_status():
    """Returns current patrol progress, logs and active station."""
    return jsonify({"status": "success", "patrol": multiagent_bus.get_patrol_status()})

# --- WEB DASHBOARD UI ---

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hệ Thống Quản Lý Kho Thông Minh & Robot AI</title>
    <style>
        :root {
            --bg-color: #f5f7fa;
            --surface-bg: #f8fafc;
            --card-bg: #ffffff;
            --card-border: #e2e8f0;
            --primary-cyan: #2563eb;
            --primary-blue: #2563eb;
            --accent-green: #16a34a;
            --danger-red: #dc2626;
            --warning-amber: #d97706;
            --text-main: #0f172a;
            --text-sub: #64748b;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
        html, body { width: 100%; min-height: 100vh; overflow-x: hidden; }
        body { background-color: var(--bg-color); color: var(--text-main); padding: 14px 20px; max-width: 1320px; margin: 0 auto; line-height: 1.45; }

        header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; border-bottom: 1px solid var(--card-border); padding-bottom: 12px; margin-bottom: 14px; }
        h1 { font-size: 1.25rem; font-weight: 700; color: var(--text-main); }
        h2 { font-size: 1.08rem; font-weight: 600; color: var(--text-main); margin-bottom: 10px; }
        h3 { font-size: 0.96rem; font-weight: 600; color: var(--text-main); }
        code { background: #f1f5f9; color: #0f172a; padding: 1px 5px; border-radius: 4px; font-size: 0.85em; }

        .nav-tabs { display: flex; gap: 6px; margin-bottom: 16px; flex-wrap: wrap; padding-bottom: 10px; border-bottom: 1px solid var(--card-border); }
        .tab-btn { background: var(--card-bg); border: 1px solid var(--card-border); color: var(--text-sub); padding: 7px 14px; border-radius: 7px; cursor: pointer; font-weight: 500; font-size: 0.84rem; transition: background 0.15s, color 0.15s, border-color 0.15s; }
        .tab-btn:hover { background: #f1f5f9; color: var(--text-main); border-color: #cbd5e1; }
        .tab-btn.active { background: var(--primary-blue); color: #fff; border-color: var(--primary-blue); font-weight: 600; }

        .tab-content { display: none; }
        .tab-content.active { display: block; }

        .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }
        .wh-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 9px; padding: 14px; cursor: pointer; transition: border-color 0.15s, background 0.15s; }
        .wh-card:hover, .wh-card.selected { border-color: var(--primary-blue); background: #f8fafc; }
        .wh-card h3 { color: var(--text-main); font-size: 1rem; margin-bottom: 4px; }
        .wh-card p { font-size: 0.84rem; color: var(--text-sub); margin-top: 4px; }

        .table-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px; padding: 16px; margin-bottom: 14px; }
        .sub-panel { background: var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 12px; margin-bottom: 10px; }

        .collapsible-panel { background: var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; margin-bottom: 10px; overflow: hidden; }
        .collapsible-panel summary { padding: 10px 12px; font-size: 0.84rem; font-weight: 600; color: var(--text-main); cursor: pointer; user-select: none; list-style: none; display: flex; justify-content: space-between; align-items: center; }
        .collapsible-panel summary::after { content: '▾'; font-size: 0.8rem; color: var(--text-sub); }
        .collapsible-panel[open] summary { border-bottom: 1px solid var(--card-border); background: #ffffff; }
        .collapsible-panel[open] summary::after { content: '▴'; }
        .collapsible-body { padding: 12px; background: #ffffff; }

        table { width: 100%; border-collapse: collapse; margin-top: 8px; text-align: left; }
        th, td { padding: 9px 12px; border-bottom: 1px solid var(--card-border); font-size: 0.86rem; color: var(--text-main); }
        th { color: var(--text-sub); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.3px; background: #f8fafc; }
        .badge { padding: 3px 8px; border-radius: 5px; font-size: 0.74rem; font-weight: 600; display: inline-block; }
        .badge-success { background: #dcfce7; color: #15803d; }
        .badge-danger { background: #fee2e2; color: #b91c1c; }

        .btn-act { background: var(--primary-blue); color: #fff; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 0.82rem; font-weight: 500; transition: filter 0.15s; }
        .btn-act:hover { filter: brightness(0.95); }
        .btn-secondary { background: #f1f5f9 !important; color: var(--text-main) !important; border: 1px solid #cbd5e1 !important; }
        .btn-secondary:hover { background: #e2e8f0 !important; }
        .btn-success { background: var(--accent-green) !important; color: #fff !important; }
        .btn-danger { background: var(--danger-red) !important; color: #fff !important; }

        /* Map 2D Styles - Clean White */
        .map-container {
            display: grid;
            grid-template-columns: minmax(420px, 1.25fr) minmax(320px, 1fr);
            gap: 16px;
            align-items: start;
        }
        @media (max-width: 960px) {
            .map-container { grid-template-columns: 1fr; }
        }
        .canvas-box {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            padding: 14px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        #mapCanvas {
            width: 100%;
            max-width: 600px;
            aspect-ratio: 1/1;
            display: block;
            margin: 0 auto;
            border-radius: 8px;
            background: #ffffff;
            border: 1px solid var(--card-border);
        }
        .map-controls {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            padding: 14px;
        }
        select, button.map-btn, input[type="range"] { width: 100%; padding: 8px 10px; margin-top: 4px; margin-bottom: 10px; border-radius: 6px; border: 1px solid #cbd5e1; background: #ffffff; color: var(--text-main); font-size: 0.86rem; }
        button.map-btn { background: var(--primary-blue); color: #fff; font-weight: 600; cursor: pointer; border: none; transition: filter 0.15s; margin-bottom: 6px; }
        button.map-btn:hover { filter: brightness(0.95); }

        .stat-pill-container { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px; margin-bottom: 10px; }
        .stat-pill { background: #ffffff; border: 1px solid var(--card-border); padding: 6px 8px; border-radius: 6px; font-size: 0.74rem; color: var(--text-sub); flex: 1; min-width: 72px; text-align: center; }
        .stat-pill strong { display: block; font-size: 0.94rem; color: var(--text-main); margin-top: 2px; }

        .calib-box { background: var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px 12px; margin-top: 10px; }
        .calib-slider-row { margin-bottom: 10px; }
        .calib-slider-row label { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--text-sub); }
        .calib-slider-row input[type="range"] { margin-top: 4px; margin-bottom: 0; padding: 0; border: none; background: transparent; }

        /* Robot Driving Cockpit - Clean White */
        .cockpit-container { display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; max-width: 1020px; margin: 0 auto; align-items: start; }
        @media (max-width: 820px) { .cockpit-container { grid-template-columns: 1fr; } }
        .cockpit-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px; padding: 14px 16px; }
        .dpad-container { display: grid; grid-template-columns: repeat(3, 82px); grid-template-rows: repeat(3, 82px); gap: 10px; justify-content: center; margin: 14px 0; }
        .btn-ctrl { width: 82px; height: 82px; border-radius: 12px; background: #f8fafc; border: 1px solid #cbd5e1; color: var(--text-main); font-size: 1.25rem; font-weight: 700; display: flex; flex-direction: column; align-items: center; justify-content: center; cursor: pointer; user-select: none; -webkit-user-select: none; touch-action: manipulation; transition: background 0.1s, transform 0.1s; }
        .btn-ctrl:hover { background: #f1f5f9; }
        .btn-ctrl:active, .btn-ctrl.active { background: var(--primary-blue) !important; border-color: var(--primary-blue) !important; transform: scale(0.95) !important; color: #fff !important; }
        .btn-ctrl:active span, .btn-ctrl.active span { color: #e2e8f0 !important; }
        #btn-w { grid-column: 2; grid-row: 1; }
        #btn-a { grid-column: 1; grid-row: 2; }
        #btn-stop { grid-column: 2; grid-row: 2; background: #fef2f2; border-color: #fca5a5; color: #b91c1c; }
        #btn-stop:active, #btn-stop.active { background: var(--danger-red) !important; border-color: var(--danger-red) !important; color: #fff !important; }
        #btn-d { grid-column: 3; grid-row: 2; }
        #btn-s { grid-column: 2; grid-row: 3; }

        /* 3-Arm Hold-to-Move Control Buttons - Clean White */
        .arm-hold-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-top: 10px; }
        @media (max-width: 760px) { .arm-hold-grid { grid-template-columns: 1fr; } }
        .arm-joint-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px; padding: 14px; transition: border-color 0.15s; }
        .arm-joint-card.moving { border-color: var(--primary-blue); }
        .arm-btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 8px; }
        .btn-arm-hold { height: 52px; border-radius: 9px; background: #f8fafc; border: 1px solid #cbd5e1; color: var(--text-main); font-size: 0.92rem; font-weight: 600; display: flex; flex-direction: column; align-items: center; justify-content: center; cursor: pointer; user-select: none; -webkit-user-select: none; touch-action: manipulation; transition: background 0.1s, transform 0.1s; }
        .btn-arm-hold:hover { background: #f1f5f9; }
        .btn-arm-hold span.sub { font-size: 0.68rem; color: var(--text-sub); font-weight: 400; margin-top: 2px; }
        .btn-arm-hold:active, .btn-arm-hold.active { background: var(--primary-blue) !important; border-color: var(--primary-blue) !important; transform: scale(0.97) !important; color: #fff !important; }
        .btn-arm-hold:active span.sub, .btn-arm-hold.active span.sub { color: #e2e8f0 !important; }

        /* Minimal Floating AI Chatbot Button & Window */
        #ai-fab-container {
            position: fixed;
            bottom: 18px;
            right: 18px;
            z-index: 9999;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        #ai-fab-badge {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: var(--text-main);
            padding: 8px 16px;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
            display: flex;
            align-items: center;
            gap: 6px;
            user-select: none;
            transition: border-color 0.15s, background 0.15s;
        }
        #ai-fab-badge:hover {
            border-color: var(--primary-blue);
            background: #f8fafc;
        }
        #ai-fab { display: none; }

        #ai-chat-window {
            position: fixed;
            bottom: 66px;
            right: 18px;
            width: 390px;
            max-width: calc(100vw - 32px);
            height: 500px;
            max-height: calc(100vh - 96px);
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 12px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.16);
            display: none;
            flex-direction: column;
            overflow: hidden;
            z-index: 10000;
        }

        .ai-chat-header {
            background: #f8fafc;
            border-bottom: 1px solid var(--card-border);
            padding: 10px 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .ai-chat-title { display: flex; align-items: center; gap: 8px; }
        .ai-chat-title h3 { font-size: 0.94rem; color: var(--text-main); margin: 0; }
        .ai-chat-actions { display: flex; align-items: center; gap: 6px; }
        .ai-btn-icon {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: var(--text-main);
            border-radius: 6px;
            width: 28px;
            height: 28px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.82rem;
        }
        .ai-btn-icon:hover { background: var(--primary-blue); color: #fff; border-color: var(--primary-blue); }

        .ai-chips-bar {
            display: flex;
            gap: 6px;
            padding: 8px 10px;
            background: #f8fafc;
            border-bottom: 1px solid var(--card-border);
            overflow-x: auto;
            white-space: nowrap;
        }
        .ai-chips-bar::-webkit-scrollbar { height: 4px; }
        .ai-chips-bar::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }
        .ai-chip {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: var(--text-main);
            padding: 4px 10px;
            border-radius: 16px;
            font-size: 0.75rem;
            cursor: pointer;
            flex-shrink: 0;
        }
        .ai-chip:hover { border-color: var(--primary-blue); color: var(--primary-blue); }

        .ai-messages-container {
            flex: 1;
            padding: 12px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 10px;
            background: #ffffff;
        }
        .ai-messages-container::-webkit-scrollbar { width: 5px; }
        .ai-messages-container::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }

        .ai-msg { display: flex; flex-direction: column; max-width: 88%; font-size: 0.85rem; line-height: 1.45; }
        .ai-msg.user { align-self: flex-end; }
        .ai-msg.user .ai-bubble { background: var(--primary-blue); color: #fff; border-radius: 12px 12px 2px 12px; padding: 8px 12px; }
        .ai-msg.bot { align-self: flex-start; }
        .ai-msg.bot .ai-bubble { background: #f8fafc; color: var(--text-main); border-radius: 12px 12px 12px 2px; padding: 9px 12px; border: 1px solid var(--card-border); }
        .ai-msg.bot .ai-bubble strong { color: #0f172a; }
        .ai-time { font-size: 0.68rem; color: #94a3b8; margin-top: 3px; align-self: flex-end; }

        .ai-input-bar {
            padding: 10px;
            background: #f8fafc;
            border-top: 1px solid var(--card-border);
            display: flex;
            gap: 8px;
            align-items: center;
        }
        .ai-input-bar input {
            flex: 1;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: var(--text-main);
            padding: 9px 11px;
            border-radius: 7px;
            font-size: 0.86rem;
            outline: none;
        }
        .ai-input-bar input:focus { border-color: var(--primary-blue); }
        .ai-send-btn {
            background: var(--primary-blue);
            color: #fff;
            border: none;
            padding: 9px 14px;
            border-radius: 7px;
            cursor: pointer;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 4px;
        }
        .ai-send-btn:hover { filter: brightness(0.95); }

        .ai-config-modal {
            position: absolute;
            top: 48px;
            left: 12px;
            right: 12px;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 14px;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
            display: none;
            z-index: 10005;
        }

        .banner-qr-note { display: flex; align-items: center; gap: 12px; padding: 12px 14px; border-radius: 9px; border: 1px solid var(--card-border); background: var(--card-bg); }
    </style>
</head>
<body>

    <header>
        <h1>Hệ Thống Robot Kho</h1>
        <div style="display:flex; align-items:center; gap:10px; font-size:0.84rem; color:var(--text-sub);">
            <span>IP: <strong style="color:var(--text-main);">{{ ip_address }}</strong></span>
            <span>•</span>
            <a href="http://localhost:5000" title="Mở bằng localhost để dùng Micro" style="color:var(--primary-blue); text-decoration:none; font-weight:500;">
                localhost:5000
            </a>
        </div>
    </header>

    <div class="nav-tabs">
        <button class="tab-btn active" onclick="switchTab('tab-warehouses', this)">Kho Hàng</button>
        <button class="tab-btn" onclick="switchTab('tab-map', this)">Bản Đồ</button>
        <button class="tab-btn" onclick="switchTab('tab-robot', this)">Lái Xe</button>
        <button class="tab-btn" onclick="switchTab('tab-arm', this)">Cánh Tay</button>
        <button class="tab-btn" onclick="switchTab('tab-ai', this)">Camera AI</button>
        <button class="tab-btn" onclick="switchTab('tab-logs', this)">Lịch Sử</button>
        <button class="tab-btn" onclick="switchTab('tab-multiagent', this)">Multi-Agent</button>
        <button class="tab-btn" id="nav-btn-ai-chat" onclick="switchTab('tab-ai-chat', this)">Trợ Lý AI</button>
    </div>

    <!-- TAB 1: WAREHOUSES & CUSTOM PRODUCT MANAGEMENT -->
    <div id="tab-warehouses" class="tab-content active">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; flex-wrap:wrap; gap:10px;">
            <h2 style="margin:0;">Quản Lý Kho A–D</h2>
            <button class="btn-act btn-danger" style="padding:7px 12px;" onclick="cleanAllDummyData()">Xóa Dữ Liệu Ảo</button>
        </div>

        <!-- PRODUCT CREATION CARD -->
        <div class="table-card" style="margin-bottom: 16px;">
            <h3 style="margin-bottom:10px;">Thêm Sản Phẩm Mới</h3>
            
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px;">
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Tên Sản Phẩm</label>
                    <input type="text" id="add-item-name" placeholder="Ví dụ: Cảm Biến IMU" style="width:100%; padding:8px; border-radius:6px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; margin-top:4px;">
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Mã Sản Phẩm</label>
                    <input type="text" id="add-item-code" placeholder="Ví dụ: SP-IMU01" style="width:100%; padding:8px; border-radius:6px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; margin-top:4px;">
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Kho Lưu Trữ</label>
                    <select id="add-item-wh" style="margin-top:4px; margin-bottom:0;" onchange="updatePickupWpOptions()">
                        <option value="A">Kho A</option>
                        <option value="B">Kho B</option>
                        <option value="C">Kho C</option>
                        <option value="D">Kho D</option>
                    </select>
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Điểm Lấy Hàng</label>
                    <select id="add-item-wp" style="margin-top:4px; margin-bottom:0;"></select>
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Số Lượng</label>
                    <input type="number" id="add-item-qty" value="10" min="1" max="999" style="width:100%; padding:8px; border-radius:6px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; margin-top:4px;">
                </div>
            </div>
            <button class="map-btn btn-success" style="margin-top:12px; margin-bottom:0; width:auto; padding:8px 18px;" onclick="createNewProduct()">Lưu Sản Phẩm</button>
        </div>

        <div class="grid-4" id="warehouses-grid"></div>

        <div class="table-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <h3 id="wh-title">Danh Sách Hàng Tồn</h3>
                <button class="btn-act" style="padding:7px 14px;" onclick="callMultiStopPickup()">Gom Các Món Đã Chọn</button>
            </div>
            <table>
                <thead>
                    <tr>
                        <th style="width:40px;"><input type="checkbox" id="chk-all-items" onchange="toggleSelectAllItems(this.checked)"></th>
                        <th>Mã SP</th>
                        <th>Tên Sản Phẩm</th>
                        <th>Kệ Hàng</th>
                        <th>Điểm Lấy</th>
                        <th>Số Lượng</th>
                        <th>Trạng Thái</th>
                        <th>Hành Động</th>
                    </tr>
                </thead>
                <tbody id="items-table-body"></tbody>
            </table>
        </div>
    </div>

    <!-- TAB 2: 2D WAREHOUSE MAP (4 POINTS: A, B, C, D) -->
    <div id="tab-map" class="tab-content">
        <div class="map-container">
            <div class="canvas-box">
                <canvas id="mapCanvas"></canvas>
                <div style="font-size: 0.82rem; color: var(--text-sub); margin-top: 8px; text-align: center;">
                    Bản đồ 4 điểm <strong>A, B, C, D</strong> • Bấm trực tiếp lên điểm để chọn điểm đến
                </div>
            </div>

            <div class="map-controls">
                <!-- ROUTE SELECTION -->
                <div class="sub-panel">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        <span style="font-weight:600; font-size:0.92rem; color:var(--text-main);">Lập Tuyến Đường</span>
                        <div style="display:flex; gap:6px;">
                            <button class="tab-btn active" id="btn-mode-single" style="padding:4px 10px; font-size:0.78rem;" onclick="setNavMode('single')">1 Chặng</button>
                            <button class="tab-btn" id="btn-mode-multi" style="padding:4px 10px; font-size:0.78rem;" onclick="setNavMode('multi')">Nhiều Trạm</button>
                        </div>
                    </div>

                    <!-- SINGLE LEG MODE -->
                    <div id="mode-single-box">
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
                            <div>
                                <label style="font-size:0.78rem; color:var(--text-sub);">Xuất Phát</label>
                                <select id="select-start" style="margin-top:4px; margin-bottom:8px;"></select>
                            </div>
                            <div>
                                <label style="font-size:0.78rem; color:var(--text-sub);">Điểm Đến</label>
                                <select id="select-goal" style="margin-top:4px; margin-bottom:8px;"></select>
                            </div>
                        </div>
                        <button class="map-btn" style="margin-top:2px; margin-bottom:0;" onclick="calculateRoute()">Tính Đường Đi</button>
                    </div>

                    <!-- MULTI-STATION MODE -->
                    <div id="mode-multi-box" style="display:none;">
                        <div id="multi-stations-container"></div>
                        <div style="display:flex; gap:6px; margin-top:6px; margin-bottom:8px;">
                            <button class="btn-act btn-secondary" style="flex:1; padding:6px;" onclick="addMultiStationRow()">+ Thêm Điểm</button>
                            <button class="btn-act btn-secondary" style="flex:1; padding:6px;" onclick="removeLastMultiStationRow()">- Bớt Điểm</button>
                        </div>
                        <button class="map-btn" style="margin-top:0; margin-bottom:0;" onclick="calculateMultiRoute()">Tính Tuyến Nhiều Trạm</button>
                    </div>
                </div>

                <!-- ROUTE SUMMARY & RUN CONTROLS -->
                <div id="route-summary-box" class="sub-panel" style="display:none;">
                    <div class="stat-pill-container" style="margin-top:0;">
                        <div class="stat-pill">Quãng Đường<strong id="stat-dist">0.0m</strong></div>
                        <div class="stat-pill">Thời Gian<strong id="stat-time">0.0s</strong></div>
                        <div class="stat-pill">Khúc Cua<strong id="stat-turns">0</strong></div>
                        <div class="stat-pill">Đoạn Thẳng<strong id="stat-straights">0</strong></div>
                    </div>

                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px;">
                        <button class="map-btn btn-success" style="margin:0;" onclick="executeRealHardwareRoute()">Chạy Xe</button>
                        <button class="map-btn btn-danger" style="margin:0;" onclick="emergencyBrake()">Dừng Khẩn Cấp</button>
                    </div>
                </div>

                <div id="route-info" style="margin: 6px 0 10px; color:var(--text-sub); font-size:0.82rem;">Chọn điểm rồi nhấn Tính Đường Đi.</div>

                <!-- SIMPLE VEHICLE STATUS BAR -->
                <div class="sub-panel" style="display:flex; justify-content:space-between; align-items:center; padding:10px 12px;">
                    <span style="font-size:0.82rem; color:var(--text-sub);">Trạng thái xe:</span>
                    <span id="hud-car-action" style="font-size:0.84rem; color:var(--accent-green); font-weight:600;">Sẵn sàng</span>
                </div>

                <!-- COLLAPSIBLE CALIBRATION PANEL -->
                <details class="collapsible-panel">
                    <summary>Hiệu chuẩn bánh xe &amp; vận tốc</summary>
                    <div class="collapsible-body">
                        <div class="calib-slider-row">
                            <label>Vận Tốc Đi Thẳng: <strong id="lbl-cal-speed">0.35 m/s</strong></label>
                            <input type="range" id="cal-speed" min="0.10" max="0.80" step="0.01" value="0.35" oninput="updateCalibLabels()">
                        </div>

                        <div class="calib-slider-row">
                            <label>Thời Gian Quay 90°: <strong id="lbl-cal-turn">0.85 giây</strong></label>
                            <input type="range" id="cal-turn" min="0.30" max="2.00" step="0.05" value="0.85" oninput="updateCalibLabels()">
                        </div>

                        <div class="calib-slider-row">
                            <label>Công Suất Động Cơ: <strong id="lbl-cal-pwm">40%</strong></label>
                            <input type="range" id="cal-pwm" min="20" max="100" step="5" value="40" oninput="updateCalibLabels()">
                        </div>

                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px;">
                            <button class="map-btn btn-secondary" style="padding:7px; font-size:0.8rem; margin:0;" onclick="testPhysicalMove('straight_1m')">Test Đi 1.0m</button>
                            <button class="map-btn btn-secondary" style="padding:7px; font-size:0.8rem; margin:0;" onclick="testPhysicalMove('turn_90', 'RIGHT')">Quay 90° Phải</button>
                            <button class="map-btn btn-secondary" style="padding:7px; font-size:0.8rem; margin:0;" onclick="testPhysicalMove('turn_90', 'LEFT')">Quay 90° Trái</button>
                            <button class="map-btn btn-success" style="padding:7px; font-size:0.8rem; margin:0;" onclick="saveCalibrationSettings()">Lưu Hiệu Chuẩn</button>
                        </div>
                    </div>
                </details>

                <!-- COLLAPSIBLE OBSTACLE SIMULATION -->
                <details class="collapsible-panel">
                    <summary>Giả lập chặn điểm</summary>
                    <div class="collapsible-body">
                        <div style="display:flex; gap:8px;">
                            <select id="select-block-node" style="margin:0; flex:1;"></select>
                            <button class="map-btn btn-danger" style="margin:0; width:auto; white-space:nowrap; padding:8px 14px;" onclick="toggleBlockNode()">Bật / Tắt Chặn</button>
                        </div>
                    </div>
                </details>
            </div>
        </div>
    </div>

    <!-- TAB 4: CAMERA AI (YOLOV8 OBJECT DETECTION) -->
    <div id="tab-ai" class="tab-content">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            <h2 style="margin:0;">Camera AI — Nhận Diện Vật Thể YOLOv8</h2>
            <div style="display:flex; align-items:center; gap:8px;">
                <span id="yolo-model-badge" class="badge badge-success">YOLOv8n</span>
                <span id="yolo-fps-badge" style="font-size:0.82rem; color:var(--text-sub);">Sẵn sàng</span>
            </div>
        </div>
        <div class="grid-4" style="grid-template-columns: 1.25fr 1fr; align-items:start;">
            <div class="table-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <h3>1. Camera Trực Tiếp</h3>
                    <div style="display:flex; gap:6px;">
                        <button id="btn-yolo-live" class="btn-act btn-success" onclick="toggleYoloLive()">Đang Quét Live</button>
                        <button class="btn-act btn-secondary" onclick="scanObjectsNow()">Quét Ngay</button>
                    </div>
                </div>
                <img id="cam-feed" src="" style="width:100%; aspect-ratio:4/3; object-fit:contain; border-radius:8px; border:1px solid var(--card-border); background:#0f172a; display:block;" alt="Camera AI YOLOv8">
                <div style="margin-top:10px; display:flex; align-items:center; gap:12px;">
                    <label style="font-size:0.82rem; color:var(--text-sub); white-space:nowrap;">
                        Ngưỡng nhận diện: <strong id="yolo-conf-val" style="color:var(--text-main);">35%</strong>
                    </label>
                    <input type="range" id="yolo-conf-slider" min="20" max="80" step="5" value="35" style="margin:0; padding:0; border:none; background:transparent;" oninput="updateYoloConf(this.value)">
                </div>
            </div>

            <div class="table-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <h3>2. Vật Thể Phát Hiện</h3>
                    <span id="yolo-count-badge" class="badge" style="background:#f1f5f9; color:#0f172a;">0 vật thể</span>
                </div>

                <div id="yolo-objects-list" style="min-height:220px; max-height:320px; overflow-y:auto; border:1px solid var(--card-border); border-radius:8px; background:var(--surface-bg); padding:10px;">
                    <div style="color:var(--text-sub); font-size:0.84rem; text-align:center; padding:24px 0;">
                        Đưa vật thể như người, chai nước, cốc, điện thoại, ghế... vào trước camera để quét.
                    </div>
                </div>

                <div style="background:var(--surface-bg); padding:10px 12px; border-radius:8px; border:1px solid var(--card-border); margin-top:12px;">
                    <div style="font-size:0.78rem; color:var(--text-sub); margin-bottom:4px;">Tóm tắt:</div>
                    <div id="ai-response-box" style="font-size:0.84rem; color:var(--text-main); white-space:pre-wrap;">Đang chờ quét...</div>
                </div>
            </div>
        </div>
    </div>

    <!-- TAB 5: PCA9685 3-SERVO ARM (CLEAN WHITE UI ONLY — ALL LOGIC & IDS UNTOUCHED) -->
    <div id="tab-arm" class="tab-content">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            <div>
                <h2 style="margin-bottom:3px;">Điều Khiển Cánh Tay Robot</h2>
                <p style="font-size:0.83rem; color:var(--text-sub);">
                    Nhấn &amp; giữ nút để chạy từng khớp — thả tay ra để dừng và giữ vị trí.
                </p>
            </div>
            <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
                <span id="arm-active-badge" class="badge badge-success" style="font-size:0.8rem; padding:6px 10px;">3 SERVO ĐANG CHỜ</span>
                <button class="btn-act btn-success" style="padding:7px 11px;" onclick="setArmActive(true, null, false)">Khóa Cứng 3 Khớp</button>
                <button class="btn-act" style="padding:7px 12px;" onclick="resetArmHome()">Về Gốc 0°</button>
                <button class="btn-act btn-secondary" style="padding:7px 11px;" onclick="setArmActive(false, null, true)">Nhả Tay, Giữ Kẹp</button>
                <button class="btn-act btn-secondary" style="padding:7px 11px;" onclick="setArmActive(false, null, false)">Nhả Tất Cả</button>
                <button class="btn-act btn-danger" style="padding:7px 12px;" onclick="stopAllArmServos()">DỪNG</button>
            </div>
        </div>

        <!-- ARM SPEED CONTROLLER BAR -->
        <div class="table-card" style="padding:12px 16px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div style="flex:1; min-width:240px;">
                    <div style="display:flex; justify-content:space-between; font-size:0.86rem; margin-bottom:4px;">
                        <span><strong>Tốc Độ Chạy Cánh Tay</strong></span>
                        <strong id="arm-speed-val" style="color:var(--primary-blue); font-size:0.95rem;">30° / giây</strong>
                    </div>
                    <input type="range" id="arm-speed-slider" min="10" max="100" value="30" style="margin:0; padding:0; border:none; background:transparent;" oninput="syncArmSpeedSlider(this.value)">
                </div>
                <div style="display:flex; gap:6px; flex-wrap:wrap;">
                    <button type="button" class="btn-act btn-secondary" onclick="syncArmSpeedSlider(15)">15°/s</button>
                    <button type="button" class="btn-act btn-secondary" onclick="syncArmSpeedSlider(30)">30°/s</button>
                    <button type="button" class="btn-act btn-secondary" onclick="syncArmSpeedSlider(55)">55°/s</button>
                    <button type="button" class="btn-act btn-secondary" onclick="syncArmSpeedSlider(85)">85°/s</button>
                </div>
            </div>
        </div>

        <!-- 3 ARM JOINTS HOLD-TO-MOVE CARDS -->
        <div class="arm-hold-grid">
            <!-- CH0: ELBOW -->
            <div class="arm-joint-card" id="card-servo-elbow">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:var(--text-main); font-size:0.98rem;">CH0 — Vươn Dài Ra</strong>
                        <div style="font-size:0.75rem; color:var(--text-sub);">Phím tắt: <code>1</code> Thu / <code>2</code> Vươn</div>
                    </div>
                    <div style="text-align:right;">
                        <span id="state-servo-elbow" class="badge" style="background:#f1f5f9; color:#64748b;">DỪNG</span>
                        <strong id="val-elbow" style="color:var(--primary-blue); font-size:1.15rem; margin-left:6px;">0°</strong>
                    </div>
                </div>
                <div class="arm-btn-row">
                    <button type="button" class="btn-arm-hold" data-servo="elbow" data-dir="-1" id="btn-arm-elbow-neg">
                        ▼ THU NGẮN
                        <span class="sub">Nhấn giữ để thu</span>
                    </button>
                    <button type="button" class="btn-arm-hold" data-servo="elbow" data-dir="1" id="btn-arm-elbow-pos">
                        VƯƠN DÀI ▲
                        <span class="sub">Nhấn giữ để vươn</span>
                    </button>
                </div>
                <input type="range" id="slider-servo-elbow" min="0" max="180" value="0" style="margin-top:10px; margin-bottom:6px; padding:0; border:none; background:transparent;" oninput="updateServo('elbow', this.value)">
                <div style="display:flex; gap:5px; justify-content:space-between;">
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('elbow', -10)">-10°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('elbow', -3)">-3°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('elbow', 3)">+3°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('elbow', 10)">+10°</button>
                    <button type="button" class="btn-act btn-success" style="flex:1.3; padding:5px; font-size:0.72rem;" onclick="lockMaxHere('elbow')">Chốt Max</button>
                </div>
            </div>

            <!-- CH1: SHOULDER -->
            <div class="arm-joint-card" id="card-servo-shoulder">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:var(--text-main); font-size:0.98rem;">CH1 — Chiều Cao</strong>
                        <div style="font-size:0.75rem; color:var(--text-sub);">Phím tắt: <code>3</code> Hạ / <code>4</code> Nâng</div>
                    </div>
                    <div style="text-align:right;">
                        <span id="state-servo-shoulder" class="badge" style="background:#f1f5f9; color:#64748b;">DỪNG</span>
                        <strong id="val-shoulder" style="color:var(--primary-blue); font-size:1.15rem; margin-left:6px;">0°</strong>
                    </div>
                </div>
                <div class="arm-btn-row">
                    <button type="button" class="btn-arm-hold" data-servo="shoulder" data-dir="-1" id="btn-arm-shoulder-neg">
                        ▼ HẠ THẤP
                        <span class="sub">Nhấn giữ để hạ</span>
                    </button>
                    <button type="button" class="btn-arm-hold" data-servo="shoulder" data-dir="1" id="btn-arm-shoulder-pos">
                        NÂNG CAO ▲
                        <span class="sub">Nhấn giữ để nâng</span>
                    </button>
                </div>
                <input type="range" id="slider-servo-shoulder" min="0" max="180" value="0" style="margin-top:10px; margin-bottom:6px; padding:0; border:none; background:transparent;" oninput="updateServo('shoulder', this.value)">
                <div style="display:flex; gap:5px; justify-content:space-between;">
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('shoulder', -10)">-10°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('shoulder', -3)">-3°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('shoulder', 3)">+3°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('shoulder', 10)">+10°</button>
                    <button type="button" class="btn-act btn-success" style="flex:1.3; padding:5px; font-size:0.72rem;" onclick="lockMaxHere('shoulder')">Chốt Max</button>
                </div>
            </div>

            <!-- CH2: GRIPPER -->
            <div class="arm-joint-card" id="card-servo-gripper" style="grid-column: 1 / -1;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <div>
                        <strong style="color:var(--text-main); font-size:0.98rem;">CH2 — Mỏ Kẹp</strong>
                        <div style="font-size:0.75rem; color:var(--text-sub);">Phím tắt: <code>5</code> Mở / <code>6</code> Kẹp</div>
                    </div>
                    <div style="text-align:right; display:flex; align-items:center; gap:6px;">
                        <span id="badge-gripper-clamp" class="badge" style="background:#f1f5f9; color:#64748b;">ĐANG MỞ</span>
                        <span id="state-servo-gripper" class="badge" style="background:#f1f5f9; color:#64748b;">DỪNG</span>
                        <strong id="val-gripper" style="color:var(--primary-blue); font-size:1.15rem; margin-left:4px;">0°</strong>
                    </div>
                </div>
                <div class="arm-btn-row">
                    <button type="button" class="btn-arm-hold" data-servo="gripper" data-dir="-1" id="btn-arm-gripper-neg">
                        ◀ MỞ RA
                        <span class="sub">Quay trái mở kẹp</span>
                    </button>
                    <button type="button" class="btn-arm-hold" data-servo="gripper" data-dir="1" id="btn-arm-gripper-pos">
                        KẸP LẠI ▶
                        <span class="sub">Quay phải kẹp chặt</span>
                    </button>
                </div>
                <input type="range" id="slider-servo-gripper" min="0" max="180" value="90" style="margin-top:10px; margin-bottom:6px; padding:0; border:none; background:transparent;" oninput="updateServo('gripper', this.value)">
                <div style="display:flex; gap:5px; justify-content:space-between; flex-wrap:wrap; margin-bottom:6px;">
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 0, 0.35)">0°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 45, 0.35)">45°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 90, 0.35)">90°</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 135, 0.35)">135°</button>
                    <button type="button" class="btn-act" style="flex:1; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 180, 0.35)">180°</button>
                </div>
                <div style="display:flex; gap:5px; justify-content:space-between; flex-wrap:wrap;">
                    <button type="button" class="btn-act btn-secondary" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('gripper', -5)">◀ -5° Mở</button>
                    <button type="button" class="btn-act btn-success" style="flex:1; padding:5px; font-size:0.74rem;" onclick="stepServo('gripper', 5)">+5° Kẹp ▶</button>
                    <button type="button" class="btn-act" style="flex:1.2; background:#d97706; padding:5px; font-size:0.74rem;" onclick="engageGripperHold()">Giữ Lực Kẹp</button>
                    <button type="button" class="btn-act btn-secondary" style="flex:1.2; padding:5px; font-size:0.74rem;" onclick="toggleGripperReverse()">Đảo Trái/Phải</button>
                    <button type="button" class="btn-act btn-secondary" id="btn-gripper-mode360" style="flex:1.2; padding:5px; font-size:0.74rem;" onclick="toggleGripper360()">Loại: 180°</button>
                </div>
            </div>
        </div>

        <!-- CALIBRATION TABLE -->
        <div class="table-card" style="margin-top:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <h3>Cấu Hình 3 Khớp</h3>
                <div style="display:flex; gap:8px;">
                    <button class="btn-act btn-success" style="padding:7px 14px;" onclick="saveArmCalibration()">Lưu Cấu Hình</button>
                    <button class="btn-act btn-secondary" style="padding:7px 14px;" onclick="reinitArmHardware()">Kết Nối Lại PCA9685</button>
                </div>
            </div>
            <div style="overflow-x:auto; margin-top:10px;">
                <table style="width:100%; border-collapse:collapse; font-size:0.82rem;">
                    <thead>
                        <tr>
                            <th style="text-align:left; padding:6px;">Khớp</th>
                            <th style="padding:6px;">Kênh</th>
                            <th style="padding:6px;">Min°</th>
                            <th style="padding:6px;">Max°</th>
                            <th style="padding:6px;">Min Tick</th>
                            <th style="padding:6px;">Max Tick</th>
                            <th style="padding:6px;">Lực Giữ</th>
                            <th style="padding:6px;">Đảo Chiều</th>
                            <th style="padding:6px;">Khóa / Nhả</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td style="padding:6px;"><strong>CH0 — Vươn Dài</strong></td>
                            <td style="padding:6px;"><input type="number" id="cfg-port-elbow" min="0" max="15" value="0" style="width:50px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-min-deg-elbow" min="0" max="180" value="0" style="width:54px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-max-deg-elbow" min="0" max="180" value="180" style="width:54px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-min-toff-elbow" min="80" max="580" value="102" style="width:58px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-max-toff-elbow" min="80" max="580" value="512" style="width:58px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px; text-align:center; color:#94a3b8;">—</td>
                            <td style="padding:6px; text-align:center;"><input type="checkbox" id="cfg-rev-elbow"></td>
                            <td style="padding:6px; text-align:center; white-space:nowrap;">
                                <button type="button" class="btn-act" style="padding:3px 7px; font-size:0.72rem;" onclick="setArmActive(true, 'elbow')">Giữ</button>
                                <button type="button" class="btn-act btn-secondary" style="padding:3px 7px; font-size:0.72rem;" onclick="setArmActive(false, 'elbow')">Nhả</button>
                            </td>
                        </tr>
                        <tr>
                            <td style="padding:6px;"><strong>CH1 — Chiều Cao</strong></td>
                            <td style="padding:6px;"><input type="number" id="cfg-port-shoulder" min="0" max="15" value="1" style="width:50px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-min-deg-shoulder" min="0" max="180" value="0" style="width:54px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-max-deg-shoulder" min="0" max="180" value="180" style="width:54px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-min-toff-shoulder" min="80" max="580" value="102" style="width:58px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-max-toff-shoulder" min="80" max="580" value="512" style="width:58px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px; text-align:center; color:#94a3b8;">—</td>
                            <td style="padding:6px; text-align:center;"><input type="checkbox" id="cfg-rev-shoulder"></td>
                            <td style="padding:6px; text-align:center; white-space:nowrap;">
                                <button type="button" class="btn-act" style="padding:3px 7px; font-size:0.72rem;" onclick="setArmActive(true, 'shoulder')">Giữ</button>
                                <button type="button" class="btn-act btn-secondary" style="padding:3px 7px; font-size:0.72rem;" onclick="setArmActive(false, 'shoulder')">Nhả</button>
                            </td>
                        </tr>
                        <tr>
                            <td style="padding:6px;"><strong>CH2 — Mỏ Kẹp</strong></td>
                            <td style="padding:6px;"><input type="number" id="cfg-port-gripper" min="0" max="15" value="2" style="width:50px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-min-deg-gripper" min="0" max="180" value="0" style="width:54px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-max-deg-gripper" min="0" max="180" value="180" style="width:54px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-min-toff-gripper" min="80" max="580" value="102" style="width:58px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px;"><input type="number" id="cfg-max-toff-gripper" min="80" max="580" value="512" style="width:58px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px; text-align:center;"><input type="number" id="cfg-hold-gripper" min="0" max="35" value="5" style="width:52px; background:#ffffff; color:var(--text-main); border:1px solid #cbd5e1; border-radius:4px; padding:3px;"></td>
                            <td style="padding:6px; text-align:center;"><input type="checkbox" id="cfg-rev-gripper"></td>
                            <td style="padding:6px; text-align:center; white-space:nowrap;">
                                <button type="button" class="btn-act" style="background:#d97706; padding:3px 7px; font-size:0.72rem;" onclick="engageGripperHold()">Giữ</button>
                                <button type="button" class="btn-act btn-secondary" style="padding:3px 7px; font-size:0.72rem;" onclick="setArmActive(false, 'gripper')">Nhả</button>
                            </td>
                        </tr>
                    </tbody>
                </table>
            </div>
            <div style="background:var(--surface-bg); padding:10px 14px; border-radius:8px; border:1px solid var(--card-border); margin-top:10px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <span style="font-size:0.82rem; color:var(--text-sub);">Phần cứng PCA9685:</span>
                <div id="arm-hardware-status" style="font-family:monospace; color:var(--text-main); font-size:0.84rem;">Đang kết nối...</div>
            </div>
        </div>
    </div>

    <!-- TAB 7: ROBOT CONTROLLER -->
    <div id="tab-robot" class="tab-content">
        <div class="cockpit-container">
            <!-- LEFT: LIVE CAMERA -->
            <div class="cockpit-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <h3>Camera Trực Tiếp</h3>
                    <span class="badge badge-success" style="font-size:0.72rem;">LIVE</span>
                </div>
                <div style="position:relative; width:100%; border-radius:8px; overflow:hidden; border:1px solid var(--card-border); background:#000;">
                    <img id="cockpit-cam-feed" src="/api/camera/stream" style="width:100%; aspect-ratio:4/3; object-fit:contain; display:block; background:#000;" alt="Robot FPV Stream">
                    <div style="position:absolute; top:8px; left:8px; background:rgba(255,255,255,0.92); color:#0f172a; padding:4px 8px; border-radius:5px; font-size:0.74rem; font-family:monospace;">
                        XE: <strong id="hud-status-text" style="color:#16a34a;">ĐÃ DỪNG</strong>
                    </div>
                    <div style="position:absolute; top:8px; right:8px; background:rgba(255,255,255,0.92); color:#0f172a; padding:4px 8px; border-radius:5px; font-size:0.74rem; font-family:monospace;">
                        TỐC ĐỘ: <strong id="hud-speed-badge" style="color:#2563eb;">40%</strong>
                    </div>
                    <div style="position:absolute; bottom:8px; left:8px; right:8px; display:flex; justify-content:space-between; align-items:center; background:rgba(255,255,255,0.92); color:#0f172a; padding:4px 10px; border-radius:5px; font-size:0.72rem;">
                        <span>Xe: <strong>WASD</strong></span>
                        <span>Tay gắp: <strong id="cockpit-arm-hud" style="color:#2563eb;">0° | 0° | 0°</strong></span>
                    </div>
                </div>
                <div style="margin-top:8px; font-size:0.78rem; color:var(--text-sub); text-align:center;">
                    Phím <strong>W-A-S-D</strong> để lái xe • Phím <strong>1/2, 3/4, 5/6</strong> để điều khiển 3 khớp tay
                </div>
            </div>

            <!-- RIGHT: D-PAD & QUICK 3-ARM PAD -->
            <div class="cockpit-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                    <h3>1. Lái Xe</h3>
                    <button class="btn-act btn-danger" style="padding:4px 10px; font-size:0.76rem;" onclick="stopContinuousDrive(); stopAllArmServos();">Dừng Xe &amp; Tay</button>
                </div>

                <div class="dpad-container">
                    <button class="btn-ctrl" id="btn-w">W<span style="font-size:0.65rem; color:var(--text-sub);">TIẾN</span></button>
                    <button class="btn-ctrl" id="btn-a">A<span style="font-size:0.65rem; color:var(--text-sub);">TRÁI</span></button>
                    <button class="btn-ctrl" id="btn-stop">STOP<span style="font-size:0.65rem;">DỪNG</span></button>
                    <button class="btn-ctrl" id="btn-d">D<span style="font-size:0.65rem; color:var(--text-sub);">PHẢI</span></button>
                    <button class="btn-ctrl" id="btn-s">S<span style="font-size:0.65rem; color:var(--text-sub);">LÙI</span></button>
                </div>

                <!-- SPEED CONTROLLER -->
                <div class="sub-panel" style="margin-top:8px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:0.82rem; color:var(--text-sub);">Công Suất Động Cơ:</span>
                        <strong id="speed-val" style="color:var(--primary-blue); font-size:1rem;">40%</strong>
                    </div>
                    <input type="range" min="15" max="100" value="40" style="width:100%; margin:6px 0; padding:0; border:none; background:transparent;" id="speed-slider">
                    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:6px;">
                        <button type="button" class="btn-act btn-secondary" style="padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(30)">30%</button>
                        <button type="button" class="btn-act btn-secondary" style="padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(50)">50%</button>
                        <button type="button" class="btn-act btn-secondary" style="padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(75)">75%</button>
                        <button type="button" class="btn-act btn-secondary" style="padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(100)">100%</button>
                    </div>
                </div>

                <!-- INTEGRATED 3-ARM HOLD-TO-MOVE PAD (UNTOUCHED LOGIC) -->
                <div class="sub-panel" style="margin-top:10px; margin-bottom:0;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-size:0.85rem; font-weight:600; color:var(--text-main);">2. Điều Khiển Nhanh 3 Khớp Tay</span>
                        <button type="button" class="btn-act btn-secondary" style="padding:3px 8px; font-size:0.72rem;" onclick="resetArmHome()">Về 0°</button>
                    </div>
                    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:8px;">
                        <div style="background:#ffffff; border:1px solid var(--card-border); padding:8px; border-radius:8px;">
                            <div style="display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:5px;">
                                <span style="color:var(--text-sub); font-weight:600;">CH0. Vươn Dài</span>
                                <strong id="cockpit-val-elbow" style="color:var(--text-main);">0°</strong>
                            </div>
                            <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="elbow" data-dir="-1">▼ Thu</button>
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="elbow" data-dir="1">Dài ▲</button>
                            </div>
                        </div>
                        <div style="background:#ffffff; border:1px solid var(--card-border); padding:8px; border-radius:8px;">
                            <div style="display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:5px;">
                                <span style="color:var(--text-sub); font-weight:600;">CH1. Chiều Cao</span>
                                <strong id="cockpit-val-shoulder" style="color:var(--text-main);">0°</strong>
                            </div>
                            <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="shoulder" data-dir="-1">▼ Thấp</button>
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="shoulder" data-dir="1">Cao ▲</button>
                            </div>
                        </div>
                        <div style="background:#ffffff; border:1px solid var(--card-border); padding:8px; border-radius:8px; grid-column: 1 / -1;">
                            <div style="display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:5px;">
                                <span style="color:var(--text-sub); font-weight:600;">CH2. Mỏ Kẹp</span>
                                <strong id="cockpit-val-gripper" style="color:var(--text-main);">0°</strong>
                            </div>
                            <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:5px;">
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="gripper" data-dir="-1">◀ Mở</button>
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="gripper" data-dir="1">Kẹp ▶</button>
                                <button type="button" class="btn-act" style="height:38px; font-size:0.74rem; background:#d97706;" onclick="engageGripperHold()">Giữ Chặt</button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- TAB 8: INVENTORY & MOVEMENT LOGS -->
    <div id="tab-logs" class="tab-content">
        <div class="table-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <h2 style="margin:0;">Lịch Sử Kho &amp; Di Chuyển Robot</h2>
                <button class="btn-act btn-secondary" onclick="loadLogs()">Làm Mới</button>
            </div>
            <table>
                <thead>
                    <tr>
                        <th>Thời Gian</th>
                        <th>Kho / Tuyến</th>
                        <th>Mã</th>
                        <th>Nội Dung</th>
                        <th>Hành Động</th>
                        <th>Thay Đổi</th>
                        <th>Ghi Chú</th>
                    </tr>
                </thead>
                <tbody id="logs-table-body"></tbody>
            </table>
        </div>
    </div>

    <!-- TAB 9: MULTI-AGENT SYSTEM & PATROL -->
    <div id="tab-multiagent" class="tab-content">
        <div class="banner-qr-note" style="margin-bottom: 16px;">
            <div>
                <strong style="font-size: 1rem; color: var(--text-main);">Hệ Thống Multi-Agent &amp; Tuần Tra Kho</strong>
                <div style="color: var(--text-sub); font-size: 0.84rem; margin-top: 2px;">
                    6 Agent phối hợp: Giọng Nói • Điều Hành • Dẫn Đường A* • Siêu Âm An Toàn • Thị Giác Camera • Cánh Tay 3 Servo.
                </div>
            </div>
        </div>

        <div style="display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; flex-wrap: wrap;">
            <!-- LEFT COLUMN -->
            <div>
                <div class="table-card" style="margin-bottom: 16px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:8px;">
                        <h3>Trạng Thái 6 Agent</h3>
                        <div style="display:flex; gap:8px;">
                            <button class="btn-act btn-secondary" style="padding:5px 12px; font-size:0.8rem;" onclick="loadMultiAgentStatus()">Làm Mới</button>
                            <button class="btn-act" style="padding:5px 12px; font-size:0.8rem;" onclick="triggerTestAgentBroadcast()">Gửi Tin Thử</button>
                        </div>
                    </div>

                    <!-- 6 AGENT CARDS GRID -->
                    <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;" id="agent-cards-grid">
                        <div style="background:var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:var(--text-main); font-size:0.88rem;">UserVoiceAgent</strong>
                                <span class="badge badge-success" style="font-size:0.68rem;">ONLINE</span>
                            </div>
                            <div style="font-size:0.78rem; color:var(--text-sub);">Nhận diện giọng nói Tiếng Việt &amp; TTS phản hồi.</div>
                        </div>

                        <div style="background:var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:var(--text-main); font-size:0.88rem;">CoordinatorAgent</strong>
                                <span id="agent-coord-badge" class="badge badge-success" style="font-size:0.68rem;">GEMINI</span>
                            </div>
                            <div style="font-size:0.78rem; color:var(--text-sub);">Điều hành kho, tra cứu SQLite &amp; phân công nhiệm vụ.</div>
                        </div>

                        <div style="background:var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:var(--text-main); font-size:0.88rem;">PathfindingAgent</strong>
                                <span class="badge badge-success" style="font-size:0.68rem;">A* (A-D)</span>
                            </div>
                            <div style="font-size:0.78rem; color:var(--text-sub);">Tìm đường ngắn nhất A* giữa 4 điểm A, B, C, D.</div>
                        </div>

                        <div style="background:var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:var(--text-main); font-size:0.88rem;">SafetyAgent</strong>
                                <span id="agent-safety-badge" class="badge badge-success" style="font-size:0.68rem;">AN TOÀN</span>
                            </div>
                            <div style="font-size:0.78rem; color:var(--text-sub);">Siêu âm HC-SR04 phanh khẩn cấp &lt;20cm.</div>
                        </div>

                        <div style="background:var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:var(--text-main); font-size:0.88rem;">VisionAgent</strong>
                                <span id="agent-vision-badge" class="badge badge-success" style="font-size:0.68rem;">CAMERA</span>
                            </div>
                            <div style="font-size:0.78rem; color:var(--text-sub);">Camera OV5647 nhận diện mã QR &amp; vật thể.</div>
                        </div>

                        <div style="background:var(--surface-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:var(--text-main); font-size:0.88rem;">ArmAgent</strong>
                                <span id="agent-arm-badge" class="badge badge-success" style="font-size:0.68rem;">3-SERVO</span>
                            </div>
                            <div style="font-size:0.78rem; color:var(--text-sub);">PCA9685 I2C điều khiển 3 khớp tay gắp.</div>
                        </div>
                    </div>
                </div>

                <!-- AUTONOMOUS PATROL & AUDIT CARD -->
                <div class="table-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:8px;">
                        <h3>Tuần Tra Kho &amp; Kiểm Đếm 4 Điểm</h3>
                        <div style="display:flex; gap:8px; flex-wrap:wrap;">
                            <button class="btn-act btn-secondary" style="padding:6px 12px;" onclick="restoreSampleDataBtn()">Nạp Hàng Mẫu</button>
                            <button class="btn-act" style="padding:6px 14px;" onclick="startPatrolMode()">Bắt Đầu Tuần Tra</button>
                        </div>
                    </div>

                    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(130px, 1fr)); gap:8px; margin-bottom:12px;">
                        <div style="background:var(--surface-bg); padding:8px 10px; border-radius:7px; border:1px solid var(--card-border);">
                            <div style="font-size:0.72rem; color:var(--text-sub);">Điểm Đang Quét</div>
                            <strong id="patrol-hud-station" style="color:var(--text-main); font-size:0.9rem;">Kho A (Chờ)</strong>
                        </div>
                        <div style="background:var(--surface-bg); padding:8px 10px; border-radius:7px; border:1px solid var(--card-border);">
                            <div style="font-size:0.72rem; color:var(--text-sub);">Siêu Âm HC-SR04</div>
                            <strong id="patrol-hud-ultrasonic" style="color:#16a34a; font-size:0.9rem;">&gt; 120cm</strong>
                        </div>
                        <div style="background:var(--surface-bg); padding:8px 10px; border-radius:7px; border:1px solid var(--card-border);">
                            <div style="font-size:0.72rem; color:var(--text-sub);">Camera AI</div>
                            <strong id="patrol-hud-vision" style="color:var(--text-main); font-size:0.9rem;">Sẵn Sàng</strong>
                        </div>
                        <div style="background:var(--surface-bg); padding:8px 10px; border-radius:7px; border:1px solid var(--card-border);">
                            <div style="font-size:0.72rem; color:var(--text-sub);">Cánh Tay</div>
                            <strong id="patrol-hud-arm" style="color:var(--text-main); font-size:0.9rem;">PCA9685 IDLE</strong>
                        </div>
                    </div>

                    <!-- PROGRESS BAR -->
                    <div style="margin-bottom: 12px;">
                        <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:var(--text-sub); margin-bottom:5px;">
                            <span id="patrol-status-label">Trạng thái: <strong>Sẵn sàng</strong></span>
                            <span id="patrol-pct-label">0%</span>
                        </div>
                        <div style="width:100%; height:7px; background:var(--surface-bg); border-radius:4px; overflow:hidden; border:1px solid var(--card-border);">
                            <div id="patrol-progress-bar" style="width:0%; height:100%; background:var(--primary-blue); transition:width 0.3s;"></div>
                        </div>
                    </div>

                    <!-- 4 STATIONS CHECKLIST -->
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px;" id="patrol-stations-row">
                        <div id="patrol-st-A" style="background:var(--surface-bg); border:1px solid var(--card-border); border-radius:7px; padding:8px; text-align:center;">
                            <strong style="color:var(--text-main); font-size:0.85rem;">Kho A</strong>
                            <div class="st-badge" style="font-size:0.7rem; color:var(--text-sub); margin-top:2px;">Chờ quét</div>
                        </div>
                        <div id="patrol-st-B" style="background:var(--surface-bg); border:1px solid var(--card-border); border-radius:7px; padding:8px; text-align:center;">
                            <strong style="color:var(--text-main); font-size:0.85rem;">Kho B</strong>
                            <div class="st-badge" style="font-size:0.7rem; color:var(--text-sub); margin-top:2px;">Chờ quét</div>
                        </div>
                        <div id="patrol-st-C" style="background:var(--surface-bg); border:1px solid var(--card-border); border-radius:7px; padding:8px; text-align:center;">
                            <strong style="color:var(--text-main); font-size:0.85rem;">Kho C</strong>
                            <div class="st-badge" style="font-size:0.7rem; color:var(--text-sub); margin-top:2px;">Chờ quét</div>
                        </div>
                        <div id="patrol-st-D" style="background:var(--surface-bg); border:1px solid var(--card-border); border-radius:7px; padding:8px; text-align:center;">
                            <strong style="color:var(--text-main); font-size:0.85rem;">Kho D</strong>
                            <div class="st-badge" style="font-size:0.7rem; color:var(--text-sub); margin-top:2px;">Chờ quét</div>
                        </div>
                    </div>

                    <!-- AUDIT FINDINGS TABLE -->
                    <div style="background:var(--surface-bg); border:1px solid var(--card-border); border-radius:8px; padding:10px; max-height:200px; overflow-y:auto;">
                        <div style="font-size:0.8rem; font-weight:600; color:var(--text-main); margin-bottom:6px;">Kết Quả Kiểm Kê:</div>
                        <table style="font-size:0.8rem; margin:0;">
                            <thead>
                                <tr>
                                    <th style="padding:6px;">Trạm</th>
                                    <th style="padding:6px;">Mặt Hàng</th>
                                    <th style="padding:6px;">Tổng SL</th>
                                    <th style="padding:6px;">Trạng Thái</th>
                                </tr>
                            </thead>
                            <tbody id="patrol-audit-tbody">
                                <tr>
                                    <td style="padding:6px; font-weight:600;">Kho A</td>
                                    <td style="padding:6px; color:var(--text-sub);">Bo Mạch ESP32, Arduino Uno, Raspberry Pi 4</td>
                                    <td style="padding:6px; font-weight:600;">43</td>
                                    <td style="padding:6px;"><span class="badge badge-success">AN TOÀN</span></td>
                                </tr>
                                <tr>
                                    <td style="padding:6px; font-weight:600;">Kho B</td>
                                    <td style="padding:6px; color:var(--text-sub);">Khung Xe AGV, Bánh Xe Mecanum</td>
                                    <td style="padding:6px; font-weight:600;">28</td>
                                    <td style="padding:6px;"><span class="badge badge-success">AN TOÀN</span></td>
                                </tr>
                                <tr>
                                    <td style="padding:6px; font-weight:600;">Kho C</td>
                                    <td style="padding:6px; color:var(--text-sub);">Cảm Biến HC-SR04, IMU 6-DOF</td>
                                    <td style="padding:6px; font-weight:600;">55</td>
                                    <td style="padding:6px;"><span class="badge badge-success">AN TOÀN</span></td>
                                </tr>
                                <tr>
                                    <td style="padding:6px; font-weight:600;">Kho D</td>
                                    <td style="padding:6px; color:var(--text-sub);">Robot AGV Hoàn Thiện</td>
                                    <td style="padding:6px; font-weight:600;">5</td>
                                    <td style="padding:6px;"><span class="badge badge-success">AN TOÀN</span></td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            <!-- RIGHT COLUMN: INTER-AGENT LIVE EVENT STREAM BUS -->
            <div>
                <div class="table-card" style="height: 100%; display: flex; flex-direction: column;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        <h3>Luồng Thông Điệp Agent</h3>
                        <span class="badge badge-success" style="font-size:0.7rem;">LIVE</span>
                    </div>
                    <div id="agent-event-stream-box" style="flex:1; min-height:420px; max-height:540px; background:var(--surface-bg); border:1px solid var(--card-border); border-radius:8px; padding:10px; overflow-y:auto; font-family:monospace; font-size:0.78rem; display:flex; flex-direction:column; gap:8px;">
                        <div style="color:var(--text-sub); text-align:center; margin-top:24px;">Đang lắng nghe thông điệp...</div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- TAB 8: AI CHATBOT & VOICE CONTROL CENTER -->
    <div id="tab-ai-chat" class="tab-content">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; flex-wrap:wrap; gap:10px;">
            <div>
                <h2 style="margin:0;">Trợ Lý AI Điều Hành Kho</h2>
                <div style="display:flex; align-items:center; gap:8px; margin-top:4px;">
                    <span id="tab-ai-status-pill" class="badge badge-success">Gemini AI</span>
                    <span style="font-size:0.8rem; color:var(--text-sub);">Hỗ trợ giọng nói Tiếng Việt &amp; tra cứu tồn kho</span>
                </div>
            </div>
            <div style="display:flex; gap:8px; align-items:center;">
                <button class="btn-act btn-secondary" style="padding:7px 12px;" onclick="clearAIChat()">Xóa Chat</button>
                <button class="btn-act" style="padding:7px 12px;" onclick="toggleAISettings()">Đổi API Key</button>
            </div>
        </div>

        <div style="display:grid; grid-template-columns: 2fr 1fr; gap:16px; align-items:start;">
            <!-- LEFT: INTERACTIVE CHAT ARENA -->
            <div class="table-card" style="display:flex; flex-direction:column; min-height:560px; padding:14px;">
                <div style="display:flex; gap:6px; overflow-x:auto; padding-bottom:10px; margin-bottom:10px; border-bottom:1px solid var(--card-border);">
                    <button class="ai-chip" onclick="sendQuickPrompt('Kho A có những hàng gì?')">Kho A có gì?</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Trong kho còn những loại cảm biến nào?')">Tìm cảm biến</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Lấy cho tôi 1 bo mạch ESP32')">Lấy ESP32</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Chuyển hàng ESP32-DEV sang kho B')">Chuyển sang Kho B</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Bắt đầu tuần tra kho tự động')">Tuần tra kho</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Robot đang ở đâu và trạng thái thế nào?')">Vị trí Robot?</button>
                </div>

                <div id="tab-ai-messages-list" class="ai-messages-container" style="flex:1; max-height:420px; min-height:360px; overflow-y:auto; padding:12px; background:var(--surface-bg); border:1px solid var(--card-border); border-radius:8px; margin-bottom:12px;">
                    <div class="ai-msg bot">
                        <div class="ai-bubble">
                            <strong>Xin chào!</strong> Tôi là Trợ Lý AI quản lý kho Robot. Bạn có thể hỏi tồn kho A–D, ra lệnh điều xe lấy hàng hoặc bấm nút micro để nói Tiếng Việt.
                        </div>
                        <div class="ai-time">Vừa xong</div>
                    </div>
                </div>

                <div style="display:flex; gap:8px; align-items:center;">
                    <button id="tab-ai-mic-btn" class="ai-btn-icon" onclick="toggleVoiceRecognition()" title="Nói Tiếng Việt" style="width:42px; height:42px; font-size:1.1rem; border-radius:8px; flex-shrink:0;">🎙️</button>
                    <input type="text" id="tab-ai-chat-input" placeholder="Nhập câu hỏi hoặc lệnh điều xe..." onkeydown="handleTabAIChatKey(event)" style="flex:1; padding:10px 12px; background:#ffffff; border:1px solid #cbd5e1; border-radius:8px; color:var(--text-main); font-size:0.88rem; outline:none;">
                    <button class="ai-send-btn" onclick="sendTabUserChatMessage()" style="height:42px; padding:0 16px; border-radius:8px;">Gửi</button>
                </div>
            </div>

            <!-- RIGHT: API KEY & STATUS -->
            <div style="display:flex; flex-direction:column; gap:12px;">
                <div class="table-card" style="margin-bottom:0;">
                    <h3 style="font-size:0.92rem; margin-bottom:6px;">Cấu Hình Gemini API Key</h3>
                    <p style="font-size:0.78rem; color:var(--text-sub); margin-bottom:8px;">Nhập Gemini API key nếu muốn dùng mô hình online:</p>
                    <div style="display:flex; gap:6px;">
                        <input type="text" id="tab-gemini-key-input" placeholder="Dán Gemini API Key..." style="flex:1; padding:8px 10px; background:var(--surface-bg); border:1px solid var(--card-border); border-radius:6px; color:var(--text-main); font-size:0.8rem;">
                        <button class="btn-act" onclick="saveAIGeminiKeyFromTab()" style="padding:8px 12px; font-size:0.8rem;">Lưu</button>
                    </div>
                    <div id="tab-ai-key-status" style="font-size:0.75rem; margin-top:6px; display:none;"></div>
                </div>

                <div class="table-card" style="margin-bottom:0;">
                    <h3 style="font-size:0.92rem; margin-bottom:8px;">Trạng Thái Robot</h3>
                    <div style="font-size:0.82rem; color:var(--text-sub); display:flex; flex-direction:column; gap:5px;">
                        <div>• Vị trí hiện tại: <strong id="tab-ai-cur-node" style="color:var(--text-main);">Điểm D</strong></div>
                        <div>• Tọa độ: <strong id="tab-ai-coords" style="color:var(--text-main);">X = 0.50m, Y = 0.75m</strong></div>
                        <div>• Siêu âm: <strong id="tab-ai-sonar" style="color:#16a34a;">AN TOÀN</strong></div>
                        <div>• Cánh tay: <strong style="color:var(--text-main);">3 Servo PCA9685</strong></div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="/static/js/map_renderer.js"></script>

    <script>
        let mapApp = null;
        let telemetryTimer = null;

        let currentActiveTab = 'tab-warehouses';

        function switchTab(tabId, btnEl = null) {
            currentActiveTab = tabId;
            document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            
            const targetTab = document.getElementById(tabId);
            if (targetTab) targetTab.classList.add('active');

            let btn = btnEl;
            if (!btn && typeof event !== 'undefined' && event && event.target) {
                btn = event.target.closest ? event.target.closest('.tab-btn') : event.target;
            }
            if (!btn) {
                btn = document.querySelector(`.tab-btn[onclick*="${tabId}"]`);
            }
            if (btn && btn.classList) btn.classList.add('active');

            if (tabId === 'tab-warehouses') loadWarehouses();
            if (tabId === 'tab-map') loadMapData();
            if (tabId === 'tab-arm') loadArmTab();
            if (tabId === 'tab-logs') loadLogs();
            if (tabId === 'tab-multiagent') loadMultiAgentStatus();
            if (tabId === 'tab-ai-chat') loadTabAIChat();
            if (tabId === 'tab-ai') {
                startYoloCameraTab();
            } else {
                stopYoloCameraTab();
            }
        }



        let cachedNodes = {};
        let currentGoalNode = "WP_KHO_A";
        let lastWasMoving = false;
        let autoAITimer = null;

        async function loadWarehouses() {
            const res = await fetch('/api/warehouses');
            const data = await res.json();
            const grid = document.getElementById('warehouses-grid');
            grid.innerHTML = '';

            data.data.forEach(wh => {
                grid.innerHTML += `
                    <div class="wh-card" onclick="loadWarehouseDetails('${wh.code}')">
                        <h3>KHO ${wh.code}</h3>
                        <strong>${wh.name}</strong>
                        <p>${wh.description}</p>
                    </div>
                `;
            });
            await loadWaypointsCache();
            loadAllItems();
        }

        async function loadWaypointsCache() {
            try {
                const res = await fetch('/api/map/waypoints');
                const data = await res.json();
                cachedNodes = data.nodes || {};
                updatePickupWpOptions();
            } catch (e) {
                console.error("Lỗi nạp mốc waypoint:", e);
            }
        }

        const MAIN_MAP_STATIONS = [
            { id: 'WP_KHO_A', label: 'Điểm A' },
            { id: 'WP_KHO_B', label: 'Điểm B' },
            { id: 'WP_KHO_C', label: 'Điểm C' },
            { id: 'WP_KHO_D', label: 'Điểm D' }
        ];

        function normalizeMainPoint(nodeId) {
            if (!nodeId) return 'WP_KHO_D';
            const up = String(nodeId).toUpperCase();
            if (up.includes('_A') || up.includes('RACK_A')) return 'WP_KHO_A';
            if (up.includes('_B') || up.includes('RACK_B')) return 'WP_KHO_B';
            if (up.includes('_C') || up.includes('RACK_C')) return 'WP_KHO_C';
            return 'WP_KHO_D';
        }

        function updatePickupWpOptions() {
            const sel = document.getElementById('add-item-wp');
            if (!sel) return;
            const whCode = (document.getElementById('add-item-wh') ? document.getElementById('add-item-wh').value : 'A').toUpperCase();
            sel.innerHTML = '';

            let defaultVal = `WP_KHO_${whCode}`;
            MAIN_MAP_STATIONS.forEach(st => {
                const isSelected = st.id === defaultVal ? 'selected' : '';
                sel.innerHTML += `<option value="${st.id}" ${isSelected}>${st.label}</option>`;
            });
        }

        async function createNewProduct() {
            const name = document.getElementById('add-item-name').value.trim();
            const code = document.getElementById('add-item-code').value.trim();
            const wh = document.getElementById('add-item-wh').value;
            const wp = document.getElementById('add-item-wp').value;
            const qty = parseInt(document.getElementById('add-item-qty').value) || 1;

            if (!name || !code) {
                alert("Vui lòng nhập đầy đủ Tên sản phẩm và Mã sản phẩm!");
                return;
            }

            const res = await fetch('/api/items', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: name,
                    code: code,
                    warehouse_code: wh,
                    pickup_location_id: wp,
                    quantity: qty
                })
            });
            const data = await res.json();
            if (data.status === 'success') {
                alert(`✅ ${data.message}`);
                document.getElementById('add-item-name').value = '';
                document.getElementById('add-item-code').value = '';
                loadAllItems();
            } else {
                alert(`❌ Lỗi: ${data.message}`);
            }
        }

        async function deleteItem(itemId, itemName) {
            if (!confirm(`Bạn có chắc chắn muốn xóa sản phẩm '${itemName}' khỏi kho không?`)) return;
            const res = await fetch(`/api/items/${itemId}`, { method: 'DELETE' });
            const data = await res.json();
            if (data.status === 'success') {
                loadAllItems();
            } else {
                alert("Lỗi khi xóa sản phẩm: " + (data.message || 'Thất bại'));
            }
        }

        async function cleanAllDummyData() {
            if (!confirm(`⚠️ BẠN CÓ CHẮC CHẮN MUỐN DỌN SẠCH TẤT CẢ DỮ LIỆU?\\n\\nThao tác này sẽ xóa toàn bộ sản phẩm và nhiệm vụ ảo để bạn bắt đầu mới từ đầu!`)) return;
            const res = await fetch('/api/database/clean', { method: 'POST' });
            const data = await res.json();
            alert(data.message || "Đã dọn sạch dữ liệu");
            loadWarehouses();
        }

        async function loadWarehouseDetails(code) {
            const res = await fetch(`/api/warehouses/${code}`);
            const data = await res.json();
            document.getElementById('wh-title').innerText = `Hàng Tồn Tại Kho ${code} - ${data.warehouse.name}`;
            
            const itemsRes = await fetch('/api/items');
            const itemsData = await itemsRes.json();
            const filtered = itemsData.items.filter(i => i.warehouse_code === code);
            renderItemsTable(filtered);
        }

        async function loadAllItems() {
            const res = await fetch('/api/items');
            const data = await res.json();
            document.getElementById('wh-title').innerText = 'Danh Sách Hàng Tồn Tại Tất Cả Kho A-D';
            renderItemsTable(data.items);
        }

        function renderItemsTable(items) {
            const tbody = document.getElementById('items-table-body');
            tbody.innerHTML = '';
            if (!items || items.length === 0) {
                tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; color:#94a3b8; padding:24px;">Kho hiện chưa có sản phẩm nào. Hãy dùng form phía trên để thêm sản phẩm thực tế của bạn!</td></tr>`;
                return;
            }
            items.forEach(item => {
                const badgeClass = item.status === 'IN_STOCK' ? 'badge-success' : 'badge-danger';
                tbody.innerHTML += `
                    <tr>
                        <td style="text-align:center;"><input type="checkbox" class="item-chk" value="${item.id}" data-wp="${item.pickup_location_id}" data-name="${item.name}"></td>
                        <td><strong>${item.code}</strong></td>
                        <td>${item.name}</td>
                        <td>${item.rack_name || 'Kệ chính'} (${item.warehouse_code})</td>
                        <td><code style="color:var(--primary-cyan); font-weight:bold;">${item.pickup_location_id}</code></td>
                        <td><strong>${item.quantity}</strong></td>
                        <td><span class="badge ${badgeClass}">${item.status}</span></td>
                        <td>
                            <button class="btn-act" style="background:#0284c7; padding:4px 8px; margin-right:4px;" onclick="dispatchCarToItem('${item.pickup_location_id}', '${item.name}')">🚀 Kêu Xe Lấy</button>
                            <button class="btn-act" style="background:#dc2626; padding:4px 8px;" onclick="deleteItem(${item.id}, '${item.name}')">🗑️ Xóa</button>
                        </td>
                    </tr>
                `;
            });
        }

        function toggleSelectAllItems(checked) {
            document.querySelectorAll('.item-chk').forEach(chk => chk.checked = checked);
        }

        function dispatchCarToItem(goalWp, itemName) {
            switchTab('tab-map');
            setNavMode('single');
            const goalSelect = document.getElementById('select-goal');
            if (goalSelect) {
                goalSelect.value = normalizeMainPoint(goalWp);
            }
            calculateRoute();
        }

        function callMultiStopPickup() {
            const checkedBoxes = Array.from(document.querySelectorAll('.item-chk:checked'));
            if (checkedBoxes.length === 0) {
                alert("Vui lòng tick chọn ít nhất 1 sản phẩm trong bảng để xe đi gom hàng!");
                return;
            }
            const wpList = checkedBoxes.map(chk => normalizeMainPoint(chk.getAttribute('data-wp'))).filter(wp => !!wp);
            
            switchTab('tab-map');
            setNavMode('multi');

            const container = document.getElementById('multi-stations-container');
            container.innerHTML = '';

            const startNode = normalizeMainPoint(document.getElementById('select-start').value || 'WP_KHO_D');
            addMultiStationRow(startNode);

            wpList.forEach(wp => {
                addMultiStationRow(wp);
            });

            // Finish tour by returning to starting point D
            addMultiStationRow('WP_KHO_D');

            calculateMultiRoute();
        }

        // --- MULTI-STATION NAVIGATION HELPERS ---
        let currentNavMode = 'single';

        function setNavMode(mode) {
            currentNavMode = mode;
            const btnSingle = document.getElementById('btn-mode-single');
            const btnMulti = document.getElementById('btn-mode-multi');
            const boxSingle = document.getElementById('mode-single-box');
            const boxMulti = document.getElementById('mode-multi-box');

            if (mode === 'single') {
                btnSingle.classList.add('active');
                btnMulti.classList.remove('active');
                boxSingle.style.display = 'block';
                boxMulti.style.display = 'none';
            } else {
                btnMulti.classList.add('active');
                btnSingle.classList.remove('active');
                boxMulti.style.display = 'block';
                boxSingle.style.display = 'none';

                const container = document.getElementById('multi-stations-container');
                if (container.children.length < 2) {
                    container.innerHTML = '';
                    const startWp = normalizeMainPoint(document.getElementById('select-start').value || 'WP_KHO_D');
                    addMultiStationRow(startWp);
                    addMultiStationRow('WP_KHO_A');
                    addMultiStationRow('WP_KHO_B');
                }
            }
        }

        function addMultiStationRow(defaultVal = null) {
            const container = document.getElementById('multi-stations-container');
            const idx = container.children.length + 1;
            const div = document.createElement('div');
            div.className = 'station-row';
            div.style.cssText = 'display:flex; align-items:center; gap:8px; margin-bottom:6px;';
            
            let optionsHtml = MAIN_MAP_STATIONS.map(st => `<option value="${st.id}">${st.label}</option>`).join('');

            div.innerHTML = `
                <span style="font-size:0.82rem; font-weight:600; color:var(--text-sub); min-width:58px;">Điểm ${idx}:</span>
                <select class="multi-station-select" style="margin:0; flex:1;">${optionsHtml}</select>
            `;
            container.appendChild(div);

            if (defaultVal) {
                div.querySelector('select').value = normalizeMainPoint(defaultVal);
            }
        }

        function removeLastMultiStationRow() {
            const container = document.getElementById('multi-stations-container');
            if (container.children.length > 2) {
                container.removeChild(container.lastChild);
            } else {
                alert("Lộ trình đa trạm cần tối thiểu 2 trạm!");
            }
        }

        async function calculateMultiRoute() {
            const selects = document.querySelectorAll('.multi-station-select');
            const stations = Array.from(selects).map(s => s.value);
            if (stations.length < 2) {
                alert("Vui lòng chọn ít nhất 2 trạm để lập tour!");
                return;
            }

            const res = await fetch('/api/map/multi_route', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ stations: stations })
            });
            const data = await res.json();
            const infoDiv = document.getElementById('route-info');
            const summaryBox = document.getElementById('route-summary-box');
            const stepper = document.getElementById('actions-stepper-list');

            if (data.success) {
                currentRouteActions = data.physical_actions || [];
                currentGoalNode = stations[stations.length - 1];
                if (infoDiv) infoDiv.style.display = 'none';
                if (summaryBox) summaryBox.style.display = 'block';

                const sDist = document.getElementById('stat-dist');
                if (sDist) sDist.innerText = `${data.total_distance_m}m`;
                const sTime = document.getElementById('stat-time');
                if (sTime) sTime.innerText = `${data.estimated_time_s}s`;
                const sTurns = document.getElementById('stat-turns');
                if (sTurns) sTurns.innerText = `${data.turn_count}`;
                const sStraights = document.getElementById('stat-straights');
                if (sStraights) sStraights.innerText = `${data.straight_count}`;

                if (stepper) {
                    stepper.innerHTML = '';
                    currentRouteActions.forEach(act => {
                        let badgeClass = 'badge-drive';
                        let badgeText = '⬆️ Đi Thẳng';

                        if (act.action_type.includes('TURN')) {
                            badgeClass = 'badge-turn';
                            badgeText = act.action_type === 'TURN_RIGHT' ? '↱ Rẽ Phải' : '↰ Rẽ Trái';
                        } else if (act.action_type === 'STATION_DWELL') {
                            badgeClass = 'badge-check';
                            badgeText = '⏸️ Dừng Bốc Hàng (2s)';
                        } else if (act.action_type === 'WAYPOINT_CHECKPOINT') {
                            badgeClass = 'badge-check';
                            badgeText = '📍 Checkpoint';
                        }

                        stepper.innerHTML += `
                            <div class="action-step-card">
                                <div>
                                    <span class="step-badge ${badgeClass}">${badgeText}</span>
                                    <strong style="margin-left:6px;">Bước ${act.step}:</strong> ${act.description}
                                </div>
                                <span style="font-family:monospace; color:var(--primary-cyan); font-weight:bold;">${act.duration_s}s</span>
                            </div>
                        `;
                    });
                }

                if (typeof mapApp !== 'undefined' && mapApp) {
                    mapApp.setActivePath(data.path_coords, data.physical_actions);
                }
            } else {
                if (infoDiv) {
                    infoDiv.style.display = 'block';
                    infoDiv.innerHTML = `<span style="color:#ef4444">❌ Lỗi: ${data.error}</span>`;
                }
                if (summaryBox) summaryBox.style.display = 'none';
                if (typeof mapApp !== 'undefined' && mapApp) {
                    mapApp.setActivePath([]);
                }
            }
        }

        async function loadLogs() {
            const res = await fetch('/api/logs');
            const data = await res.json();
            const tbody = document.getElementById('logs-table-body');
            tbody.innerHTML = '';
            if (!data.logs || data.logs.length === 0) {
                tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:#64748b; padding:18px;">Chưa có lịch sử hoạt động.</td></tr>';
                return;
            }
            data.logs.forEach(log => {
                const whText = (log.warehouse_code && (log.warehouse_code.includes('➔') || log.warehouse_code.length > 2))
                    ? log.warehouse_code
                    : `Kho ${log.warehouse_code}`;
                const qtyVal = Number(log.quantity_changed || 0);
                const qtyHtml = qtyVal === 0
                    ? '<span style="color:#64748b;">—</span>'
                    : `<span style="color:${qtyVal > 0 ? '#16a34a' : '#dc2626'}; font-weight:600;">${qtyVal > 0 ? '+' + qtyVal : qtyVal}</span>`;
                tbody.innerHTML += `
                    <tr>
                        <td>${log.timestamp}</td>
                        <td><strong>${whText}</strong></td>
                        <td>${log.item_code}</td>
                        <td>${log.item_name}</td>
                        <td><span class="badge badge-success">${log.action_type}</span></td>
                        <td>${qtyHtml}</td>
                        <td>${log.note || ''}</td>
                    </tr>
                `;
            });
        }

        // --- MAP 2D & REALTIME TRACKING (4 POINTS A, B, C, D) ---
        async function loadMapData() {
            if (!mapApp) {
                mapApp = new WarehouseMapCanvas('mapCanvas');
                mapApp.setOnStationClick((stationId) => {
                    if (currentNavMode === 'single') {
                        const goalSel = document.getElementById('select-goal');
                        const startSel = document.getElementById('select-start');
                        if (goalSel && startSel) {
                            if (startSel.value === stationId) return;
                            goalSel.value = stationId;
                            calculateRoute();
                        }
                    } else {
                        addMultiStationRow(stationId);
                    }
                });
            }

            const res = await fetch('/api/map/waypoints');
            const data = await res.json();
            cachedNodes = data.nodes || {};
            mapApp.setGraphData(data.nodes, data.edges);

            const startSelect = document.getElementById('select-start');
            const goalSelect = document.getElementById('select-goal');
            const blockSelect = document.getElementById('select-block-node');

            const currentStartVal = startSelect.value;
            const currentGoalVal = goalSelect.value;

            const optionsHtml = MAIN_MAP_STATIONS.map(st => `<option value="${st.id}">${st.label}</option>`).join('');
            startSelect.innerHTML = optionsHtml;
            goalSelect.innerHTML = optionsHtml;
            blockSelect.innerHTML = optionsHtml;

            startSelect.value = currentStartVal ? normalizeMainPoint(currentStartVal) : "WP_KHO_D";
            goalSelect.value = currentGoalVal ? normalizeMainPoint(currentGoalVal) : "WP_KHO_A";

            updatePickupWpOptions();
            loadKinematicsConfig();
            startTelemetryPolling();
        }

        let currentRouteActions = [];
        let isPollingTelemetry = false;
        let isUserInspectingRoute = false;

        async function pollTelemetryOnce() {
            if (isPollingTelemetry) return;
            isPollingTelemetry = true;

            let nextPollMs = 550;
            try {
                const res = await fetch('/api/missions/active');
                if (res.ok) {
                    const data = await res.json();
                    if (data.status === 'success') {
                        const telem = data.data.telemetry;
                        const activeMission = data.data.active_mission;
                        const safety = data.data.safety;
                        const kin = data.data.kinematics;

                        if ((kin && kin.is_moving) || (telem && (telem.status === 'NAVIGATING' || telem.status === 'PATROLLING'))) {
                            nextPollMs = 180;
                        }

                        if (mapApp) {
                            mapApp.setRobotPosition(telem.x, telem.y, telem.heading_angle || 0);
                            const liveRoute = (activeMission && activeMission.route_data && activeMission.route_data.length >= 2)
                                ? activeMission.route_data
                                : ((telem && telem.active_route_coords && telem.active_route_coords.length >= 2) ? telem.active_route_coords : null);
                            const isRobotActive = (kin && kin.is_moving) || (telem && (telem.status === 'NAVIGATING' || telem.status === 'PATROLLING'));
                            if (liveRoute && (isRobotActive || !isUserInspectingRoute)) {
                                mapApp.setActivePath(liveRoute);
                            }
                        }

                        // Auto-update Start Point dropdown when vehicle reaches destination
                        if (lastWasMoving && !kin.is_moving) {
                            const arrivedNode = telem.current_node_id || currentGoalNode;
                            if (arrivedNode && document.getElementById('select-start')) {
                                document.getElementById('select-start').value = normalizeMainPoint(arrivedNode);
                                console.log("[AUTO-NAV] Xe đã đến đích, tự động cập nhật Điểm Xuất Phát:", arrivedNode);
                            }
                        }
                        lastWasMoving = kin.is_moving;

                        // Update Live Hardware Cockpit on Map Tab
                        const elDist = document.getElementById('hud-distance-val');
                        const elState = document.getElementById('hud-sensor-state');
                        const elQr = document.getElementById('hud-cam-qr');
                        const elCarAct = document.getElementById('hud-car-action');

                        if (elDist && safety) {
                            elDist.innerText = safety.distance_cm;
                            if (safety.safety_state === 'EMERGENCY_SAFE_STOP') {
                                elDist.style.color = '#ef4444';
                                if (elState) {
                                    elState.className = 'badge badge-danger';
                                    elState.innerText = '🛑 VẬT CẢN DỪNG XE';
                                }
                            } else if (safety.safety_state === 'OBSTACLE_WARNING') {
                                elDist.style.color = '#f59e0b';
                                if (elState) {
                                    elState.className = 'badge';
                                    elState.style.background = 'rgba(245, 158, 11, 0.2)';
                                    elState.style.color = '#f59e0b';
                                    elState.innerText = '⚠️ CẢNH BÁO';
                                }
                            } else {
                                elDist.style.color = '#2563eb';
                                if (elState) {
                                    elState.className = 'badge badge-success';
                                    elState.innerText = '✅ AN TOÀN';
                                }
                            }
                        }

                        if (elQr && safety) {
                            elQr.innerHTML = `🔍 Landmark gần nhất: <strong>${safety.last_landmark || 'Đang quét...'}</strong>`;
                        }

                        if (elCarAct && kin) {
                            elCarAct.innerText = kin.is_moving ? `${kin.current_action}` : 'Đang dừng';
                            elCarAct.style.color = kin.is_moving ? '#2563eb' : '#16a34a';
                        }
                    }
                }
            } catch (e) {
                // Ignore transient network errors
            } finally {
                isPollingTelemetry = false;
                telemetryTimer = setTimeout(pollTelemetryOnce, nextPollMs);
            }
        }

        function startTelemetryPolling() {
            if (telemetryTimer) clearTimeout(telemetryTimer);
            telemetryTimer = setTimeout(pollTelemetryOnce, 150);
        }

        async function calculateRoute() {
            isUserInspectingRoute = true;
            const start = document.getElementById('select-start').value;
            const goal = document.getElementById('select-goal').value;
            currentGoalNode = goal;

            const res = await fetch(`/api/map/route?start=${start}&goal=${goal}`);
            const data = await res.json();
            const infoDiv = document.getElementById('route-info');
            const summaryBox = document.getElementById('route-summary-box');
            const stepper = document.getElementById('actions-stepper-list');

            if (data.success) {
                currentRouteActions = data.physical_actions || [];
                if (infoDiv) infoDiv.style.display = 'none';
                if (summaryBox) summaryBox.style.display = 'block';

                const sDist = document.getElementById('stat-dist');
                if (sDist) sDist.innerText = `${data.total_distance_m}m`;
                const sTime = document.getElementById('stat-time');
                if (sTime) sTime.innerText = `${data.estimated_time_s}s`;
                const sTurns = document.getElementById('stat-turns');
                if (sTurns) sTurns.innerText = `${data.turn_count}`;
                const sStraights = document.getElementById('stat-straights');
                if (sStraights) sStraights.innerText = `${data.straight_count}`;

                if (stepper) {
                    stepper.innerHTML = '';
                    currentRouteActions.forEach(act => {
                        let badgeClass = 'badge-drive';
                        let badgeText = '⬆️ Đi Thẳng';

                        if (act.action_type.includes('TURN')) {
                            badgeClass = 'badge-turn';
                            badgeText = act.action_type === 'TURN_RIGHT' ? '↱ Rẽ Phải' : '↰ Rẽ Trái';
                        } else if (act.action_type === 'WAYPOINT_CHECKPOINT') {
                            badgeClass = 'badge-check';
                            badgeText = '📍 Checkpoint';
                        }

                        stepper.innerHTML += `
                            <div class="action-step-card">
                                <div>
                                    <span class="step-badge ${badgeClass}">${badgeText}</span>
                                    <strong style="margin-left:6px;">Bước ${act.step}:</strong> ${act.description}
                                </div>
                                <span style="font-family:monospace; color:var(--primary-cyan); font-weight:bold;">${act.duration_s}s</span>
                            </div>
                        `;
                    });
                }

                if (typeof mapApp !== 'undefined' && mapApp) {
                    mapApp.setActivePath(data.path_coords, data.physical_actions);
                }
            } else {
                if (infoDiv) {
                    infoDiv.style.display = 'block';
                    infoDiv.innerHTML = `<span style="color:#ef4444">❌ Lỗi: ${data.error}</span>`;
                }
                if (summaryBox) summaryBox.style.display = 'none';
                if (typeof mapApp !== 'undefined' && mapApp) {
                    mapApp.setActivePath([]);
                }
            }
        }

        async function executeRealHardwareRoute() {
            isUserInspectingRoute = false;
            if (currentNavMode === 'multi') {
                await calculateMultiRoute();
            } else if (!currentRouteActions || currentRouteActions.length === 0) {
                await calculateRoute();
            }
            if (!currentRouteActions || currentRouteActions.length === 0) {
                const hudAction = document.getElementById('hud-car-action');
                if (hudAction) {
                    hudAction.innerText = "Điểm xuất phát trùng điểm đến";
                    hudAction.style.color = "#d97706";
                }
                return;
            }

            // Chạy ngay lập tức, không dùng popup confirm/alert gây phiền toái
            const hudAction = document.getElementById('hud-car-action');
            if (hudAction) {
                hudAction.innerText = "Đang chạy lộ trình...";
                hudAction.style.color = "#2563eb";
            }

            // Tự động cập nhật điểm xuất phát bằng điểm đích đến cho lượt chạy kế tiếp
            if (currentGoalNode && document.getElementById('select-start')) {
                document.getElementById('select-start').value = currentGoalNode;
            }

            const res = await fetch('/api/kinematics/execute_route', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ actions: currentRouteActions })
            });
            const data = await res.json();
            if (!data.success) {
                console.error("Lỗi chạy xe:", data.error || data.message);
                if (hudAction) {
                    hudAction.innerText = "❌ Lỗi: " + (data.error || data.message);
                    hudAction.style.color = "#ef4444";
                }
            }
        }

        async function emergencyBrake() {
            const hudAction = document.getElementById('hud-car-action');
            if (hudAction) {
                hudAction.innerText = "🛑 ĐÃ KÍCH HOẠT DỪNG KHẨN CẤP!";
                hudAction.style.color = "#ef4444";
            }
            await fetch('/api/kinematics/emergency_stop', { method: 'POST' });
        }

        // --- CONTINUOUS CAMERA STREAM & AUTO AI HELPERS ---
        function toggleAutoAI(enabled) {
            const liveBox = document.getElementById('hud-ai-live-box');
            if (enabled) {
                if (liveBox) {
                    liveBox.style.display = 'block';
                    liveBox.innerText = '🤖 AI: Đã bật chế độ tự động gửi ảnh mỗi 3 giây...';
                }
                if (autoAITimer) clearInterval(autoAITimer);
                autoAITimer = setInterval(runAutoAICheck, 3000);
                runAutoAICheck();
            } else {
                if (autoAITimer) {
                    clearInterval(autoAITimer);
                    autoAITimer = null;
                }
                if (liveBox) {
                    liveBox.style.display = 'none';
                }
            }
        }

        async function runAutoAICheck() {
            try {
                const liveBox = document.getElementById('hud-ai-live-box');
                if (liveBox) liveBox.innerText = '⏳ AI: Đang gửi khung hình camera phân tích...';
                const res = await fetch('/api/ai/analyze_current_frame', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt: 'Nhận diện sản phẩm, mã QR và chướng ngại vật trên đường đi' })
                });
                const data = await res.json();
                if (liveBox) {
                    liveBox.innerText = '🤖 AI: ' + (data.response || 'Đã kiểm tra an toàn.');
                }
            } catch (e) {
                // Ignore transient network errors
            }
        }

        function manualSnapshot() {
            window.open('/api/camera/frame?' + Date.now(), '_blank');
        }

        // --- KINEMATICS CALIBRATION HELPERS ---
        async function loadKinematicsConfig() {
            const res = await fetch('/api/kinematics/config');
            const data = await res.json();
            if (data.status === 'success') {
                const cfg = data.config;
                document.getElementById('cal-speed').value = cfg.linear_speed_mps;
                document.getElementById('cal-turn').value = cfg.turn_90_duration_s;
                document.getElementById('cal-pwm').value = cfg.drive_pwm;
                updateCalibLabels();
            }
        }

        function updateCalibLabels() {
            const speed = document.getElementById('cal-speed').value;
            const turn = document.getElementById('cal-turn').value;
            const pwm = document.getElementById('cal-pwm').value;

            document.getElementById('lbl-cal-speed').innerText = `${parseFloat(speed).toFixed(2)} m/s`;
            document.getElementById('lbl-cal-turn').innerText = `${parseFloat(turn).toFixed(2)} giây`;
            document.getElementById('lbl-cal-pwm').innerText = `${pwm}%`;
        }

        async function saveCalibrationSettings() {
            const speed = parseFloat(document.getElementById('cal-speed').value);
            const turn = parseFloat(document.getElementById('cal-turn').value);
            const pwm = parseInt(document.getElementById('cal-pwm').value);

            const res = await fetch('/api/kinematics/calibrate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    linear_speed_mps: speed,
                    turn_90_duration_s: turn,
                    drive_pwm: pwm,
                    turn_pwm: pwm
                })
            });
            const data = await res.json();
            if (data.status === 'success') {
                alert("💾 Đã lưu thành công thông số hiệu chuẩn bánh xe và vận tốc!");
                calculateRoute();
            }
        }

        async function testPhysicalMove(moveType, direction = 'RIGHT') {
            const hudAction = document.getElementById('hud-car-action');
            if (hudAction) {
                hudAction.innerText = moveType === 'straight_1m' 
                    ? "📏 Đang chạy test thẳng đúng 1.0m..." 
                    : `📐 Đang chạy test quay 90° ${direction === 'RIGHT' ? 'Phải' : 'Trái'}...`;
                hudAction.style.color = "#2563eb";
            }

            const res = await fetch('/api/kinematics/test_move', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ type: moveType, direction: direction })
            });
            const data = await res.json();
            if (data.success) {
                if (hudAction) {
                    hudAction.innerText = `✅ ${data.message} (${data.duration_s}s)`;
                    hudAction.style.color = "#22c55e";
                }
            } else {
                if (hudAction) {
                    hudAction.innerText = `❌ Lỗi: ${data.error}`;
                    hudAction.style.color = "#ef4444";
                }
            }
        }

        async function toggleBlockNode() {
            const nodeId = document.getElementById('select-block-node').value;
            const res = await fetch('/api/map/block', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ node_id: nodeId })
            });
            const data = await res.json();
            alert(data.message);
            mapApp.toggleBlockNode(nodeId);
            calculateRoute();
        }

        // --- MISSION PLANNER TAB ---
        async function loadMissionsTab() {
            const itemsRes = await fetch('/api/items');
            const itemsData = await itemsRes.json();
            const selectItem = document.getElementById('select-mission-item');
            selectItem.innerHTML = '';
            itemsData.items.forEach(item => {
                selectItem.innerHTML += `<option value="${item.id}" data-wh="${item.warehouse_code}" data-wp="${item.pickup_location_id}">${item.name} (${item.code} - Kho ${item.warehouse_code})</option>`;
            });

            updateActiveMissionUI();
            loadMissionsList();
        }

        async function createMission() {
            const selectItem = document.getElementById('select-mission-item');
            const selectedOpt = selectItem.options[selectItem.selectedIndex];
            const itemId = selectItem.value;
            const whCode = selectedOpt.getAttribute('data-wh');
            const goalWp = selectedOpt.getAttribute('data-wp');

            const res = await fetch('/api/missions', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ item_id: itemId, warehouse_code: whCode, goal_wp: goalWp })
            });
            const data = await res.json();
            if (data.status === 'success') {
                alert(`🚀 Đã khởi tạo thành công Nhiệm vụ ${data.data.mission_code}!`);
                updateActiveMissionUI();
                loadMissionsList();
            } else {
                alert(`❌ Lỗi: ${data.message}`);
            }
        }

        async function updateActiveMissionUI() {
            const res = await fetch('/api/missions/active');
            const data = await res.json();
            const box = document.getElementById('active-mission-box');
            const btnCancel = document.getElementById('btn-cancel-mission');

            if (data.status === 'success' && data.data.active_mission) {
                const m = data.data.active_mission;
                const telem = data.data.telemetry;
                box.innerHTML = `
                    <strong style="color:var(--primary-cyan);">📌 CHỦ THỂ NHIỆM VỤ: ${m.mission_code}</strong><br>
                    - Trạng thái: <span class="badge badge-success">${m.status}</span><br>
                    - Sản phẩm: <strong>${m.item_name} (${m.item_code})</strong><br>
                    - Điểm đến: <code>${m.goal_waypoint}</code><br>
                    - Phân Tích Molmo 2 AI: <span style="color:#22c55e;">${telem.ai_verification || 'Chưa thực hiện'}</span><br>
                    - Góc Cánh Tay Servo: Base:${telem.arm_angles.base}° Shoulder:${telem.arm_angles.shoulder}° Elbow:${telem.arm_angles.elbow}° Gripper:${telem.arm_angles.gripper}°<br>
                    - Tiến trình Robot: <strong>${telem.progress_percent}%</strong> (Nút hiện tại: ${telem.current_node_id})
                `;
                btnCancel.style.display = 'block';
            } else {
                box.innerHTML = 'Không có nhiệm vụ nào đang thực thi.';
                btnCancel.style.display = 'none';
            }
        }

        async function cancelActiveMission() {
            const res = await fetch('/api/missions/cancel', { method: 'POST' });
            const data = await res.json();
            alert(data.message || data.error);
            updateActiveMissionUI();
            loadMissionsList();
        }

        async function loadMissionsList() {
            const res = await fetch('/api/missions');
            const data = await res.json();
            const tbody = document.getElementById('missions-table-body');
            tbody.innerHTML = '';
            data.missions.forEach(m => {
                tbody.innerHTML += `
                    <tr>
                        <td><strong>${m.mission_code}</strong></td>
                        <td>Kho ${m.warehouse_code}</td>
                        <td>${m.item_name} (${m.item_code})</td>
                        <td>${m.start_waypoint} ➔ ${m.goal_waypoint}</td>
                        <td><span class="badge ${m.status === 'COMPLETED' ? 'badge-success' : 'badge-danger'}">${m.status}</span></td>
                        <td>${m.created_at}</td>
                    </tr>
                `;
            });
        }

        // --- CAMERA AI (YOLOV8 LIVE OBJECT DETECTION) ---
        let yoloLiveActive = true;
        let yoloPollTimer = null;

        function startYoloCameraTab() {
            const img = document.getElementById('cam-feed');
            if (yoloLiveActive) {
                if (img) img.src = '/api/camera/ai_stream?' + Date.now();
                fetch('/api/ai/detect', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ live: true, scan_now: true })
                }).then(r => r.json()).then(renderYoloDetections).catch(() => {});
                if (yoloPollTimer) clearInterval(yoloPollTimer);
                yoloPollTimer = setInterval(pollYoloDetections, 700);
            } else {
                scanObjectsNow();
            }
        }

        function stopYoloCameraTab() {
            if (yoloPollTimer) {
                clearInterval(yoloPollTimer);
                yoloPollTimer = null;
            }
            const img = document.getElementById('cam-feed');
            if (img) img.src = '';
            fetch('/api/ai/detect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ live: false, scan_now: false })
            }).catch(() => {});
        }

        function toggleYoloLive() {
            yoloLiveActive = !yoloLiveActive;
            const btn = document.getElementById('btn-yolo-live');
            const img = document.getElementById('cam-feed');
            if (yoloLiveActive) {
                if (btn) { btn.innerText = 'Đang Quét Live'; btn.className = 'btn-act btn-success'; }
                if (img) img.src = '/api/camera/ai_stream?' + Date.now();
                fetch('/api/ai/detect', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ live: true, scan_now: false })
                }).catch(() => {});
                if (yoloPollTimer) clearInterval(yoloPollTimer);
                yoloPollTimer = setInterval(pollYoloDetections, 700);
            } else {
                if (btn) { btn.innerText = 'Bật Quét Live'; btn.className = 'btn-act btn-secondary'; }
                if (yoloPollTimer) { clearInterval(yoloPollTimer); yoloPollTimer = null; }
                if (img) img.src = '/api/camera/ai_frame?' + Date.now();
                fetch('/api/ai/detect', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ live: false, scan_now: false })
                }).catch(() => {});
            }
        }

        function updateYoloConf(val) {
            const lbl = document.getElementById('yolo-conf-val');
            if (lbl) lbl.innerText = `${val}%`;
            fetch('/api/ai/detect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ conf: parseInt(val) / 100.0, scan_now: !yoloLiveActive })
            }).then(r => r.json()).then(renderYoloDetections).catch(() => {});
        }

        async function pollYoloDetections() {
            if (currentActiveTab !== 'tab-ai') return;
            try {
                const res = await fetch('/api/ai/detect');
                const data = await res.json();
                renderYoloDetections(data);
            } catch (e) {}
        }

        async function scanObjectsNow() {
            const confEl = document.getElementById('yolo-conf-slider');
            const conf = confEl ? parseInt(confEl.value) / 100.0 : 0.35;
            const box = document.getElementById('ai-response-box');
            if (box) box.innerText = 'Đang quét vật thể...';
            try {
                const res = await fetch('/api/ai/detect', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ conf: conf, scan_now: true })
                });
                const data = await res.json();
                renderYoloDetections(data);
                if (!yoloLiveActive) {
                    const img = document.getElementById('cam-feed');
                    if (img) img.src = '/api/camera/ai_frame?' + Date.now();
                }
            } catch (e) {
                if (box) box.innerText = 'Lỗi kết nối khi quét vật thể.';
            }
        }

        function renderYoloDetections(data) {
            if (!data) return;
            const modelBadge = document.getElementById('yolo-model-badge');
            const fpsBadge = document.getElementById('yolo-fps-badge');
            const countBadge = document.getElementById('yolo-count-badge');
            const listEl = document.getElementById('yolo-objects-list');
            const box = document.getElementById('ai-response-box');

            if (modelBadge && data.backend) modelBadge.innerText = data.backend;
            if (fpsBadge && typeof data.inference_ms !== 'undefined') {
                fpsBadge.innerText = data.inference_ms > 0 ? `${data.inference_ms} ms / khung` : 'Sẵn sàng';
            }

            const dets = data.detections || [];
            if (countBadge) countBadge.innerText = `${dets.length} vật thể`;

            if (listEl) {
                if (data.init_error && !dets.length && data.backend === 'OFFLINE') {
                    listEl.innerHTML = `<div style="color:#dc2626; font-size:0.84rem; padding:12px;">${data.init_error}</div>`;
                } else if (dets.length === 0) {
                    listEl.innerHTML = `<div style="color:#64748b; font-size:0.84rem; text-align:center; padding:24px 0;">Chưa phát hiện vật thể nào trong khung hình.</div>`;
                } else {
                    listEl.innerHTML = dets.map(d => {
                        const pct = Math.round((d.confidence || 0) * 100);
                        return `
                            <div style="display:flex; justify-content:space-between; align-items:center; background:#ffffff; border:1px solid #e2e8f0; border-radius:7px; padding:8px 10px; margin-bottom:6px;">
                                <div>
                                    <strong style="color:#0f172a; font-size:0.9rem;">${d.label_vi}</strong>
                                    <span style="color:#64748b; font-size:0.76rem; margin-left:6px;">${d.label}</span>
                                </div>
                                <span class="badge badge-success">${pct}%</span>
                            </div>
                        `;
                    }).join('');
                }
            }

            if (box) {
                let txt = data.summary || 'Đang chờ quét...';
                if (data.detected_qr) txt += `\nMã QR: ${data.detected_qr}`;
                box.innerText = txt;
            }
        }

        function refreshCameraFrame() { scanObjectsNow(); }
        function analyzeCurrentFrame() { scanObjectsNow(); }

        // --- PHASE 6: ROBOTIC ARM TAB & HOLD-TO-MOVE PER-SERVO CONTROLLER ---
        let armHoldTimers = {};      // servo_name -> setInterval ID
        let armActiveDirs = {};      // servo_name -> -1 | 1 | 0
        let armStatusPollTimer = null;

        function syncArmSpeedSlider(val) {
            const slider = document.getElementById('arm-speed-slider');
            const lbl = document.getElementById('arm-speed-val');
            if (slider) slider.value = val;
            if (lbl) lbl.innerText = `${val}° / giây`;
        }

        function getArmJogSpeed() {
            const slider = document.getElementById('arm-speed-slider');
            return slider ? parseInt(slider.value) || 45 : 45;
        }

        function applyArmAnglesToUI(angles, activeJogs = {}) {
            if (!angles) return;
            ['base', 'shoulder', 'elbow', 'gripper'].forEach(name => {
                if (typeof angles[name] === 'undefined') return;
                const ang = angles[name];
                const elVal = document.getElementById(`val-${name}`);
                if (elVal) elVal.innerText = `${ang}°`;
                const elCockpitVal = document.getElementById(`cockpit-val-${name}`);
                if (elCockpitVal) elCockpitVal.innerText = `${ang}°`;
                const elSlider = document.getElementById(`slider-servo-${name}`);
                if (elSlider && !armActiveDirs[name]) elSlider.value = ang;

                const dir = armActiveDirs[name] || activeJogs[name] || 0;
                const elState = document.getElementById(`state-servo-${name}`);
                const elCard = document.getElementById(`card-servo-${name}`);
                if (elState) {
                    if (dir < 0) {
                        elState.innerText = '◀ ĐANG CHẠY (-)';
                        elState.style.background = 'rgba(236, 72, 153, 0.25)';
                        elState.style.color = '#f472b6';
                    } else if (dir > 0) {
                        elState.innerText = 'ĐANG CHẠY (+) ▶';
                        elState.style.background = 'rgba(56, 189, 248, 0.25)';
                        elState.style.color = '#38bdf8';
                    } else {
                        elState.innerText = 'DỪNG';
                        elState.style.background = '#1e293b';
                        elState.style.color = '#94a3b8';
                    }
                }
                if (elCard) {
                    if (dir !== 0) elCard.classList.add('moving');
                    else elCard.classList.remove('moving');
                }
            });

            const cockpitHud = document.getElementById('cockpit-arm-hud');
            if (cockpitHud) {
                cockpitHud.innerText = `${angles.elbow ?? 0}° | ${angles.shoulder ?? 0}° | ${angles.gripper ?? 0}°`;
            }

            const anyMoving = Object.values(armActiveDirs).some(d => d && d !== 0);
            const badge = document.getElementById('arm-active-badge');
            if (badge) {
                if (anyMoving) {
                    badge.className = 'badge badge-danger';
                    badge.style.background = 'rgba(236, 72, 153, 0.25)';
                    badge.style.color = '#f472b6';
                    badge.innerText = '🦾 ĐANG CHẠY CÁNH TAY (GIỮ NÚT)';
                } else {
                    badge.className = 'badge badge-success';
                    badge.style.background = '';
                    badge.style.color = '';
                    badge.innerText = '🛑 3 KHỚP ĐANG GIỮ YÊN';
                }
            }
        }

        function updateGripperClampBadge(isHolding) {
            const b = document.getElementById('badge-gripper-clamp');
            if (!b) return;
            if (isHolding) {
                b.style.background = 'rgba(245, 158, 11, 0.25)';
                b.style.color = '#fbbf24';
                b.innerText = '✊ ĐANG GIỮ LỰC KẸP LIÊN TỤC';
            } else {
                b.style.background = '#1e293b';
                b.style.color = '#94a3b8';
                b.innerText = 'ĐANG MỞ / CHỜ';
            }
        }

        async function loadArmTab() {
            try {
                const res = await fetch('/api/arm/status');
                const data = await res.json();
                const arm = data.data;
                applyArmAnglesToUI(arm.angles, arm.active_jogs || {});
                updateGripperClampBadge(!!arm.gripper_clamp_holding);
                if (arm.config) applyArmConfigToUI(arm.config);
                const hwEl = document.getElementById('arm-hardware-status');
                if (hwEl) {
                    if (arm.pca9685_available) {
                        const anyOn = arm.motors_active && Object.values(arm.motors_active).some(Boolean);
                        hwEl.style.color = '#22c55e';
                        hwEl.innerText = `✅ ONLINE — PCA9685 (${arm.i2c_address || '0x40'}) qua ${arm.backend || 'I2C'} | Lực giữ: ${anyOn ? 'ĐANG BẬT' : 'CHỜ AN TOÀN 0°'} | Kẹp CH2: ${arm.gripper_clamp_holding ? '✊ GIỮ LỰC LIÊN TỤC' : 'MỞ'}`;
                    } else {
                        hwEl.style.color = '#f59e0b';
                        hwEl.innerText = `⚠️ SIMULATION (Chưa nhận PCA9685 ${arm.i2c_address || '0x40'}) — ${arm.init_error || 'Kiểm tra bật I2C & dây SDA/SCL'}`;
                    }
                }
            } catch (e) {
                console.error("Arm status error:", e);
            }
        }

        async function sendArmJogCommand(servoName, dir) {
            try {
                const speed = getArmJogSpeed();
                const res = await fetch(`/api/arm/jog?servo=${servoName}&dir=${dir}&speed=${speed}`);
                const data = await res.json();
                if (data && data.angles) {
                    applyArmAnglesToUI(data.angles);
                    if (typeof data.clamp_holding !== 'undefined') updateGripperClampBadge(data.clamp_holding);
                    const slider = document.getElementById(`slider-servo-${servoName}`);
                    if (slider && typeof data.angles[servoName] !== 'undefined') {
                        slider.value = data.angles[servoName];
                    }
                }
            } catch (err) {
                console.error("Arm jog error:", err);
            }
        }

        // Chặn xung đột khớp (CH0 <-> CH1): khi điều khiển 1 khớp thì lập tức dừng toàn bộ khớp khác
        function stopOtherArmJogs(exceptServo) {
            ['elbow', 'shoulder', 'gripper'].forEach(other => {
                if (other === exceptServo) return;
                if (armHoldTimers[other]) {
                    clearInterval(armHoldTimers[other]);
                    armHoldTimers[other] = null;
                }
                if (armActiveDirs[other]) {
                    armActiveDirs[other] = 0;
                    document.querySelectorAll(`.btn-arm-hold[data-servo="${other}"]`).forEach(b => b.classList.remove('active'));
                }
            });
        }

        // BẮT ĐẦU CHẠY 1 CÁNH TAY KHI NHẤN & GIỮ NÚT (ĐỘC LẬP — CHỐNG XUNG ĐỘT CH0/CH2)
        function startArmJog(servoName, dir, btnEl = null) {
            dir = parseInt(dir) || 0;
            if (!servoName || dir === 0) {
                stopArmJog(servoName);
                return;
            }
            if (armActiveDirs[servoName] === dir && armHoldTimers[servoName]) {
                return;
            }

            // Dừng cứng mọi khớp khác (CH0 chạy -> CH2 đứng yên tuyệt đối và ngược lại)
            stopOtherArmJogs(servoName);

            // Nếu đang chạy chiều ngược lại trên cùng servo thì xóa timer cũ
            if (armHoldTimers[servoName]) {
                clearInterval(armHoldTimers[servoName]);
                armHoldTimers[servoName] = null;
            }

            armActiveDirs[servoName] = dir;
            document.querySelectorAll(`.btn-arm-hold[data-servo="${servoName}"][data-dir="${dir}"]`).forEach(b => b.classList.add('active'));
            if (navigator.vibrate) navigator.vibrate(20);

            sendArmJogCommand(servoName, dir);

            // Gửi xung giữ liên tục mỗi 90ms (nhả nút ra sẽ ngừng ngay lập tức)
            armHoldTimers[servoName] = setInterval(() => {
                if (armActiveDirs[servoName] === dir) {
                    sendArmJogCommand(servoName, dir);
                } else {
                    clearInterval(armHoldTimers[servoName]);
                    armHoldTimers[servoName] = null;
                }
            }, 90);
        }

        // DỪNG NGAY LẬP TỨC CÁNH TAY ĐÓ KHI BUÔNG NÚT / NHẢ PHÍM
        function stopArmJog(servoName) {
            if (!servoName) return;
            if (armHoldTimers[servoName]) {
                clearInterval(armHoldTimers[servoName]);
                armHoldTimers[servoName] = null;
            }
            const wasActive = !!armActiveDirs[servoName];
            armActiveDirs[servoName] = 0;
            document.querySelectorAll(`.btn-arm-hold[data-servo="${servoName}"]`).forEach(b => b.classList.remove('active'));
            if (wasActive) {
                sendArmJogCommand(servoName, 0);
            }
        }

        async function stopAllArmServos() {
            ['elbow', 'shoulder', 'gripper'].forEach(name => {
                if (armHoldTimers[name]) {
                    clearInterval(armHoldTimers[name]);
                    armHoldTimers[name] = null;
                }
                armActiveDirs[name] = 0;
            });
            document.querySelectorAll('.btn-arm-hold').forEach(b => b.classList.remove('active'));
            const res = await fetch('/api/arm/stop', { method: 'POST' });
            const data = await res.json();
            if (data && data.angles) applyArmAnglesToUI(data.angles);
        }

        async function resetArmHome() {
            await stopAllArmServos();
            const res = await fetch('/api/arm/home', { method: 'POST' });
            const data = await res.json();
            if (data && data.angles) applyArmAnglesToUI(data.angles);
            updateGripperClampBadge(false);
        }

        function applyArmConfigToUI(cfg) {
            ['elbow', 'shoulder', 'gripper'].forEach(name => {
                const c = cfg[name];
                if (!c) return;
                const elPort = document.getElementById(`cfg-port-${name}`);
                const elMinD = document.getElementById(`cfg-min-deg-${name}`);
                const elMaxD = document.getElementById(`cfg-max-deg-${name}`);
                const elMinT = document.getElementById(`cfg-min-toff-${name}`);
                const elMaxT = document.getElementById(`cfg-max-toff-${name}`);
                const elRev = document.getElementById(`cfg-rev-${name}`);
                const slider = document.getElementById(`slider-servo-${name}`);
                if (elPort) elPort.value = c.port;
                if (elMinD) elMinD.value = c.min_deg;
                if (elMaxD) elMaxD.value = c.max_deg;
                if (elMinT) elMinT.value = c.min;
                if (elMaxT) elMaxT.value = c.max;
                if (elRev) elRev.checked = !!c.reverse;
                if (name === 'gripper') {
                    const elHold = document.getElementById('cfg-hold-gripper');
                    if (elHold && typeof c.grip_hold_ticks !== 'undefined') elHold.value = c.grip_hold_ticks;
                    const btn360 = document.getElementById('btn-gripper-mode360');
                    if (btn360) {
                        btn360.dataset.is360 = c.continuous_360 ? '1' : '0';
                        btn360.innerText = c.continuous_360 ? '⚙️ Loại: 360°' : '⚙️ Loại: 180°';
                        btn360.style.background = c.continuous_360 ? '#0284c7' : '#334155';
                    }
                }
                if (slider) {
                    slider.min = c.min_deg;
                    slider.max = c.max_deg;
                }
            });
        }

        async function saveArmCalibration() {
            const payload = {};
            ['elbow', 'shoulder', 'gripper'].forEach(name => {
                payload[name] = {
                    port: parseInt(document.getElementById(`cfg-port-${name}`)?.value || 0),
                    min_deg: parseInt(document.getElementById(`cfg-min-deg-${name}`)?.value || 0),
                    max_deg: parseInt(document.getElementById(`cfg-max-deg-${name}`)?.value || 180),
                    min: parseInt(document.getElementById(`cfg-min-toff-${name}`)?.value || 102),
                    max: parseInt(document.getElementById(`cfg-max-toff-${name}`)?.value || 512),
                    reverse: !!document.getElementById(`cfg-rev-${name}`)?.checked
                };
                if (name === 'gripper') {
                    payload[name].grip_hold_ticks = parseInt(document.getElementById('cfg-hold-gripper')?.value || 8);
                }
            });
            const res = await fetch('/api/arm/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            if (data.status === 'success') {
                if (data.all_config) applyArmConfigToUI(data.all_config);
                alert('✅ Đã lưu cấu hình 3 khớp & lực giữ kẹp vào robot/arm_calibration.json!');
                loadArmTab();
            } else {
                alert('❌ Lỗi lưu cấu hình: ' + (data.message || 'Unknown'));
            }
        }

        async function setArmActive(active, servoName = null, keepGripperClamp = false) {
            await stopAllArmServos();
            const res = await fetch('/api/arm/active', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ active: !!active, servo: servoName, keep_gripper_clamp: !!keepGripperClamp })
            });
            await res.json();
            loadArmTab();
        }

        async function engageGripperHold() {
            stopOtherArmJogs('gripper');
            const res = await fetch('/api/arm/gripper_hold', { method: 'POST' });
            const data = await res.json();
            if (data && data.data) {
                applyArmAnglesToUI(data.data.angles);
                updateGripperClampBadge(!!data.data.gripper_clamp_holding);
            }
        }

        async function toggleGripperReverse() {
            const cb = document.getElementById('cfg-rev-gripper');
            const nextRev = cb ? !cb.checked : true;
            const res = await fetch('/api/arm/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ servo: 'gripper', reverse: nextRev })
            });
            const data = await res.json();
            if (data && data.all_config) applyArmConfigToUI(data.all_config);
            loadArmTab();
        }

        async function toggleGripper360() {
            const btn = document.getElementById('btn-gripper-mode360');
            const next360 = !(btn && btn.dataset.is360 === '1');
            const res = await fetch('/api/arm/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ servo: 'gripper', continuous_360: next360 })
            });
            const data = await res.json();
            if (data && data.all_config) applyArmConfigToUI(data.all_config);
            loadArmTab();
        }

        async function stepServo(servoName, delta) {
            stopOtherArmJogs(servoName);
            const res = await fetch('/api/arm/step', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ servo_name: servoName, delta: delta })
            });
            const data = await res.json();
            if (data && data.angles) applyArmAnglesToUI(data.angles);
        }

        async function lockMaxHere(servoName) {
            const res = await fetch('/api/arm/set_max_here', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ servo_name: servoName })
            });
            const data = await res.json();
            if (data.status === 'success') {
                if (data.all_config) applyArmConfigToUI(data.all_config);
                alert(`✅ Đã chốt góc Max an toàn = ${data.config.max_deg}° cho ${data.config.label} (chống kẹt/giật)!`);
            }
        }

        async function updateServo(servoName, angle, seconds = 0) {
            stopOtherArmJogs(servoName);
            const valEl = document.getElementById(`val-${servoName}`);
            if (valEl) valEl.innerText = angle + '°';
            const res = await fetch('/api/arm/servo', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ servo_name: servoName, angle: parseInt(angle), seconds: seconds })
            });
            const data = await res.json();
            if (data && data.angles) applyArmAnglesToUI(data.angles);
        }

        async function reinitArmHardware() {
            const hwEl = document.getElementById('arm-hardware-status');
            if (hwEl) hwEl.innerText = 'Đang kết nối lại PCA9685...';
            try {
                await fetch('/api/arm/reinit', { method: 'POST' });
                await loadArmTab();
            } catch (e) {
                console.error("Reinit arm error:", e);
            }
        }

        async function executeArmPickup() {
            const res = await fetch('/api/arm/pickup_sequence', { method: 'POST' });
            const data = await res.json();
            alert(data.message);
            setTimeout(loadArmTab, 3000);
        }

        // Tu dong dong bo trang thai 4 servo (0 deg) ngay khi mo trang Web
        window.addEventListener('load', () => { loadArmTab(); });

        // Gắn sự kiện Nhấn Giữ (Mouse + Touch) cho tất cả các nút điều khiển 4 cánh tay
        document.querySelectorAll('.btn-arm-hold').forEach(btn => {
            const servo = btn.getAttribute('data-servo');
            const dir = parseInt(btn.getAttribute('data-dir'));

            btn.addEventListener('mousedown', (e) => { e.preventDefault(); startArmJog(servo, dir, btn); });
            btn.addEventListener('mouseup', (e) => { e.preventDefault(); stopArmJog(servo); });
            btn.addEventListener('mouseleave', (e) => {
                if (armActiveDirs[servo] === dir) stopArmJog(servo);
            });

            btn.addEventListener('touchstart', (e) => { e.preventDefault(); startArmJog(servo, dir, btn); }, { passive: false });
            btn.addEventListener('touchend', (e) => { e.preventDefault(); stopArmJog(servo); }, { passive: false });
            btn.addEventListener('touchcancel', (e) => { e.preventDefault(); stopArmJog(servo); }, { passive: false });
        });

        // Phím tắt 1/2 (CH0 Vươn Dài), 3/4 (CH1 Chiều Cao), 5/6 (CH2 Mỏ Kẹp)
        const armKeyMap = {
            '1': { servo: 'elbow', dir: -1 },
            '2': { servo: 'elbow', dir: 1 },
            '3': { servo: 'shoulder', dir: -1 },
            '4': { servo: 'shoulder', dir: 1 },
            '5': { servo: 'gripper', dir: -1 },
            '6': { servo: 'gripper', dir: 1 }
        };

        document.addEventListener('keydown', (e) => {
            const tag = e.target ? e.target.tagName : '';
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (e.target && e.target.isContentEditable)) return;
            const cfg = armKeyMap[e.key];
            if (cfg) {
                e.preventDefault();
                startArmJog(cfg.servo, cfg.dir);
            }
        });

        document.addEventListener('keyup', (e) => {
            const tag = e.target ? e.target.tagName : '';
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
            const cfg = armKeyMap[e.key];
            if (cfg) {
                e.preventDefault();
                stopArmJog(cfg.servo);
            }
        });

        window.addEventListener('blur', () => {
            ['base', 'shoulder', 'elbow', 'gripper'].forEach(s => stopArmJog(s));
        });

        // --- SENSORS & SAFETY TAB ---
        async function loadSensorsTab() {
            const res = await fetch('/api/sensors');
            const data = await res.json();
            const s = data.data;

            const box = document.getElementById('sensor-status-box');
            const badgeClass = s.safety_state === 'SAFE_NORMAL' ? 'badge-success' : 'badge-danger';

            box.innerHTML = `
                <div style="background:#f8fafc; padding:14px; border-radius:8px; border:1px solid #e2e8f0; margin-bottom:12px;">
                    <div style="font-size:1rem; margin-bottom:8px; color:#0f172a; font-weight:600;">Cảm Biến Siêu Âm HC-SR04</div>
                    - Chân Kết Nối: <strong>Pin 38 &amp; Pin 40</strong><br>
                    - Trạng Thái: <strong style="color:${s.hardware_active ? '#16a34a' : '#d97706'}">${s.hardware_active ? 'ONLINE' : 'MÔ PHỎNG'}</strong><br>
                    - Khoảng Cách: <strong style="color:#2563eb; font-size:1.2rem;">${s.distance_cm} cm</strong><br>
                    - Ngưỡng Dừng: <strong>&lt; ${s.min_safe_dist_cm} cm</strong><br>
                    - Trạng Thái: <span class="badge ${badgeClass}">${s.safety_state}</span>
                </div>

                <div style="background:#f8fafc; padding:14px; border-radius:8px; border:1px solid #e2e8f0;">
                    <div style="font-size:1rem; margin-bottom:8px; color:#0f172a; font-weight:600;">Camera OV5647</div>
                    - Trình Điều Khiển: <strong style="color:#16a34a;">${s.camera ? s.camera.backend : 'ONLINE'}</strong><br>
                    - Mã QR Gần Nhất: <code>${s.last_landmark || 'Chưa phát hiện'}</code>
                </div>
            `;

            const tbody = document.getElementById('landmark-history-body');
            tbody.innerHTML = '';
            (s.history || []).forEach(h => {
                tbody.innerHTML += `
                    <tr>
                        <td>${h.timestamp}</td>
                        <td><code>${h.node_id}</code></td>
                        <td><span class="badge badge-success">XÁC MINH HỢP LỆ (${h.source || 'CAMERA'})</span></td>
                    </tr>
                `;
            });
        }

        async function triggerSimulatedObstacle(distCm) {
            const res = await fetch('/api/sensors/simulate_obstacle', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ distance_cm: distCm })
            });
            const data = await res.json();
            alert(data.message);
            loadSensorsTab();
        }

        // ========================================================
        // ROBOT MOTOR CONTROLLER: HOLD-TO-DRIVE (ALL TABS)
        // ========================================================
        let activeDriveCmd = null;
        let driveHeartbeatTimer = null;
        const activeKeysDown = new Set();

        const speedSlider = document.getElementById("speed-slider");
        const speedVal = document.getElementById("speed-val");

        if (speedSlider) {
            speedSlider.addEventListener("input", function() {
                if (speedVal) speedVal.innerText = this.value + "%";
                const hudSpeed = document.getElementById("hud-speed-badge");
                if (hudSpeed) hudSpeed.innerText = this.value + "%";
            });
        }

        function setSpeedPreset(val) {
            if (speedSlider) {
                speedSlider.value = val;
                if (speedVal) speedVal.innerText = val + "%";
                const hudSpeed = document.getElementById("hud-speed-badge");
                if (hudSpeed) hudSpeed.innerText = val + "%";
            }
        }

        function sendCommand(cmd) {
            const speed = speedSlider ? speedSlider.value : 40;
            fetch(`/control?cmd=${cmd}&speed=${speed}`).catch(err => console.error("Motor control error:", err));
        }

        function updateDriveHud(cmd) {
            const hudText = document.getElementById("hud-status-text");
            const mapHudAction = document.getElementById("hud-car-action");
            const names = {
                'w': 'TIẾN ⬆️',
                's': 'LÙI ⬇️',
                'a': 'RẼ TRÁI ⬅️',
                'd': 'RẼ PHẢI ➡️',
                'stop': 'ĐÃ DỪNG 🛑'
            };
            const label = names[cmd] || 'ĐÃ DỪNG 🛑';
            const color = cmd === 'stop' ? '#ef4444' : '#22c55e';
            if (hudText) {
                hudText.innerText = label;
                hudText.style.color = color;
            }
            if (mapHudAction) {
                mapHudAction.innerText = label;
                mapHudAction.style.color = color;
            }
        }

        function highlightCtrlBtn(cmd, active) {
            const btnMap = { 'w': 'btn-w', 'a': 'btn-a', 's': 'btn-s', 'd': 'btn-d', 'stop': 'btn-stop' };
            const id = btnMap[cmd];
            if (id) {
                const btn = document.getElementById(id);
                if (btn) {
                    if (active) {
                        btn.classList.add('active');
                    } else {
                        btn.classList.remove('active');
                    }
                }
            }
        }

        function highlightAllCtrlBtns(active) {
            ['w', 'a', 's', 'd', 'stop'].forEach(c => highlightCtrlBtn(c, active));
        }

        // BẮT ĐẦU CHẠY LIÊN TỤC KHI ĐÈ NÚT / PHÍM
        function startContinuousDrive(cmd) {
            if (!cmd || cmd === 'stop') {
                stopContinuousDrive();
                return;
            }

            if (activeDriveCmd === cmd && driveHeartbeatTimer) {
                return; // Đang chạy đúng hướng này rồi
            }

            activeDriveCmd = cmd;
            highlightCtrlBtn(cmd, true);
            updateDriveHud(cmd);
            sendCommand(cmd);

            // Gửi xung nhịp định kỳ 120ms để xe chạy liên tục không bị watchdog ngắt
            if (driveHeartbeatTimer) clearInterval(driveHeartbeatTimer);
            driveHeartbeatTimer = setInterval(() => {
                if (activeDriveCmd) {
                    sendCommand(activeDriveCmd);
                } else {
                    clearInterval(driveHeartbeatTimer);
                    driveHeartbeatTimer = null;
                }
            }, 120);
        }

        // DỪNG XE NGAY KHI NHẢ TAY HOẶC BUÔNG PHÍM
        function stopContinuousDrive(cmd = null) {
            if (cmd && activeDriveCmd && activeDriveCmd !== cmd) {
                // Nhả 1 phím khác không phải hướng đang điều khiển
                highlightCtrlBtn(cmd, false);
                return;
            }

            if (driveHeartbeatTimer) {
                clearInterval(driveHeartbeatTimer);
                driveHeartbeatTimer = null;
            }
            activeDriveCmd = null;
            highlightAllCtrlBtns(false);
            updateDriveHud('stop');
            sendCommand('stop');
        }

        // BẮT PHÍM WASD: HOẠT ĐỘNG TRÊN TẤT CẢ TAB (CHỈ BỎ QUA KHI ĐANG GÕ CHỮ TRONG Ô INPUT)
        document.addEventListener("keydown", (e) => {
            const tag = e.target ? e.target.tagName : '';
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (e.target && e.target.isContentEditable)) {
                return; // Cho phép người dùng gõ chữ bình thường
            }

            const key = e.key.toLowerCase();
            if (["w", "a", "s", "d"].includes(key)) {
                e.preventDefault();
                if (!activeKeysDown.has(key)) {
                    activeKeysDown.add(key);
                    startContinuousDrive(key);
                }
            } else if (key === " " || key === "x") {
                e.preventDefault();
                activeKeysDown.clear();
                stopContinuousDrive();
            }
        });

        document.addEventListener("keyup", (e) => {
            const tag = e.target ? e.target.tagName : '';
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

            const key = e.key.toLowerCase();
            if (["w", "a", "s", "d"].includes(key)) {
                activeKeysDown.delete(key);
                highlightCtrlBtn(key, false);
                if (activeKeysDown.size > 0) {
                    // Nếu vẫn còn phím khác đang giữ, chuyển sang phím đó
                    const nextKey = Array.from(activeKeysDown).pop();
                    startContinuousDrive(nextKey);
                } else {
                    stopContinuousDrive();
                }
            } else if (key === " " || key === "x") {
                highlightCtrlBtn('stop', false);
            }
        });

        // Tự động dừng xe nếu cửa sổ trình duyệt bị mất focus để bảo đảm an toàn
        window.addEventListener("blur", () => {
            activeKeysDown.clear();
            stopContinuousDrive();
        });

        // GẮN SỰ KIỆN CHUỘT & CẢM ỨNG TRÊN MÀN HÌNH (ẤN ĐÈ THÌ CHẠY, NHẢ THÌ DỪNG)
        ['w', 'a', 's', 'd'].forEach(cmd => {
            const btn = document.getElementById(`btn-${cmd}`);
            if (btn) {
                // Chuột máy tính
                btn.addEventListener('mousedown', (e) => { e.preventDefault(); startContinuousDrive(cmd); });
                btn.addEventListener('mouseup', (e) => { e.preventDefault(); stopContinuousDrive(cmd); });
                btn.addEventListener('mouseleave', (e) => {
                    if (activeDriveCmd === cmd) stopContinuousDrive(cmd);
                });

                // Chạm cảm ứng điện thoại / tablet
                btn.addEventListener('touchstart', (e) => { e.preventDefault(); startContinuousDrive(cmd); }, { passive: false });
                btn.addEventListener('touchend', (e) => { e.preventDefault(); stopContinuousDrive(cmd); }, { passive: false });
                btn.addEventListener('touchcancel', (e) => { e.preventDefault(); stopContinuousDrive(cmd); }, { passive: false });
            }
        });

        const stopBtn = document.getElementById('btn-stop');
        if (stopBtn) {
            stopBtn.addEventListener('click', (e) => { e.preventDefault(); stopContinuousDrive(); });
            stopBtn.addEventListener('touchstart', (e) => { e.preventDefault(); stopContinuousDrive(); }, { passive: false });
        }

        // --- FLOATING AI CHATBOT & TAB 10 COMMAND CONTROLLER ---
        let aiChatHistory = [];

        function toggleAIChat(forceState = null) {
            const win = document.getElementById('ai-chat-window');
            if (!win) return;
            const isCurrentlyOpen = (win.style.display === 'flex' || (window.getComputedStyle && getComputedStyle(win).display === 'flex'));
            const willOpen = (forceState !== null) ? forceState : !isCurrentlyOpen;
            if (willOpen) {
                win.style.display = 'flex';
                localStorage.setItem('ai_chat_window_open', 'true');
                const inp = document.getElementById('ai-chat-input');
                if (inp) inp.focus();
                scrollAIChatToBottom();
            } else {
                win.style.display = 'none';
                localStorage.setItem('ai_chat_window_open', 'false');
            }
        }


        // Luôn sử dụng chatbot nổi ở dạng bong bóng popup
        localStorage.removeItem('ai_chat_docked');

        function toggleAISettings() {
            const m = document.getElementById('ai-settings-modal');
            m.style.display = (m.style.display === 'block') ? 'none' : 'block';
            if (m.style.display === 'block') {
                updateAIEngineBadges();
            }
        }

        function updateAIEngineBadges() {
            fetch('/api/agent/config')
                .then(r => r.json())
                .then(d => {
                    const badge = document.getElementById('ai-provider-badge');
                    const tabPill = document.getElementById('tab-ai-status-pill');
                    const engineName = document.getElementById('ai-engine-name');
                    const engineIcon = document.getElementById('ai-engine-icon');
                    const tabKeyInp = document.getElementById('tab-gemini-key-input');
                    const popKeyInp = document.getElementById('gemini-api-key-input');

                    if (d.has_key) {
                        if (badge) { badge.innerHTML = '⚡ Gemini 3.5 Flash (Online)'; badge.style.color = '#22c55e'; }
                        if (tabPill) { tabPill.className = 'badge badge-success'; tabPill.innerHTML = '⚡ Đang Dùng: Gemini 3.5 Flash (Trí tuệ nhân tạo toàn diện)'; }
                        if (engineName) { engineName.innerHTML = 'Google Gemini 3.5 Flash'; engineName.style.color = '#22c55e'; }
                        if (engineIcon) engineIcon.innerHTML = '⚡';
                        if (tabKeyInp && !tabKeyInp.value && d.key_preview) tabKeyInp.value = d.key_preview;
                        if (popKeyInp && !popKeyInp.value && d.key_preview) popKeyInp.value = d.key_preview;
                    } else {
                        if (badge) { badge.innerHTML = '💡 Local Semantic Brain (Offline)'; badge.style.color = '#f59e0b'; }
                        if (tabPill) { tabPill.className = 'badge badge-warning'; tabPill.innerHTML = '🧠 Đang Dùng: Local Semantic Brain (Không cần API Key)'; }
                        if (engineName) { engineName.innerHTML = 'Local Semantic Brain'; engineName.style.color = '#f59e0b'; }
                        if (engineIcon) engineIcon.innerHTML = '🧠';
                    }
                });
        }


        function saveAIGeminiKey() {
            const key = document.getElementById('gemini-api-key-input').value.trim();
            saveKeyToServer(key, document.getElementById('ai-key-save-status'), () => {
                setTimeout(() => { toggleAISettings(); }, 1200);
            });
        }

        function saveAIGeminiKeyFromTab() {
            const key = document.getElementById('tab-gemini-key-input').value.trim();
            saveKeyToServer(key, document.getElementById('tab-ai-key-status'), null);
        }

        function clearGeminiKey() {
            saveKeyToServer('', document.getElementById('tab-ai-key-status'), () => {
                const inp1 = document.getElementById('gemini-api-key-input');
                const inp2 = document.getElementById('tab-gemini-key-input');
                if (inp1) inp1.value = '';
                if (inp2) inp2.value = '';
            });
        }

        function saveKeyToServer(key, statusEl, callback) {
            fetch('/api/agent/config', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({gemini_api_key: key})
            })
            .then(r => r.json())
            .then(d => {
                if (statusEl) {
                    statusEl.style.display = 'block';
                    statusEl.style.color = '#22c55e';
                    statusEl.innerText = key ? '✅ Đã lưu Gemini API Key! Trợ lý AI đã được kích hoạt chế độ thông minh toàn diện.' : '✅ Đã chuyển sang chế độ Local Semantic Brain (hoạt động offline).';
                }
                updateAIEngineBadges();
                if (callback) callback();
            })
            .catch(err => {
                if (statusEl) {
                    statusEl.style.display = 'block';
                    statusEl.style.color = '#ef4444';
                    statusEl.innerText = '❌ Lỗi khi lưu API Key: ' + err;
                }
            });
        }

        function loadTabAIChat() {
            updateAIEngineBadges();
            syncTabChatMirror();
            setTimeout(() => {
                const inp = document.getElementById('tab-ai-chat-input');
                if (inp) inp.focus();
            }, 100);
        }

        function syncTabChatMirror() {
            const list = document.getElementById('ai-messages-list');
            const tabList = document.getElementById('tab-ai-messages-list');
            if (list && tabList) {
                tabList.innerHTML = list.innerHTML;
                tabList.scrollTop = tabList.scrollHeight;
            }
        }

        function clearAIChat() {
            aiChatHistory = [];
            const list = document.getElementById('ai-messages-list');
            const html = `
                <div class="ai-msg bot">
                    <div class="ai-bubble">Đã xóa đoạn hội thoại. Bạn muốn tôi kiểm tra kho hay điều động xe gắp/chuyển món hàng nào?</div>
                    <div class="ai-time">Vừa xong</div>
                </div>
            `;
            if (list) list.innerHTML = html;
            syncTabChatMirror();
        }

        function scrollAIChatToBottom() {
            const list = document.getElementById('ai-messages-list');
            if (list) list.scrollTop = list.scrollHeight;
            const tabList = document.getElementById('tab-ai-messages-list');
            if (tabList) tabList.scrollTop = tabList.scrollHeight;
        }

        function handleAIChatKey(e) {
            if (e.key === 'Enter') {
                sendUserChatMessage();
            }
        }

        function handleTabAIChatKey(e) {
            if (e.key === 'Enter') {
                sendTabUserChatMessage();
            }
        }

        function sendTabUserChatMessage() {
            const tabInp = document.getElementById('tab-ai-chat-input');
            const text = tabInp.value.trim();
            if (!text) return;
            tabInp.value = '';
            const inp = document.getElementById('ai-chat-input');
            if (inp) inp.value = text;
            sendUserChatMessage();
        }

        function sendQuickPrompt(promptText) {
            const inp = document.getElementById('ai-chat-input');
            if (inp) inp.value = promptText;
            const tabInp = document.getElementById('tab-ai-chat-input');
            if (tabInp) tabInp.value = promptText;
            sendUserChatMessage();
        }

        function formatAIMarkdown(text) {
            if (!text) return '';
            let html = text
                .replace(/```[a-zA-Z]*\\n?([\\s\\S]*?)```/g, '<pre style="background:#f1f5f9; color:#0f172a; padding:8px 10px; border-radius:6px; overflow-x:auto; font-size:0.78rem; margin:6px 0;">$1</pre>')
                .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
                .replace(/\\*(.*?)\\*/g, '<em>$1</em>')
                .replace(/`([^`]+)`/g, '<code style="background:#e2e8f0; padding:2px 5px; border-radius:4px; color:#0f172a;">$1</code>')
                .replace(/\\n/g, '<br>');
            return html;
        }

        function sendUserChatMessage() {
            const inp = document.getElementById('ai-chat-input');
            const text = inp.value.trim();
            if (!text) return;
            inp.value = '';
            const tabInp = document.getElementById('tab-ai-chat-input');
            if (tabInp) tabInp.value = '';

            const list = document.getElementById('ai-messages-list');
            const tabList = document.getElementById('tab-ai-messages-list');
            const nowTime = new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});

            // Add user bubble
            const userMsgHtml = `<div class="ai-msg user"><div class="ai-bubble">${text}</div><div class="ai-time">${nowTime}</div></div>`;
            if (list) list.insertAdjacentHTML('beforeend', userMsgHtml);
            if (tabList) tabList.insertAdjacentHTML('beforeend', userMsgHtml);
            scrollAIChatToBottom();

            // Add typing indicator
            const typingHtml = `<div class="ai-msg bot" id="ai-typing-temp"><div class="ai-bubble" style="color:#94a3b8;">🤖 <em>Đang suy nghĩ và kiểm tra cơ sở dữ liệu kho...</em></div></div>`;
            if (list) list.insertAdjacentHTML('beforeend', typingHtml);
            if (tabList) tabList.insertAdjacentHTML('beforeend', typingHtml);
            scrollAIChatToBottom();

            aiChatHistory.push({sender: 'user', text: text});

            fetch('/api/agent/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    message: text,
                    history: aiChatHistory
                })
            })
            .then(r => r.json())
            .then(res => {
                document.querySelectorAll('#ai-typing-temp').forEach(el => el.remove());

                const replyText = res.reply || 'Không có phản hồi từ Agent.';
                aiChatHistory.push({sender: 'bot', text: replyText});

                const botMsgHtml = `<div class="ai-msg bot"><div class="ai-bubble">${formatAIMarkdown(replyText)}</div><div class="ai-time">${nowTime}</div></div>`;
                if (list) list.insertAdjacentHTML('beforeend', botMsgHtml);
                if (tabList) tabList.insertAdjacentHTML('beforeend', botMsgHtml);
                scrollAIChatToBottom();

                // Đồng bộ đường màu xanh lên bản đồ & cập nhật lịch sử ngay lập tức sau mọi lệnh AI
                if (res.tool_data && res.tool_data.path_coords && res.tool_data.path_coords.length >= 2) {
                    isUserInspectingRoute = false;
                    if (typeof mapApp !== 'undefined' && mapApp) {
                        mapApp.setActivePath(res.tool_data.path_coords);
                    }
                }
                if (['dispatch_robot_pickup', 'transfer_item_warehouse', 'navigate_to_warehouse', 'navigate_multi_stations', 'start_warehouse_patrol'].includes(res.tool_called)) {
                    isUserInspectingRoute = false;
                    setTimeout(() => {
                        loadWarehouses();
                        loadLogs();
                    }, 400);
                } else {
                    setTimeout(() => { loadLogs(); }, 400);
                }

                // Voice Speech Output (TTS)
                speakVietnamese(replyText);
            })
            .catch(err => {
                document.querySelectorAll('#ai-typing-temp').forEach(el => el.remove());
                const errMsgHtml = `<div class="ai-msg bot"><div class="ai-bubble" style="color:#ef4444;">⚠️ Lỗi kết nối tới AI Agent: ${err}</div></div>`;
                if (list) list.insertAdjacentHTML('beforeend', errMsgHtml);
                if (tabList) tabList.insertAdjacentHTML('beforeend', errMsgHtml);
                scrollAIChatToBottom();
            });
        }

        // --- VOICE RECOGNITION (SPEECH-TO-TEXT) & SPEECH SYNTHESIS (TTS) ---
        let recognition = null;
        let isRecordingVoice = false;
        let isTTSEnabled = true;

        function setMicButtonsVisual(recording) {
            ['ai-mic-btn', 'tab-ai-mic-btn'].forEach(id => {
                const btn = document.getElementById(id);
                if (!btn) return;
                if (recording) {
                    btn.style.background = '#dc2626';
                    btn.style.color = '#ffffff';
                    btn.style.borderColor = '#dc2626';
                } else {
                    btn.style.background = '#ffffff';
                    btn.style.color = '#0f172a';
                    btn.style.borderColor = '#cbd5e1';
                }
            });
            ['ai-chat-input', 'tab-ai-chat-input'].forEach(id => {
                const inp = document.getElementById(id);
                if (!inp) return;
                inp.placeholder = recording
                    ? 'Đang nghe giọng nói... Hãy nói lệnh của bạn!'
                    : 'Nhập câu hỏi hoặc lệnh điều xe...';
            });
        }

        function initVoiceRecognition() {
            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SpeechRecognition) {
                console.warn("Trình duyệt không hỗ trợ Web Speech API.");
                return null;
            }
            const rec = new SpeechRecognition();
            rec.lang = 'vi-VN';
            rec.continuous = false;
            rec.interimResults = true;

            rec.onstart = function() {
                isRecordingVoice = true;
                setMicButtonsVisual(true);
            };

            rec.onresult = function(event) {
                let transcript = '';
                let isFinal = false;
                for (let i = event.resultIndex; i < event.results.length; i++) {
                    transcript += event.results[i][0].transcript;
                    if (event.results[i].isFinal) isFinal = true;
                }
                const inp = document.getElementById('ai-chat-input');
                const tabInp = document.getElementById('tab-ai-chat-input');
                if (inp) inp.value = transcript;
                if (tabInp) tabInp.value = transcript;

                if (isFinal && transcript.trim()) {
                    console.log("[VOICE] Nhận diện được:", transcript);
                    sendUserChatMessage();
                }
            };

            rec.onerror = function(event) {
                console.error("[VOICE] Lỗi nhận diện:", event.error);
                resetMicButton();
                if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
                    showMicPermissionHelp();
                }
            };

            rec.onend = function() {
                resetMicButton();
            };

            return rec;
        }

        function showMicPermissionHelp() {
            const modal = document.getElementById('mic-help-modal');
            if (modal) modal.style.display = 'flex';
        }

        function resetMicButton() {
            isRecordingVoice = false;
            setMicButtonsVisual(false);
        }

        function toggleVoiceRecognition() {
            if (!recognition) {
                recognition = initVoiceRecognition();
            }
            if (!recognition) {
                alert("Trình duyệt hiện tại không hỗ trợ nhận diện giọng nói. Vui lòng dùng Chrome hoặc Edge.");
                return;
            }
            if (isRecordingVoice) {
                try { recognition.stop(); } catch (e) {}
                resetMicButton();
            } else {
                try {
                    recognition.start();
                } catch (e) {
                    console.warn("Speech recognition restart:", e);
                    try { recognition.stop(); } catch (e2) {}
                    setTimeout(() => {
                        try { recognition.start(); } catch (e3) { console.error(e3); }
                    }, 150);
                }
            }
        }


        function toggleVoiceSpeech() {
            isTTSEnabled = !isTTSEnabled;
            const ttsBtn = document.getElementById('ai-tts-btn');
            if (ttsBtn) {
                ttsBtn.innerText = isTTSEnabled ? '🔊' : '🔇';
                ttsBtn.title = isTTSEnabled ? 'Giọng nói AI: ĐANG BẬT' : 'Giọng nói AI: ĐÃ TẮT';
                ttsBtn.style.color = isTTSEnabled ? '#22c55e' : '#64748b';
            }
        }

        function speakVietnamese(text) {
            if (!isTTSEnabled || !('speechSynthesis' in window)) return;
            window.speechSynthesis.cancel(); // Dừng câu cũ nếu đang đọc

            // Lược bỏ markdown, icon và url để đọc tiếng Việt chuẩn xác
            let clean = text.split(' ').filter(w => w && !w.startsWith('http://') && !w.startsWith('https://')).join(' ');
            clean = clean.split('').filter(c => !'*_#`~[]()'.includes(c)).join('').replace(/➔/g, 'đến').trim();

            if (!clean) return;

            const utterance = new SpeechSynthesisUtterance(clean);
            utterance.lang = 'vi-VN';
            utterance.rate = 1.05;
            utterance.pitch = 1.0;

            const voices = window.speechSynthesis.getVoices();
            const viVoice = voices.find(v => v.lang.includes('vi') || v.name.includes('Vietnamese') || v.name.includes('Vietnam'));
            if (viVoice) utterance.voice = viVoice;

            window.speechSynthesis.speak(utterance);
        }

        // --- MULTI-AGENT STATUS & AUTONOMOUS PATROL CONTROLLERS ---
        let multiAgentTimer = null;

        async function loadMultiAgentStatus() {
            try {
                const res = await fetch('/api/agents/network');
                const data = await res.json();
                if (data.status !== 'success') return;

                // 1. Cập nhật Badge Agents
                const agents = data.agents || {};
                const coordBadge = document.getElementById('agent-coord-badge');
                if (coordBadge && agents.CoordinatorAgent) {
                    coordBadge.innerText = agents.CoordinatorAgent.status === 'ONLINE' ? 'GEMINI 2.0' : 'LOCAL NLP';
                }
                const safetyBadge = document.getElementById('agent-safety-badge');
                if (safetyBadge && agents.SafetyAgent) {
                    safetyBadge.innerText = agents.SafetyAgent.status;
                }
                const visionBadge = document.getElementById('agent-vision-badge');
                if (visionBadge && agents.VisionAgent) {
                    visionBadge.innerText = agents.VisionAgent.backend || 'YOLOV8n';
                }

                // 2. Cập nhật Luồng Thông Điệp Inter-Agent
                const events = data.recent_events || [];
                const streamBox = document.getElementById('agent-event-stream-box');
                if (streamBox) {
                    if (events.length === 0) {
                        streamBox.innerHTML = '<div style="color:#64748b; text-align:center; margin-top:30px;">Chưa có thông điệp.</div>';
                    } else {
                        streamBox.innerHTML = events.map(evt => `
                            <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #2563eb; padding:6px 10px; border-radius:4px; margin-bottom:4px; line-height:1.4;">
                                <div style="display:flex; justify-content:space-between; color:#64748b; font-size:0.72rem;">
                                    <span>[${evt.timestamp}] <strong style="color:#2563eb;">${evt.from_agent}</strong> ➔ <strong style="color:#0f172a;">${evt.to_agent}</strong></span>
                                    <span style="color:#16a34a;">${evt.event_type}</span>
                                </div>
                                <div style="color:#0f172a; margin-top:2px;">${evt.message}</div>
                            </div>
                        `).join('');
                    }
                }

                // 3. Cập nhật Trạng Thái Tuần Tra
                const patrol = data.patrol || {};
                const pLabel = document.getElementById('patrol-status-label');
                const pctLabel = document.getElementById('patrol-pct-label');
                const pBar = document.getElementById('patrol-progress-bar');
                if (pLabel && pBar && pctLabel) {
                    const isP = patrol.is_patrolling;
                    pLabel.innerHTML = isP ? `Trạng thái: <strong style="color:#22c55e;">Đang tuần tra tại Trạm ${patrol.current_station}...</strong>` : `Trạng thái: <strong>Sẵn sàng</strong>`;
                    pctLabel.innerText = `${patrol.progress_percent || 0}%`;
                    pBar.style.width = `${patrol.progress_percent || 0}%`;
                }

                // Cập nhật thẻ các trạm tuần tra
                const completed = patrol.stations_completed || [];
                ['A', 'B', 'C', 'D'].forEach(code => {
                    const el = document.getElementById(`patrol-st-${code}`);
                    if (el) {
                        const badgeEl = el.querySelector('.st-badge');
                        if (completed.includes(code)) {
                            el.style.borderColor = '#22c55e';
                            if (badgeEl) { badgeEl.innerText = '✅ Đã kiểm kê'; badgeEl.style.color = '#22c55e'; }
                        } else if (patrol.current_station === code) {
                            el.style.borderColor = '#2563eb';
                            if (badgeEl) { badgeEl.innerText = 'Đang quét'; badgeEl.style.color = '#2563eb'; }
                        } else {
                            el.style.borderColor = '#e2e8f0';
                            if (badgeEl) { badgeEl.innerText = 'Chờ quét'; badgeEl.style.color = '#64748b'; }
                        }
                    }
                });

                // Cập nhật bảng kiểm kê
                const logs = patrol.patrol_logs || [];
                const auditTbody = document.getElementById('patrol-audit-tbody');
                if (auditTbody && logs.length > 0) {
                    auditTbody.innerHTML = logs.map(l => `
                        <tr style="border-bottom:1px solid #e2e8f0;">
                            <td style="padding:6px; font-weight:600; color:#0f172a;">${l.station_name}</td>
                            <td style="padding:6px; color:#475569;">${l.sample_preview}</td>
                            <td style="padding:6px; font-weight:600; color:#16a34a;">${l.total_quantity}</td>
                            <td style="padding:6px;"><span class="badge badge-success" style="font-size:0.7rem;">${l.vision_check}</span></td>
                        </tr>
                    `).join('');
                }

                // Cập nhật Radar HUD Telemetry
                const hudStation = document.getElementById('patrol-hud-station');
                if (hudStation) {
                    hudStation.innerText = patrol.current_station ? `Trạm ${patrol.current_station}` : 'Kho A';
                    hudStation.style.color = patrol.is_patrolling ? '#16a34a' : '#2563eb';
                }
                const hudUltra = document.getElementById('patrol-hud-ultrasonic');
                if (hudUltra && agents.SafetyAgent) {
                    const dist = agents.SafetyAgent.obstacle_distance_cm || 120;
                    hudUltra.innerText = `${dist} cm (${agents.SafetyAgent.status || 'AN TOÀN'})`;
                    hudUltra.style.color = dist < 20 ? '#ef4444' : '#22c55e';
                }
                const hudVision = document.getElementById('patrol-hud-vision');
                if (hudVision) {
                    hudVision.innerText = patrol.current_station ? `QR_KHO_${patrol.current_station} (Khớp 100%)` : 'YOLOv8 Sẵn Sàng';
                }
                const hudArm = document.getElementById('patrol-hud-arm');
                if (hudArm && agents.ArmAgent) {
                    hudArm.innerText = `PCA9685 ${agents.ArmAgent.status || 'IDLE'}`;
                }

            } catch (err) {
                console.error("Lỗi cập nhật mạng Multi-Agent:", err);
            }
        }

        async function restoreSampleDataBtn() {
            try {
                const res = await fetch('/api/database/restore_samples', { method: 'POST' });
                const d = await res.json();
                alert(d.message || "Đã nạp lại 8 linh kiện mẫu!");
                loadWarehouses();
                loadMultiAgentStatus();
            } catch (e) {
                alert("Lỗi kết nối khi nạp lại dữ liệu: " + e);
            }
        }

        async function startPatrolMode() {
            try {
                const res = await fetch('/api/patrol/start', { method: 'POST' });
                const data = await res.json();
                if (data.success) {
                    alert(data.message);
                    loadMultiAgentStatus();
                    if (!multiAgentTimer) {
                        multiAgentTimer = setInterval(loadMultiAgentStatus, 2500);
                    }
                } else {
                    alert(data.error);
                }
            } catch (e) {
                alert("Lỗi kết nối khi khởi động tuần tra: " + e);
            }
        }

        function triggerTestAgentBroadcast() {
            fetch('/api/agent/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ message: "Robot đang ở đâu và an toàn thế nào?" })
            }).then(() => {
                setTimeout(loadMultiAgentStatus, 400);
            });
        }

        // Initialize on load
        loadWarehouses();
        loadMapData();
        // Định kỳ kiểm tra mạng Multi-Agent mỗi 6s
        setInterval(loadMultiAgentStatus, 6000);
        updateAIEngineBadges();

        // Chỉ mở khung chat nổi khi người dùng chủ động bật trước đó
        if (localStorage.getItem('ai_chat_window_open') === 'true') {
            toggleAIChat(true);
        }

    </script>

    <!-- FLOATING AI CHATBOT FAB & WINDOW -->
    <div id="ai-fab-container">
        <div id="ai-fab-badge" onclick="toggleAIChat()" title="Mở Trợ Lý AI">
            <span>Trợ Lý AI</span>
        </div>
        <div id="ai-fab" onclick="toggleAIChat()"></div>
    </div>

    <div id="ai-chat-window">
        <!-- Header -->
        <div class="ai-chat-header">
            <div class="ai-chat-title">
                <span style="font-size:1.3rem;">🤖</span>
                <div>
                    <h3>Trợ Lý AI Kho</h3>
                    <div id="ai-provider-badge" style="font-size:0.68rem; color:#2563eb;">Gemini Flash</div>
                </div>
            </div>
            <div class="ai-chat-actions">
                <button class="ai-btn-icon" id="ai-tts-btn" onclick="toggleVoiceSpeech()" title="Bật/Tắt Giọng Nói Tiếng Việt">🔊</button>
                <button class="ai-btn-icon" onclick="toggleAISettings()" title="Cài đặt API Key">⚙️</button>
                <button class="ai-btn-icon" onclick="clearAIChat()" title="Xóa đoạn chat">🗑️</button>
                <button class="ai-btn-icon" onclick="toggleAIChat(false)" title="Thu nhỏ chat">⚊</button>
                <button class="ai-btn-icon" onclick="toggleAIChat(false)" title="Đóng chat">✕</button>
            </div>
        </div>

        <!-- Quick Status & Connect Bar -->
        <div id="ai-mode-bar" style="background: #f1f5f9; border-bottom: 1px solid #e2e8f0; padding: 7px 14px; display: flex; justify-content: space-between; align-items: center; font-size: 0.74rem;">
            <div style="display:flex; align-items:center; gap:6px;">
                <span id="ai-engine-icon"></span>
                <span style="color:#475569;">Bộ não: <strong id="ai-engine-name" style="color:#0f172a;">Local Brain</strong></span>
            </div>
            <button onclick="toggleAISettings()" style="background:#2563eb; border:none; color:#fff; border-radius:4px; padding:3px 9px; font-size:0.7rem; cursor:pointer; font-weight:600;">
                Cài API Key
            </button>
        </div>

        <!-- API Key Settings Modal -->
        <div id="ai-settings-modal" class="ai-config-modal">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong style="color:#0f172a; font-size:0.9rem;">Cài Đặt Gemini API Key</strong>
                <button onclick="toggleAISettings()" style="background:none; border:none; color:#64748b; cursor:pointer; font-size:1rem;">✕</button>
            </div>
            <p style="font-size:0.78rem; color:#475569; margin-bottom:8px; line-height:1.4;">
                Tạo key miễn phí tại <a href="https://aistudio.google.com" target="_blank" style="color:#2563eb; text-decoration:underline;">Google AI Studio</a>.
            </p>
            <input type="password" id="gemini-api-key-input" placeholder="Dán mã API Key..." style="width:100%; padding:8px 10px; background:#ffffff; border:1px solid #cbd5e1; color:#0f172a; border-radius:6px; font-size:0.85rem; margin-bottom:10px;">
            <div style="display:flex; gap:8px; justify-content:flex-end;">
                <button onclick="toggleAISettings()" class="btn-act btn-secondary" style="padding:6px 12px; font-size:0.8rem;">Hủy</button>
                <button onclick="saveAIGeminiKey()" class="btn-act" style="padding:6px 14px; font-size:0.8rem;">Lưu Key</button>
            </div>
            <div id="ai-key-save-status" style="font-size:0.75rem; color:#16a34a; margin-top:6px; display:none;"></div>
        </div>

        <!-- Quick Prompt Chips -->
        <div class="ai-chips-bar">
            <div class="ai-chip" onclick="sendQuickPrompt('Kho A có những hàng gì?')">Kho A có gì?</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Trong kho còn những loại cảm biến nào?')">Tìm cảm biến</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Lấy cho tôi bo mạch ESP32')">Lấy ESP32</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Chuyển hàng ESP32-DEV sang kho B')">Chuyển sang Kho B</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Bắt đầu tuần tra kho tự động')">Tuần tra kho</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Robot đang ở đâu và trạng thái thế nào?')">Vị trí Robot?</div>
        </div>

        <!-- Chat Messages Container -->
        <div class="ai-messages-container" id="ai-messages-list">
            <div class="ai-msg bot">
                <div class="ai-bubble">
                    <strong>Xin chào!</strong> Tôi là Trợ Lý AI quản lý kho Robot. Bạn có thể tra cứu tồn kho A–D hoặc điều xe bằng chữ hoặc giọng nói.
                </div>
                <div class="ai-time">Vừa xong</div>
            </div>
        </div>

        <!-- Input Bar -->
        <div class="ai-input-bar">
            <button class="ai-btn-icon" id="ai-mic-btn" onclick="toggleVoiceRecognition()" title="Nói Tiếng Việt" style="width:38px; height:38px; font-size:1.1rem;">🎙️</button>
            <input type="text" id="ai-chat-input" placeholder="Hỏi kho có gì hoặc ra lệnh..." onkeydown="handleAIChatKey(event)">
            <button class="ai-send-btn" onclick="sendUserChatMessage()">Gửi</button>
        </div>
    </div>

    <!-- MICROPHONE PERMISSION HELP MODAL -->
    <div id="mic-help-modal" style="display:none; position:fixed; top:0; left:0; width:100vw; height:100vh; background:rgba(15,23,42,0.45); z-index:999999; align-items:center; justify-content:center;">
        <div style="background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; padding:20px; max-width:460px; width:90%; box-shadow:0 16px 40px rgba(15,23,42,0.2);">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <h3 style="color:#0f172a; font-size:1.05rem;">Khắc Phục Lỗi Micro Bị Chặn</h3>
                <button onclick="document.getElementById('mic-help-modal').style.display='none'" style="background:none; border:none; color:#64748b; font-size:1.1rem; cursor:pointer;">✕</button>
            </div>
            <p style="font-size:0.86rem; color:#475569; line-height:1.5; margin-bottom:12px;">
                Trình duyệt chặn Micro khi truy cập qua địa chỉ IP HTTP. Hãy mở bằng <code>localhost:5000</code> hoặc cấp quyền Microphone trong cài đặt trình duyệt.
            </p>
            <button onclick="window.location.href='http://localhost:5000'" class="map-btn" style="margin-bottom:8px;">Mở http://localhost:5000</button>
            <button onclick="document.getElementById('mic-help-modal').style.display='none'" class="map-btn btn-secondary" style="margin-bottom:0;">Đóng</button>
        </div>
    </div>
</body>
</html>
"""

@app.after_request
def add_no_cache_headers(response):
    if response.content_type and "text/html" in response.content_type:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

@app.route("/")
def index():
    return redirect(url_for("page_home"))

@app.route("/home")
def page_home():
    return render_template(
        "home.html",
        active_page="home",
        page_title="Trang chủ",
        page_subtitle="Tổng quan nhanh về kho hàng và trạng thái robot"
    )

@app.route("/dashboard")
def page_dashboard():
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        page_title="Quản lý kho",
        page_subtitle="Xem danh sách hàng tồn, thêm mới hoặc nhờ robot đi lấy hàng"
    )

@app.route("/map")
def page_map():
    return render_template(
        "map.html",
        active_page="map",
        page_title="Bản đồ & Lộ trình",
        page_subtitle="Chọn điểm đi và điểm đến để robot tự động di chuyển trong kho"
    )

@app.route("/robot")
def page_robot():
    return render_template(
        "robot.html",
        active_page="robot",
        page_title="Điều khiển Robot",
        page_subtitle="Xem camera trực tiếp, lái xe và điều khiển cánh tay gắp hàng"
    )

@app.route("/assistant")
def page_assistant():
    return render_template(
        "assistant.html",
        active_page="assistant",
        page_title="Trợ lý ảo",
        page_subtitle="Hỏi thông tin kho hoặc ra lệnh bằng tiếng Việt tự nhiên"
    )

@app.route("/history")
def page_history():
    return render_template(
        "history.html",
        active_page="history",
        page_title="Lịch sử hoạt động",
        page_subtitle="Theo dõi các lần xuất nhập hàng và những chuyến đi của robot"
    )

def ensure_https_cert(ip_addr):
    """Auto-generates a local self-signed TLS cert (using openssl) for HTTPS phone mic support."""
    import subprocess
    cert_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certs")
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, "server.crt")
    key_path = os.path.join(cert_dir, "server.key")
    if os.path.exists(cert_path) and os.path.exists(key_path):
        return cert_path, key_path
    try:
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", key_path, "-out", cert_path,
                "-days", "365",
                "-subj", f"/CN={ip_addr}"
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return cert_path, key_path
    except Exception as e:
        print(f"[HTTPS] Không thể tự tạo chứng chỉ TLS (cần openssl): {e}")
        return None, None


def start_https_server(ip_addr, port=5443):
    """Starts parallel HTTPS server on port 5443 so mobile browsers allow Microphone access."""
    cert_path, key_path = ensure_https_cert(ip_addr)
    if not cert_path or not key_path:
        return
    try:
        import ssl
        from werkzeug.serving import make_server, WSGIRequestHandler

        class QuietHTTPSRequestHandler(WSGIRequestHandler):
            def handle(self):
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
                    pass

            def run_wsgi(self):
                try:
                    super().run_wsgi()
                except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
                    pass

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
        ctx.load_cert_chain(cert_path, key_path)
        srv = make_server("0.0.0.0", port, app, threaded=True, ssl_context=ctx, request_handler=QuietHTTPSRequestHandler)
        print(f"[SMART WAREHOUSE HTTPS] Mobile Mic URL: https://{ip_addr}:{port}/home")
        srv.serve_forever()
    except Exception as e:
        print(f"[HTTPS] Không khởi động được cổng {port}: {e}")


if __name__ == "__main__":
    init_gpio()
    init_oled()
    ip = get_ip_address()
    show_qr_code(ip, 5000)

    wd_thread = threading.Thread(target=watchdog_loop, daemon=True)
    wd_thread.start()

    https_thread = threading.Thread(target=start_https_server, args=(ip, 5443), daemon=True)
    https_thread.start()

    try:
        print(f"[SMART WAREHOUSE MASTER SERVER] Starting on http://0.0.0.0:5000")
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        cleanup_gpio()
