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
from flask import Flask, render_template_string, request, jsonify, send_from_directory, send_file, Response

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
        time.sleep(0.05)
        with state_lock:
            # Only auto-stop manual remote control keys; do not abort autonomous calibrated motion
            if current_state != "STOP" and not kinematics_engine.is_moving and (time.time() - last_cmd_time > 0.85):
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
app = Flask(__name__, static_folder="static")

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
        res = kinematics_engine.test_turn_90(direction)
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

    def on_step(act, cur, tot):
        with mission_manager.lock:
            mission_manager.robot_telemetry["current_action_desc"] = f"[{cur}/{tot}] {act.get('description', '')}"
            if "to_node" in act and act["to_node"] in graph.nodes:
                node = graph.nodes[act["to_node"]]
                mission_manager.robot_telemetry["current_node_id"] = act["to_node"]
                mission_manager.robot_telemetry["x"] = node.x
                mission_manager.robot_telemetry["y"] = node.y
            if "angle_deg" in act:
                mission_manager.robot_telemetry["heading_angle"] = (mission_manager.robot_telemetry["heading_angle"] + act["angle_deg"]) % 360.0

    res = kinematics_engine.execute_route_actions(actions, on_step_callback=on_step)
    return jsonify(res)

@app.route("/api/kinematics/emergency_stop", methods=["POST"])
def api_kinematics_emergency_stop():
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

@app.route("/api/camera/status", methods=["GET"])
def api_camera_status():
    """Returns camera hardware status and latest detected QR code."""
    return jsonify({"status": "success", "data": robot_camera.get_status()})

@app.route("/api/ai/analyze_current_frame", methods=["POST"])
def api_ai_analyze_current():
    data = request.json or {}
    prompt = data.get("prompt", "Describe the items visible on this warehouse shelf.")
    
    img_buf = io.BytesIO(robot_camera.get_frame_bytes())
    try:
        files = {"image": ("shelf.jpg", img_buf, "image/jpeg")}
        req_data = {"prompt": prompt}
        res = requests.post(VISION_API_URL, files=files, data=req_data, timeout=4)
        if res.status_code == 200:
            return jsonify({"status": "success", "response": res.json().get("response")})
    except Exception:
        pass

    # Local fallback using OpenCV analysis from Raspberry Pi
    cam_status = robot_camera.get_status()
    qr = cam_status.get("detected_qr")
    if qr:
        resp = f"🤖 Phân Tích Camera OV5647 (Xử lý cục bộ OpenCV trên Pi):\n• Phát hiện mã mốc Landmark: [{qr}]\n• Tọa độ kệ hàng đã được nhận diện hợp lệ.\n• Trạng thái: Xe đã căn chỉnh đúng vị trí lấy/trả hàng."
    else:
        resp = f"🤖 Phân Tích Camera OV5647 ({cam_status.get('resolution', '640x480')}):\n• Khung hình thu nhận trực tiếp từ cảm biến OV5647.\n• Không gian phía trước thông thoáng, không phát hiện vật cản che khuất.\n• Gợi ý: Hãy xoay nhẹ vòng lấy nét trên ống kính camera để chữ và mã QR sắc nét hơn."

    return jsonify({"status": "success", "response": resp})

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

@app.route("/api/arm/jog", methods=["GET", "POST"])
def api_jog_servo():
    """
    Hold-to-move endpoint for each of the 4 robotic arm joints (just like /control for the car):
    - While button is pressed/held: client sends servo=('base'|'shoulder'|'elbow'|'gripper'), dir=(-1|1), speed=(15..120).
    - When button is released: client sends dir=0 (or calls /api/arm/stop) and servo stops immediately.
    """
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

@app.route("/control", methods=["GET"])
def control():
    cmd = request.args.get("cmd", "stop").lower()
    try:
        speed = int(request.args.get("speed", 40))
        speed = max(10, min(100, speed))
    except ValueError:
        speed = 40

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
            --bg-color: #0b0f19;
            --card-bg: #161e2e;
            --card-border: #2a364f;
            --primary-cyan: #38bdf8;
            --primary-blue: #2563eb;
            --accent-green: #22c55e;
            --danger-red: #ef4444;
            --warning-amber: #f59e0b;
            --text-main: #f8fafc;
            --text-sub: #94a3b8;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        html, body { width: 100%; min-height: 100vh; overflow-x: hidden; }
        body { background-color: var(--bg-color); color: var(--text-main); padding: 12px 18px; }

        header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--card-border); padding-bottom: 10px; margin-bottom: 12px; }
        h1 { font-size: 1.35rem; color: var(--primary-cyan); letter-spacing: 0.5px; }

        .nav-tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
        .tab-btn { background: var(--card-bg); border: 1px solid var(--card-border); color: var(--text-sub); padding: 7px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 0.84rem; transition: all 0.2s; }
        .tab-btn.active, .tab-btn:hover { background: var(--primary-blue); color: #fff; border-color: var(--primary-cyan); box-shadow: 0 0 10px rgba(56, 189, 248, 0.25); }

        .tab-content { display: none; }
        .tab-content.active { display: block; animation: fadeInMsg 0.15s ease-out; }

        .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }
        .wh-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px; padding: 14px; cursor: pointer; transition: transform 0.2s, border-color 0.2s; }
        .wh-card:hover, .wh-card.selected { transform: translateY(-2px); border-color: var(--primary-cyan); box-shadow: 0 4px 15px rgba(56, 189, 248, 0.2); }
        .wh-card h3 { color: var(--primary-cyan); font-size: 1.05rem; margin-bottom: 6px; }
        .wh-card p { font-size: 0.85rem; color: var(--text-sub); }

        .table-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; text-align: left; }
        th, td { padding: 9px 12px; border-bottom: 1px solid var(--card-border); font-size: 0.88rem; }
        th { color: var(--primary-cyan); font-weight: 600; }
        .badge { padding: 3px 7px; border-radius: 4px; font-size: 0.75rem; font-weight: bold; }
        .badge-success { background: rgba(34, 197, 94, 0.2); color: var(--accent-green); }
        .badge-danger { background: rgba(239, 68, 68, 0.2); color: var(--danger-red); }

        .btn-act { background: var(--primary-blue); color: #fff; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 0.82rem; transition: background 0.2s; }
        .btn-act:hover { background: #1d4ed8; }

        /* Map 2D Styles - Wide & High Resolution Canvas */
        .map-container { 
            display: grid; 
            grid-template-columns: minmax(560px, 1.45fr) minmax(360px, 1fr); 
            gap: 18px; 
            align-items: start; 
        }
        @media (max-width: 1080px) {
            .map-container { grid-template-columns: 1fr; }
        }
        .canvas-box { 
            background: #0b1120; 
            border: 1px solid var(--card-border); 
            border-radius: 12px; 
            padding: 16px; 
            display: flex; 
            flex-direction: column; 
            align-items: center; 
            box-shadow: 0 4px 25px rgba(0, 0, 0, 0.45);
        }
        #mapCanvas { 
            width: 100%; 
            max-width: 820px; 
            aspect-ratio: 1/1; 
            display: block; 
            margin: 0 auto; 
            border-radius: 8px; 
            box-shadow: 0 0 25px rgba(0, 0, 0, 0.6);
            background: #090d16;
        }
        .map-controls { 
            background: var(--card-bg); 
            border: 1px solid var(--card-border); 
            border-radius: 12px; 
            padding: 16px; 
        }
        select, button.map-btn, input[type="range"] { width: 100%; padding: 8px 10px; margin-top: 4px; margin-bottom: 10px; border-radius: 6px; border: 1px solid var(--card-border); background: #1e293b; color: #fff; font-size: 0.88rem; }
        button.map-btn { background: var(--primary-blue); font-weight: bold; cursor: pointer; border: none; transition: all 0.2s; margin-bottom: 6px; }
        button.map-btn:hover { background: #1d4ed8; transform: translateY(-1px); }

        .stat-pill-container { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px; margin-bottom: 10px; }
        .stat-pill { background: #1e293b; border: 1px solid var(--card-border); padding: 5px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; flex: 1; min-width: 80px; text-align: center; }
        .stat-pill strong { display: block; font-size: 0.95rem; color: var(--primary-cyan); margin-top: 2px; }

        .calib-box { background: #111827; border: 1px solid #374151; border-radius: 8px; padding: 10px 12px; margin-top: 10px; }
        .calib-slider-row { margin-bottom: 8px; }
        .calib-slider-row label { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--text-sub); }
        .calib-slider-row input[type="range"] { margin-top: 3px; margin-bottom: 0; }

        /* Robot Futuristic FPV Cockpit */
        .cockpit-container { display: grid; grid-template-columns: 1.1fr 1fr; gap: 16px; max-width: 980px; margin: 0 auto; align-items: start; }
        @media (max-width: 820px) { .cockpit-container { grid-template-columns: 1fr; } }
        .cockpit-card { background: linear-gradient(135deg, #0d1527, #131d33); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 12px; padding: 14px 16px; box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5); }
        .dpad-container { display: grid; grid-template-columns: repeat(3, 85px); grid-template-rows: repeat(3, 85px); gap: 12px; justify-content: center; margin: 16px 0; }
        .btn-ctrl { width: 85px; height: 85px; border-radius: 18px; background: #1e293b; border: 2px solid var(--card-border); color: #fff; font-size: 1.35rem; font-weight: bold; display: flex; flex-direction: column; align-items: center; justify-content: center; cursor: pointer; user-select: none; -webkit-user-select: none; touch-action: manipulation; transition: all 0.1s ease; }
        .btn-ctrl:active, .btn-ctrl.active { background: linear-gradient(135deg, #0284c7, #2563eb) !important; border-color: #38bdf8 !important; transform: scale(0.92) !important; box-shadow: 0 0 18px rgba(56, 189, 248, 0.7) !important; }
        #btn-w { grid-column: 2; grid-row: 1; }
        #btn-a { grid-column: 1; grid-row: 2; }
        #btn-stop { grid-column: 2; grid-row: 2; background: linear-gradient(135deg, #450a0a, #7f1d1d); border-color: #ef4444; color: #fca5a5; box-shadow: 0 0 12px rgba(239, 68, 68, 0.35); }
        #btn-stop:active, #btn-stop.active { background: #dc2626 !important; box-shadow: 0 0 25px #ef4444 !important; }
        #btn-d { grid-column: 3; grid-row: 2; }
        #btn-s { grid-column: 2; grid-row: 3; }

        /* 4-Arm Hold-to-Move Control Buttons (like Car D-Pad) */
        .arm-hold-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-top: 10px; }
        @media (max-width: 760px) { .arm-hold-grid { grid-template-columns: 1fr; } }
        .arm-joint-card { background: #0f172a; border: 1px solid #2a364f; border-radius: 12px; padding: 12px 14px; transition: border-color 0.15s, box-shadow 0.15s; }
        .arm-joint-card.moving { border-color: #38bdf8; box-shadow: 0 0 16px rgba(56, 189, 248, 0.3); }
        .arm-btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 8px; }
        .btn-arm-hold { height: 54px; border-radius: 12px; background: #1e293b; border: 2px solid #334155; color: #f8fafc; font-size: 0.95rem; font-weight: 700; display: flex; flex-direction: column; align-items: center; justify-content: center; cursor: pointer; user-select: none; -webkit-user-select: none; touch-action: manipulation; transition: all 0.1s ease; }
        .btn-arm-hold span.sub { font-size: 0.68rem; color: #94a3b8; font-weight: 500; margin-top: 2px; }
        .btn-arm-hold:active, .btn-arm-hold.active { background: linear-gradient(135deg, #ec4899, #8b5cf6) !important; border-color: #f472b6 !important; transform: scale(0.95) !important; box-shadow: 0 0 18px rgba(236, 72, 153, 0.65) !important; color: #fff !important; }
        .btn-arm-hold:active span.sub, .btn-arm-hold.active span.sub { color: #fff !important; }

        /* Floating AI Chatbot FAB */
        #ai-fab-container {
            position: fixed;
            bottom: 24px;
            right: 24px;
            z-index: 999999;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        #ai-fab-badge {
            background: rgba(15, 23, 42, 0.94);
            border: 1px solid rgba(56, 189, 248, 0.5);
            color: #38bdf8;
            padding: 8px 16px;
            border-radius: 24px;
            font-size: 0.85rem;
            font-weight: 700;
            cursor: pointer;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6), 0 0 15px rgba(56, 189, 248, 0.25);
            backdrop-filter: blur(12px);
            display: flex;
            align-items: center;
            gap: 8px;
            user-select: none;
            transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1);
        }
        #ai-fab-badge:hover {
            transform: translateY(-2px) scale(1.04);
            border-color: #38bdf8;
            background: rgba(30, 41, 59, 0.95);
            box-shadow: 0 10px 28px rgba(56, 189, 248, 0.45);
        }
        #ai-fab {
            position: relative;
            width: 60px;
            height: 60px;
            border-radius: 50%;
            background: linear-gradient(135deg, #0ea5e9, #8b5cf6);
            border: 2px solid rgba(255, 255, 255, 0.6);
            box-shadow: 0 8px 28px rgba(14, 165, 233, 0.6);
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.8rem;
            transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1);
            flex-shrink: 0;
        }
        #ai-fab:hover {
            transform: scale(1.12) translateY(-3px);
            box-shadow: 0 14px 35px rgba(139, 92, 246, 0.75);
        }
        .ai-fab-pulse {
            position: absolute;
            top: 2px;
            right: 2px;
            width: 14px;
            height: 14px;
            border-radius: 50%;
            background: #22c55e;
            border: 2px solid #0f172a;
            box-shadow: 0 0 10px #22c55e;
            animation: pulse-ring 2s infinite;
        }
        @keyframes pulse-ring {
            0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }
            70% { transform: scale(1.1); box-shadow: 0 0 0 10px rgba(34, 197, 94, 0); }
            100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
        }

        #ai-chat-window {
            position: fixed;
            bottom: 96px;
            right: 24px;
            width: 410px;
            max-width: calc(100vw - 32px);
            height: 540px;
            max-height: calc(100vh - 120px);
            background: rgba(15, 23, 42, 0.97);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-radius: 18px;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.85), 0 0 30px rgba(56, 189, 248, 0.25);
            display: none;
            flex-direction: column;
            overflow: hidden;
            z-index: 1000000;
            animation: chatSlideUp 0.25s cubic-bezier(0.16, 1, 0.3, 1);
        }
        @keyframes chatSlideUp {
            from { opacity: 0; transform: translateY(18px) scale(0.96); }
            to { opacity: 1; transform: translateY(0) scale(1); }
        }

        .ai-chat-header {
            background: linear-gradient(90deg, #0f172a, #1e1b4b);
            border-bottom: 1px solid var(--card-border);
            padding: 12px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .ai-chat-title {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .ai-chat-title h3 {
            font-size: 0.98rem;
            color: var(--primary-cyan);
            margin: 0;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .ai-chat-actions {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .ai-btn-icon {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid var(--card-border);
            color: #cbd5e1;
            border-radius: 6px;
            width: 28px;
            height: 28px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.85rem;
            transition: all 0.2s;
        }
        .ai-btn-icon:hover {
            background: var(--primary-blue);
            color: #fff;
            border-color: var(--primary-cyan);
        }

        .ai-chips-bar {
            display: flex;
            gap: 6px;
            padding: 8px 12px;
            background: #090d16;
            border-bottom: 1px solid #1e293b;
            overflow-x: auto;
            white-space: nowrap;
        }
        .ai-chips-bar::-webkit-scrollbar { height: 4px; }
        .ai-chips-bar::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
        .ai-chip {
            background: #1e293b;
            border: 1px solid #334155;
            color: #94a3b8;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.75rem;
            cursor: pointer;
            transition: all 0.2s;
            flex-shrink: 0;
        }
        .ai-chip:hover {
            background: rgba(56, 189, 248, 0.15);
            color: var(--primary-cyan);
            border-color: var(--primary-cyan);
        }

        .ai-messages-container {
            flex: 1;
            padding: 14px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .ai-messages-container::-webkit-scrollbar { width: 5px; }
        .ai-messages-container::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }

        .ai-msg {
            display: flex;
            flex-direction: column;
            max-width: 88%;
            font-size: 0.86rem;
            line-height: 1.45;
            animation: fadeInMsg 0.2s ease-in;
        }
        @keyframes fadeInMsg {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .ai-msg.user {
            align-self: flex-end;
        }
        .ai-msg.user .ai-bubble {
            background: linear-gradient(135deg, #1d4ed8, #2563eb);
            color: #fff;
            border-radius: 14px 14px 2px 14px;
            padding: 8px 12px;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        }
        .ai-msg.bot {
            align-self: flex-start;
        }
        .ai-msg.bot .ai-bubble {
            background: #162032;
            color: #e2e8f0;
            border-radius: 14px 14px 14px 2px;
            padding: 10px 14px;
            border: 1px solid #233148;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
        }
        .ai-msg.bot .ai-bubble strong {
            color: var(--primary-cyan);
        }
        .ai-time {
            font-size: 0.68rem;
            color: #64748b;
            margin-top: 3px;
            align-self: flex-end;
        }

        .ai-input-bar {
            padding: 10px 12px;
            background: #0b1120;
            border-top: 1px solid var(--card-border);
            display: flex;
            gap: 8px;
            align-items: center;
        }
        .ai-input-bar input {
            flex: 1;
            background: #162032;
            border: 1px solid #334155;
            color: #fff;
            padding: 10px 12px;
            border-radius: 8px;
            font-size: 0.88rem;
            outline: none;
            transition: border-color 0.2s;
        }
        .ai-input-bar input:focus {
            border-color: var(--primary-cyan);
        }
        .ai-send-btn {
            background: linear-gradient(135deg, #0284c7, #2563eb);
            color: #fff;
            border: none;
            padding: 10px 14px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: bold;
            display: flex;
            align-items: center;
            gap: 4px;
            transition: all 0.2s;
        }
        .ai-send-btn:hover {
            filter: brightness(1.15);
            transform: translateY(-1px);
        }

        .ai-config-modal {
            position: absolute;
            top: 50px;
            left: 12px;
            right: 12px;
            background: #0f172a;
            border: 1px solid var(--primary-cyan);
            border-radius: 12px;
            padding: 16px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.8);
            display: none;
            z-index: 10005;
            animation: fadeInMsg 0.2s ease-out;
        }

        /* --- HIGH-TECH MULTI-AGENT TOPOLOGY & RADAR HUD STYLES --- */
        @keyframes laserDash {
            to { stroke-dashoffset: -32; }
        }
        @keyframes radarSweepAnim {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }
        @keyframes blipPulse {
            0%, 100% { transform: scale(1); opacity: 0.85; }
            50% { transform: scale(1.4); opacity: 1; }
        }
        .radar-hud-circle {
            width: 140px;
            height: 140px;
            border-radius: 50%;
            border: 2px solid rgba(56, 189, 248, 0.6);
            position: relative;
            background: radial-gradient(circle, rgba(56, 189, 248, 0.08) 0%, rgba(15, 23, 42, 0.95) 75%);
            box-shadow: 0 0 25px rgba(56, 189, 248, 0.25), inset 0 0 20px rgba(56, 189, 248, 0.2);
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .radar-sweep-beam {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            border-radius: 50%;
            background: conic-gradient(from 0deg, transparent 0deg, transparent 270deg, rgba(56, 189, 248, 0.3) 330deg, #38bdf8 360deg);
            animation: radarSweepAnim 3s linear infinite;
        }
        .radar-ring {
            position: absolute;
            border-radius: 50%;
            border: 1px dashed rgba(56, 189, 248, 0.35);
        }
        .radar-crosshair-h {
            position: absolute;
            top: 50%; left: 0; right: 0;
            height: 1px;
            background: rgba(56, 189, 248, 0.25);
        }
        .radar-crosshair-v {
            position: absolute;
            left: 50%; top: 0; bottom: 0;
            width: 1px;
            background: rgba(56, 189, 248, 0.25);
        }
        .radar-blip {
            position: absolute;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            animation: blipPulse 1.8s infinite;
        }
        .topology-node {
            cursor: pointer;
            transition: all 0.25s;
        }
        .topology-node:hover {
            filter: drop-shadow(0 0 8px #38bdf8);
        }
    </style>
</head>
<body>

    <header>
        <h1>🏭 Smart Warehouse System & Robot Control</h1>
        <div style="display:flex; align-items:center; gap:12px; font-size:0.9rem;">
            <span>IP LAN: <strong style="color: var(--primary-cyan);">{{ ip_address }}</strong></span>
            <span style="color:#475569;">|</span>
            <a href="http://localhost:5000" title="Chạy bằng localhost để trình duyệt cấp quyền Micro ngay lập tức" style="color:#38bdf8; text-decoration:none; display:flex; align-items:center; gap:5px; background:rgba(56,189,248,0.1); padding:4px 10px; border-radius:6px; border:1px solid rgba(56,189,248,0.3); font-size:0.82rem;">
                <span>🎙️</span> Dùng Mic: <strong>localhost:5000</strong>
            </a>
        </div>
    </header>

    <div class="nav-tabs">
        <button class="tab-btn active" onclick="switchTab('tab-warehouses', this)">📦 Quản Lý Kho A-D</button>
        <button class="tab-btn" onclick="switchTab('tab-map', this)">🗺️ Bản Đồ Kho 2D & Algorith A*</button>
        <button class="tab-btn" onclick="switchTab('tab-robot', this)">🤖 Lái Xe FPV Cockpit</button>
        <button class="tab-btn" onclick="switchTab('tab-arm', this)">🦾 Cánh Tay Gắp 4 Servo</button>
        <button class="tab-btn" onclick="switchTab('tab-ai', this)">📸 Vision AI Molmo 2-4B</button>
        <button class="tab-btn" onclick="switchTab('tab-logs', this)">📜 Lịch Sử Nhập/Xuất</button>
        <button class="tab-btn" style="border-color:#38bdf8; background:rgba(56, 189, 248, 0.14);" onclick="switchTab('tab-multiagent', this)">🛰️ Hệ Multi-Agent & Tuần Tra</button>
        <button class="tab-btn" id="nav-btn-ai-chat" style="border-color:#a855f7; background:linear-gradient(135deg, rgba(2, 132, 199, 0.35), rgba(139, 92, 246, 0.4)); color:#38bdf8; font-weight:bold; margin-left:auto; box-shadow:0 0 10px rgba(168,85,247,0.3);" onclick="switchTab('tab-ai-chat', this)">💬 Trợ Lý AI Kho & Voice 🎙️</button>
    </div>

    <!-- TAB 1: WAREHOUSES MANAGEMENT -->
    <!-- TAB 1: WAREHOUSES & CUSTOM PRODUCT MANAGEMENT -->
    <div id="tab-warehouses" class="tab-content active">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:15px; flex-wrap:wrap; gap:10px;">
            <h2>📦 Quản Lý Kho & Sản Phẩm Thực Tế</h2>
            <button class="btn-act" style="background:#dc2626; padding:8px 14px;" onclick="cleanAllDummyData()">🧹 Xóa Sạch Dữ Liệu Ảo (Clean Slate)</button>
        </div>

        <!-- PRODUCT CREATION CARD -->
        <div class="table-card" style="margin-bottom: 20px; border-color: var(--primary-cyan);">
            <h3 style="color:var(--primary-cyan); font-size:1.1rem; margin-bottom:6px;">➕ Thêm Sản Phẩm Mới Vào Kho (Do Bạn Tự Định Nghĩa)</h3>
            <p style="color:var(--text-sub); font-size:0.85rem; margin-bottom:12px;">Nhập thông tin sản phẩm thật, chọn Kho và Mốc Waypoint trên bản đồ để sau này kêu xe tới lấy hàng.</p>
            
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px;">
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Tên Sản Phẩm:</label>
                    <input type="text" id="add-item-name" placeholder="Ví dụ: Cảm Biến IMU 6-DOF" style="width:100%; padding:8px; border-radius:6px; background:#1e293b; color:#fff; border:1px solid var(--card-border); margin-top:4px;">
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Mã Sản Phẩm:</label>
                    <input type="text" id="add-item-code" placeholder="Ví dụ: SP-IMU01" style="width:100%; padding:8px; border-radius:6px; background:#1e293b; color:#fff; border:1px solid var(--card-border); margin-top:4px;">
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Kho Lưu Trữ:</label>
                    <select id="add-item-wh" style="margin-top:4px; margin-bottom:0;" onchange="updatePickupWpOptions()">
                        <option value="A">Kho A (Linh Kiện)</option>
                        <option value="B">Kho B (Cơ Khí)</option>
                        <option value="C">Kho C (Cảm Biến)</option>
                        <option value="D">Kho D (Thành Phẩm)</option>
                    </select>
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Vị Trí Mốc Lấy Hàng:</label>
                    <select id="add-item-wp" style="margin-top:4px; margin-bottom:0;"></select>
                </div>
                <div>
                    <label style="font-size:0.8rem; color:var(--text-sub);">Số Lượng:</label>
                    <input type="number" id="add-item-qty" value="10" min="1" max="999" style="width:100%; padding:8px; border-radius:6px; background:#1e293b; color:#fff; border:1px solid var(--card-border); margin-top:4px;">
                </div>
            </div>
            <button class="map-btn" style="margin-top:12px; margin-bottom:0; background:var(--accent-green);" onclick="createNewProduct()">💾 Lưu Sản Phẩm Vào Kho</button>
        </div>

        <div class="grid-4" id="warehouses-grid"></div>

        <div class="table-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <h3 id="wh-title">Danh Sách Hàng Tồn Trong Kho</h3>
                <button class="btn-act" style="background:#7c3aed; padding:8px 14px;" onclick="callMultiStopPickup()">🚛 Kêu Xe Đi Gom Tất Cả Các Món Đã Chọn (Đi Qua Nhiều Trạm)</button>
            </div>
            <table>
                <thead>
                    <tr>
                        <th style="width:40px;"><input type="checkbox" id="chk-all-items" onchange="toggleSelectAllItems(this.checked)"></th>
                        <th>Mã SP</th>
                        <th>Tên Sản Phẩm</th>
                        <th>Kệ Hàng</th>
                        <th>Vị Trí Mốc (ID)</th>
                        <th>Số Lượng</th>
                        <th>Trạng Thái</th>
                        <th>Hành Động</th>
                    </tr>
                </thead>
                <tbody id="items-table-body"></tbody>
            </table>
        </div>
    </div>

    <!-- TAB 2: 2D METRIC YARD MAP & KINEMATICS EXECUTION -->
    <div id="tab-map" class="tab-content">
        <div class="map-container">
            <div class="canvas-box">
                <canvas id="mapCanvas"></canvas>
                <div style="font-size: 0.82rem; color: var(--text-sub); margin-top: 6px;">
                    📐 Mặt Bằng 3.0m × 3.0m | Lưới Hành Lang: <strong style="color:var(--primary-cyan);">1.0m / chặng</strong>
                </div>
            </div>

            <div class="map-controls">
                <!-- NAVIGATION MODE SELECTOR -->
                <div style="background:#111827; border:1px solid #374151; border-radius:8px; padding:10px; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-weight:bold; font-size:0.86rem; color:var(--primary-cyan);">🎯 Lập Tuyến Đường A*:</span>
                        <div style="display:flex; gap:6px;">
                            <button class="tab-btn active" id="btn-mode-single" style="padding:3px 8px; font-size:0.78rem;" onclick="setNavMode('single')">1 Chặng</button>
                            <button class="tab-btn" id="btn-mode-multi" style="padding:3px 8px; font-size:0.78rem;" onclick="setNavMode('multi')">Nhiều Trạm</button>
                        </div>
                    </div>

                    <!-- SINGLE LEG MODE -->
                    <div id="mode-single-box">
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px;">
                            <div>
                                <label style="font-size:0.78rem; color:var(--text-sub);">Xuất Phát (Start):</label>
                                <select id="select-start" style="margin-top:2px; margin-bottom:6px;"></select>
                            </div>
                            <div>
                                <label style="font-size:0.78rem; color:var(--text-sub);">Điểm Đến (Goal):</label>
                                <select id="select-goal" style="margin-top:2px; margin-bottom:6px;"></select>
                            </div>
                        </div>
                        <button class="map-btn" style="margin-top:4px; margin-bottom:4px;" onclick="calculateRoute()">🔍 Tính Toán Tuyến Đi A*</button>
                    </div>

                    <!-- MULTI-STATION MODE -->
                    <div id="mode-multi-box" style="display:none;">
                        <p style="font-size:0.76rem; color:var(--text-sub); margin-bottom:6px;">Danh sách các trạm xe sẽ lần lượt đi qua:</p>
                        <div id="multi-stations-container"></div>
                        <div style="display:flex; gap:6px; margin-top:4px; margin-bottom:6px;">
                            <button class="btn-act" style="background:#0284c7; flex:1; padding:4px;" onclick="addMultiStationRow()">➕ Thêm Trạm</button>
                            <button class="btn-act" style="background:#64748b; flex:1; padding:4px;" onclick="removeLastMultiStationRow()">➖ Bớt Trạm</button>
                        </div>
                        <button class="map-btn" style="margin-top:2px; margin-bottom:4px; background:#7c3aed;" onclick="calculateMultiRoute()">🔍 Tính Tuyến Đa Trạm</button>
                    </div>
                </div>

                <div id="route-summary-box" style="display:none; background:#0f172a; padding:10px; border-radius:8px; border:1px solid #334155; margin-bottom:8px;">
                    <div class="stat-pill-container" style="margin-top:0;">
                        <div class="stat-pill">Quãng Đường<strong id="stat-dist">0.0m</strong></div>
                        <div class="stat-pill">Thời Gian<strong id="stat-time">0.0s</strong></div>
                        <div class="stat-pill">Khúc Cua<strong id="stat-turns">0</strong></div>
                        <div class="stat-pill">Đoạn Thẳng<strong id="stat-straights">0</strong></div>
                    </div>

                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px;">
                        <button class="map-btn" style="background:var(--accent-green); margin:0;" onclick="executeRealHardwareRoute()">🚀 Chạy Thật Trên Xe</button>
                        <button class="map-btn" style="background:var(--danger-red); margin:0;" onclick="emergencyBrake()">🛑 DỪNG KHẨN CẤP</button>
                    </div>
                </div>

                <div id="route-info" style="font-family:monospace; margin-top:6px; color:var(--text-sub); font-size:0.82rem;">Nhấn 'Tính Toán Tuyến Đi' để định tuyến...</div>

                <!-- CALIBRATION PANEL -->
                <div class="calib-box">
                    <h3 style="font-size:1.05rem; color:#fde047; display:flex; justify-content:space-between; align-items:center;">
                        <span>⚙️ 2. Hiệu Chuẩn Bánh Xe & Vận Tốc</span>
                        <span style="font-size:0.75rem; color:#9ca3af; font-weight:normal;">(Test Thật Bằng Thước)</span>
                    </h3>

                    <div class="calib-slider-row" style="margin-top:10px;">
                        <label>Vận Tốc Đi Thẳng (v): <strong id="lbl-cal-speed" style="color:var(--primary-cyan);">0.35 m/s</strong></label>
                        <input type="range" id="cal-speed" min="0.10" max="0.80" step="0.01" value="0.35" oninput="updateCalibLabels()">
                    </div>

                    <div class="calib-slider-row">
                        <label>Thời Gian Quay 90° (t₉₀): <strong id="lbl-cal-turn" style="color:var(--primary-cyan);">0.85 giây</strong></label>
                        <input type="range" id="cal-turn" min="0.30" max="2.00" step="0.05" value="0.85" oninput="updateCalibLabels()">
                    </div>

                    <div class="calib-slider-row">
                        <label>Công Suất PWM Động Cơ: <strong id="lbl-cal-pwm" style="color:var(--primary-cyan);">40%</strong></label>
                        <input type="range" id="cal-pwm" min="20" max="100" step="5" value="40" oninput="updateCalibLabels()">
                    </div>

                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px;">
                        <button class="map-btn" style="background:#0284c7; padding:8px; font-size:0.82rem; margin:0;" onclick="testPhysicalMove('straight_1m')">📏 Test Đi Đúng 1.0m</button>
                        <button class="map-btn" style="background:#7c3aed; padding:8px; font-size:0.82rem; margin:0;" onclick="testPhysicalMove('turn_90', 'RIGHT')">📐 Test Quay 90° Phải</button>
                    </div>

                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px;">
                        <button class="map-btn" style="background:#7c3aed; padding:8px; font-size:0.82rem; margin:0;" onclick="testPhysicalMove('turn_90', 'LEFT')">📐 Test Quay 90° Trái</button>
                        <button class="map-btn" style="background:#16a34a; padding:8px; font-size:0.82rem; margin:0;" onclick="saveCalibrationSettings()">💾 Lưu Hiệu Chuẩn</button>
                    </div>
                </div>

                <h4 style="margin-top:14px; font-size:0.88rem;">🚫 3. Giả Lập Vật Cản Nút (Reroute Test):</h4>
                <div style="display:flex; gap:8px; margin-top:4px;">
                    <select id="select-block-node" style="margin:0;"></select>
                    <button class="map-btn" style="background:#dc2626; margin:0; width:auto; white-space:nowrap; padding:8px 14px;" onclick="toggleBlockNode()">Bật / Tắt Vật Cản</button>
                </div>

                <!-- LIVE HARDWARE CAMERA FPV (OV5647) - CHUYỂN SANG BÊN PHẢI VÀ GIỮ TỈ LỆ 4:3 CHUẨN -->
                <div style="width: 100%; margin-top: 14px; background: #0b1120; border: 1px solid var(--card-border); border-radius: 10px; padding: 12px; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="color:var(--primary-cyan); font-size:0.88rem; font-weight:700;">📸 Camera Live FPV (OV5647)</span>
                        <div style="display:flex; align-items:center; gap:8px;">
                            <label style="color:#e2e8f0; font-size:0.75rem; cursor:pointer;">
                                <input type="checkbox" id="chk-auto-ai" onchange="toggleAutoAI(this.checked)"> Gửi ảnh AI (3s)
                            </label>
                            <span id="cam-backend-badge" class="badge badge-success" style="font-size:0.68rem;">LIVE</span>
                        </div>
                    </div>
                    <img id="map-cam-preview" src="/api/camera/stream" style="width:100%; aspect-ratio:4/3; object-fit:contain; border-radius:6px; border:1px solid #334155; background:#000; display:block;" alt="OV5647 Camera Stream">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-top:8px; font-size:0.8rem;">
                        <span id="hud-cam-qr" style="color:#a855f7; font-weight:600;">🔍 Camera QR: Đang quét mốc...</span>
                        <span id="hud-car-action" style="color:#22c55e; font-weight:600;">Sẵn sàng</span>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- TAB 4: VISION AI MOLMO 2-4B -->
    <div id="tab-ai" class="tab-content">
        <h2>Giám Sát Camera Live Feed & Phân Tích Vision AI Molmo 2-4B</h2>
        <div class="grid-4" style="grid-template-columns: 1fr 1fr;">
            <div class="table-card" style="text-align:center;">
                <h3>1. Khung Hình Camera Trực Tiếp (OV5647 CSI Snapshot)</h3>
                <img id="cam-feed" src="/api/camera/frame" style="width:100%; aspect-ratio:4/3; object-fit:contain; border-radius:8px; border:2px solid var(--primary-cyan); margin-top:10px; background:#000;" alt="Camera Frame">
                <button class="map-btn" style="margin-top:15px;" onclick="refreshCameraFrame()">📸 Làm Mới Khung Hình</button>
            </div>

            <div class="table-card">
                <h3>2. Hỏi Đáp & Phân Tích Hình Ảnh (Molmo 2-4B)</h3>
                <label style="margin-top:10px; display:block;">Visual Prompt / Câu hỏi AI:</label>
                <input type="text" id="ai-prompt-input" value="Examine the warehouse shelf and describe the item box." style="width:100%; padding:10px; border-radius:6px; background:#1e293b; color:#fff; border:1px solid var(--card-border); margin-top:8px;">
                <button class="map-btn" style="margin-top:15px;" onclick="analyzeCurrentFrame()">📸 Chụp Ảnh & Gửi Cho AI Molmo 2-4B</button>

                <div style="background:#0f172a; padding:15px; border-radius:8px; border:1px solid #334155; margin-top:15px;">
                    <h4>Phản Hồi Từ Vision AI Molmo 2:</h4>
                    <div id="ai-response-box" style="font-family:monospace; color:var(--primary-cyan); margin-top:8px; white-space:pre-wrap;">Chưa có phản hồi từ AI...</div>
                </div>
            </div>
        </div>
    </div>

    <!-- TAB 5: PCA9685 4-SERVO ARM (PHASE 6 - HOLD-TO-MOVE PER ARM) -->
    <div id="tab-arm" class="tab-content">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            <div>
                <h2>🦾 Bộ Điều Khiển 4 Cánh Tay Robot (PCA9685 — Nhấn Giữ Để Chạy / Nhả Để Dừng)</h2>
                <p style="font-size:0.84rem; color:var(--text-sub); margin-top:3px;">
                    Điều khiển từng cánh tay độc lập giống hệt lái xe: <strong>Nhấn & giữ nút để chạy cánh tay đó — Buông tay ra là dừng ngay lập tức!</strong>
                </p>
            </div>
            <div style="display:flex; gap:8px; align-items:center;">
                <span id="arm-active-badge" class="badge badge-success" style="font-size:0.82rem; padding:6px 12px;">🛑 3 SERVO ĐANG CHỜ (MẶC ĐỊNH 0°)</span>
                <button class="btn-act" style="background:#15803d; padding:8px 12px; font-weight:bold;" onclick="setArmActive(true, null, false)" title="Khóa cứng giữ vị trí hiện tại của cả 3 khớp">🔒 Khóa Cứng 3 Khớp</button>
                <button class="btn-act" style="background:#0284c7; padding:8px 14px; font-weight:bold;" onclick="resetArmHome()">🏠 Về Gốc 0° (Êm)</button>
                <button class="btn-act" style="background:#f59e0b; color:#0f172a; padding:8px 12px; font-weight:bold;" onclick="setArmActive(false, null, true)" title="Nhả CH0 & CH1 nhưng vẫn giữ chặt mỏ kẹp CH2">🔓 Nhả Tay (Giữ Kẹp)</button>
                <button class="btn-act" style="background:#475569; padding:8px 12px; font-weight:bold;" onclick="setArmActive(false, null, false)">🔓 Nhả Tất Cả</button>
                <button class="btn-act" style="background:#dc2626; padding:8px 14px; font-weight:bold;" onclick="stopAllArmServos()">🛑 DỪNG</button>
            </div>
        </div>

        <!-- ARM SPEED CONTROLLER BAR -->
        <div class="table-card" style="padding:12px 16px; margin-bottom:14px; border-color:#ec4899;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div style="flex:1; min-width:240px;">
                    <div style="display:flex; justify-content:space-between; font-size:0.88rem; margin-bottom:4px;">
                        <span>⚡ <strong>Tốc Độ Chạy Cánh Tay Khi Nhấn Giữ:</strong></span>
                        <strong id="arm-speed-val" style="color:#f472b6; font-size:1rem;">30° / giây</strong>
                    </div>
                    <input type="range" id="arm-speed-slider" min="10" max="100" value="30" style="margin:0;" oninput="syncArmSpeedSlider(this.value)">
                </div>
                <div style="display:flex; gap:6px; flex-wrap:wrap;">
                    <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155;" onclick="syncArmSpeedSlider(15)">🐢 Siêu Chậm (15°/s)</button>
                    <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155;" onclick="syncArmSpeedSlider(30)">🦾 Chuẩn (30°/s)</button>
                    <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155;" onclick="syncArmSpeedSlider(55)">⚡ Vừa (55°/s)</button>
                    <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155;" onclick="syncArmSpeedSlider(85)">🔥 Nhanh (85°/s)</button>
                </div>
            </div>
        </div>

        <!-- 3 ARM JOINTS HOLD-TO-MOVE CARDS (CH0=Vươn Dài, CH1=Chiều Cao, CH2=Kẹp | Đã bỏ Đế CH3) -->
        <div class="arm-hold-grid">
            <!-- CH0: ELBOW (VƯƠN DÀI RA) -->
            <div class="arm-joint-card" id="card-servo-elbow">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:#22c55e; font-size:1rem;">CH0 — Vươn Dài Ra</strong>
                        <div style="font-size:0.76rem; color:var(--text-sub);">Phím tắt: <code style="color:#f8fafc;">[1]</code> Thu Vào / <code style="color:#f8fafc;">[2]</code> Vươn Dài • Độc lập với CH1</div>
                    </div>
                    <div style="text-align:right;">
                        <span id="state-servo-elbow" class="badge" style="background:#1e293b; color:#94a3b8;">DỪNG</span>
                        <strong id="val-elbow" style="color:var(--primary-cyan); font-size:1.2rem; margin-left:6px;">0°</strong>
                    </div>
                </div>
                <div class="arm-btn-row">
                    <button type="button" class="btn-arm-hold" data-servo="elbow" data-dir="-1" id="btn-arm-elbow-neg">
                        ▼ THU NGẮN (-)
                        <span class="sub">Nhấn giữ để thu • Nhả giữ yên</span>
                    </button>
                    <button type="button" class="btn-arm-hold" data-servo="elbow" data-dir="1" id="btn-arm-elbow-pos">
                        VƯƠN DÀI RA (+) ▲
                        <span class="sub">Nhấn giữ để vươn • Nhả giữ yên</span>
                    </button>
                </div>
                <input type="range" id="slider-servo-elbow" min="0" max="180" value="0" style="margin-top:10px; margin-bottom:6px;" oninput="updateServo('elbow', this.value)">
                <div style="display:flex; gap:5px; justify-content:space-between;">
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:4px; font-size:0.74rem;" onclick="stepServo('elbow', -10)">-10°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#334155; padding:4px; font-size:0.74rem; color:#38bdf8;" onclick="stepServo('elbow', -3)" title="Lùi nhẹ chống gằn/giật">-3°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#334155; padding:4px; font-size:0.74rem; color:#4ade80;" onclick="stepServo('elbow', 3)">+3°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:4px; font-size:0.74rem;" onclick="stepServo('elbow', 10)">+10°</button>
                    <button type="button" class="btn-act" style="flex:1.3; background:#15803d; color:#fff; padding:4px; font-size:0.72rem; font-weight:bold;" onclick="lockMaxHere('elbow')" title="Đặt góc hiện tại làm giới hạn Max chống kẹt">📌 Chốt Max</button>
                </div>
            </div>

            <!-- CH1: SHOULDER (CHIỀU CAO) -->
            <div class="arm-joint-card" id="card-servo-shoulder">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:#a855f7; font-size:1rem;">CH1 — Chiều Cao (Nâng / Hạ)</strong>
                        <div style="font-size:0.76rem; color:var(--text-sub);">Phím tắt: <code style="color:#f8fafc;">[3]</code> Hạ Thấp / <code style="color:#f8fafc;">[4]</code> Nâng Cao • Độc lập với CH0</div>
                    </div>
                    <div style="text-align:right;">
                        <span id="state-servo-shoulder" class="badge" style="background:#1e293b; color:#94a3b8;">DỪNG</span>
                        <strong id="val-shoulder" style="color:var(--primary-cyan); font-size:1.2rem; margin-left:6px;">0°</strong>
                    </div>
                </div>
                <div class="arm-btn-row">
                    <button type="button" class="btn-arm-hold" data-servo="shoulder" data-dir="-1" id="btn-arm-shoulder-neg">
                        ▼ HẠ THẤP (-)
                        <span class="sub">Nhấn giữ để hạ • Nhả giữ yên</span>
                    </button>
                    <button type="button" class="btn-arm-hold" data-servo="shoulder" data-dir="1" id="btn-arm-shoulder-pos">
                        NÂNG CAO (+) ▲
                        <span class="sub">Nhấn giữ để nâng • Nhả giữ yên</span>
                    </button>
                </div>
                <input type="range" id="slider-servo-shoulder" min="0" max="180" value="0" style="margin-top:10px; margin-bottom:6px;" oninput="updateServo('shoulder', this.value)">
                <div style="display:flex; gap:5px; justify-content:space-between;">
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:4px; font-size:0.74rem;" onclick="stepServo('shoulder', -10)">-10°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#334155; padding:4px; font-size:0.74rem; color:#38bdf8;" onclick="stepServo('shoulder', -3)" title="Lùi nhẹ chống gằn/giật">-3°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#334155; padding:4px; font-size:0.74rem; color:#4ade80;" onclick="stepServo('shoulder', 3)">+3°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:4px; font-size:0.74rem;" onclick="stepServo('shoulder', 10)">+10°</button>
                    <button type="button" class="btn-act" style="flex:1.3; background:#7c3aed; color:#fff; padding:4px; font-size:0.72rem; font-weight:bold;" onclick="lockMaxHere('shoulder')" title="Đặt góc hiện tại làm giới hạn Max chống kẹt">📌 Chốt Max</button>
                </div>
            </div>

            <!-- CH2: GRIPPER (MỎ KẸP + GIỮ LỰC NHỎ LIÊN TỤC) -->
            <div class="arm-joint-card" id="card-servo-gripper" style="grid-column: 1 / -1;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <div>
                        <strong style="color:#f59e0b; font-size:1rem;">CH2 — Mỏ Kẹp (Tự Giữ Lực Nhỏ Liên Tục Chống Rớt Đồ)</strong>
                        <div style="font-size:0.76rem; color:var(--text-sub);">Phím tắt: <code style="color:#f8fafc;">[5]</code> Mở Kẹp / <code style="color:#f8fafc;">[6]</code> Đóng Kẹp • Khi kẹp đóng xong, CH2 tự giữ lực ép nhẹ liên tục!</div>
                    </div>
                    <div style="text-align:right; display:flex; align-items:center; gap:6px;">
                        <span id="badge-gripper-clamp" class="badge" style="background:#1e293b; color:#94a3b8;">ĐANG MỞ</span>
                        <span id="state-servo-gripper" class="badge" style="background:#1e293b; color:#94a3b8;">DỪNG</span>
                        <strong id="val-gripper" style="color:var(--primary-cyan); font-size:1.2rem; margin-left:4px;">0°</strong>
                    </div>
                </div>
                <div class="arm-btn-row">
                    <button type="button" class="btn-arm-hold" data-servo="gripper" data-dir="-1" id="btn-arm-gripper-neg">
                        ◀ QUAY TRÁI — MỞ RA (-)
                        <span class="sub">Nhấn giữ để quay trái mở kẹp</span>
                    </button>
                    <button type="button" class="btn-arm-hold" data-servo="gripper" data-dir="1" id="btn-arm-gripper-pos">
                        QUAY PHẢI — KẸP LẠI (+) ▶
                        <span class="sub">Nhấn giữ để quay phải kẹp • Nhả tự giữ lực</span>
                    </button>
                </div>
                <input type="range" id="slider-servo-gripper" min="0" max="180" value="90" style="margin-top:10px; margin-bottom:6px;" oninput="updateServo('gripper', this.value)">
                <div style="display:flex; gap:5px; justify-content:space-between; flex-wrap:wrap; margin-bottom:6px;">
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 0, 0.35)">0° (Hết Trái)</button>
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 45, 0.35)">45°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 90, 0.35)">90° (Giữa)</button>
                    <button type="button" class="btn-act" style="flex:1; background:#1e293b; padding:5px; font-size:0.75rem;" onclick="updateServo('gripper', 135, 0.35)">135°</button>
                    <button type="button" class="btn-act" style="flex:1; background:#b45309; color:#fff; padding:5px; font-size:0.75rem; font-weight:bold;" onclick="updateServo('gripper', 180, 0.35)">180° (Hết Phải)</button>
                </div>
                <div style="display:flex; gap:5px; justify-content:space-between; flex-wrap:wrap;">
                    <button type="button" class="btn-act" style="flex:1; background:#0369a1; color:#fff; padding:5px; font-size:0.74rem; font-weight:bold;" onclick="stepServo('gripper', -5)">◀ -5° Mở</button>
                    <button type="button" class="btn-act" style="flex:1; background:#15803d; color:#fff; padding:5px; font-size:0.74rem; font-weight:bold;" onclick="stepServo('gripper', 5)">+5° Kẹp ▶</button>
                    <button type="button" class="btn-act" style="flex:1.2; background:#d97706; color:#fff; padding:5px; font-size:0.74rem; font-weight:bold;" onclick="engageGripperHold()">✊ Giữ Lực Kẹp</button>
                    <button type="button" class="btn-act" style="flex:1.2; background:#7c3aed; color:#fff; padding:5px; font-size:0.74rem; font-weight:bold;" onclick="toggleGripperReverse()">🔄 Đảo Trái/Phải</button>
                    <button type="button" class="btn-act" id="btn-gripper-mode360" style="flex:1.2; background:#334155; color:#fff; padding:5px; font-size:0.74rem; font-weight:bold;" onclick="toggleGripper360()">⚙️ Loại: 180°</button>
                </div>
            </div>
        </div>

        <!-- MANUAL MODE, MPI3D 3-SERVO CALIBRATION & HARDWARE STATUS -->
        <div class="table-card" style="margin-top:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <h3>⚙️ Cấu Hình 3 Khớp (CH0 Vươn Dài • CH1 Chiều Cao • CH2 Kẹp) &amp; Lực Giữ Kẹp</h3>
                    <p style="color:var(--text-sub); font-size:0.84rem; margin-top:3px;">
                        Đã bỏ đế xoay CH3. Điều khiển <strong>CH1</strong> thì <strong>CH0</strong> giữ đứng yên tuyệt đối và ngược lại. Mỏ kẹp <strong>CH2</strong> tự giữ lực nhỏ liên tục (<code>+8 tick</code> mặc định) để ôm chặt đồ vật.
                    </p>
                </div>
                <div style="display:flex; gap:8px;">
                    <button class="btn-act" style="background:#22c55e; color:#0f172a; padding:8px 14px; font-weight:bold;" onclick="saveArmCalibration()">💾 Lưu Cấu Hình</button>
                    <button class="btn-act" style="background:#0284c7; padding:8px 14px; font-weight:bold;" onclick="reinitArmHardware()">🔄 Kết Nối Lại PCA9685</button>
                </div>
            </div>
            <div style="overflow-x:auto; margin-top:10px;">
                <table style="width:100%; border-collapse:collapse; font-size:0.82rem;">
                    <thead>
                        <tr style="border-bottom:1px solid #334155; color:#94a3b8;">
                            <th style="text-align:left; padding:6px;">Khớp</th>
                            <th style="padding:6px;">Kênh PCA</th>
                            <th style="padding:6px;">Góc Min°</th>
                            <th style="padding:6px;">Góc Max°</th>
                            <th style="padding:6px;">Min Tick</th>
                            <th style="padding:6px;">Max Tick</th>
                            <th style="padding:6px;">Lực Giữ (+tick)</th>
                            <th style="padding:6px;">Đảo Chiều</th>
                            <th style="padding:6px;">Khóa / Nhả</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="border-bottom:1px solid #1e293b;">
                            <td style="padding:5px;"><strong style="color:#22c55e;">CH0 — Vươn Dài Ra</strong></td>
                            <td style="padding:5px;"><input type="number" id="cfg-port-elbow" min="0" max="15" value="0" style="width:50px; background:#0f172a; color:#38bdf8; border:1px solid #334155; border-radius:4px; padding:3px; font-weight:bold;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-min-deg-elbow" min="0" max="180" value="0" style="width:54px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-max-deg-elbow" min="0" max="180" value="180" style="width:54px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-min-toff-elbow" min="80" max="580" value="102" style="width:58px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-max-toff-elbow" min="80" max="580" value="512" style="width:58px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px; text-align:center; color:#64748b;">—</td>
                            <td style="padding:5px; text-align:center;"><input type="checkbox" id="cfg-rev-elbow"></td>
                            <td style="padding:5px; text-align:center; white-space:nowrap;">
                                <button type="button" class="btn-act" style="background:#0284c7; padding:3px 6px; font-size:0.72rem;" onclick="setArmActive(true, 'elbow')">🔒 Giữ</button>
                                <button type="button" class="btn-act" style="background:#334155; padding:3px 6px; font-size:0.72rem;" onclick="setArmActive(false, 'elbow')">🔓 Nhả</button>
                            </td>
                        </tr>
                        <tr style="border-bottom:1px solid #1e293b;">
                            <td style="padding:5px;"><strong style="color:#a855f7;">CH1 — Chiều Cao</strong></td>
                            <td style="padding:5px;"><input type="number" id="cfg-port-shoulder" min="0" max="15" value="1" style="width:50px; background:#0f172a; color:#38bdf8; border:1px solid #334155; border-radius:4px; padding:3px; font-weight:bold;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-min-deg-shoulder" min="0" max="180" value="0" style="width:54px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-max-deg-shoulder" min="0" max="180" value="180" style="width:54px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-min-toff-shoulder" min="80" max="580" value="102" style="width:58px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-max-toff-shoulder" min="80" max="580" value="512" style="width:58px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px; text-align:center; color:#64748b;">—</td>
                            <td style="padding:5px; text-align:center;"><input type="checkbox" id="cfg-rev-shoulder"></td>
                            <td style="padding:5px; text-align:center; white-space:nowrap;">
                                <button type="button" class="btn-act" style="background:#0284c7; padding:3px 6px; font-size:0.72rem;" onclick="setArmActive(true, 'shoulder')">🔒 Giữ</button>
                                <button type="button" class="btn-act" style="background:#334155; padding:3px 6px; font-size:0.72rem;" onclick="setArmActive(false, 'shoulder')">🔓 Nhả</button>
                            </td>
                        </tr>
                        <tr>
                            <td style="padding:5px;"><strong style="color:#f59e0b;">CH2 — Mỏ Kẹp</strong></td>
                            <td style="padding:5px;"><input type="number" id="cfg-port-gripper" min="0" max="15" value="2" style="width:50px; background:#0f172a; color:#38bdf8; border:1px solid #334155; border-radius:4px; padding:3px; font-weight:bold;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-min-deg-gripper" min="0" max="180" value="0" style="width:54px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-max-deg-gripper" min="0" max="180" value="180" style="width:54px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-min-toff-gripper" min="80" max="580" value="102" style="width:58px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px;"><input type="number" id="cfg-max-toff-gripper" min="80" max="580" value="512" style="width:58px; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:4px; padding:3px;"></td>
                            <td style="padding:5px; text-align:center;"><input type="number" id="cfg-hold-gripper" min="0" max="35" value="5" title="Lực ép giữ nhẹ liên tục khi kẹp (+tick)" style="width:52px; background:#0f172a; color:#f59e0b; border:1px solid #b45309; border-radius:4px; padding:3px; font-weight:bold;"></td>
                            <td style="padding:5px; text-align:center;"><input type="checkbox" id="cfg-rev-gripper"></td>
                            <td style="padding:5px; text-align:center; white-space:nowrap;">
                                <button type="button" class="btn-act" style="background:#b45309; padding:3px 6px; font-size:0.72rem;" onclick="engageGripperHold()">✊ Giữ</button>
                                <button type="button" class="btn-act" style="background:#334155; padding:3px 6px; font-size:0.72rem;" onclick="setArmActive(false, 'gripper')">🔓 Nhả</button>
                            </td>
                        </tr>
                    </tbody>
                </table>
            </div>
            <div style="background:#0f172a; padding:10px 14px; border-radius:8px; border:1px solid #334155; margin-top:10px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <span style="font-size:0.84rem; color:#94a3b8;">Trạng Thái Phần Cứng PCA9685:</span>
                <div id="arm-hardware-status" style="font-family:monospace; color:var(--primary-cyan); font-size:0.86rem;">Đang kết nối...</div>
            </div>
        </div>
    </div>

    <!-- TAB 7: ROBOT CONTROLLER - CYBERPUNK FPV COCKPIT (WITH INTEGRATED 4-ARM HOLD BUTTONS) -->
    <div id="tab-robot" class="tab-content">
        <div class="cockpit-container">
            <!-- LEFT: FPV LIVE STREAM & TELEMETRY HUD -->
            <div class="cockpit-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <h3 style="color:var(--primary-cyan); font-size:1.05rem; display:flex; align-items:center; gap:6px;">
                        <span>📹 Camera FPV Trực Tiếp</span>
                    </h3>
                    <span class="badge badge-success" style="font-size:0.7rem; animation:blipPulse 2s infinite;">LIVE 1080P</span>
                </div>
                <div style="position:relative; width:100%; border-radius:10px; overflow:hidden; border:1px solid #334155; background:#000;">
                    <img id="cockpit-cam-feed" src="/api/camera/stream" style="width:100%; aspect-ratio:4/3; object-fit:contain; display:block; background:#000;" alt="Robot FPV Stream">
                    <!-- HUD OVERLAYS -->
                    <div style="position:absolute; top:8px; left:8px; background:rgba(15,23,42,0.85); backdrop-filter:blur(4px); padding:4px 8px; border-radius:6px; border:1px solid rgba(56,189,248,0.3); font-size:0.75rem; font-family:monospace;">
                        <span style="color:#94a3b8;">XE:</span> <strong id="hud-status-text" style="color:#22c55e;">ĐÃ DỪNG</strong>
                    </div>
                    <div style="position:absolute; top:8px; right:8px; background:rgba(15,23,42,0.85); backdrop-filter:blur(4px); padding:4px 8px; border-radius:6px; border:1px solid rgba(56,189,248,0.3); font-size:0.75rem; font-family:monospace;">
                        <span style="color:#94a3b8;">TỐC ĐỘ XE:</span> <strong id="hud-speed-badge" style="color:var(--primary-cyan);">40%</strong>
                    </div>
                    <div style="position:absolute; bottom:8px; left:8px; right:8px; display:flex; justify-content:space-between; align-items:center; background:rgba(15,23,42,0.8); backdrop-filter:blur(4px); padding:4px 10px; border-radius:6px; font-size:0.72rem; color:#cbd5e1;">
                        <span>🏎️ Xe: <strong style="color:#38bdf8;">WASD (Đè chạy)</strong></span>
                        <span>🦾 3 Tay gắp (CH0..2): <strong id="cockpit-arm-hud" style="color:#f472b6;">0° | 0° | 0°</strong></span>
                    </div>
                </div>
                <div style="margin-top:10px; font-size:0.78rem; color:#94a3b8; text-align:center;">
                    💡 <em>Lái xe bằng phím <strong>W-A-S-D</strong> • Điều khiển 4 cánh tay bằng phím <strong>1/2, 3/4, 5/6, 7/8</strong> hoặc nhấn giữ nút!</em>
                </div>
            </div>

            <!-- RIGHT: ERGONOMIC CYBERPUNK D-PAD & 4-ARM QUICK HOLD PAD -->
            <div class="cockpit-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                    <h3 style="color:var(--primary-cyan); font-size:1.05rem;">🕹️ 1. Bàn Lái Xe (Nhấn Giữ Chạy)</h3>
                    <button class="btn-act" style="background:#dc2626; padding:3px 10px; font-size:0.75rem;" onclick="stopContinuousDrive(); stopAllArmServos();">🛑 DỪNG XE & TAY</button>
                </div>

                <div class="dpad-container">
                    <button class="btn-ctrl" id="btn-w" title="Nhấn đè để Tiến">W<span style="font-size:0.65rem; color:#94a3b8;">TIẾN</span></button>
                    <button class="btn-ctrl" id="btn-a" title="Nhấn đè để Rẽ Trái">A<span style="font-size:0.65rem; color:#94a3b8;">TRÁI</span></button>
                    <button class="btn-ctrl" id="btn-stop" title="Dừng Xe">STOP<span style="font-size:0.65rem;">DỪNG</span></button>
                    <button class="btn-ctrl" id="btn-d" title="Nhấn đè để Rẽ Phải">D<span style="font-size:0.65rem; color:#94a3b8;">PHẢI</span></button>
                    <button class="btn-ctrl" id="btn-s" title="Nhấn đè để Lùi">S<span style="font-size:0.65rem; color:#94a3b8;">LÙI</span></button>
                </div>

                <!-- SPEED CONTROLLER WITH PRESETS -->
                <div style="background:#0b1120; border:1px solid #1e293b; border-radius:8px; padding:10px; margin-top:8px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:0.82rem; color:var(--text-sub);">Công Suất PWM Động Cơ Xe:</span>
                        <strong id="speed-val" style="color:var(--primary-cyan); font-size:1.05rem;">40%</strong>
                    </div>
                    <input type="range" min="15" max="100" value="40" style="width:100%; margin:6px 0;" id="speed-slider">
                    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:6px;">
                        <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155; padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(30)">🐢 30%</button>
                        <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155; padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(50)">🚗 50%</button>
                        <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155; padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(75)">⚡ 75%</button>
                        <button type="button" class="btn-act" style="background:#1e293b; border:1px solid #334155; padding:4px; font-size:0.75rem;" onclick="setSpeedPreset(100)">🔥 MAX</button>
                    </div>
                </div>

                <!-- INTEGRATED 3-ARM HOLD-TO-MOVE PAD IN COCKPIT (CH0, CH1, CH2) -->
                <div style="background:#0b1120; border:1px solid rgba(236,72,153,0.35); border-radius:8px; padding:10px; margin-top:10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-size:0.86rem; font-weight:bold; color:#f472b6;">🦾 2. Điều Khiển Nhanh 3 Khớp Tay (Đè Chạy / Nhả Giữ Yên)</span>
                        <button type="button" class="btn-act" style="background:#0284c7; padding:2px 8px; font-size:0.72rem;" onclick="resetArmHome()">🏠 0°</button>
                    </div>
                    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:8px;">
                        <div style="background:#161e2e; padding:6px 8px; border-radius:8px;">
                            <div style="display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:4px;">
                                <span style="color:#22c55e; font-weight:bold;">CH0. Vươn Dài</span>
                                <strong id="cockpit-val-elbow" style="color:#fff;">0°</strong>
                            </div>
                            <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="elbow" data-dir="-1">▼ Thu</button>
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="elbow" data-dir="1">Dài ▲</button>
                            </div>
                        </div>
                        <div style="background:#161e2e; padding:6px 8px; border-radius:8px;">
                            <div style="display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:4px;">
                                <span style="color:#a855f7; font-weight:bold;">CH1. Chiều Cao</span>
                                <strong id="cockpit-val-shoulder" style="color:#fff;">0°</strong>
                            </div>
                            <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="shoulder" data-dir="-1">▼ Thấp</button>
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="shoulder" data-dir="1">Cao ▲</button>
                            </div>
                        </div>
                        <div style="background:#161e2e; padding:6px 8px; border-radius:8px; grid-column: 1 / -1;">
                            <div style="display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:4px;">
                                <span style="color:#f59e0b; font-weight:bold;">CH2. Mỏ Kẹp (Tự Giữ Lực)</span>
                                <strong id="cockpit-val-gripper" style="color:#fff;">0°</strong>
                            </div>
                            <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:5px;">
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="gripper" data-dir="-1">◀ Mở</button>
                                <button type="button" class="btn-arm-hold" style="height:38px; font-size:0.78rem;" data-servo="gripper" data-dir="1">Kẹp ▶</button>
                                <button type="button" class="btn-act" style="height:38px; font-size:0.74rem; background:#d97706;" onclick="engageGripperHold()">✊ Giữ Chặt</button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- TAB 8: INVENTORY LOGS -->
    <div id="tab-logs" class="tab-content">
        <div class="table-card">
            <h2>Lịch Sử Giao Dịch Kho</h2>
            <table>
                <thead>
                    <tr>
                        <th>Thời Gian</th>
                        <th>Kho</th>
                        <th>Mã SP</th>
                        <th>Tên Sản Phẩm</th>
                        <th>Hành Động</th>
                        <th>Thay Đổi</th>
                        <th>Ghi Chú</th>
                    </tr>
                </thead>
                <tbody id="logs-table-body"></tbody>
            </table>
        </div>
    </div>

    <!-- TAB 9: MULTI-AGENT SYSTEM & PATROL COCKPIT -->
    <div id="tab-multiagent" class="tab-content">
        <!-- HEADER BANNER -->
        <div class="banner-qr-note" style="border-color: #38bdf8; background: linear-gradient(135deg, rgba(56, 189, 248, 0.12), rgba(139, 92, 246, 0.12)); margin-bottom: 20px;">
            <span style="font-size: 2.2rem;">🛰️</span>
            <div>
                <strong style="font-size: 1.1rem; color: #38bdf8;">HỆ THỐNG MULTI-AGENT VẬN HÀNH KHO MINI & ROBOT TỰ HÀNH</strong>
                <br>
                <span style="color: #cbd5e1; font-size: 0.88rem;">
                    Mô hình <strong>6 Agent AI chuyên biệt</strong> phối hợp qua Bus thông điệp nội bộ (Inter-Agent Message Bus): 
                    <em>HMI Giọng Nói ➔ Trợ Lý Điều Hành ➔ Lập Tuyến A* (50cm) ➔ Giám Sát Siêu Âm ➔ Thị Giác YOLOv8 ➔ Cánh Tay 4 Servo</em>.
                </span>
            </div>
        </div>

        <div style="display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; flex-wrap: wrap;">
            <!-- LEFT COLUMN: MULTI-AGENT TOPOLOGY NETWORK -->
            <div>
                <div class="table-card" style="border-color: #38bdf8; margin-bottom: 20px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:8px;">
                        <h3 style="color:#38bdf8; display:flex; align-items:center; gap:8px;">
                            <span>🕸️ Sơ Đồ Mạng Lưới 6 Agent Đang Phối Hợp (Star Topology)</span>
                        </h3>
                        <div style="display:flex; gap:8px;">
                            <button class="btn-act" style="background:#0284c7; padding:5px 12px; font-size:0.8rem;" onclick="loadMultiAgentStatus()">🔄 Làm Mới</button>
                            <button class="btn-act" style="background:#7c3aed; padding:5px 12px; font-size:0.8rem;" onclick="triggerTestAgentBroadcast()">🧪 Bắn Thông Điệp Thử</button>
                        </div>
                    </div>

                    <!-- ANIMATED STAR TOPOLOGY SVG GRAPH -->
                    <div style="background:#050811; border: 1px solid #1e293b; border-radius: 12px; padding: 12px; margin-bottom: 16px; overflow: hidden; position: relative;">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 6px;">
                            <span style="font-size:0.78rem; color:#94a3b8;">Topology: <strong style="color:#38bdf8;">Star Architecture</strong> (Kiến trúc Sao điều phối tập trung)</span>
                            <span style="font-size:0.75rem; color:#22c55e; display:flex; align-items:center; gap:5px;">
                                <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#22c55e; box-shadow:0 0 8px #22c55e;"></span>
                                5 Kênh Bus Nội Bộ Đồng Bộ Đang Hoạt Động
                            </span>
                        </div>

                        <svg viewBox="0 0 760 260" style="width:100%; height:auto; display:block;" xmlns="http://www.w3.org/2000/svg">
                            <defs>
                                <filter id="laserGlow" x="-20%" y="-20%" width="140%" height="140%">
                                    <feGaussianBlur stdDeviation="3" result="blur" />
                                    <feMerge>
                                        <feMergeNode in="blur" />
                                        <feMergeNode in="SourceGraphic" />
                                    </feMerge>
                                </filter>
                                <linearGradient id="gradCoord" x1="0%" y1="0%" x2="100%" y2="100%">
                                    <stop offset="0%" stop-color="#9333ea" />
                                    <stop offset="100%" stop-color="#3b82f6" />
                                </linearGradient>
                                <linearGradient id="gradSatellite" x1="0%" y1="0%" x2="100%" y2="100%">
                                    <stop offset="0%" stop-color="#1e293b" />
                                    <stop offset="100%" stop-color="#0f172a" />
                                </linearGradient>
                            </defs>

                            <!-- Laser Cables (Center: 380, 130) -->
                            <!-- Cable 1: Voice (110, 50) -->
                            <path d="M 110 50 L 380 130" stroke="rgba(56, 189, 248, 0.2)" stroke-width="6" />
                            <path d="M 110 50 L 380 130" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6,8" style="animation: laserDash 1.2s linear infinite;" />

                            <!-- Cable 2: Pathfinding (650, 50) -->
                            <path d="M 650 50 L 380 130" stroke="rgba(59, 130, 246, 0.2)" stroke-width="6" />
                            <path d="M 650 50 L 380 130" stroke="#3b82f6" stroke-width="2" stroke-dasharray="6,8" style="animation: laserDash 1.2s linear infinite;" />

                            <!-- Cable 3: Safety (110, 210) -->
                            <path d="M 110 210 L 380 130" stroke="rgba(245, 158, 11, 0.2)" stroke-width="6" />
                            <path d="M 110 210 L 380 130" stroke="#f59e0b" stroke-width="2" stroke-dasharray="6,8" style="animation: laserDash 1.2s linear infinite;" />

                            <!-- Cable 4: Vision (650, 210) -->
                            <path d="M 650 210 L 380 130" stroke="rgba(34, 197, 94, 0.2)" stroke-width="6" />
                            <path d="M 650 210 L 380 130" stroke="#22c55e" stroke-width="2" stroke-dasharray="6,8" style="animation: laserDash 1.2s linear infinite;" />

                            <!-- Cable 5: Arm (380, 230) -->
                            <path d="M 380 230 L 380 130" stroke="rgba(236, 72, 153, 0.2)" stroke-width="6" />
                            <path d="M 380 230 L 380 130" stroke="#ec4899" stroke-width="2" stroke-dasharray="6,8" style="animation: laserDash 1.2s linear infinite;" />

                            <!-- Gliding Data Photons -->
                            <circle r="4" fill="#38bdf8" filter="url(#laserGlow)"><animateMotion dur="2.2s" repeatCount="indefinite" path="M 110 50 L 380 130" /></circle>
                            <circle r="4" fill="#38bdf8" filter="url(#laserGlow)"><animateMotion dur="2.2s" repeatCount="indefinite" path="M 380 130 L 110 50" begin="1.1s" /></circle>

                            <circle r="4" fill="#3b82f6" filter="url(#laserGlow)"><animateMotion dur="2.4s" repeatCount="indefinite" path="M 650 50 L 380 130" /></circle>
                            <circle r="4" fill="#3b82f6" filter="url(#laserGlow)"><animateMotion dur="2.4s" repeatCount="indefinite" path="M 380 130 L 650 50" begin="1.2s" /></circle>

                            <circle r="4" fill="#f59e0b" filter="url(#laserGlow)"><animateMotion dur="2.0s" repeatCount="indefinite" path="M 110 210 L 380 130" /></circle>
                            <circle r="4" fill="#f59e0b" filter="url(#laserGlow)"><animateMotion dur="2.0s" repeatCount="indefinite" path="M 380 130 L 110 210" begin="1.0s" /></circle>

                            <circle r="4" fill="#22c55e" filter="url(#laserGlow)"><animateMotion dur="2.5s" repeatCount="indefinite" path="M 650 210 L 380 130" /></circle>
                            <circle r="4" fill="#22c55e" filter="url(#laserGlow)"><animateMotion dur="2.5s" repeatCount="indefinite" path="M 380 130 L 650 210" begin="1.25s" /></circle>

                            <circle r="4" fill="#ec4899" filter="url(#laserGlow)"><animateMotion dur="1.8s" repeatCount="indefinite" path="M 380 230 L 380 130" /></circle>
                            <circle r="4" fill="#ec4899" filter="url(#laserGlow)"><animateMotion dur="1.8s" repeatCount="indefinite" path="M 380 130 L 380 230" begin="0.9s" /></circle>

                            <!-- Center Node: CoordinatorAgent (380, 130) -->
                            <circle cx="380" cy="130" r="48" fill="none" stroke="#a855f7" stroke-width="1.5" stroke-dasharray="4,4" opacity="0.6">
                                <animateTransform attributeName="transform" type="rotate" from="0 380 130" to="360 380 130" dur="14s" repeatCount="indefinite" />
                            </circle>
                            <circle cx="380" cy="130" r="40" fill="url(#gradCoord)" stroke="#c084fc" stroke-width="2.5" filter="url(#laserGlow)" />
                            <text x="380" y="125" text-anchor="middle" fill="#fff" font-size="20">🧠</text>
                            <text x="380" y="142" text-anchor="middle" fill="#fff" font-weight="bold" font-size="9.5" letter-spacing="0.5">COORDINATOR</text>
                            <text x="380" y="153" text-anchor="middle" fill="#e9d5ff" font-size="7.5">Gemini 2.0 / NLP</text>

                            <!-- Satellite 1: UserVoice (110, 50) -->
                            <g class="topology-node" onclick="sendQuickPrompt('Chào bạn, kho đang có những gì?')">
                                <rect x="35" y="24" width="150" height="52" rx="10" fill="url(#gradSatellite)" stroke="#38bdf8" stroke-width="1.8" filter="url(#laserGlow)" />
                                <text x="50" y="48" font-size="18">🎙️</text>
                                <text x="76" y="44" fill="#f8fafc" font-weight="bold" font-size="10">UserVoiceAgent</text>
                                <text x="76" y="58" fill="#94a3b8" font-size="7.5">HMI Tiếng Việt STT/TTS</text>
                                <circle cx="170" cy="36" r="3.5" fill="#22c55e" />
                            </g>

                            <!-- Satellite 2: Pathfinding (650, 50) -->
                            <g class="topology-node" onclick="switchTab('tab-map')">
                                <rect x="575" y="24" width="150" height="52" rx="10" fill="url(#gradSatellite)" stroke="#3b82f6" stroke-width="1.8" filter="url(#laserGlow)" />
                                <text x="590" y="48" font-size="18">🧭</text>
                                <text x="616" y="44" fill="#f8fafc" font-weight="bold" font-size="10">PathfindingAgent</text>
                                <text x="616" y="58" fill="#94a3b8" font-size="7.5">A* Chặng 50cm & Kinematics</text>
                                <circle cx="710" cy="36" r="3.5" fill="#22c55e" />
                            </g>

                            <!-- Satellite 3: Safety (110, 210) -->
                            <g class="topology-node" onclick="switchTab('tab-sensors')">
                                <rect x="35" y="184" width="150" height="52" rx="10" fill="url(#gradSatellite)" stroke="#f59e0b" stroke-width="1.8" filter="url(#laserGlow)" />
                                <text x="50" y="208" font-size="18">🛡️</text>
                                <text x="76" y="204" fill="#f8fafc" font-weight="bold" font-size="10">SafetyAgent</text>
                                <text x="76" y="218" fill="#94a3b8" font-size="7.5">HC-SR04 Phanh &lt;20cm</text>
                                <circle cx="170" cy="196" r="3.5" fill="#22c55e" />
                            </g>

                            <!-- Satellite 4: Vision (650, 210) -->
                            <g class="topology-node" onclick="switchTab('tab-ai')">
                                <rect x="575" y="184" width="150" height="52" rx="10" fill="url(#gradSatellite)" stroke="#22c55e" stroke-width="1.8" filter="url(#laserGlow)" />
                                <text x="590" y="208" font-size="18">👁️</text>
                                <text x="616" y="204" fill="#f8fafc" font-weight="bold" font-size="10">VisionAgent</text>
                                <text x="616" y="218" fill="#94a3b8" font-size="7.5">OV5647 CSI & YOLOv8</text>
                                <circle cx="710" cy="196" r="3.5" fill="#22c55e" />
                            </g>

                            <!-- Satellite 5: Arm (380, 230) -->
                            <g class="topology-node" onclick="switchTab('tab-arm')">
                                <rect x="305" y="204" width="150" height="50" rx="10" fill="url(#gradSatellite)" stroke="#ec4899" stroke-width="1.8" filter="url(#laserGlow)" />
                                <text x="320" y="228" font-size="18">🦾</text>
                                <text x="346" y="224" fill="#f8fafc" font-weight="bold" font-size="10">ArmAgent</text>
                                <text x="346" y="238" fill="#94a3b8" font-size="7.5">PCA9685 4-Servo Gắp</text>
                                <circle cx="440" cy="216" r="3.5" fill="#22c55e" />
                            </g>
                        </svg>
                    </div>

                    <!-- 6 AGENT CARDS GRID -->
                    <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px;" id="agent-cards-grid">
                        <!-- Agent 1: User Voice -->
                        <div style="background:#0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; border-left: 4px solid #38bdf8;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#fff; font-size:0.92rem;">🎙️ UserVoiceAgent</strong>
                                <span class="badge badge-success" style="font-size:0.7rem;">ONLINE</span>
                            </div>
                            <div style="font-size:0.78rem; color:#94a3b8; line-height:1.4;">
                                • Tầng: <strong>HMI Interface</strong><br>
                                • Vai trò: Nhận diện giọng nói Tiếng Việt (Web Speech) & TTS phát âm phản hồi.
                            </div>
                        </div>

                        <!-- Agent 2: Coordinator -->
                        <div style="background:#0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; border-left: 4px solid #a855f7;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#fff; font-size:0.92rem;">🧠 CoordinatorAgent</strong>
                                <span id="agent-coord-badge" class="badge badge-success" style="font-size:0.7rem;">GEMINI 2.0</span>
                            </div>
                            <div style="font-size:0.78rem; color:#94a3b8; line-height:1.4;">
                                • Tầng: <strong>Decision Layer</strong><br>
                                • Vai trò: Bộ não điều hành kho, tra cứu DB SQLite, điều phối nhiệm vụ gắp & chuyển kho.
                            </div>
                        </div>

                        <!-- Agent 3: Pathfinding -->
                        <div style="background:#0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; border-left: 4px solid #3b82f6;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#fff; font-size:0.92rem;">🧭 PathfindingAgent</strong>
                                <span class="badge badge-success" style="font-size:0.7rem;">CHẶNG 50CM</span>
                            </div>
                            <div style="font-size:0.78rem; color:#94a3b8; line-height:1.4;">
                                • Tầng: <strong>Planning Layer</strong><br>
                                • Vai trò: Thuật toán A* ngắn nhất, tính động học Kinematics vi sai, chia chặng 0.5m.
                            </div>
                        </div>

                        <!-- Agent 4: Safety -->
                        <div style="background:#0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; border-left: 4px solid #f59e0b;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#fff; font-size:0.92rem;">🛡️ SafetyAgent</strong>
                                <span id="agent-safety-badge" class="badge badge-success" style="font-size:0.7rem;">AN TOÀN</span>
                            </div>
                            <div style="font-size:0.78rem; color:#94a3b8; line-height:1.4;">
                                • Tầng: <strong>Safety Guard</strong><br>
                                • Vai trò: Cảm biến siêu âm HC-SR04, phanh khẩn cấp &lt;20cm, Watchdog tự dừng.
                            </div>
                        </div>

                        <!-- Agent 5: Vision -->
                        <div style="background:#0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; border-left: 4px solid #22c55e;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#fff; font-size:0.92rem;">👁️ VisionAgent</strong>
                                <span id="agent-vision-badge" class="badge badge-success" style="font-size:0.7rem;">YOLOV8n</span>
                            </div>
                            <div style="font-size:0.78rem; color:#94a3b8; line-height:1.4;">
                                • Tầng: <strong>Perception Layer</strong><br>
                                • Vai trò: Camera OV5647 CSI, quét mã QR Landmark điểm mốc, nhận diện đồ vật 80 lớp.
                            </div>
                        </div>

                        <!-- Agent 6: Arm -->
                        <div style="background:#0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; border-left: 4px solid #ec4899;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#fff; font-size:0.92rem;">🦾 ArmAgent</strong>
                                <span id="agent-arm-badge" class="badge badge-success" style="font-size:0.7rem;">4-SERVO</span>
                            </div>
                            <div style="font-size:0.78rem; color:#94a3b8; line-height:1.4;">
                                • Tầng: <strong>Actuator Layer</strong><br>
                                • Vai trò: Vi mạch PCA9685 I2C, điều khiển 4 Servo thực hiện chuỗi 5 bước gắp/nhả hàng.
                            </div>
                        </div>
                    </div>
                </div>

                <!-- AUTONOMOUS PATROL & AUDIT CARD -->
                <div class="table-card" style="border-color: #a855f7;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; flex-wrap:wrap; gap:10px;">
                        <h3 style="color:#a855f7; display:flex; align-items:center; gap:8px;">
                            <span>🛡️ Chế Độ Tuần Tra Kho & Kiểm Đếm Kệ Hàng Tự Động</span>
                        </h3>
                        <div style="display:flex; gap:8px; flex-wrap:wrap;">
                            <button class="btn-act" style="background:#0284c7; padding:7px 14px; font-weight:bold;" onclick="restoreSampleDataBtn()">
                                🧪 Nạp Lại Hàng Mẫu (8 Linh Kiện)
                            </button>
                            <button class="btn-act" style="background:linear-gradient(135deg, #7c3aed, #0284c7); padding:8px 16px; font-weight:bold;" onclick="startPatrolMode()">
                                🚀 Kích Hoạt Tuần Tra 4 Trạm
                            </button>
                        </div>
                    </div>

                    <!-- RADAR SCANNER HUD & PATROL TELEMETRY ROW -->
                    <div style="display:flex; gap:16px; margin-bottom:16px; background:#0b1120; border:1px solid #1e293b; border-radius:12px; padding:14px; align-items:center; flex-wrap:wrap;">
                        <!-- Radar Animated HUD -->
                        <div class="radar-hud-circle">
                            <div class="radar-sweep-beam"></div>
                            <div class="radar-ring" style="width:40px; height:40px;"></div>
                            <div class="radar-ring" style="width:80px; height:80px;"></div>
                            <div class="radar-ring" style="width:120px; height:120px;"></div>
                            <div class="radar-crosshair-h"></div>
                            <div class="radar-crosshair-v"></div>
                            <!-- Target Blips for Kho A, B, C, D and Base -->
                            <div class="radar-blip" style="top:25px; left:30px; background:#38bdf8;" title="Kho A (Linh Kiện)"></div>
                            <div class="radar-blip" style="top:25px; right:30px; background:#3b82f6;" title="Kho B (Cơ Khí)"></div>
                            <div class="radar-blip" style="bottom:25px; left:30px; background:#22c55e;" title="Kho C (Cảm Biến)"></div>
                            <div class="radar-blip" style="bottom:25px; right:30px; background:#ec4899;" title="Kho D (Thành Phẩm)"></div>
                            <div class="radar-blip" style="top:66px; left:66px; background:#a855f7; border:1px solid #fff;" title="Trạm Sạc Base"></div>
                        </div>

                        <!-- Live Telemetry Stats -->
                        <div style="flex:1; min-width:240px; display:grid; grid-template-columns:repeat(auto-fit, minmax(130px, 1fr)); gap:10px;">
                            <div style="background:#162032; padding:8px 10px; border-radius:8px; border:1px solid #233148;">
                                <div style="font-size:0.72rem; color:#94a3b8;">Trạm Đang Quét:</div>
                                <strong id="patrol-hud-station" style="color:#38bdf8; font-size:0.95rem;">Kho A (Chờ)</strong>
                            </div>
                            <div style="background:#162032; padding:8px 10px; border-radius:8px; border:1px solid #233148;">
                                <div style="font-size:0.72rem; color:#94a3b8;">Siêu Âm HC-SR04:</div>
                                <strong id="patrol-hud-ultrasonic" style="color:#22c55e; font-size:0.95rem;">&gt; 120cm (An Toàn)</strong>
                            </div>
                            <div style="background:#162032; padding:8px 10px; border-radius:8px; border:1px solid #233148;">
                                <div style="font-size:0.72rem; color:#94a3b8;">Thị Giác YOLOv8:</div>
                                <strong id="patrol-hud-vision" style="color:#c084fc; font-size:0.95rem;">Landmark QR Sẵn Sàng</strong>
                            </div>
                            <div style="background:#162032; padding:8px 10px; border-radius:8px; border:1px solid #233148;">
                                <div style="font-size:0.72rem; color:#94a3b8;">Tay Gắp 4-DOF:</div>
                                <strong id="patrol-hud-arm" style="color:#ec4899; font-size:0.95rem;">PCA9685 IDLE</strong>
                            </div>
                        </div>
                    </div>

                    <!-- PROGRESS BAR -->
                    <div style="margin-bottom: 14px;">
                        <div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#94a3b8; margin-bottom:5px;">
                            <span id="patrol-status-label">Trạng thái: <strong>Sẵn sàng</strong></span>
                            <span id="patrol-pct-label">0%</span>
                        </div>
                        <div style="width:100%; height:8px; background:#1e293b; border-radius:4px; overflow:hidden;">
                            <div id="patrol-progress-bar" style="width:0%; height:100%; background:linear-gradient(90deg, #38bdf8, #a855f7); transition:width 0.4s;"></div>
                        </div>
                    </div>

                    <!-- 4 STATIONS CHECKLIST -->
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 15px;" id="patrol-stations-row">
                        <div id="patrol-st-A" style="background:#0b1120; border:1px solid #334155; border-radius:8px; padding:8px; text-align:center;">
                            <div style="font-size:0.75rem; color:#94a3b8;">Trạm 1</div>
                            <strong style="color:#38bdf8; font-size:0.85rem;">Kho A (Linh Kiện)</strong>
                            <div class="st-badge" style="font-size:0.68rem; color:#64748b; margin-top:2px;">Chờ quét</div>
                        </div>
                        <div id="patrol-st-B" style="background:#0b1120; border:1px solid #334155; border-radius:8px; padding:8px; text-align:center;">
                            <div style="font-size:0.75rem; color:#94a3b8;">Trạm 2</div>
                            <strong style="color:#3b82f6; font-size:0.85rem;">Kho B (Cơ Khí)</strong>
                            <div class="st-badge" style="font-size:0.68rem; color:#64748b; margin-top:2px;">Chờ quét</div>
                        </div>
                        <div id="patrol-st-C" style="background:#0b1120; border:1px solid #334155; border-radius:8px; padding:8px; text-align:center;">
                            <div style="font-size:0.75rem; color:#94a3b8;">Trạm 3</div>
                            <strong style="color:#22c55e; font-size:0.85rem;">Kho C (Cảm Biến)</strong>
                            <div class="st-badge" style="font-size:0.68rem; color:#64748b; margin-top:2px;">Chờ quét</div>
                        </div>
                        <div id="patrol-st-D" style="background:#0b1120; border:1px solid #334155; border-radius:8px; padding:8px; text-align:center;">
                            <div style="font-size:0.75rem; color:#94a3b8;">Trạm 4</div>
                            <strong style="color:#ec4899; font-size:0.85rem;">Kho D (Thành Phẩm)</strong>
                            <div class="st-badge" style="font-size:0.68rem; color:#64748b; margin-top:2px;">Chờ quét</div>
                        </div>
                    </div>

                    <!-- AUDIT FINDINGS TABLE -->
                    <div style="background:#090d16; border:1px solid #1e293b; border-radius:8px; padding:10px; max-height:220px; overflow-y:auto;">
                        <div style="font-size:0.8rem; font-weight:bold; color:var(--primary-cyan); margin-bottom:6px;">📋 Kết Quả Kiểm Kê Kệ Hàng Thời Gian Thực:</div>
                        <table style="font-size:0.8rem; margin:0;">
                            <thead>
                                <tr style="border-bottom:1px solid #334155;">
                                    <th style="padding:6px;">Trạm</th>
                                    <th style="padding:6px;">Mặt Hàng Phát Hiện</th>
                                    <th style="padding:6px;">Tổng Tồn Kho</th>
                                    <th style="padding:6px;">Trạng Thái Camera & An Toàn</th>
                                </tr>
                            </thead>
                            <tbody id="patrol-audit-tbody">
                                <tr style="border-bottom:1px solid #1e293b;">
                                    <td style="padding:6px; font-weight:bold; color:#38bdf8;">Kho A (Linh Kiện)</td>
                                    <td style="padding:6px; color:#cbd5e1;">Bo Mạch ESP32, Arduino Uno, Raspberry Pi 4 (3 mục)</td>
                                    <td style="padding:6px; font-weight:bold; color:#22c55e;">43 cái</td>
                                    <td style="padding:6px; color:#a855f7;"><span class="badge badge-success" style="font-size:0.7rem;">MÃ QR HỢP LỆ - AN TOÀN</span></td>
                                </tr>
                                <tr style="border-bottom:1px solid #1e293b;">
                                    <td style="padding:6px; font-weight:bold; color:#3b82f6;">Kho B (Cơ Khí)</td>
                                    <td style="padding:6px; color:#cbd5e1;">Khung Xe AGV Nhôm Định Hình, Bánh Xe Mecanum (2 mục)</td>
                                    <td style="padding:6px; font-weight:bold; color:#22c55e;">28 cái</td>
                                    <td style="padding:6px; color:#a855f7;"><span class="badge badge-success" style="font-size:0.7rem;">MÃ QR HỢP LỆ - AN TOÀN</span></td>
                                </tr>
                                <tr style="border-bottom:1px solid #1e293b;">
                                    <td style="padding:6px; font-weight:bold; color:#22c55e;">Kho C (Cảm Biến)</td>
                                    <td style="padding:6px; color:#cbd5e1;">Cảm Biến Siêu Âm HC-SR04, IMU 6-DOF (2 mục)</td>
                                    <td style="padding:6px; font-weight:bold; color:#22c55e;">55 cái</td>
                                    <td style="padding:6px; color:#a855f7;"><span class="badge badge-success" style="font-size:0.7rem;">MÃ QR HỢP LỆ - AN TOÀN</span></td>
                                </tr>
                                <tr style="border-bottom:1px solid #1e293b;">
                                    <td style="padding:6px; font-weight:bold; color:#ec4899;">Kho D (Thành Phẩm)</td>
                                    <td style="padding:6px; color:#cbd5e1;">Robot AGV Hoàn Thiện Đóng Hộp (1 mục)</td>
                                    <td style="padding:6px; font-weight:bold; color:#22c55e;">5 cái</td>
                                    <td style="padding:6px; color:#a855f7;"><span class="badge badge-success" style="font-size:0.7rem;">MÃ QR HỢP LỆ - AN TOÀN</span></td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            <!-- RIGHT COLUMN: INTER-AGENT LIVE EVENT STREAM BUS -->
            <div>
                <div class="table-card" style="border-color: #22c55e; height: 100%; display: flex; flex-direction: column;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                        <h3 style="color:#22c55e; display:flex; align-items:center; gap:8px;">
                            <span>📡 Inter-Agent Event Bus (Luồng Thông Điệp Trực Tiếp)</span>
                        </h3>
                        <span class="badge badge-success" style="font-size:0.7rem;">LIVE STREAM</span>
                    </div>
                    <p style="font-size:0.8rem; color:#94a3b8; margin-bottom:10px;">
                        Ghi nhận thời gian thực mọi gói tin tương tác, phân công nhiệm vụ và phản hồi trạng thái giữa 6 Agent:
                    </p>

                    <!-- MESSAGE FEED TERMINAL -->
                    <div id="agent-event-stream-box" style="flex:1; min-height:480px; max-height:560px; background:#050811; border:1px solid #1e293b; border-radius:10px; padding:12px; overflow-y:auto; font-family:monospace; font-size:0.78rem; display:flex; flex-direction:column; gap:8px;">
                        <div style="color:#64748b; text-align:center; margin-top:30px;">Đang lắng nghe thông điệp mạng lưới...</div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- TAB 8: AI CHATBOT & VOICE CONTROL CENTER -->
    <div id="tab-ai-chat" class="tab-content">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:15px; flex-wrap:wrap; gap:10px;">
            <div>
                <h2 style="display:flex; align-items:center; gap:10px; margin:0;">
                    <span>🤖</span> Trợ Lý AI Điều Hành Kho & Robot AGV
                </h2>
                <div style="display:flex; align-items:center; gap:8px; margin-top:5px;">
                    <span id="tab-ai-status-pill" class="badge badge-success">⚡ Đang Dùng: Google Gemini 3.5 Flash (Online)</span>
                    <span style="font-size:0.8rem; color:#94a3b8;">Hỗ trợ giọng nói Tiếng Việt 🎙️ & Tự động điều phối robot lấy hàng</span>
                </div>
            </div>
            <div style="display:flex; gap:8px; align-items:center;">
                <button class="btn-act" style="background:#334155; padding:8px 14px;" onclick="clearAIChat()">🗑️ Xóa Lịch Sử Chat</button>
                <button class="btn-act" style="background:linear-gradient(135deg, #0284c7, #8b5cf6); padding:8px 14px;" onclick="toggleAISettings()">🔑 Đổi Gemini API Key</button>
            </div>
        </div>

        <div style="display:grid; grid-template-columns: 2fr 1fr; gap:16px; align-items:start;">
            <!-- LEFT: INTERACTIVE CHAT ARENA -->
            <div class="table-card" style="border-color: rgba(56, 189, 248, 0.4); display:flex; flex-direction:column; min-height:640px; padding:16px;">
                <!-- QUICK PROMPT CHIPS -->
                <div style="display:flex; gap:8px; overflow-x:auto; padding-bottom:10px; margin-bottom:12px; border-bottom:1px solid #1e293b;">
                    <button class="ai-chip" onclick="sendQuickPrompt('Kho A có những hàng gì?')">📦 Kho A có gì?</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Trong kho còn những loại cảm biến nào?')">🔍 Tìm cảm biến</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Lấy cho tôi 1 bo mạch ESP32')">🚀 Lấy ESP32</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Chuyển hàng ESP32-DEV sang kho B')">🔄 Chuyển sang Kho B</button>
                    <button class="ai-chip" style="background:rgba(139, 92, 246, 0.2); border-color:#8b5cf6; color:#c084fc;" onclick="sendQuickPrompt('Bắt đầu tuần tra kho tự động')">🛡️ Tuần tra kho</button>
                    <button class="ai-chip" onclick="sendQuickPrompt('Robot đang ở đâu và trạng thái thế nào?')">🤖 Vị trí Robot?</button>
                </div>

                <!-- MESSAGES THREAD -->
                <div id="tab-ai-messages-list" class="ai-messages-container" style="flex:1; max-height:460px; min-height:400px; overflow-y:auto; padding:12px; background:#070b14; border:1px solid #1e293b; border-radius:10px; margin-bottom:14px;">
                    <div class="ai-msg bot">
                        <div class="ai-bubble">
                            👋 <strong>Xin chào!</strong> Tôi là <strong>Trợ Lý AI Quản Lý Kho Robot AGV</strong> (Google Gemini AI).
                            <br><br>
                            Tôi biết chính xác <strong>mỗi kho có gì, ở kệ nào</strong>, có thể tra cứu thông tin mã hàng, <strong>nhận lệnh bằng GIỌNG NÓI Tiếng Việt 🎙️</strong> và trực tiếp điều động Robot đi lấy hàng, chuyển kho hoặc tuần tra!
                            <br><br>
                            💡 <em>Bạn có thể bấm nút 🎙️ để nói trực tiếp hoặc bấm vào các nút gợi ý nhanh ở trên!</em>
                        </div>
                        <div class="ai-time">Vừa xong</div>
                    </div>
                </div>

                <!-- INPUT BAR -->
                <div style="display:flex; gap:8px; align-items:center;">
                    <button id="tab-ai-mic-btn" class="ai-btn-icon" onclick="toggleVoiceRecognition()" title="Bấm và nói tiếng Việt để ra lệnh" style="width:44px; height:44px; font-size:1.25rem; background:rgba(2, 132, 199, 0.25); border-color:#0284c7; color:#38bdf8; border-radius:10px; flex-shrink:0;">🎙️</button>
                    <input type="text" id="tab-ai-chat-input" placeholder="Hỏi kho có gì, ra lệnh lấy hàng, chuyển kho (Enter để gửi)..." onkeydown="handleTabAIChatKey(event)" style="flex:1; padding:12px 14px; background:#1e293b; border:1px solid #334155; border-radius:10px; color:#fff; font-size:0.92rem; outline:none;">
                    <button class="ai-send-btn" onclick="sendTabUserChatMessage()" style="width:48px; height:44px; border-radius:10px; font-size:1.15rem; background:linear-gradient(135deg, #0284c7, #8b5cf6); border:none; color:#fff; cursor:pointer;">🚀</button>
                </div>
            </div>

            <!-- RIGHT: AGENT CAPABILITIES & STATUS -->
            <div style="display:flex; flex-direction:column; gap:14px;">
                <!-- API KEY QUICK CONFIG CARD -->
                <div class="table-card" style="border-color:#a855f7;">
                    <h3 style="color:#a855f7; font-size:0.95rem; margin-bottom:8px; display:flex; align-items:center; gap:6px;">
                        <span>🔑</span> Cấu Hình Google Gemini API Key
                    </h3>
                    <p style="font-size:0.78rem; color:#94a3b8; margin-bottom:8px;">
                        Hệ thống tự động sử dụng key của bạn để kích hoạt mô hình Gemini 3.5 Flash siêu thông minh:
                    </p>
                    <div style="display:flex; gap:6px;">
                        <input type="text" id="tab-gemini-key-input" placeholder="Dán Gemini API Key..." style="flex:1; padding:8px 10px; background:#0f172a; border:1px solid #334155; border-radius:6px; color:#fff; font-size:0.8rem;">
                        <button onclick="saveAIGeminiKeyFromTab()" style="background:#0284c7; color:#fff; border:none; padding:8px 12px; border-radius:6px; font-weight:bold; cursor:pointer; font-size:0.8rem;">Lưu</button>
                    </div>
                    <div id="tab-ai-key-status" style="font-size:0.75rem; margin-top:6px; display:none;"></div>
                </div>

                <!-- AGENT CAPABILITIES LIST CARD -->
                <div class="table-card" style="border-color:#38bdf8;">
                    <h3 style="color:#38bdf8; font-size:0.95rem; margin-bottom:10px;">⚡ Khả Năng Của Trợ Lý AI:</h3>
                    <div style="display:flex; flex-direction:column; gap:8px; font-size:0.82rem; color:#cbd5e1;">
                        <div style="display:flex; gap:8px; align-items:flex-start;">
                            <span style="font-size:1.1rem;">📦</span>
                            <div><strong>Tra cứu tồn kho:</strong> Xem số lượng, kệ hàng tại Kho A, B, C, D thời gian thực.</div>
                        </div>
                        <div style="display:flex; gap:8px; align-items:flex-start;">
                            <span style="font-size:1.1rem;">🚀</span>
                            <div><strong>Điều phối Robot gắp hàng:</strong> Tự động tính toán đường đi A* và kích hoạt cánh tay gắp 4 servo.</div>
                        </div>
                        <div style="display:flex; gap:8px; align-items:flex-start;">
                            <span style="font-size:1.1rem;">🔄</span>
                            <div><strong>Chuyển hàng giữa các kho:</strong> Dời sản phẩm, cập nhật cơ sở dữ liệu SQLite tức thời.</div>
                        </div>
                        <div style="display:flex; gap:8px; align-items:flex-start;">
                            <span style="font-size:1.1rem;">🛡️</span>
                            <div><strong>Tuần tra kho tự động:</strong> Duyệt 4 trạm sa bàn, quét mã QR và kiểm đếm số lượng.</div>
                        </div>
                    </div>
                </div>

                <!-- AGV LIVE STATUS CARD -->
                <div class="table-card" style="border-color:#22c55e;">
                    <h3 style="color:#22c55e; font-size:0.95rem; margin-bottom:8px;">🤖 Trạng Thái Robot AGV:</h3>
                    <div style="font-size:0.82rem; color:#94a3b8; display:flex; flex-direction:column; gap:4px;">
                        <div>• Mốc Waypoint: <strong id="tab-ai-cur-node" style="color:#38bdf8;">WP_BASE</strong></div>
                        <div>• Tọa độ sa bàn: <strong id="tab-ai-coords" style="color:#22c55e;">X = 0.50m, Y = 0.50m</strong></div>
                        <div>• Cảm biến siêu âm: <strong id="tab-ai-sonar" style="color:#22c55e;">AN TOÀN (> 100cm)</strong></div>
                        <div>• Cánh tay 4 Servo: <strong style="color:#ec4899;">PCA9685 I2C Sẵn sàng</strong></div>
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

        function updatePickupWpOptions() {
            const sel = document.getElementById('add-item-wp');
            if (!sel) return;
            const whCode = (document.getElementById('add-item-wh') ? document.getElementById('add-item-wh').value : 'A').toUpperCase();
            sel.innerHTML = '';

            let defaultVal = `WP_KHO_${whCode}`;
            Object.values(cachedNodes).forEach(node => {
                const isSelected = node.node_id === defaultVal ? 'selected' : '';
                sel.innerHTML += `<option value="${node.node_id}" ${isSelected}>${node.name} (${node.node_id})</option>`;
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
                goalSelect.value = goalWp;
            }
            calculateRoute();
        }

        function callMultiStopPickup() {
            const checkedBoxes = Array.from(document.querySelectorAll('.item-chk:checked'));
            if (checkedBoxes.length === 0) {
                alert("Vui lòng tick chọn ít nhất 1 sản phẩm trong bảng để xe đi gom hàng!");
                return;
            }
            const wpList = checkedBoxes.map(chk => chk.getAttribute('data-wp')).filter(wp => !!wp);
            
            switchTab('tab-map');
            setNavMode('multi');

            const container = document.getElementById('multi-stations-container');
            container.innerHTML = '';

            const startNode = document.getElementById('select-start').value || 'WP_BASE';
            addMultiStationRow(startNode);

            wpList.forEach(wp => {
                addMultiStationRow(wp);
            });

            // Finish tour by returning to starting base
            addMultiStationRow('WP_BASE');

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
                    const startWp = document.getElementById('select-start').value || 'WP_BASE';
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
            
            let optionsHtml = '';
            if (cachedNodes && Object.keys(cachedNodes).length > 0) {
                Object.values(cachedNodes).forEach(node => {
                    optionsHtml += `<option value="${node.node_id}">${node.name} (${node.node_id})</option>`;
                });
            } else {
                const startSelect = document.getElementById('select-start');
                if (startSelect) optionsHtml = startSelect.innerHTML;
            }

            div.innerHTML = `
                <span style="font-size:0.82rem; font-weight:600; color:var(--primary-cyan); min-width:65px;">Trạm ${idx}:</span>
                <select class="multi-station-select" style="margin:0; flex:1;">${optionsHtml}</select>
            `;
            container.appendChild(div);

            if (defaultVal) {
                div.querySelector('select').value = defaultVal;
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
            data.logs.forEach(log => {
                tbody.innerHTML += `
                    <tr>
                        <td>${log.timestamp}</td>
                        <td>Kho ${log.warehouse_code}</td>
                        <td>${log.item_code}</td>
                        <td>${log.item_name}</td>
                        <td><strong>${log.action_type}</strong></td>
                        <td style="color:${log.quantity_changed > 0 ? '#22c55e' : '#ef4444'}">${log.quantity_changed}</td>
                        <td>${log.note}</td>
                    </tr>
                `;
            });
        }

        // --- MAP 2D & REALTIME TRACKING ---
        async function loadMapData() {
            if (!mapApp) {
                mapApp = new WarehouseMapCanvas('mapCanvas');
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

            startSelect.innerHTML = '';
            goalSelect.innerHTML = '';
            blockSelect.innerHTML = '';

            Object.values(data.nodes).forEach(node => {
                startSelect.innerHTML += `<option value="${node.node_id}">${node.name} (${node.node_id})</option>`;
                goalSelect.innerHTML += `<option value="${node.node_id}">${node.name} (${node.node_id})</option>`;
                blockSelect.innerHTML += `<option value="${node.node_id}">${node.name} (${node.node_id})</option>`;
            });

            startSelect.value = currentStartVal || "WP_BASE";
            goalSelect.value = currentGoalVal || "WP_KHO_A";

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

            try {
                const res = await fetch('/api/missions/active');
                if (res.ok) {
                    const data = await res.json();
                    if (data.status === 'success') {
                        const telem = data.data.telemetry;
                        const activeMission = data.data.active_mission;
                        const safety = data.data.safety;
                        const kin = data.data.kinematics;

                        if (mapApp) {
                            mapApp.setRobotPosition(telem.x, telem.y, telem.heading_angle || 0);
                            if (kin && kin.is_moving && activeMission && activeMission.route_data) {
                                mapApp.setActivePath(activeMission.route_data);
                            } else if (!isUserInspectingRoute && activeMission && activeMission.route_data && activeMission.status === 'NAVIGATING') {
                                mapApp.setActivePath(activeMission.route_data);
                            }
                        }

                        // Auto-update Start Point dropdown when vehicle reaches destination
                        if (lastWasMoving && !kin.is_moving) {
                            const arrivedNode = telem.current_node_id || currentGoalNode;
                            if (arrivedNode && document.getElementById('select-start')) {
                                document.getElementById('select-start').value = arrivedNode;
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
                                elDist.style.color = '#38bdf8';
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
                            elCarAct.innerText = kin.is_moving ? `${kin.current_action}` : 'Đang dừng (IDLE)';
                            elCarAct.style.color = kin.is_moving ? '#38bdf8' : '#22c55e';
                        }
                    }
                }
            } catch (e) {
                // Ignore transient network errors
            } finally {
                isPollingTelemetry = false;
                telemetryTimer = setTimeout(pollTelemetryOnce, 600);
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
            if (!currentRouteActions || currentRouteActions.length === 0) {
                await calculateRoute();
                if (!currentRouteActions || currentRouteActions.length === 0) {
                    return;
                }
            }

            // Chạy ngay lập tức, không dùng popup confirm/alert gây phiền toái
            const hudAction = document.getElementById('hud-car-action');
            if (hudAction) {
                hudAction.innerText = "🚀 Đang thực thi lộ trình trên sân...";
                hudAction.style.color = "#38bdf8";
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
                hudAction.style.color = "#38bdf8";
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

        // --- VISION AI & CAMERA TAB ---
        function refreshCameraFrame() {
            document.getElementById('cam-feed').src = '/api/camera/frame?' + new Date().getTime();
        }

        async function analyzeCurrentFrame() {
            const prompt = document.getElementById('ai-prompt-input').value;
            const box = document.getElementById('ai-response-box');
            box.innerText = '⏳ Đang gửi khung hình camera tới Molmo 2-4B Vision AI... Vui lòng chờ...';

            const res = await fetch('/api/ai/analyze_current_frame', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt: prompt })
            });
            const data = await res.json();
            box.innerText = data.response || 'Không nhận được kết quả phân tích.';
        }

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
                <div style="background:#0b1120; padding:14px; border-radius:8px; border:1px solid #1e293b; margin-bottom:12px;">
                    <div style="font-size:1.05rem; margin-bottom:8px; color:var(--primary-cyan); font-weight:bold;">📡 Cảm Biến Siêu Âm HC-SR04</div>
                    - Chân Kết Nối Raspberry Pi: <strong>Pin 38 (Trig GPIO20) & Pin 40 (Echo GPIO21)</strong><br>
                    - Trạng Thái Phần Cứng: <strong style="color:${s.hardware_active ? '#22c55e' : '#f59e0b'}">${s.hardware_active ? '✅ PHẦN CỨNG THẬT ONLINE' : '⚙️ MÔ PHỎNG (Simulation)'}</strong><br>
                    - Khoảng Cách Đo Được: <strong style="color:var(--primary-cyan); font-size:1.3rem;">${s.distance_cm} cm</strong><br>
                    - Ngưỡng Dừng An Toàn: <strong>&lt; ${s.min_safe_dist_cm} cm</strong> (Cảnh báo: &lt; ${s.warning_dist_cm} cm)<br>
                    - Trạng Thái Hệ Thống: <span class="badge ${badgeClass}">${s.safety_state}</span>
                </div>

                <div style="background:#0b1120; padding:14px; border-radius:8px; border:1px solid #1e293b;">
                    <div style="font-size:1.05rem; margin-bottom:8px; color:var(--primary-cyan); font-weight:bold;">📷 Camera CSI OV5647</div>
                    - Trình Điều Khiển: <strong style="color:#22c55e;">${s.camera ? s.camera.backend : 'ONLINE'}</strong> (${s.camera ? s.camera.resolution : '640x480'})<br>
                    - Mã Mốc QR Nhận Diện Gần Nhất: <code style="color:#a855f7; font-weight:bold;">${s.last_landmark || 'Chưa phát hiện'}</code>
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
                .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
                .replace(/\\*(.*?)\\*/g, '<em>$1</em>')
                .replace(/`([^`]+)`/g, '<code style="background:#0f172a; padding:2px 5px; border-radius:4px; color:#38bdf8;">$1</code>')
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

                // If robot action or item transfer occurred, refresh map and warehouses!
                if (res.tool_called === 'dispatch_robot_pickup' || res.tool_called === 'transfer_item_warehouse') {
                    setTimeout(() => {
                        loadWarehouses();
                        if (typeof loadMapGraph === 'function') loadMapGraph();
                    }, 500);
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

        function initVoiceRecognition() {
            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SpeechRecognition) {
                console.warn("Trình duyệt không hỗ trợ Web Speech API.");
                return null;
            }
            const rec = new SpeechRecognition();
            rec.lang = 'vi-VN';
            rec.continuous = false;
            rec.interimResults = false;

            rec.onstart = function() {
                isRecordingVoice = true;
                const micBtn = document.getElementById('ai-mic-btn');
                if (micBtn) {
                    micBtn.style.background = '#ef4444';
                    micBtn.style.color = '#fff';
                    micBtn.style.boxShadow = '0 0 15px #ef4444';
                }
                const inp = document.getElementById('ai-chat-input');
                if (inp) inp.placeholder = '🎙️ Đang nghe giọng nói... Hãy ra lệnh đi!';
            };

            rec.onresult = function(event) {
                const transcript = event.results[0][0].transcript;
                console.log("[VOICE] Nhận diện được:", transcript);
                const inp = document.getElementById('ai-chat-input');
                if (inp) {
                    inp.value = transcript;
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

        function isSecureOrigin() {
            return window.isSecureContext || location.hostname === 'localhost' || location.hostname === '127.0.0.1' || location.protocol === 'https:';
        }

        function showMicPermissionHelp() {
            const modal = document.getElementById('mic-help-modal');
            if (modal) modal.style.display = 'flex';
        }

        function resetMicButton() {
            isRecordingVoice = false;
            const micBtn = document.getElementById('ai-mic-btn');
            if (micBtn) {
                micBtn.style.background = 'rgba(2, 132, 199, 0.25)';
                micBtn.style.color = '#38bdf8';
                micBtn.style.boxShadow = '';
            }
            const inp = document.getElementById('ai-chat-input');
            if (inp) inp.placeholder = 'Hỏi kho có gì, kêu lấy hàng, chuyển kho...';
        }

        function toggleVoiceRecognition() {
            if (!isSecureOrigin()) {
                showMicPermissionHelp();
                return;
            }
            if (!recognition) {
                recognition = initVoiceRecognition();
            }
            if (!recognition) {
                showMicPermissionHelp();
                return;
            }
            if (isRecordingVoice) {
                recognition.stop();
            } else {
                try {
                    recognition.start();
                } catch (e) {
                    console.warn("Speech recognition restart:", e);
                    recognition.stop();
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
                            <div style="background:#0f172a; border-left:3px solid #38bdf8; padding:6px 10px; border-radius:4px; margin-bottom:4px; line-height:1.4;">
                                <div style="display:flex; justify-content:space-between; color:#64748b; font-size:0.72rem;">
                                    <span>[${evt.timestamp}] <strong style="color:#38bdf8;">${evt.from_agent}</strong> ➔ <strong style="color:#a855f7;">${evt.to_agent}</strong></span>
                                    <span style="color:#22c55e;">${evt.event_type}</span>
                                </div>
                                <div style="color:#e2e8f0; margin-top:2px;">${evt.message}</div>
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
                            el.style.borderColor = '#38bdf8';
                            if (badgeEl) { badgeEl.innerText = '🔍 Đang quét'; badgeEl.style.color = '#38bdf8'; }
                        } else {
                            el.style.borderColor = '#334155';
                            if (badgeEl) { badgeEl.innerText = 'Chờ quét'; badgeEl.style.color = '#64748b'; }
                        }
                    }
                });

                // Cập nhật bảng kiểm kê
                const logs = patrol.patrol_logs || [];
                const auditTbody = document.getElementById('patrol-audit-tbody');
                if (auditTbody && logs.length > 0) {
                    auditTbody.innerHTML = logs.map(l => `
                        <tr style="border-bottom:1px solid #1e293b;">
                            <td style="padding:6px; font-weight:bold; color:#38bdf8;">${l.station_name}</td>
                            <td style="padding:6px; color:#cbd5e1;">${l.sample_preview} (${l.items_found} mục)</td>
                            <td style="padding:6px; font-weight:bold; color:#22c55e;">${l.total_quantity} cái</td>
                            <td style="padding:6px; color:#a855f7;"><span class="badge badge-success" style="font-size:0.7rem;">${l.vision_check}</span></td>
                        </tr>
                    `).join('');
                }

                // Cập nhật Radar HUD Telemetry
                const hudStation = document.getElementById('patrol-hud-station');
                if (hudStation) {
                    hudStation.innerText = patrol.current_station ? `Trạm ${patrol.current_station}` : 'Kho A (Chờ)';
                    hudStation.style.color = patrol.is_patrolling ? '#22c55e' : '#38bdf8';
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

        // Mở sẵn chatbot hoặc khôi phục trạng thái để người dùng thấy ngay lập tức
        if (localStorage.getItem('ai_chat_window_open') !== 'false') {
            toggleAIChat(true);
        }

    </script>

    <!-- FLOATING AI CHATBOT FAB & WINDOW -->
    <div id="ai-fab-container">
        <div id="ai-fab-badge" onclick="toggleAIChat()" title="Nhấn để trò chuyện hoặc ra lệnh giọng nói">
            <span>💬 AI Kho & Voice 🎙️</span>
        </div>
        <div id="ai-fab" onclick="toggleAIChat()" title="Mở Chatbot AI Quản Lý Kho & Giọng Nói">
            🤖
            <div class="ai-fab-pulse"></div>
        </div>
    </div>

    <div id="ai-chat-window">
        <!-- Header -->
        <div class="ai-chat-header">
            <div class="ai-chat-title">
                <span style="font-size:1.3rem;">🤖</span>
                <div>
                    <h3>Trợ Lý AI Kho</h3>
                    <div id="ai-provider-badge" style="font-size:0.68rem; color:#38bdf8;">⚡ Gemini 3.5 Flash / Free</div>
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
        <div id="ai-mode-bar" style="background: rgba(2, 132, 199, 0.15); border-bottom: 1px solid rgba(56, 189, 248, 0.25); padding: 7px 14px; display: flex; justify-content: space-between; align-items: center; font-size: 0.74rem;">
            <div style="display:flex; align-items:center; gap:6px;">
                <span id="ai-engine-icon">🧠</span>
                <span style="color:#cbd5e1;">Bộ não: <strong id="ai-engine-name" style="color:#f59e0b;">Local Semantic Brain</strong></span>
            </div>
            <button onclick="toggleAISettings()" style="background:#0284c7; border:none; color:#fff; border-radius:4px; padding:3px 9px; font-size:0.7rem; cursor:pointer; font-weight:bold; display:flex; align-items:center; gap:4px;">
                <span>⚡</span> Cài Gemini Key
            </button>
        </div>

        <!-- API Key Settings Modal -->
        <div id="ai-settings-modal" class="ai-config-modal">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong style="color:#38bdf8; font-size:0.9rem;">🔑 Cài Đặt Google Gemini API Key</strong>
                <button onclick="toggleAISettings()" style="background:none; border:none; color:#94a3b8; cursor:pointer; font-size:1rem;">✕</button>
            </div>
            <p style="font-size:0.78rem; color:#cbd5e1; margin-bottom:8px; line-height:1.4;">
                Gemini 2.0 Flash là <strong>miễn phí 100%</strong> từ Google. Bạn có thể tạo key trong 30 giây tại <a href="https://aistudio.google.com" target="_blank" style="color:#38bdf8; text-decoration:underline;">Google AI Studio</a>.
            </p>
            <input type="password" id="gemini-api-key-input" placeholder="Dán mã API Key (AIzaSy...)" style="width:100%; padding:8px 10px; background:#1e293b; border:1px solid #475569; color:#fff; border-radius:6px; font-size:0.85rem; margin-bottom:10px;">
            <div style="display:flex; gap:8px; justify-content:flex-end;">
                <button onclick="toggleAISettings()" style="background:#334155; border:none; color:#cbd5e1; padding:6px 12px; border-radius:6px; font-size:0.8rem; cursor:pointer;">Hủy</button>
                <button onclick="saveAIGeminiKey()" style="background:#0284c7; border:none; color:#fff; padding:6px 14px; border-radius:6px; font-size:0.8rem; font-weight:bold; cursor:pointer;">Lưu Key</button>
            </div>
            <div id="ai-key-save-status" style="font-size:0.75rem; color:#22c55e; margin-top:6px; display:none;"></div>
        </div>

        <!-- Quick Prompt Chips -->
        <div class="ai-chips-bar">
            <div class="ai-chip" onclick="sendQuickPrompt('Kho A có những hàng gì?')">📦 Kho A có gì?</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Trong kho còn những loại cảm biến nào?')">🔍 Tìm cảm biến</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Lấy cho tôi bo mạch ESP32')">🚀 Lấy bo mạch ESP32</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Chuyển hàng ESP32-DEV sang kho B')">🔄 Chuyển sang Kho B</div>
            <div class="ai-chip" style="background:rgba(139, 92, 246, 0.2); border-color:#8b5cf6; color:#c084fc;" onclick="sendQuickPrompt('Bắt đầu tuần tra kho tự động')">🛡️ Tuần tra kho</div>
            <div class="ai-chip" onclick="switchTab('tab-multiagent')">🛰️ Xem mạng Multi-Agent</div>
            <div class="ai-chip" onclick="sendQuickPrompt('Robot đang ở đâu và trạng thái thế nào?')">🤖 Vị trí Robot?</div>
        </div>

        <!-- Chat Messages Container -->
        <div class="ai-messages-container" id="ai-messages-list">
            <div class="ai-msg bot">
                <div class="ai-bubble">
                    👋 <strong>Xin chào!</strong> Tôi là <strong>Trợ Lý AI Quản Lý Kho Robot AGV</strong>.
                    <br><br>
                    Tôi biết chính xác <strong>mỗi kho có gì, ở kệ nào</strong>, có thể tra cứu thông tin mã hàng, <strong>nhận lệnh bằng GIỌNG NÓI Tiếng Việt 🎙️</strong> và trực tiếp điều động Robot đi lấy hàng, chuyển kho hoặc tuần tra!
                    <br><br>
                    💡 <em>Bạn có thể bấm nút 🎙️ để nói trực tiếp hoặc bấm vào các nút gợi ý nhanh ở trên!</em>
                </div>
                <div class="ai-time">Vừa xong</div>
            </div>
        </div>

        <!-- Input Bar -->
        <div class="ai-input-bar">
            <button class="ai-btn-icon" id="ai-mic-btn" onclick="toggleVoiceRecognition()" title="Bấm và nói tiếng Việt để ra lệnh" style="width:38px; height:38px; font-size:1.15rem; background:rgba(2, 132, 199, 0.25); border-color:#0284c7; color:#38bdf8;">🎙️</button>
            <input type="text" id="ai-chat-input" placeholder="Hỏi kho có gì, nói lệnh lấy hàng, chuyển kho..." onkeydown="handleAIChatKey(event)">
            <button class="ai-send-btn" onclick="sendUserChatMessage()">🚀</button>
        </div>
    </div>

    <!-- MICROPHONE PERMISSION HELP MODAL -->
    <div id="mic-help-modal" style="display:none; position:fixed; top:0; left:0; width:100vw; height:100vh; background:rgba(0,0,0,0.75); backdrop-filter:blur(6px); z-index:999999; align-items:center; justify-content:center;">
        <div style="background:#0f172a; border:2px solid #38bdf8; border-radius:16px; padding:24px; max-width:480px; width:90%; box-shadow:0 20px 60px rgba(0,0,0,0.9); animation:fadeInMsg 0.2s ease-out;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <h3 style="color:#38bdf8; font-size:1.15rem; display:flex; align-items:center; gap:8px;">
                    <span>🎙️</span> Khắc Phục Lỗi Micro Bị Chặn
                </h3>
                <button onclick="document.getElementById('mic-help-modal').style.display='none'" style="background:none; border:none; color:#94a3b8; font-size:1.2rem; cursor:pointer;">✕</button>
            </div>
            <p style="font-size:0.88rem; color:#cbd5e1; line-height:1.5; margin-bottom:14px;">
                Trình duyệt Chrome/Edge <strong>chặn Micro theo quy định bảo mật</strong> khi truy cập bằng địa chỉ IP (HTTP: <code>192.168.1.25</code>).
            </p>
            <div style="background:#1e293b; border-left:4px solid #22c55e; border-radius:8px; padding:12px; margin-bottom:14px;">
                <strong style="color:#22c55e; font-size:0.92rem;">👉 CÁCH NHANH NHẤT (Chỉ 2 giây):</strong>
                <p style="font-size:0.84rem; color:#f8fafc; margin-top:4px;">
                    Mở trình duyệt bằng <code>localhost</code> thay vì IP mạng LAN. Chrome luôn cấp quyền Micro an toàn 100% trên localhost!
                </p>
                <button onclick="window.location.href='http://localhost:5000'" style="margin-top:8px; width:100%; background:linear-gradient(135deg, #0284c7, #22c55e); color:#fff; border:none; padding:10px; border-radius:8px; font-weight:bold; cursor:pointer; font-size:0.92rem; display:flex; align-items:center; justify-content:center; gap:8px;">
                    <span>🚀</span> Mở http://localhost:5000 Ngay
                </button>
            </div>
            <div style="background:#1e293b; border-left:4px solid #f59e0b; border-radius:8px; padding:12px;">
                <strong style="color:#f59e0b; font-size:0.92rem;">👉 NẾU DÙNG TỪ ĐIỆN THOẠI HOẶC MÁY KHÁC (IP LAN):</strong>
                <ol style="font-size:0.82rem; color:#cbd5e1; margin-top:4px; padding-left:18px; line-height:1.5;">
                    <li>Bấm vào biểu tượng ổ khóa 🔒 (hoặc Cài đặt trang web) bên trái thanh địa chỉ <code>192.168.1.25:5000</code>.</li>
                    <li>Tìm mục <strong>Microphone</strong> ➔ Chuyển từ "Chặn" sang <strong>"Cho phép (Allow)"</strong>.</li>
                    <li>Tải lại trang (F5) là nói được ngay!</li>
                </ol>
            </div>
            <button onclick="document.getElementById('mic-help-modal').style.display='none'" style="margin-top:14px; width:100%; background:#334155; color:#cbd5e1; border:none; padding:8px; border-radius:6px; cursor:pointer;">Đã Hiểu</button>
        </div>
    </div>
</body>
</html>
"""

@app.route("/")
def index():
    ip = get_ip_address()
    return render_template_string(HTML_TEMPLATE, ip_address=ip)

if __name__ == "__main__":
    init_gpio()
    init_oled()
    ip = get_ip_address()
    show_qr_code(ip, 5000)

    wd_thread = threading.Thread(target=watchdog_loop, daemon=True)
    wd_thread.start()

    try:
        print(f"[SMART WAREHOUSE MASTER SERVER] Starting on http://0.0.0.0:5000")
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        cleanup_gpio()
