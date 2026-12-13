#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Database Management Layer for Smart Warehouse System
---------------------------------------------------
Manages SQLite database (warehouse.db) for Warehouses A-D, Racks, Items, Inventory Logs, and Missions.
"""

import os
import sqlite3
import json
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "warehouse.db")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Create all required tables if they don't exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Table Warehouses
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS warehouses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            description TEXT,
            floor_plan_data TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 2. Table Racks
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS racks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            warehouse_id INTEGER NOT NULL,
            code TEXT NOT NULL,
            name TEXT NOT NULL,
            x_coord REAL DEFAULT 0.0,
            y_coord REAL DEFAULT 0.0,
            description TEXT,
            FOREIGN KEY (warehouse_id) REFERENCES warehouses(id) ON DELETE CASCADE,
            UNIQUE(warehouse_id, code)
        )
    """)

    # 3. Table Items (Packages / Products)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rack_id INTEGER NOT NULL,
            code TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            sku TEXT,
            quantity INTEGER DEFAULT 0,
            pickup_location_id TEXT NOT NULL,
            status TEXT DEFAULT 'IN_STOCK',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (rack_id) REFERENCES racks(id) ON DELETE CASCADE
        )
    """)

    # 4. Table Inventory Logs
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inventory_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id INTEGER NOT NULL,
            warehouse_id INTEGER NOT NULL,
            action_type TEXT NOT NULL, -- 'IMPORT', 'EXPORT', 'PICK'
            quantity_changed INTEGER NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            note TEXT,
            FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE,
            FOREIGN KEY (warehouse_id) REFERENCES warehouses(id) ON DELETE CASCADE
        )
    """)

    # 5. Table Robot Activity & Movement Logs (always records robot trips & events)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS robot_activity_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            warehouse_code TEXT DEFAULT '-',
            item_code TEXT DEFAULT 'AGV',
            item_name TEXT NOT NULL,
            action_type TEXT NOT NULL,
            quantity_changed INTEGER DEFAULT 0,
            note TEXT
        )
    """)

    # 6. Table Missions (Phase 3)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS missions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mission_code TEXT UNIQUE NOT NULL,
            warehouse_code TEXT NOT NULL,
            item_id INTEGER NOT NULL,
            start_waypoint TEXT NOT NULL,
            goal_waypoint TEXT NOT NULL,
            status TEXT DEFAULT 'CREATED', 
            current_waypoint_index INTEGER DEFAULT 0,
            route_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (item_id) REFERENCES items(id) ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()

def seed_initial_data():
    """Populate initial sample warehouses A, B, C, D if DB is fresh."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM warehouses")
    count = cursor.fetchone()[0]
    if count == 0:
        warehouses_data = [
            ("A", "Kho Hàng Linh Kiện Đột Phá A", "Kho chuyên chứa bo mạch và thiết bị điện tử.", None),
            ("B", "Kho Hàng Động Cơ & Cơ Khí B", "Kho chứa động cơ, linh kiện cơ khí nặng.", None),
            ("C", "Kho Hàng Cảm Biến & Vi Mạch C", "Kho chứa cảm biến, chip bán dẫn vi mô.", None),
            ("D", "Kho Hàng Đóng Gói Thành Phẩm D", "Kho lưu trữ hàng hóa hoàn thiện sẵn sàng xuất kho.", None),
        ]

        for code, name, desc, plan in warehouses_data:
            cursor.execute(
                "INSERT INTO warehouses (code, name, description, floor_plan_data) VALUES (?, ?, ?, ?)",
                (code, name, desc, plan)
            )
            wh_id = cursor.lastrowid

            # Create 3 Racks for each Warehouse
            for r_idx in range(1, 4):
                rack_code = f"RACK-{code}{r_idx}"
                rack_name = f"Kệ Hàng {code}{r_idx}"
                x_c = 100.0 * r_idx
                y_c = 150.0

                cursor.execute(
                    "INSERT INTO racks (warehouse_id, code, name, x_coord, y_coord, description) VALUES (?, ?, ?, ?, ?, ?)",
                    (wh_id, rack_code, rack_name, x_c, y_c, f"Kệ số {r_idx} tại Kho {code}")
                )

        conn.commit()
        print("[DATABASE] Đã tạo 4 Kho A, B, C, D sẵn sàng cho người dùng tự thêm sản phẩm thật!")
    
    conn.close()

def delete_item(item_id):
    """Deletes an item, logging the deletion first so history stays visible."""
    conn = get_db_connection()
    cursor = conn.cursor()
    row = cursor.execute("""
        SELECT i.code, i.name, i.quantity, w.code as wh_code
        FROM items i
        JOIN racks r ON i.rack_id = r.id
        JOIN warehouses w ON r.warehouse_id = w.id
        WHERE i.id = ?
    """, (item_id,)).fetchone()
    if row:
        cursor.execute("""
            INSERT INTO robot_activity_logs (timestamp, warehouse_code, item_code, item_name, action_type, quantity_changed, note)
            VALUES (?, ?, ?, ?, 'XÓA SP', ?, 'Đã xóa sản phẩm khỏi kho')
        """, (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), row["wh_code"], row["code"], row["name"], -int(row["quantity"] or 0)))
    cursor.execute("DELETE FROM items WHERE id = ?", (item_id,))
    cursor.execute("DELETE FROM inventory_logs WHERE item_id = ?", (item_id,))
    cursor.execute("DELETE FROM missions WHERE item_id = ?", (item_id,))
    conn.commit()
    conn.close()
    return True

def clear_dummy_data():
    """Wipes all dummy items, missions, and logs to provide a clean slate."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM items")
    cursor.execute("DELETE FROM inventory_logs")
    cursor.execute("DELETE FROM robot_activity_logs")
    cursor.execute("DELETE FROM missions")
    conn.commit()
    conn.close()
    return True


def log_robot_movement(from_code, to_code, action_type="DI CHUYỂN", distance_m=0.0, note="", route_summary=None):
    """Ghi nhật ký mỗi lần xe robot di chuyển giữa các điểm kho A, B, C, D."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    route_text = route_summary or f"{from_code} ➔ {to_code}"
    dist_note = f"Quãng đường {round(float(distance_m), 2)}m" if distance_m else ""
    full_note = f"{dist_note} — {note}".strip(" —") if note else (dist_note or "Di chuyển trên bản đồ")
    cursor.execute("""
        INSERT INTO robot_activity_logs (timestamp, warehouse_code, item_code, item_name, action_type, quantity_changed, note)
        VALUES (?, ?, 'AGV', ?, ?, 0, ?)
    """, (ts, route_text, f"Xe di chuyển: {route_text}", action_type, full_note))
    conn.commit()
    conn.close()
    return True

def seed_sample_items():
    """Populates 8 sample items across warehouses A, B, C, D."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM items")
    if cursor.fetchone()[0] > 0:
        conn.close()
        return False
    
    racks = {row["code"]: row["id"] for row in conn.execute("SELECT id, code FROM racks").fetchall()}
    samples = [
        (racks.get("RACK-A1", 1), "ESP32-DEV", "Bo Mạch ESP32 NodeMCU Wi-Fi/BLE", "SKU-ESP32", 15, "WP_KHO_A"),
        (racks.get("RACK-A2", 2), "ARD-UNO", "Bo Mạch Arduino Uno R3 ATmega328P", "SKU-UNO", 20, "WP_KHO_A"),
        (racks.get("RACK-A3", 3), "RPI-4B", "Mạch Nhúng Raspberry Pi 4 Model B 4GB", "SKU-RPI4", 8, "WP_KHO_A"),
        (racks.get("RACK-B1", 4), "CHASSIS-AGV", "Khung Xe AGV Nhôm Định Hình 2020", "SKU-CHASSIS", 12, "WP_KHO_B"),
        (racks.get("RACK-B2", 5), "MECANUM-SET", "Bộ 4 Bánh Xe Mecanum Đa Hướng 80mm", "SKU-MECANUM", 16, "WP_KHO_B"),
        (racks.get("RACK-C1", 7), "HC-SR04", "Cảm Biến Khoảng Cách Siêu Âm HC-SR04", "SKU-SR04", 30, "WP_KHO_C"),
        (racks.get("RACK-C2", 8), "MPU-6050", "Cảm Biến Góc Nghiêng IMU 6-DOF Gyro", "SKU-MPU", 25, "WP_KHO_C"),
        (racks.get("RACK-D1", 10), "AGV-PACK", "Kiện Hàng Robot AGV Hoàn Thiện Đóng Hộp", "SKU-AGVPACK", 5, "WP_KHO_D")
    ]
    for r_id, code, name, sku, qty, wp in samples:
        cursor.execute(
            "INSERT INTO items (rack_id, code, name, sku, quantity, pickup_location_id, status) VALUES (?, ?, ?, ?, ?, ?, 'IN_STOCK')",
            (r_id, code, name, sku, qty, wp)
        )
    conn.commit()
    conn.close()
    return True


# --- CRUD HELPER FUNCTIONS ---

def get_all_warehouses():
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM warehouses ORDER BY code ASC").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_warehouse_by_code(code):
    conn = get_db_connection()
    row = conn.execute("SELECT * FROM warehouses WHERE code = ?", (code,)).fetchone()
    conn.close()
    return dict(row) if row else None

def get_racks_by_warehouse(warehouse_id):
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM racks WHERE warehouse_id = ? ORDER BY code ASC", (warehouse_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_items_by_rack(rack_id):
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM items WHERE rack_id = ? ORDER BY code ASC", (rack_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_all_items():
    conn = get_db_connection()
    query = """
        SELECT i.*, r.name as rack_name, r.code as rack_code, w.code as warehouse_code, w.name as warehouse_name
        FROM items i
        JOIN racks r ON i.rack_id = r.id
        JOIN warehouses w ON r.warehouse_id = w.id
        ORDER BY i.id DESC
    """
    rows = conn.execute(query).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def add_warehouse(code, name, description="", floor_plan_data=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO warehouses (code, name, description, floor_plan_data) VALUES (?, ?, ?, ?)",
        (code.upper(), name, description, floor_plan_data)
    )
    conn.commit()
    wh_id = cursor.lastrowid
    conn.close()
    return wh_id

def add_rack(warehouse_id, code, name, x_coord=0.0, y_coord=0.0, description=""):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO racks (warehouse_id, code, name, x_coord, y_coord, description) VALUES (?, ?, ?, ?, ?, ?)",
        (warehouse_id, code, name, x_coord, y_coord, description)
    )
    conn.commit()
    rack_id = cursor.lastrowid
    conn.close()
    return rack_id

def add_item(rack_id, code, name, sku="", quantity=0, pickup_location_id=""):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO items (rack_id, code, name, sku, quantity, pickup_location_id) VALUES (?, ?, ?, ?, ?, ?)",
        (rack_id, code, name, sku, quantity, pickup_location_id)
    )
    item_id = cursor.lastrowid
    
    rack = cursor.execute("SELECT warehouse_id FROM racks WHERE id = ?", (rack_id,)).fetchone()
    if rack:
        cursor.execute(
            "INSERT INTO inventory_logs (item_id, warehouse_id, action_type, quantity_changed, note) VALUES (?, ?, ?, ?, ?)",
            (item_id, rack['warehouse_id'], 'IMPORT', quantity, 'Nhập hàng mới vào hệ thống')
        )

    conn.commit()
    conn.close()
    return item_id

def log_pickup_action(item_id, qty=1, note="Lấy hàng thành công bởi Robot"):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    item = cursor.execute("SELECT i.*, r.warehouse_id FROM items i JOIN racks r ON i.rack_id = r.id WHERE i.id = ?", (item_id,)).fetchone()
    if not item:
        conn.close()
        return False
    
    new_qty = max(0, item['quantity'] - qty)
    new_status = 'OUT_OF_STOCK' if new_qty == 0 else 'IN_STOCK'

    cursor.execute("UPDATE items SET quantity = ?, status = ? WHERE id = ?", (new_qty, new_status, item_id))
    cursor.execute(
        "INSERT INTO inventory_logs (item_id, warehouse_id, action_type, quantity_changed, note) VALUES (?, ?, ?, ?, ?)",
        (item_id, item['warehouse_id'], 'PICK', -qty, note)
    )

    conn.commit()
    conn.close()
    return True

def get_inventory_logs(limit=60):
    init_db()
    conn = get_db_connection()
    query = """
        SELECT timestamp, warehouse_code, item_code, item_name, action_type, quantity_changed, note
        FROM (
            SELECT l.timestamp as timestamp, w.code as warehouse_code, i.code as item_code,
                   i.name as item_name, l.action_type as action_type, l.quantity_changed as quantity_changed, l.note as note
            FROM inventory_logs l
            JOIN items i ON l.item_id = i.id
            JOIN warehouses w ON l.warehouse_id = w.id
            UNION ALL
            SELECT r.timestamp as timestamp, r.warehouse_code as warehouse_code, r.item_code as item_code,
                   r.item_name as item_name, r.action_type as action_type, r.quantity_changed as quantity_changed, r.note as note
            FROM robot_activity_logs r
        )
        ORDER BY timestamp DESC LIMIT ?
    """
    rows = conn.execute(query, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# --- MISSION MANAGEMENT FUNCTIONS (PHASE 3) ---

def create_mission_in_db(mission_code, warehouse_code, item_id, start_wp, goal_wp, route_data):
    conn = get_db_connection()
    cursor = conn.cursor()
    route_json = json.dumps(route_data)
    cursor.execute("""
        INSERT INTO missions (mission_code, warehouse_code, item_id, start_waypoint, goal_waypoint, status, route_json)
        VALUES (?, ?, ?, ?, ?, 'CREATED', ?)
    """, (mission_code, warehouse_code, item_id, start_wp, goal_wp, route_json))
    conn.commit()
    m_id = cursor.lastrowid
    conn.close()
    return m_id

def update_mission_status_in_db(mission_id, status, index=0):
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now().isoformat()
    cursor.execute("""
        UPDATE missions 
        SET status = ?, current_waypoint_index = ?, updated_at = ?
        WHERE id = ?
    """, (status, index, now, mission_id))
    conn.commit()
    conn.close()

def get_active_mission_from_db():
    conn = get_db_connection()
    query = """
        SELECT m.*, i.name as item_name, i.code as item_code, i.pickup_location_id
        FROM missions m
        JOIN items i ON m.item_id = i.id
        WHERE m.status IN ('CREATED', 'NAVIGATING', 'ARRIVED', 'AI_VERIFYING', 'GRASPING')
        ORDER BY m.id DESC LIMIT 1
    """
    row = conn.execute(query).fetchone()
    conn.close()
    if row:
        res = dict(row)
        res['route_data'] = json.loads(res['route_json']) if res['route_json'] else []
        return res
    return None

def get_all_missions_from_db(limit=30):
    conn = get_db_connection()
    query = """
        SELECT m.*, i.name as item_name, i.code as item_code
        FROM missions m
        JOIN items i ON m.item_id = i.id
        ORDER BY m.id DESC LIMIT ?
    """
    rows = conn.execute(query, (limit,)).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d['route_data'] = json.loads(d['route_json']) if d['route_json'] else []
        result.append(d)
    return result

if __name__ == "__main__":
    seed_initial_data()
    print("Warehouses:", get_all_warehouses())
