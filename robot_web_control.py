#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raspberry Pi Robot Web Control with OLED QR Code Display
---------------------------------------------------------
- Displays QR Code on OLED (SSD1306 128x64) with Pi's LAN IP address.
- Hosts a web server (Flask) on port 5000.
- Allows controlling the robot via Phone/PC browser (W: Forward, S: Backward, A: Left, D: Right).
- Moves ONLY while button is pressed / held down (Stop on release).
- Includes Watchdog timer for safety auto-stop.
"""

import os
import sys
import time
import socket
import threading
from PIL import Image, ImageDraw, ImageFont
import qrcode

# Try importing RPi.GPIO (with fallback for testing/non-Pi environments)
try:
    import RPi.GPIO as GPIO
    HAS_GPIO = True
except ImportError:
    HAS_GPIO = False
    print("[WARNING] RPi.GPIO not found. Running in simulation mode.")

# Try importing luma OLED modules
try:
    from luma.core.interface.serial import i2c
    from luma.oled.device import ssd1306
    HAS_OLED = True
except ImportError:
    HAS_OLED = False
    print("[WARNING] luma.oled not found. OLED display disabled.")

from flask import Flask, render_template_string, request, jsonify
from robot.arm_driver import arm_driver

# ==========================================
# 1. GPIO PIN DEFINITIONS & MOTOR SETUP
# ==========================================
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

pwm_LA = None
pwm_LB = None
pwm_RA = None
pwm_RB = None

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
    set_left(1)
    set_right(1)
    set_speed(speed)

def motor_backward(speed=40):
    set_left(-1)
    set_right(-1)
    set_speed(speed)

def motor_left(speed=40):
    set_left(-1)
    set_right(1)
    set_speed(speed)

def motor_right(speed=40):
    set_left(1)
    set_right(-1)
    set_speed(speed)

def motor_stop():
    set_speed(0)
    set_left(0)
    set_right(0)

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

        if cmd == "w" or cmd == "forward":
            motor_forward(speed)
        elif cmd == "s" or cmd == "backward":
            motor_backward(speed)
        elif cmd == "a" or cmd == "left":
            motor_left(speed)
        elif cmd == "d" or cmd == "right":
            motor_right(speed)
        else:
            motor_stop()
            current_state = "STOP"

def watchdog_loop():
    """Stops the robot if no press/heartbeat command received within 0.35s."""
    global current_state
    while True:
        time.sleep(0.05)
        with state_lock:
            if current_state != "STOP" and (time.time() - last_cmd_time > 0.35):
                motor_stop()
                current_state = "STOP"

# ==========================================
# 3. GET LOCAL IP ADDRESS & DISPLAY QR ON OLED
# ==========================================
def get_ip_address():
    """Detect local IP address on Wi-Fi/LAN."""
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
        print(f"[OLED Warning] OLED initialization failed: {e}")
        oled_device = None
        return None

def show_qr_code(ip_address, port=5000):
    """Generate QR code & display on OLED with IP details."""
    url = f"http://{ip_address}:{port}"
    print("--------------------------------------------------")
    print(f"[ROBOT SERVER] Control URL: {url}")
    print("--------------------------------------------------")

    if oled_device is None:
        return

    try:
        # Create QR Code
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=2,
            border=1
        )
        qr.add_data(url)
        qr.make(fit=True)

        qr_img = qr.make_image(fill_color="black", back_color="white").convert("1")
        # Resize QR image to fit left side (60x60)
        qr_img = qr_img.resize((60, 60))

        # Create 128x64 display canvas
        canvas_img = Image.new("1", (128, 64), 0)
        # Paste QR code on left (x=2, y=2)
        canvas_img.paste(qr_img, (2, 2))

        # Draw text info on right pane (x: 64 to 127)
        draw = ImageDraw.Draw(canvas_img)
        draw.text((64, 2), "ROBOT PI", fill=1)
        draw.text((64, 16), "Quet ma QR:", fill=1)
        
        # Display IP address (wrap if long)
        draw.text((64, 30), f"{ip_address}", fill=1)
        draw.text((64, 46), f"Port: {port}", fill=1)

        oled_device.display(canvas_img)
    except Exception as e:
        print(f"[OLED Error] Failed to display QR on OLED: {e}")

# ==========================================
# 4. FLASK WEB APPLICATION & WEB UI
# ==========================================
app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>Robot Control Center</title>
    <style>
        :root {
            --bg-color: #0d1117;
            --card-bg: #161b22;
            --primary-cyan: #00f2fe;
            --primary-blue: #4facfe;
            --danger-red: #ff4b2b;
            --btn-bg: #21262d;
            --btn-active: #30363d;
            --text-color: #c9d1d9;
        }

        * {
            box-sizing: border-box;
            user-select: none;
            -webkit-user-select: none;
            touch-action: manipulation;
        }

        body {
            margin: 0;
            padding: 0;
            background-color: var(--bg-color);
            color: var(--text-color);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: space-between;
            min-height: 100vh;
            padding: 16px;
        }

        header {
            text-align: center;
            margin-top: 10px;
        }

        h1 {
            margin: 0;
            font-size: 1.5rem;
            background: linear-gradient(135deg, var(--primary-cyan), var(--primary-blue));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            letter-spacing: 1px;
        }

        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            margin-top: 6px;
            padding: 4px 12px;
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.05);
            font-size: 0.85rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        .dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background-color: #2ea44f;
            box-shadow: 0 0 8px #2ea44f;
        }

        /* Speed Control Card */
        .card {
            background: var(--card-bg);
            border: 1px solid #30363d;
            border-radius: 16px;
            padding: 16px 20px;
            width: 100%;
            max-width: 360px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
            margin: 10px 0;
        }

        .speed-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.95rem;
            margin-bottom: 8px;
            font-weight: 600;
        }

        .slider {
            width: 100%;
            height: 8px;
            border-radius: 5px;
            background: #21262d;
            outline: none;
            -webkit-appearance: none;
        }

        .slider::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 22px;
            height: 22px;
            border-radius: 50%;
            background: var(--primary-cyan);
            cursor: pointer;
            box-shadow: 0 0 10px var(--primary-cyan);
        }

        /* Controls Grid */
        .controls-container {
            display: grid;
            grid-template-columns: repeat(3, 90px);
            grid-template-rows: repeat(3, 90px);
            gap: 14px;
            justify-content: center;
            align-items: center;
            margin: 15px 0;
        }

        .btn-ctrl {
            width: 90px;
            height: 90px;
            border-radius: 20px;
            background: var(--btn-bg);
            border: 2px solid #30363d;
            color: #ffffff;
            font-size: 1.4rem;
            font-weight: 700;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            cursor: pointer;
            transition: all 0.1s ease;
            box-shadow: 0 6px 14px rgba(0, 0, 0, 0.3);
            position: relative;
            overflow: hidden;
        }

        .btn-ctrl span.sub {
            font-size: 0.75rem;
            font-weight: 500;
            color: #8b949e;
            margin-top: 2px;
        }

        .btn-ctrl:active, .btn-ctrl.active {
            transform: scale(0.94);
            background: linear-gradient(135deg, #0052d4, #4364f7, #6fb1fc);
            
            border-color: var(--primary-cyan);
            box-shadow: 0 0 20px rgba(0, 242, 254, 0.6);
        }

        .btn-ctrl:active span.sub, .btn-ctrl.active span.sub {
            color: #ffffff;
        }

        #btn-w { grid-column: 2; grid-row: 1; }
        #btn-a { grid-column: 1; grid-row: 2; }
        #btn-stop { grid-column: 2; grid-row: 2; background: #2a1215; border-color: #5c1d24; color: var(--danger-red); }
        #btn-stop:active { background: var(--danger-red); color: white; border-color: #ff758c; }
        #btn-d { grid-column: 3; grid-row: 2; }
        #btn-s { grid-column: 2; grid-row: 3; }

        /* 4-Arm Hold-to-Move Controls */
        .arm-section-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--primary-cyan);
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .arm-row {
            background: #0d1117;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 10px 12px;
            margin-bottom: 10px;
        }
        .arm-row-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .arm-btns {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }
        .btn-arm {
            height: 46px;
            border-radius: 12px;
            background: var(--btn-bg);
            border: 2px solid #30363d;
            color: #ffffff;
            font-size: 0.9rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            transition: all 0.1s ease;
        }
        .btn-arm:active, .btn-arm.active {
            transform: scale(0.95);
            background: linear-gradient(135deg, #ec4899, #8b5cf6);
            border-color: #f472b6;
            box-shadow: 0 0 16px rgba(236, 72, 153, 0.6);
        }

        /* Keyboard Info */
        footer {
            font-size: 0.8rem;
            color: #6e7681;
            text-align: center;
            margin-bottom: 10px;
        }

        .key-badge {
            background: #21262d;
            border: 1px solid #30363d;
            padding: 2px 6px;
            border-radius: 4px;
            color: #c9d1d9;
            font-family: monospace;
        }
    </style>
</head>
<body>

    <header>
        <h1>XE ROBOT RASPBERRY PI</h1>
        <div class="status-badge">
            <div class="dot" id="status-dot"></div>
            <span id="status-text">ĐÃ KẾT NỐI</span>
        </div>
    </header>

    <div class="card">
        <div class="speed-label">
            <span>Tốc độ Động Cơ:</span>
            <span id="speed-val" style="color: var(--primary-cyan);">40%</span>
        </div>
        <input type="range" min="10" max="100" value="40" class="slider" id="speed-slider">
    </div>

    <div class="controls-container">
        <button class="btn-ctrl" id="btn-w" data-cmd="w">
            W
            <span class="sub">TIẾN</span>
        </button>

        <button class="btn-ctrl" id="btn-a" data-cmd="a">
            A
            <span class="sub">TRÁI</span>
        </button>

        <button class="btn-ctrl" id="btn-stop" data-cmd="stop">
            STOP
            <span class="sub">DỪNG</span>
        </button>

        <button class="btn-ctrl" id="btn-d" data-cmd="d">
            D
            <span class="sub">PHẢI</span>
        </button>

        <button class="btn-ctrl" id="btn-s" data-cmd="s">
            S
            <span class="sub">LÙI</span>
        </button>
    </div>

    <!-- 4-SERVO ARM HOLD-TO-MOVE CONTROL CARD -->
    <div class="card" style="max-width: 400px;">
        <div class="arm-section-title">
            <span>🦾 ĐIỀU KHIỂN 4 CÁNH TAY (ĐÈ CHẠY / NHẢ DỪNG)</span>
            <button type="button" onclick="resetArmHome()" style="background:#21262d; color:#00f2fe; border:1px solid #30363d; border-radius:8px; padding:4px 8px; font-size:0.75rem; font-weight:700; cursor:pointer;">🏠 HOME</button>
        </div>

        <div class="speed-label" style="font-size:0.82rem;">
            <span>Tốc độ chạy cánh tay:</span>
            <span id="arm-speed-val" style="color: #f472b6;">45°/s</span>
        </div>
        <input type="range" min="15" max="110" value="45" class="slider" id="arm-speed-slider" style="margin-bottom:12px;">

        <!-- CH0: Vươn dài ra -->
        <div class="arm-row">
            <div class="arm-row-header">
                <span>CH0 - Vươn Dài Ra [Phím 1/2]</span>
                <span id="ang-elbow" style="color:var(--primary-cyan);">0°</span>
            </div>
            <div class="arm-btns">
                <button type="button" class="btn-arm" data-servo="elbow" data-dir="-1">▼ Thu Ngắn (-)</button>
                <button type="button" class="btn-arm" data-servo="elbow" data-dir="1">Vươn Dài Ra (+) ▲</button>
            </div>
        </div>

        <!-- CH1: Chiều cao -->
        <div class="arm-row">
            <div class="arm-row-header">
                <span>CH1 - Chiều Cao (Nâng / Hạ) [Phím 3/4]</span>
                <span id="ang-shoulder" style="color:var(--primary-cyan);">0°</span>
            </div>
            <div class="arm-btns">
                <button type="button" class="btn-arm" data-servo="shoulder" data-dir="-1">▼ Hạ Thấp (-)</button>
                <button type="button" class="btn-arm" data-servo="shoulder" data-dir="1">Nâng Cao (+) ▲</button>
            </div>
        </div>

        <!-- CH2: Mỏ kẹp -->
        <div class="arm-row" style="margin-bottom: 4px;">
            <div class="arm-row-header">
                <span>CH2 - Mỏ Kẹp (Giữ Lực Liên Tục) [Phím 5/6]</span>
                <span id="ang-gripper" style="color:var(--primary-cyan);">0°</span>
            </div>
            <div class="arm-btns">
                <button type="button" class="btn-arm" data-servo="gripper" data-dir="-1">◀ Mở Kẹp (-)</button>
                <button type="button" class="btn-arm" data-servo="gripper" data-dir="1">Đóng Kẹp (+) ▶</button>
            </div>
        </div>
    </div>

    <footer>
        <p>Xe: Giữ nút / phím <span class="key-badge">W</span> <span class="key-badge">A</span> <span class="key-badge">S</span> <span class="key-badge">D</span> • 4 Cánh tay: Giữ nút / phím <span class="key-badge">1-8</span></p>
    </footer>

    <script>
        let currentCmd = "stop";
        let intervalTimer = null;
        let speedSlider = document.getElementById("speed-slider");
        let speedVal = document.getElementById("speed-val");

        speedSlider.addEventListener("input", function() {
            speedVal.innerText = this.value + "%";
        });

        function sendCommand(cmd) {
            let speed = speedSlider.value;
            fetch(`/control?cmd=${cmd}&speed=${speed}`)
                .catch(err => console.error("Error sending command:", err));
        }

        function startMove(cmd) {
            if (currentCmd === cmd && intervalTimer !== null) return;
            currentCmd = cmd;
            
            // Haptic vibration feedback on mobile
            if (navigator.vibrate) navigator.vibrate(30);

            // Send command immediately
            sendCommand(cmd);

            // Keep sending command every 120ms while holding down
            if (intervalTimer) clearInterval(intervalTimer);
            intervalTimer = setInterval(() => {
                if (currentCmd !== "stop") {
                    sendCommand(currentCmd);
                }
            }, 120);
        }

        function stopMove() {
            if (currentCmd === "stop") return;
            currentCmd = "stop";
            if (intervalTimer) {
                clearInterval(intervalTimer);
                intervalTimer = null;
            }
            sendCommand("stop");
        }

        // Attach Touch & Mouse events to control buttons
        const buttons = document.querySelectorAll(".btn-ctrl");
        buttons.forEach(btn => {
            let cmd = btn.getAttribute("data-cmd");

            if (cmd === "stop") {
                btn.addEventListener("click", stopMove);
                return;
            }

            // Mouse Events
            btn.addEventListener("mousedown", (e) => { e.preventDefault(); startMove(cmd); });
            btn.addEventListener("mouseup", (e) => { e.preventDefault(); stopMove(); });
            btn.addEventListener("mouseleave", (e) => { e.preventDefault(); stopMove(); });

            // Touch Events (Mobile)
            btn.addEventListener("touchstart", (e) => { e.preventDefault(); startMove(cmd); });
            btn.addEventListener("touchend", (e) => { e.preventDefault(); stopMove(); });
            btn.addEventListener("touchcancel", (e) => { e.preventDefault(); stopMove(); });
        });

        // Keyboard Controls (W, A, S, D)
        const keyMap = {
            'w': 'w', 'W': 'w', 'ArrowUp': 'w',
            's': 's', 'S': 's', 'ArrowDown': 's',
            'a': 'a', 'A': 'a', 'ArrowLeft': 'a',
            'd': 'd', 'D': 'd', 'ArrowRight': 'd'
        };

        // 4-Servo Arm Hold-to-Move Controls (Move while held, stop immediately on release)
        const armSpeedSlider = document.getElementById("arm-speed-slider");
        const armSpeedVal = document.getElementById("arm-speed-val");
        if (armSpeedSlider) {
            armSpeedSlider.addEventListener("input", function() {
                armSpeedVal.innerText = this.value + "°/s";
            });
        }

        let armTimers = {};
        let armDirs = {};

        function updateArmLabels(angles) {
            if (!angles) return;
            ['base', 'shoulder', 'elbow', 'gripper'].forEach(s => {
                const el = document.getElementById(`ang-${s}`);
                if (el && typeof angles[s] !== 'undefined') el.innerText = angles[s] + "°";
            });
        }

        function sendArmCmd(servo, dir) {
            let spd = armSpeedSlider ? armSpeedSlider.value : 45;
            fetch(`/arm_control?servo=${servo}&dir=${dir}&speed=${spd}`)
                .then(r => r.json())
                .then(d => { if (d && d.angles) updateArmLabels(d.angles); })
                .catch(err => console.error("Arm control error:", err));
        }

        function startArmMove(servo, dir) {
            dir = parseInt(dir) || 0;
            if (armDirs[servo] === dir && armTimers[servo]) return;
            if (armTimers[servo]) clearInterval(armTimers[servo]);
            armDirs[servo] = dir;
            document.querySelectorAll(`.btn-arm[data-servo="${servo}"][data-dir="${dir}"]`).forEach(b => b.classList.add("active"));
            if (navigator.vibrate) navigator.vibrate(20);
            sendArmCmd(servo, dir);
            armTimers[servo] = setInterval(() => {
                if (armDirs[servo] === dir) sendArmCmd(servo, dir);
            }, 90);
        }

        function stopArmMove(servo) {
            if (armTimers[servo]) {
                clearInterval(armTimers[servo]);
                armTimers[servo] = null;
            }
            const wasRunning = !!armDirs[servo];
            armDirs[servo] = 0;
            document.querySelectorAll(`.btn-arm[data-servo="${servo}"]`).forEach(b => b.classList.remove("active"));
            if (wasRunning) sendArmCmd(servo, 0);
        }

        function resetArmHome() {
            ['base', 'shoulder', 'elbow', 'gripper'].forEach(s => stopArmMove(s));
            fetch('/arm_home', { method: 'POST' })
                .then(r => r.json())
                .then(d => { if (d && d.angles) updateArmLabels(d.angles); });
        }

        document.querySelectorAll(".btn-arm").forEach(btn => {
            const servo = btn.getAttribute("data-servo");
            const dir = parseInt(btn.getAttribute("data-dir"));
            btn.addEventListener("mousedown", (e) => { e.preventDefault(); startArmMove(servo, dir); });
            btn.addEventListener("mouseup", (e) => { e.preventDefault(); stopArmMove(servo); });
            btn.addEventListener("mouseleave", (e) => { e.preventDefault(); if (armDirs[servo] === dir) stopArmMove(servo); });
            btn.addEventListener("touchstart", (e) => { e.preventDefault(); startArmMove(servo, dir); }, { passive: false });
            btn.addEventListener("touchend", (e) => { e.preventDefault(); stopArmMove(servo); }, { passive: false });
            btn.addEventListener("touchcancel", (e) => { e.preventDefault(); stopArmMove(servo); }, { passive: false });
        });

        const armKeyMap = {
            '1': { servo: 'elbow', dir: -1 },
            '2': { servo: 'elbow', dir: 1 },
            '3': { servo: 'shoulder', dir: -1 },
            '4': { servo: 'shoulder', dir: 1 },
            '5': { servo: 'gripper', dir: -1 },
            '6': { servo: 'gripper', dir: 1 }
        };

        window.addEventListener("keydown", (e) => {
            if (armKeyMap[e.key]) {
                e.preventDefault();
                startArmMove(armKeyMap[e.key].servo, armKeyMap[e.key].dir);
            }
        });
        window.addEventListener("keyup", (e) => {
            if (armKeyMap[e.key]) {
                e.preventDefault();
                stopArmMove(armKeyMap[e.key].servo);
            }
        });
        window.addEventListener("blur", () => {
            stopMove();
            ['base', 'shoulder', 'elbow', 'gripper'].forEach(s => stopArmMove(s));
        });

        let activeKeys = {};

        window.addEventListener("keydown", (e) => {
            let key = e.key;
            if (keyMap[key] && !activeKeys[key]) {
                activeKeys[key] = true;
                let cmd = keyMap[key];
                let btn = document.getElementById(`btn-${cmd}`);
                if (btn) btn.classList.add("active");
                startMove(cmd);
            }
        });

        window.addEventListener("keyup", (e) => {
            let key = e.key;
            if (keyMap[key]) {
                activeKeys[key] = false;
                let cmd = keyMap[key];
                let btn = document.getElementById(`btn-${cmd}`);
                if (btn) btn.classList.remove("active");
                
                // If no movement keys are active, stop
                let stillPressed = Object.keys(activeKeys).some(k => activeKeys[k]);
                if (!stillPressed) {
                    stopMove();
                }
            }
        });
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/control")
def control():
    cmd = request.args.get("cmd", "stop").lower()
    try:
        speed = int(request.args.get("speed", 40))
    except ValueError:
        speed = 40
    
    update_command(cmd, speed)
    return jsonify({"status": "ok", "command": cmd, "speed": speed})

@app.route("/arm_control")
def arm_control():
    servo = request.args.get("servo", "base").lower().strip()
    try:
        direction = int(request.args.get("dir", 0))
    except ValueError:
        direction = 0
    try:
        speed = float(request.args.get("speed", 45))
    except ValueError:
        speed = 45.0
    try:
        res = arm_driver.jog_servo(servo, direction, speed)
        return jsonify({"status": "ok", **res})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/arm_home", methods=["POST"])
def arm_home():
    angles = arm_driver.reset_home()
    return jsonify({"status": "ok", "angles": angles})

# ==========================================
# 5. MAIN ENTRY POINT
# ==========================================
if __name__ == "__main__":
    print("==================================================")
    print("   RASPBERRY PI ROBOT WEB CONTROL INITIALIZING    ")
    print("==================================================")

    # Init GPIO & Motors
    init_gpio()

    # Init OLED & Show QR Code
    init_oled()
    ip_addr = get_ip_address()
    show_qr_code(ip_addr, port=5000)

    # Start Watchdog Background Thread
    wd_thread = threading.Thread(target=watchdog_loop, daemon=True)
    wd_thread.start()

    try:
        # Start Flask Web Server on 0.0.0.0:5000
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n[INFO] Stopping Robot Server...")
    finally:
        cleanup_gpio()
        if oled_device:
            try:
                oled_device.clear()
            except Exception:
                pass
        print("[INFO] GPIO Cleaned up. Goodbye!")
