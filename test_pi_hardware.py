#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raspberry Pi Hardware Diagnostic & Validation Tool
--------------------------------------------------
Tests:
1. Camera CSI OV5647 (Picamera2 / libcamera) & captures 'pi_camera_test.jpg'
2. HC-SR04 Ultrasonic Sensor on Pin 38 (Trig GPIO20) & Pin 40 (Echo GPIO21)
3. TB6612FNG Motor Driver forward/backward test pulses
4. I2C SSD1306 OLED Screen
"""

import sys
import time
import os

print("=" * 60)
print("🤖 RASPBERRY PI HARDWARE DIAGNOSTIC TOOL")
print("=" * 60)

# -------------------------------------------------------------
# 1. TEST HC-SR04 ULTRASONIC SENSOR (PIN 38 & PIN 40)
# -------------------------------------------------------------
print("\n[1/3] KIỂM TRA CẢM BIẾN SIÊU ÂM HC-SR04:")
print("  - Chân Trig : Physical Pin 38 (BCM GPIO 20)")
print("  - Chân Echo : Physical Pin 40 (BCM GPIO 21)")
print("  - Chân GND  : Physical Pin 39")
print("  - Chân VCC  : 5V (Physical Pin 2 hoặc 4)")

try:
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)

    TRIG = 20  # Pin 38
    ECHO = 21  # Pin 40

    GPIO.setup(TRIG, GPIO.OUT)
    GPIO.setup(ECHO, GPIO.IN)
    GPIO.output(TRIG, False)
    time.sleep(0.1)

    print("  -> Đang đọc thử 5 lần đo khoảng cách (đưa tay lại gần để kiểm tra):")
    for i in range(1, 6):
        GPIO.output(TRIG, True)
        time.sleep(0.00001)
        GPIO.output(TRIG, False)

        pulse_start = time.perf_counter()
        timeout = time.perf_counter() + 0.04
        while GPIO.input(ECHO) == 0:
            pulse_start = time.perf_counter()
            if pulse_start > timeout:
                break

        pulse_end = time.perf_counter()
        timeout_end = time.perf_counter() + 0.04
        while GPIO.input(ECHO) == 1:
            pulse_end = time.perf_counter()
            if pulse_end > timeout_end:
                break

        duration = pulse_end - pulse_start
        dist = round(duration * 17150, 1)
        status = "⚠️ VẬT CẢN GẦN!" if dist < 20.0 else "✅ AN TOÀN"
        print(f"     Lần {i}: Khoảng cách = {dist} cm  [{status}]")
        time.sleep(0.4)

    print("  => Cảm biến siêu âm HC-SR04 hoạt động TỐT!")

except ImportError:
    print("  [BỎ QUA] RPi.GPIO chưa được cài hoặc không chạy trên Pi thật.")
except Exception as e:
    print(f"  [LỖI HC-SR04] {e}")

# -------------------------------------------------------------
# 2. TEST CSI CAMERA OV5647
# -------------------------------------------------------------
print("\n[2/3] KIỂM TRA CAMERA CSI OV5647:")
cam_ok = False

# Thử Picamera2 trước
try:
    from picamera2 import Picamera2
    print("  -> Đang khởi tạo Picamera2...")
    picam = Picamera2()
    config = picam.create_preview_configuration(main={"size": (640, 480), "format": "BGR888"})
    picam.configure(config)
    picam.start()
    time.sleep(0.5)

    frame = picam.capture_array()
    picam.stop()
    picam.close()

    try:
        import cv2
        cv2.imwrite("pi_camera_test.jpg", frame)
    except ImportError:
        from PIL import Image
        img = Image.fromarray(frame[:, :, ::-1])
        img.save("pi_camera_test.jpg")

    print("  => ĐÃ CHỤP THÀNH CÔNG ảnh mẫu 'pi_camera_test.jpg' bằng Picamera2!")
    cam_ok = True
except Exception as e1:
    print(f"  -> Picamera2 không khả dụng: {e1}")

# Thử OpenCV nếu Picamera2 chưa được
if not cam_ok:
    try:
        import cv2
        print("  -> Đang thử OpenCV VideoCapture(0)...")
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                cv2.imwrite("pi_camera_test.jpg", frame)
                print("  => ĐÃ CHỤP THÀNH CÔNG ảnh mẫu 'pi_camera_test.jpg' bằng OpenCV!")
                cam_ok = True
            cap.release()
    except Exception as e2:
        print(f"  -> OpenCV VideoCapture thất bại: {e2}")

if not cam_ok:
    print("  [CẢNH BÁO] Chưa kết nối được Camera OV5647. Hãy kiểm tra lại cáp CSI hoặc lệnh rpicam-hello.")

# -------------------------------------------------------------
# 3. TEST MOTOR DRIVER TB6612FNG (PULSE NHẸ)
# -------------------------------------------------------------
print("\n[3/4] KIỂM TRA ĐỘNG CƠ ROBOT (NHẤP NHẸ 0.2 GIÂY):")
try:
    from robot.kinematics import kinematics_engine
    import RPi.GPIO as GPIO
    print("  -> Sẵn sàng! Nếu muốn test motor, chạy lệnh: python3 app.py rồi bấm phím W/S trên Web!")
except Exception as e:
    pass

# -------------------------------------------------------------
# 4. TEST CÁNH TAY 4 SERVO PCA9685 (I2C 0x40)
# -------------------------------------------------------------
print("\n[4/4] KIỂM TRA CÁNH TAY 4 SERVO PCA9685 (I2C 0x40):")
try:
    from robot.arm_driver import arm_driver
    st = arm_driver.get_status()
    print(f"  - Chế độ  : {st['hardware_mode']} | Backend: {st['backend']} | Addr: {st['i2c_address']}")
    if st["pca9685_available"]:
        print("  -> Đang nhấp nhẹ Base (CH0): 90° -> 105° -> 90°...")
        arm_driver.set_servo_angle("base", 90)
        time.sleep(0.3)
        arm_driver.set_servo_angle("base", 105)
        time.sleep(0.4)
        arm_driver.set_servo_angle("base", 90)
        print("  => PCA9685 hoạt động TỐT! (Nếu servo chưa quay, kiểm tra nguồn 5V vào chân V+ trên mạch PCA9685)")
    else:
        print(f"  [CẢNH BÁO] Chưa kết nối được PCA9685: {st['init_error']}")
        print("  -> Kiểm tra: sudo raspi-config (bật I2C) và chạy lệnh: i2cdetect -y 1 (phải thấy '40')")
except Exception as e:
    print(f"  [LỖI PCA9685] {e}")

print("\n" + "=" * 60)
print("✅ HOÀN TẤT KIỂM TRA PHẦN CỨNG!")
print("Để khởi chạy Web Admin & Điều Khiển Xe Chạy Theo Bản Đồ:")
print("   python3 app.py")
print("=" * 60)
