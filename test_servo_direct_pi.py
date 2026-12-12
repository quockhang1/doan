#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TEST TRUC TIEP 1 SERVO LEN RASPBERRY PI (KHONG CAN PCA9685)
-----------------------------------------------------------
Dung de kiem tra nhanh xem SERVO con song hay da chay sau khi cam nham 12V!

Cach dau 3 day cua 1 con Servo (CHI TEST TUNG CON MOT):
  - Day CAM / VANG (Signal) --> Pin 7  (BCM GPIO 4) tren Raspberry Pi
  - Day NAU / DEN  (GND)    --> Pin 9  (GND) tren Raspberry Pi (noi chung GND nguon 5V)
  - Day DO         (+5V)    --> +5V cuc nguon 5V ngoai (AN TOAN NHAT!)
                                (Hoac Pin 2/4 5V tren Pi: CHI thu 1 servo khong tai,
                                 neu thay servo NONG RAN hoac Pi sap nguon thi RUT NGAY!)

Cach chay tren Raspberry Pi:
  python3 test_servo_direct_pi.py
"""

import sys
import time

SERVO_BCM_PIN = 4  # Chan vat ly Pin 7 (nam ngay tren Pin 9 GND)


def angle_to_duty(angle):
    """50Hz (chu ky 20ms): 0 deg = 0.5ms (2.5%), 90 deg = 1.5ms (7.5%), 180 deg = 2.5ms (12.5%)."""
    angle = max(0.0, min(180.0, float(angle)))
    return 2.5 + (angle / 180.0) * 10.0


def main():
    print("=" * 60)
    print("  TEST TRUC TIEP 1 SERVO LEN RASPBERRY PI (KHONG QUA PCA)")
    print("  Tin hieu: Pin 7 (GPIO 4) | GND: Pin 9 | Nguon: +5V")
    print("=" * 60)

    try:
        import RPi.GPIO as GPIO
    except ImportError:
        print("[LOI] Khong tim thay thu vien RPi.GPIO (chay file nay tren Raspberry Pi!).")
        sys.exit(1)

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SERVO_BCM_PIN, GPIO.OUT)

    pwm = GPIO.PWM(SERVO_BCM_PIN, 50)  # 50Hz chuan Servo
    pwm.start(0)

    def move_servo(angle, hold_sec=0.6):
        duty = angle_to_duty(angle)
        print(f"  -> Xoay toi {angle:3.0f} do (duty={duty:.2f}%)...")
        pwm.ChangeDutyCycle(duty)
        time.sleep(hold_sec)
        pwm.ChangeDutyCycle(0)  # Tat xung giu de do rung/giat

    try:
        print("\n[TU DONG] Dang thu quay servo: 90 -> 45 -> 135 -> 90 do...")
        for ang in (90, 45, 135, 90):
            move_servo(ang, hold_sec=0.7)
            time.sleep(0.25)

        print("\nXong test nhanh! Ban co the nhap goc (0..180), 'auto', hoac 'q' de thoat:")
        while True:
            cmd = input("Nhap goc (0..180 | auto | q): ").strip().lower()
            if not cmd:
                continue
            if cmd in ("q", "quit", "exit"):
                break
            if cmd == "auto":
                for ang in (90, 45, 135, 90):
                    move_servo(ang, hold_sec=0.7)
                    time.sleep(0.25)
            else:
                try:
                    ang = float(cmd)
                    move_servo(ang, hold_sec=0.7)
                except ValueError:
                    print("  ! Nhap so goc tu 0 den 180 (VD: 90) hoac 'auto' / 'q'.")
    except KeyboardInterrupt:
        pass
    finally:
        pwm.stop()
        GPIO.cleanup(SERVO_BCM_PIN)
        print("\nDa dung PWM va giai phong GPIO 4 (Pin 7).")


if __name__ == "__main__":
    main()
