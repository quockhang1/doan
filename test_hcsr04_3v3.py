#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TEST RIENG CAM BIEN SIEU AM HC-SR04 (NGUON 3.3V) TREN RASPBERRY PI
------------------------------------------------------------------
Dau day theo dung so chan do an (Raspberry Pi 40-pin header):
  - VCC  --> Pin 1 hoac Pin 17 (3.3V)
  - GND  --> Pin 39 (GND)
  - TRIG --> Pin 38 (BCM GPIO 20)
  - ECHO --> Pin 40 (BCM GPIO 21)  [Vi dung nguon 3.3V nen ECHO ra 3.3V, cam thang vao Pi]

LUU Y QUAN TRONG KHI DUNG 3.3V:
  - Ban HC-SR04P / HC-SR04+ (ho tro 3V-5.5V): Chay truc tiep voi 3.3V, KHONG can cau phan ap.
  - Ban HC-SR04 loai thuong (chi chay 5V): Cap 3.3V thuong se luon TIMEOUT (khong phat song)
    -> Phai cap VCC=5V (Pin 2/4) VA mac cau phan ap R1=1k, R2=2k tren chan ECHO truoc khi vao Pi!

Cach chay tren Raspberry Pi:
  python3 test_hcsr04_3v3.py
  (Hoac doi chan GPIO tuy y: python3 test_hcsr04_3v3.py --trig 20 --echo 21)
"""

import argparse
import statistics
import sys
import time


def measure_once(GPIO, trig_pin, echo_pin, timeout_s=0.10):
    """Do 1 lan va tra ve (distance_cm, error_code)."""
    # Kiem tra xem ECHO co dang bi ket muc 1 SAN tu truoc khi kich TRIG khong
    if GPIO.input(echo_pin) == 1:
        time.sleep(0.05)
        if GPIO.input(echo_pin) == 1:
            return None, "STUCK_HIGH_IDLE"

    # Dam bao TRIG o muc LOW truoc khi phat xung
    GPIO.output(trig_pin, False)
    time.sleep(0.002)

    # Phat xung 10 micro-giay tren chan TRIG
    GPIO.output(trig_pin, True)
    time.sleep(0.00001)
    GPIO.output(trig_pin, False)

    # 1. Cho chan ECHO len muc HIGH (1)
    t_wait = time.perf_counter()
    deadline = t_wait + 0.04
    while GPIO.input(echo_pin) == 0:
        t_wait = time.perf_counter()
        if t_wait > deadline:
            return None, "TIMEOUT_NO_ECHO"

    pulse_start = t_wait

    # 2. Cho chan ECHO ha xuong muc LOW (0) (cho toi da 100ms de khong bao nham timeout 38-60ms)
    t_end = pulse_start
    deadline_end = pulse_start + timeout_s
    while GPIO.input(echo_pin) == 1:
        t_end = time.perf_counter()
        if t_end > deadline_end:
            return None, "TIMEOUT_STUCK_HIGH"

    duration = t_end - pulse_start
    distance_cm = round(duration * 17150.0, 1)
    if distance_cm < 1.5 or distance_cm > 450.0:
        return distance_cm, "OUT_OF_RANGE"
    return distance_cm, None


def main():
    parser = argparse.ArgumentParser(description="Test rieng HC-SR04 (3.3V) tren Raspberry Pi")
    parser.add_argument("--trig", type=int, default=20, help="Chan BCM TRIG (mac dinh: 20 = Pin 38)")
    parser.add_argument("--echo", type=int, default=21, help="Chan BCM ECHO (mac dinh: 21 = Pin 40)")
    parser.add_argument("--interval", type=float, default=0.35, help="Chu ky do (giay)")
    args = parser.parse_args()

    print("=" * 64)
    print("  TEST RIENG CAM BIEN SIEU AM HC-SR04 (NGUON 3.3V)")
    print(f"  TRIG = BCM GPIO {args.trig} (Pin 38) | ECHO = BCM GPIO {args.echo} (Pin 40)")
    print("  VCC  = 3.3V (Pin 1/17)       | GND  = Pin 39")
    print("  Nhan Ctrl + C de dung.")
    print("=" * 64)

    try:
        import RPi.GPIO as GPIO
    except ImportError:
        print("[LOI] Khong tim thay RPi.GPIO! Hay chay file nay tren Raspberry Pi.")
        sys.exit(1)

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(args.trig, GPIO.OUT)
    GPIO.setup(args.echo, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
    GPIO.output(args.trig, False)
    time.sleep(0.2)

    consecutive_timeouts = 0
    count = 0

    try:
        while True:
            count += 1
            samples = []
            last_err = None

            # Lay 3 mau nhanh va lay trung vi (loc nhieu)
            for _ in range(3):
                dist, err = measure_once(GPIO, args.trig, args.echo)
                if err is None and dist is not None:
                    samples.append(dist)
                else:
                    last_err = err
                time.sleep(0.03)

            if samples:
                consecutive_timeouts = 0
                med = round(statistics.median(samples), 1)
                bar_len = min(30, max(1, int(med / 3)))
                bar = "#" * bar_len
                warn = "⚠️ VAT CAN GAN!" if med < 20.0 else "✅ AN TOAN"
                print(f"[{count:03d}] Khoang cach: {med:6.1f} cm  |{bar:<30}| {warn}")
            else:
                consecutive_timeouts += 1
                if last_err == "STUCK_HIGH_IDLE":
                    print(f"[{count:03d}] [LOI] ECHO bi ket muc 1 SAN (ngay ca khi chua kich TRIG)!")
                    if consecutive_timeouts == 2:
                        print("      -> 99% do: (1) Long/dut day GND, (2) Cam nham ECHO vao 3.3V/nguoc 4 chan,")
                        print("         hoac (3) Cam bien la ban 5V thuong bi treo chip khi cap 3.3V!")
                elif last_err == "TIMEOUT_NO_ECHO":
                    print(f"[{count:03d}] [LOI] Khong nhan duoc xung ECHO (ECHO luon = 0).")
                    if consecutive_timeouts == 3:
                        print("      -> Goi y: Kiem tra lai day TRIG/ECHO/GND. Neu la ban HC-SR04 loai thuong")
                        print("         (chi ho tro 5V, khong phai HC-SR04P 3.3V) thi cap 3.3V se KHONG phat song!")
                elif last_err == "TIMEOUT_STUCK_HIGH":
                    print(f"[{count:03d}] [LOI] ECHO len 1 sau TRIG nhung khong ha xuong sau 100ms (treo/khong co song phan xa).")
                else:
                    print(f"[{count:03d}] [NGOAI PHAM VI] Gia tri do ngoai 2..400 cm ({last_err}).")

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nDa dung test HC-SR04.")
    finally:
        GPIO.cleanup([args.trig, args.echo])


if __name__ == "__main__":
    main()
