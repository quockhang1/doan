#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TEST RIENG CANH TAY 4 SERVO QUA PCA9685 (CHAY DOC LAP TREN RASPBERRY PI)
-----------------------------------------------------------------------
Dau day chuan theo so chan vat ly Raspberry Pi (40-pin header):
  - Pin 1 (3.3V)  --> VCC  (PCA9685)
  - Pin 3 (SDA1)  --> SDA  (PCA9685)
  - Pin 5 (SCL1)  --> SCL  (PCA9685)
  - Pin 9 (GND)   --> GND  (PCA9685)
  - Chan OE       --> DE TRONG (khong cam day!)
  - Coc xanh V+   --> +5V nguon ngoai (dung cuc +)
  - Coc xanh GND  --> GND nguon ngoai (chung GND voi Pi)

Cach chay tren Raspberry Pi:
  python3 test_arm_only.py
"""

import os
import sys
import time

# Thanh ghi chuan PCA9685
MODE1 = 0x00
MODE2 = 0x01
PRESCALE = 0xFE
LED0_ON_L = 0x06
ALL_LED_OFF_H = 0xFD


class SimplePCA9685:
    def __init__(self, addr=0x40, freq=50, bus_num=1):
        self.addr = addr
        self.freq = freq
        self.bus_num = bus_num
        self._bus = None
        self._fd = None
        self.backend = None

        # Tu dong chon smbus2 -> smbus -> /dev/i2c-1 (khong can cai them thu vien)
        try:
            from smbus2 import SMBus
            self._bus = SMBus(bus_num)
            self.backend = "smbus2"
        except Exception:
            try:
                import smbus
                self._bus = smbus.SMBus(bus_num)
                self.backend = "smbus"
            except Exception:
                import fcntl
                self._fd = os.open(f"/dev/i2c-{bus_num}", os.O_RDWR)
                fcntl.ioctl(self._fd, 0x0703, addr)
                self.backend = f"/dev/i2c-{bus_num}"

    def write_reg(self, reg, val):
        val = int(val) & 0xFF
        if self._bus is not None:
            self._bus.write_byte_data(self.addr, reg, val)
        else:
            os.write(self._fd, bytes([reg & 0xFF, val]))

    def read_reg(self, reg):
        if self._bus is not None:
            return self._bus.read_byte_data(self.addr, reg) & 0xFF
        os.write(self._fd, bytes([reg & 0xFF]))
        return os.read(self._fd, 1)[0] & 0xFF

    def scan_i2c(self):
        """Quet cac dia chi I2C dang co mat tren bus 1."""
        found = []
        if self._bus is not None:
            for a in range(0x03, 0x78):
                try:
                    self._bus.read_byte(a)
                    found.append(f"0x{a:02X}")
                except Exception:
                    pass
        return found

    def init_50hz(self):
        # Kiem tra chip co tra loi khong
        _ = self.read_reg(MODE1)
        # Cau hinh totem-pole & thuc day chip
        self.write_reg(MODE2, 0x04)
        self.write_reg(MODE1, 0x00)
        time.sleep(0.005)
        # Vao SLEEP de ghi tan so 50Hz (prescale = 121 = 0x79)
        oldmode = self.read_reg(MODE1)
        prescale = int(round(25_000_000.0 / (4096.0 * self.freq))) - 1
        self.write_reg(MODE1, (oldmode & 0x7F) | 0x10)
        self.write_reg(PRESCALE, prescale)
        self.write_reg(MODE1, oldmode & ~0x10)
        time.sleep(0.005)
        self.write_reg(MODE1, (oldmode & ~0x10) | 0xA0)
        return self.read_reg(MODE1), self.read_reg(PRESCALE)

    def set_angle(self, ch, angle):
        """Dat goc 0..180 do (500us..2500us tai 50Hz -> 102..512 tick)."""
        ch = int(ch)
        angle = max(0.0, min(180.0, float(angle)))
        pulse_us = 500.0 + (angle / 180.0) * 2000.0
        off_tick = int(round((pulse_us / 20000.0) * 4096.0))
        base = LED0_ON_L + 4 * ch
        self.write_reg(base, 0)
        self.write_reg(base + 1, 0)
        self.write_reg(base + 2, off_tick & 0xFF)
        self.write_reg(base + 3, (off_tick >> 8) & 0x0F)
        return off_tick

    def release_all(self):
        """Tat xung PWM toan bo 16 kenh (servo nha luc)."""
        self.write_reg(ALL_LED_OFF_H, 0x10)


def main():
    print("=" * 60)
    print("  TEST RIENG CANH TAY 4 SERVO - PCA9685 (0x40, 50Hz)")
    print("=" * 60)

    try:
        pca = SimplePCA9685(addr=0x40, freq=50, bus_num=1)
        print(f"[1] Backend I2C : {pca.backend}")
        devices = pca.scan_i2c()
        if devices:
            print(f"[2] Thiet bi I2C tim thay: {', '.join(devices)}")
        mode1, prescale = pca.init_50hz()
        print(f"[3] PCA9685 OK! MODE1=0x{mode1:02X}, PRESCALE={prescale} (~50Hz)")
    except Exception as e:
        print(f"[LOI] Khong ket noi duoc PCA9685 tai 0x40: {e}")
        print("Kiem tra lai:")
        print("  - Pin 1 -> VCC (3.3V), Pin 3 -> SDA, Pin 5 -> SCL, Pin 9 -> GND")
        print("  - Bat I2C: sudo raspi-config -> Interface Options -> I2C -> Enable")
        sys.exit(1)

    print("\nHuong dan lenh test:")
    print("  <kenh> <goc> : VD '0 90' -> xoay kenh CH0 toi 90 do (kenh 0..15, goc 0..180)")
    print("  auto         : Test lan luot TUNG SERVO MOT CH0 -> CH3 (tranh sut ap Pi)")
    print("  off          : Tat PWM tat ca servo (nha luc)")
    print("  q            : Thoat")
    print("-" * 60)

    try:
        while True:
            cmd = input("Nhap lenh (VD: 0 90 | auto | off | q): ").strip().lower()
            if not cmd:
                continue
            if cmd in ("q", "quit", "exit"):
                break
            elif cmd == "off":
                pca.release_all()
                print("  -> Da tat xung PWM toan bo 16 kenh.")
            elif cmd == "auto":
                # Test TUNG CON MOT de khong gay sut ap khi dung chung nguon 5V voi Pi
                for ch, name in [(0, "Base"), (1, "Shoulder"), (2, "Elbow"), (3, "Gripper")]:
                    print(f"  -> Test CH{ch} ({name}): 90 -> 115 -> 65 -> 90 ...")
                    for ang in (90, 115, 65, 90):
                        tick = pca.set_angle(ch, ang)
                        print(f"       CH{ch} = {ang:3d} deg (tick={tick})")
                        time.sleep(0.55)
                    # Nha luc kenh vua test xong truoc khi sang kenh ke tiep (tiet kiem dong)
                    time.sleep(0.2)
                print("  -> Hoan tat test 4 kenh CH0..CH3!")
            else:
                parts = cmd.split()
                if len(parts) == 2:
                    try:
                        ch = int(parts[0])
                        ang = float(parts[1])
                        if not (0 <= ch <= 15):
                            print("  ! Kenh phai tu 0 den 15.")
                            continue
                        tick = pca.set_angle(ch, ang)
                        print(f"  -> Da gui CH{ch} = {ang:.0f} deg (off_tick={tick})")
                    except ValueError:
                        print("  ! Sai cu phap. Vi du: 0 90")
                else:
                    print("  ! Nhap '<kenh> <goc>' (VD: 0 90), hoac 'auto', 'off', 'q'.")
    except KeyboardInterrupt:
        pass
    finally:
        pca.release_all()
        print("\nDa tat PWM va thoat.")


if __name__ == "__main__":
    main()
