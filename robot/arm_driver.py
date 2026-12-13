#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCA9685 3-Servo Robotic Arm Driver (Based on mpi3d/robotic-arm-control OneMotor & Arm)
--------------------------------------------------------------------------------------
Mapping 3 khop thuc te (da bo de xoay CH3):
  - CH0: elbow    (Vuon Dai Ra / Thu Ngan)
  - CH1: shoulder (Chieu Cao: Nang Cao / Ha Thap)
  - CH2: gripper  (Mo Kep: Mo / Dong Kep + Giu Luc Nho Kep Lien Tuc)

Tinh nang chong xung dot & giu do vat chac chan:
  1. Strict CH0 <-> CH1 isolation: Khi dieu khien CH1 (Chieu Cao), CH0 (Vuon Dai) lap tuc
     dung moi chuyen dong va GIU DUNG YEN tuyet doi tai goc hien tai (khong doi xung CH0),
     va nguoc lai khi dieu khien CH0 thi CH1 dung yen tuyet doi!
  2. Continuous Gentle Clamp Hold tren CH2 (Mo Kep): Khi kep dong (goc > 0°), CH2 luon duy
     tri xung PWM 50Hz kem 1 luc ep nhe lien tuc (+grip_hold_ticks, mac dinh +8 tick ~ +3.5°)
     de giu chat do vat ma khong bi sut ap giat hay tu nha do!
  3. Default 0° khi khoi chay, khong tu giat manh (active=False luc moi mo) va khong tu gap
     cho toi khi ket hop Camera + OpenAI Vision.
"""

import json
import os
import sys
import time
import threading

# PCA9685 Register Addresses (NXP Datasheet)
_MODE1 = 0x00
_MODE2 = 0x01
_PRESCALE = 0xFE
_LED0_ON_L = 0x06
_ALL_LED_OFF_H = 0xFD

CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_calibration.json")
CALIB_SCHEMA_VERSION = 5

DEFAULT_MOTOR_PARAMS = {
    "elbow": {
        "port": 0, "label": "CH0 - Vươn Dài Ra",
        "min": 102, "max": 512, "adjust": 0, "reverse": False,
        "min_deg": 0, "max_deg": 180, "default_deg": 0,
    },
    "shoulder": {
        "port": 1, "label": "CH1 - Chiều Cao",
        "min": 102, "max": 512, "adjust": 0, "reverse": False,
        "min_deg": 0, "max_deg": 180, "default_deg": 0,
    },
    "gripper": {
        "port": 2, "label": "CH2 - Mỏ Kẹp",
        "min": 102, "max": 512, "adjust": 0, "reverse": False,
        "min_deg": 0, "max_deg": 180, "default_deg": 90,
        "grip_hold_ticks": 4,
        "continuous_360": False,
    },
}


class _DirectI2CPCA9685:
    """
    Direct PCA9685 I2C driver (smbus2 -> smbus -> /dev/i2c-1) with thread-safe I/O lock.
    """

    def __init__(self, address=0x40, frequency=50, bus_num=1):
        self.address = address
        self.frequency = frequency
        self.bus_num = bus_num
        self.backend_name = None
        self._bus = None
        self._fd = None
        self._io_lock = threading.Lock()

        self._open_bus()
        self.set_pwm_freq(frequency)

    def _open_bus(self):
        errors = []
        try:
            from smbus2 import SMBus
            self._bus = SMBus(self.bus_num)
            self.backend_name = f"smbus2(/dev/i2c-{self.bus_num})"
            return
        except Exception as e:
            errors.append(f"smbus2: {e}")

        try:
            import smbus
            self._bus = smbus.SMBus(self.bus_num)
            self.backend_name = f"smbus(/dev/i2c-{self.bus_num})"
            return
        except Exception as e:
            errors.append(f"smbus: {e}")

        try:
            import fcntl
            I2C_SLAVE = 0x0703
            dev_path = f"/dev/i2c-{self.bus_num}"
            fd = os.open(dev_path, os.O_RDWR)
            try:
                fcntl.ioctl(fd, I2C_SLAVE, self.address)
            except Exception:
                os.close(fd)
                raise
            self._fd = fd
            self.backend_name = f"linux_i2c({dev_path})"
            return
        except Exception as e:
            errors.append(f"linux_i2c: {e}")

        raise RuntimeError("; ".join(errors))

    def _write_byte(self, reg, val):
        val = int(val) & 0xFF
        if self._bus is not None:
            self._bus.write_byte_data(self.address, reg, val)
        elif self._fd is not None:
            os.write(self._fd, bytes([reg & 0xFF, val]))
        else:
            raise RuntimeError("I2C bus not open")

    def _read_byte(self, reg):
        if self._bus is not None:
            return self._bus.read_byte_data(self.address, reg) & 0xFF
        elif self._fd is not None:
            os.write(self._fd, bytes([reg & 0xFF]))
            data = os.read(self._fd, 1)
            if not data:
                raise OSError("Empty I2C read")
            return data[0] & 0xFF
        else:
            raise RuntimeError("I2C bus not open")

    def is_chip_reset(self):
        """Returns True if PCA9685 suffered a brownout/EMI reset (SLEEP bit = 1)."""
        with self._io_lock:
            mode1 = self._read_byte(_MODE1)
            return bool(mode1 & 0x10)

    def set_pwm_freq(self, freq_hz):
        with self._io_lock:
            self.frequency = float(freq_hz)
            _ = self._read_byte(_MODE1)
            self._write_byte(_MODE2, 0x04)  # OUTDRV totem-pole
            self._write_byte(_MODE1, 0x00)  # Wake up
            time.sleep(0.005)
            oldmode = self._read_byte(_MODE1)
            prescale = int(round(25_000_000.0 / (4096.0 * self.frequency))) - 1
            prescale = max(3, min(255, prescale))  # 50Hz -> 121
            self._write_byte(_MODE1, (oldmode & 0x7F) | 0x10)  # SLEEP
            self._write_byte(_PRESCALE, prescale)
            self._write_byte(_MODE1, oldmode & ~0x10)
            time.sleep(0.005)
            self._write_byte(_MODE1, (oldmode & ~0x10) | 0xA0)  # RESTART + AI

    def set_pwm(self, channel, on_tick, off_tick):
        ch = int(channel)
        if not (0 <= ch <= 15):
            raise ValueError(f"Invalid PCA9685 channel: {ch}")
        on_tick = max(0, min(4095, int(on_tick)))
        off_tick = max(0, min(4095, int(off_tick)))
        base = _LED0_ON_L + 4 * ch
        with self._io_lock:
            if off_tick == 0 and on_tick == 0:
                # Clean FULL_OFF on this channel only
                self._write_byte(base, 0)
                self._write_byte(base + 1, 0)
                self._write_byte(base + 2, 0)
                self._write_byte(base + 3, 0x10)
            else:
                self._write_byte(base, on_tick & 0xFF)
                self._write_byte(base + 1, (on_tick >> 8) & 0x0F)
                self._write_byte(base + 2, off_tick & 0xFF)
                self._write_byte(base + 3, (off_tick >> 8) & 0x0F)

    def release_all(self):
        with self._io_lock:
            self._write_byte(_ALL_LED_OFF_H, 0x10)

    def close(self):
        with self._io_lock:
            if self._bus is not None:
                try:
                    self._bus.close()
                except Exception:
                    pass
                self._bus = None
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except Exception:
                    pass
                self._fd = None


class _AdafruitPCA9685Wrapper:
    """Fallback wrapper for adafruit_pca9685 matching set_pwm_freq() / set_pwm()."""

    def __init__(self, address=0x40, frequency=50):
        import board
        import busio
        from adafruit_pca9685 import PCA9685

        i2c = busio.I2C(board.SCL, board.SDA)
        self._pca = PCA9685(i2c, address=address)
        self._pca.frequency = frequency
        self.backend_name = "adafruit_pca9685"
        self._io_lock = threading.Lock()

    def is_chip_reset(self):
        return False

    def set_pwm_freq(self, freq_hz):
        with self._io_lock:
            self._pca.frequency = float(freq_hz)

    def set_pwm(self, channel, on_tick, off_tick):
        duty_16 = 0 if off_tick == 0 else max(0, min(65535, int(round((off_tick / 4096.0) * 65535.0))))
        with self._io_lock:
            self._pca.channels[int(channel)].duty_cycle = duty_16

    def release_all(self):
        with self._io_lock:
            for ch in range(16):
                self._pca.channels[ch].duty_cycle = 0

    def close(self):
        try:
            self._pca.deinit()
        except Exception:
            pass


class OneMotor:
    """
    Ported & enhanced from mpi3d/robotic-arm-control's OneMotor:
    - Controls a single servo joint with calibrated min/max toff, adjust, reverse, min_deg/max_deg.
    - Supports smooth 1-tick ramping via set_position(degrees, seconds=...) and set_active(True/False).
    - Optional gentle continuous hold bias (grip_hold_ticks) for gripper clamping!
    """

    def __init__(self, name, parameters, position=0, get_pca_cb=None, start_active=False):
        self.name = name
        self._get_pca = get_pca_cb
        self._motor_lock = threading.Lock()
        self._abort_ramp = False

        self.apply_parameters(parameters)

        self.position = self._degrees_to_toff(position)
        self.active = False
        self.clamp_holding = False

        if start_active:
            self.set_position(position, seconds=0)

    def apply_parameters(self, parameters):
        self.port = int(parameters["port"])
        self.label = str(parameters.get("label", f"CH{self.port}"))
        p_min = int(round(parameters["min"]))
        p_max = int(round(parameters["max"]))
        self.min = min(p_min, p_max)
        self.max = max(p_min, p_max)
        self.adjust = int(round(parameters.get("adjust", 0)))
        self.reverse = bool(parameters.get("reverse", False))
        self.min_deg = max(0, min(180, int(round(parameters.get("min_deg", 0)))))
        self.max_deg = max(self.min_deg, min(180, int(round(parameters.get("max_deg", 180)))))
        self.default_deg = max(self.min_deg, min(self.max_deg, int(round(parameters.get("default_deg", 0)))))
        self.grip_hold_ticks = max(0, min(35, int(round(parameters.get("grip_hold_ticks", 0)))))
        self.continuous_360 = bool(parameters.get("continuous_360", False))

    def to_dict(self):
        d = {
            "port": self.port,
            "label": self.label,
            "min": self.min,
            "max": self.max,
            "adjust": self.adjust,
            "reverse": self.reverse,
            "min_deg": self.min_deg,
            "max_deg": self.max_deg,
            "default_deg": self.default_deg,
        }
        if self.name == "gripper":
            d["grip_hold_ticks"] = self.grip_hold_ticks
            d["continuous_360"] = self.continuous_360
        return d

    def clamp_degrees(self, degrees):
        return max(float(self.min_deg), min(float(self.max_deg), float(degrees)))

    def _degrees_to_toff(self, degrees):
        deg = self.clamp_degrees(degrees)
        toff = round((self.max - self.min) / 180.0 * deg + self.min)
        return max(self.min, min(self.max, int(toff)))

    def _toff_to_degrees(self, toff):
        if self.max == self.min:
            return 0
        deg = round(180.0 / (self.max - self.min) * (toff - self.min))
        return max(0, min(180, int(deg)))

    def _compute_pwm_tick(self, toff, extra_hold_ticks=0):
        # Respect each joint's calibrated [self.min, self.max] (allows extending gripper max up to 570 if needed)
        eff_toff = max(self.min, min(self.max, toff + extra_hold_ticks))
        if self.reverse:
            toff_sum = self.min + self.max
            out = toff_sum - eff_toff + self.adjust
        else:
            out = eff_toff + self.adjust
        return max(90, min(570, int(round(out))))

    def _send_pwm(self, off_tick):
        pca = self._get_pca() if self._get_pca else None
        if pca is not None:
            try:
                pca.set_pwm(self.port, 0, off_tick)
            except Exception as e:
                print(f"[ARM ERROR] CH{self.port} ({self.name}) write failed: {e}")

    def set_active(self, active=True):
        """Activates (holds current angle rigidly) or deactivates (cuts PWM -> relaxes)."""
        with self._motor_lock:
            self._abort_ramp = True
            if active:
                self.active = True
                extra = self.grip_hold_ticks if self.clamp_holding else 0
                out_tick = self._compute_pwm_tick(self.position, extra_hold_ticks=extra)
                self._send_pwm(out_tick)
            else:
                self.active = False
                self.clamp_holding = False
                self._send_pwm(0)

    def engage_gentle_clamp_hold(self):
        """
        Applies a small continuous clamping preload (+grip_hold_ticks, e.g. +8 ticks ~ +3.5°)
        on the gripper channel so the jaws continuously hold the object firmly without
        stalling/browning out!
        """
        with self._motor_lock:
            self._abort_ramp = True
            cur_deg = self.get_position()
            if cur_deg <= 2:
                self.clamp_holding = False
                return cur_deg
            self.active = True
            self.clamp_holding = True
            out_tick = self._compute_pwm_tick(self.position, extra_hold_ticks=self.grip_hold_ticks)
            self._send_pwm(out_tick)
            print(f"[ARM] CH{self.port} (gripper) CLAMP-HOLD engaged at {cur_deg}° (+{self.grip_hold_ticks} ticks -> toff={out_tick})")
            return cur_deg

    def is_active(self):
        return self.active

    def get_position(self):
        return self._toff_to_degrees(self.position)

    def set_position(self, degrees, seconds=0.0, log=True, apply_hold_bias=False):
        """
        Moves articulation to `degrees` (clamped to [min_deg, max_deg]).
        - seconds <= 0: immediate move (slider / hold-to-move).
        - seconds >  0: smooth 1-tick ramp over `seconds`.
        """
        clamped_deg = self.clamp_degrees(degrees)
        target_toff = self._degrees_to_toff(clamped_deg)

        with self._motor_lock:
            self._abort_ramp = False
            self.active = True
            # Automatically turn off clamp preload when opening gripper back near 0 deg
            if clamped_deg <= 2.0:
                self.clamp_holding = False
            elif apply_hold_bias and self.grip_hold_ticks > 0:
                self.clamp_holding = True

            extra = self.grip_hold_ticks if (self.clamp_holding and clamped_deg > 2.0) else 0

            if seconds <= 0 or target_toff == self.position:
                self.position = target_toff
                out_tick = self._compute_pwm_tick(self.position, extra_hold_ticks=extra)
                self._send_pwm(out_tick)
                if log:
                    hold_tag = f" [CLAMP-HOLD +{extra}]" if extra > 0 else ""
                    print(f"[ARM] CH{self.port} ({self.name}) -> {self.get_position()}° (toff={out_tick}){hold_tag}")
                return self.get_position()

            steps = abs(target_toff - self.position)
            direction = 1 if target_toff > self.position else -1
            interval = float(seconds) / float(steps)

            if log:
                print(f"[ARM] CH{self.port} ({self.name}) ramping -> {int(round(clamped_deg))}° in {seconds:.2f}s ({steps} ticks)")

            while self.position != target_toff and not self._abort_ramp:
                t0 = time.time()
                self.position += direction
                out_tick = self._compute_pwm_tick(self.position, extra_hold_ticks=0)
                self._send_pwm(out_tick)
                remain = interval - (time.time() - t0)
                if remain > 0:
                    time.sleep(remain)

            # Once target is reached on gripper, gently apply continuous clamp hold preload
            if not self._abort_ramp and extra > 0:
                out_tick = self._compute_pwm_tick(self.position, extra_hold_ticks=extra)
                self._send_pwm(out_tick)
                if log:
                    print(f"[ARM] CH{self.port} ({self.name}) holding gently at {self.get_position()}° (+{extra} ticks -> toff={out_tick})")

            return self.get_position()


class RoboticArmDriver:
    """
    3-DOF Robotic Arm Controller (CH0=Vươn Dài, CH1=Chiều Cao, CH2=Mỏ Kẹp; CH3 Base removed):
    - Strict CH0 <-> CH1 isolation: controlling CH1 keeps CH0 completely frozen & untouched, and vice versa.
    - CH2 Gripper continuous gentle clamping hold: stays clamped with gentle holding force even while
      CH0 or CH1 move to lift/carry the object!
    - Default 0° on startup with zero jolt (active=False until commanded).
    """

    JOINT_ORDER = ("elbow", "shoulder", "gripper")

    def __init__(self, i2c_address=0x40, frequency=50):
        self.lock = threading.Lock()
        self.i2c_address = i2c_address
        self.frequency = frequency

        self.pca = None
        self.backend_name = "NONE"
        self.init_error = None
        self._last_reinit_try = 0.0

        # Aliases mapped to the 3 active joints (CH0=elbow, CH1=shoulder, CH2=gripper)
        self.servo_aliases = {
            "ch0": "elbow",    "0": "elbow",    "reach": "elbow",    "extend": "elbow",   "elbow": "elbow",
            "ch1": "shoulder", "1": "shoulder", "height": "shoulder","lift": "shoulder",  "shoulder": "shoulder",
            "ch2": "gripper",  "2": "gripper",  "clamp": "gripper",  "claw": "gripper",   "gripper": "gripper",
        }

        params = self._load_calibration()
        self._init_hardware()

        self.motors = {}
        for name in self.JOINT_ORDER:
            p = params[name]
            self.motors[name] = OneMotor(
                name=name,
                parameters=p,
                position=p.get("default_deg", 0),
                get_pca_cb=self._ensure_pca,
                start_active=False,
            )

        self.elbow = self.motors["elbow"]        # CH0: Vuon Dai Ra
        self.shoulder = self.motors["shoulder"]  # CH1: Chieu Cao
        self.gripper = self.motors["gripper"]    # CH2: Mo Kep

        self.servo_channels = {n: self.motors[n].port for n in self.JOINT_ORDER}
        self.servo_labels = {n: self.motors[n].label for n in self.JOINT_ORDER}
        self.angles = {n: self.motors[n].get_position() for n in self.JOINT_ORDER}
        self._float_angles = {n: float(self.angles[n]) for n in self.JOINT_ORDER}

        self.active_jogs = {
            name: {"direction": 0, "speed": 30.0, "last_time": 0.0}
            for name in self.JOINT_ORDER
        }

        self.auto_grasp_enabled = False
        self.sequence_running = False
        self.sequence_abort = False
        self._last_cmd_time = time.time()
        self.idle_relax_seconds = 8.0

        print("[ARM DRIVER] Ready (3-Servo CH0=VuonDai, CH1=ChieuCao, CH2=Kep | CH3 Base removed) — Default 0°.")

        self._jog_thread = threading.Thread(target=self._jog_watchdog_loop, daemon=True)
        self._jog_thread.start()

    def _load_calibration(self):
        merged = {k: dict(v) for k, v in DEFAULT_MOTOR_PARAMS.items()}
        needs_reset_save = False
        if os.path.exists(CALIB_FILE):
            try:
                with open(CALIB_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                # Auto-migrate from old 4-servo schema (prevents stale CH0/CH2 ports or max_deg blocking movement!)
                if saved.get("schema_version") != CALIB_SCHEMA_VERSION:
                    print(f"[ARM DRIVER] Migrating old arm_calibration.json to v{CALIB_SCHEMA_VERSION} (3-servo CH0/CH1/CH2).")
                    needs_reset_save = True
                else:
                    for name in self.JOINT_ORDER:
                        if name in saved and isinstance(saved[name], dict):
                            merged[name].update(saved[name])
            except Exception as e:
                print(f"[ARM WARNING] Could not load {CALIB_FILE}: {e}. Resetting defaults.")
                needs_reset_save = True
        else:
            needs_reset_save = True

        if needs_reset_save:
            try:
                out = {"schema_version": CALIB_SCHEMA_VERSION}
                out.update(merged)
                with open(CALIB_FILE, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=2, ensure_ascii=False)
            except Exception:
                pass
        return merged

    def _save_calibration(self):
        try:
            data = {"schema_version": CALIB_SCHEMA_VERSION}
            for name in self.JOINT_ORDER:
                data[name] = self.motors[name].to_dict()
            with open(CALIB_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"[ARM ERROR] Failed saving {CALIB_FILE}: {e}")
            return False

    def _resolve_servo_name(self, servo_name):
        key = str(servo_name).lower().strip()
        if key in self.servo_aliases:
            return self.servo_aliases[key]
        raise ValueError(f"Invalid servo name: {servo_name}. Active joints: elbow(CH0), shoulder(CH1), gripper(CH2).")

    def _init_hardware(self):
        self._last_reinit_try = time.time()
        errors = []

        try:
            self.pca = _DirectI2CPCA9685(address=self.i2c_address, frequency=self.frequency, bus_num=1)
            self.backend_name = self.pca.backend_name
            self.init_error = None
            print(f"[ARM DRIVER] PCA9685 ONLINE at 0x{self.i2c_address:02X} ({self.frequency}Hz) via {self.backend_name}")
            return True
        except Exception as e:
            errors.append(f"DirectI2C: {e}")
            self.pca = None

        try:
            self.pca = _AdafruitPCA9685Wrapper(address=self.i2c_address, frequency=self.frequency)
            self.backend_name = self.pca.backend_name
            self.init_error = None
            print(f"[ARM DRIVER] PCA9685 ONLINE at 0x{self.i2c_address:02X} ({self.frequency}Hz) via {self.backend_name}")
            return True
        except Exception as e:
            errors.append(f"Adafruit: {e}")
            self.pca = None

        self.backend_name = "SIMULATION"
        self.init_error = " | ".join(errors)
        print(f"[ARM DRIVER] PCA9685 OFFLINE -> SIMULATION mode. Detail: {self.init_error}")
        return False

    def _ensure_pca(self):
        if self.pca is None and (time.time() - self._last_reinit_try) >= 2.0:
            self._init_hardware()
        return self.pca

    def reinit_hardware(self):
        with self.lock:
            if self.pca is not None:
                try:
                    self.pca.close()
                except Exception:
                    pass
                self.pca = None
            return self._init_hardware()

    def _angle_to_pca_ticks(self, angle, servo_name="shoulder"):
        m = self.motors[self._resolve_servo_name(servo_name)]
        return m._compute_pwm_tick(m._degrees_to_toff(angle))

    def _sync_angles(self):
        for name in self.JOINT_ORDER:
            self.angles[name] = self.motors[name].get_position()

    def _angles_with_compat(self):
        """Returns angles dict (includes base=0 for legacy telemetry displays that read arm_angles.base)."""
        d = dict(self.angles)
        d["base"] = 0
        return d

    def update_joint_config(self, servo_name, cfg):
        resolved = self._resolve_servo_name(servo_name)
        m = self.motors[resolved]
        cur = m.to_dict()
        for key in ("port", "min", "max", "adjust", "min_deg", "max_deg", "default_deg", "grip_hold_ticks"):
            if key in cfg and cfg[key] is not None:
                val = int(round(float(cfg[key])))
                if key == "port":
                    val = max(0, min(15, val))
                elif key == "grip_hold_ticks":
                    val = max(0, min(35, val))
                cur[key] = val
        if "reverse" in cfg and cfg["reverse"] is not None:
            val = cfg["reverse"]
            cur["reverse"] = val if isinstance(val, bool) else str(val).lower() in ("true", "1", "yes", "on")
        if "continuous_360" in cfg and cfg["continuous_360"] is not None:
            val = cfg["continuous_360"]
            cur["continuous_360"] = val if isinstance(val, bool) else str(val).lower() in ("true", "1", "yes", "on")

        with self.lock:
            m.apply_parameters(cur)
            self.servo_channels[resolved] = m.port
            clamped = m.clamp_degrees(self._float_angles[resolved])
            self._float_angles[resolved] = clamped
            m.position = m._degrees_to_toff(clamped)
            self._sync_angles()
            self._save_calibration()
            if m.is_active():
                m.set_position(clamped, seconds=0, log=True, apply_hold_bias=(resolved == "gripper" and m.clamp_holding))
            return m.to_dict()

    def set_active(self, active=True, servo_name=None, keep_gripper_clamp=False):
        """
        Activates (locks rigid) or deactivates (relaxes PWM) one or all joints.
        If keep_gripper_clamp=True, relaxes CH0 & CH1 while keeping CH2 clamped tightly!
        """
        if not active:
            self.stop_servo(servo_name)
        if servo_name:
            resolved = self._resolve_servo_name(servo_name)
            self.motors[resolved].set_active(bool(active))
        else:
            for name in self.JOINT_ORDER:
                if not active and keep_gripper_clamp and name == "gripper" and self.motors["gripper"].clamp_holding:
                    continue
                self.motors[name].set_active(bool(active))
            if not active and not keep_gripper_clamp and self.pca is not None:
                try:
                    self.pca.release_all()
                except Exception:
                    pass
        print(f"[ARM] set_active({active}, servo={servo_name or 'ALL'}, keep_gripper={keep_gripper_clamp})")
        return self.get_status()

    def engage_gripper_hold(self):
        """Explicitly locks CH2 (Gripper) with continuous gentle clamping force (+grip_hold_ticks)."""
        with self.lock:
            self.active_jogs["gripper"]["direction"] = 0
        deg = self.gripper.engage_gentle_clamp_hold()
        with self.lock:
            self.angles["gripper"] = int(deg)
            self._float_angles["gripper"] = float(deg)
        return self.get_status()

    def _isolate_joint_unlocked(self, active_name):
        """
        Strict CH0 <-> CH1 isolation:
        - Immediately stops any motion on all OTHER joints.
        - Crucially: NEVER alters the angle of other joints and NEVER cuts their holding PWM!
        - If CH2 (gripper) is currently clamping a box, re-asserts its gentle clamp PWM whenever
          CH0 or CH1 moves so the gripper never loosens while lifting/extending the arm!
        """
        for other in self.JOINT_ORDER:
            if other != active_name:
                self.active_jogs[other]["direction"] = 0
                self.motors[other]._abort_ramp = True

        if active_name != "gripper" and self.gripper.is_active() and self.gripper.clamp_holding and self.angles.get("gripper", 0) > 2:
            out_tick = self.gripper._compute_pwm_tick(self.gripper.position, extra_hold_ticks=self.gripper.grip_hold_ticks)
            self.gripper._send_pwm(out_tick)

    def set_servo_angle(self, servo_name, angle, seconds=0.0):
        """
        Moves ONLY the specified joint (CH0, CH1, or CH2).
        - CH0 & CH1 are strictly isolated from each other.
        - On CH2 (gripper): if closing to > 2°, automatically maintains continuous gentle clamping force!
        """
        resolved = self._resolve_servo_name(servo_name)
        m = self.motors[resolved]
        self._last_cmd_time = time.time()
        with self.lock:
            self._isolate_joint_unlocked(resolved)
            self.active_jogs[resolved]["direction"] = 0

        # Apply gentle +4 tick hold ONLY on gripper (CH2) when closing (>2 deg); CH0/CH1 always 0 extra ticks
        is_closing_grip = (resolved == "gripper" and float(angle) > 2.0)
        final_deg = m.set_position(float(angle), seconds=float(seconds), log=True, apply_hold_bias=is_closing_grip)
        with self.lock:
            self._float_angles[resolved] = float(final_deg)
            self.angles[resolved] = int(final_deg)
        return int(final_deg)

    def step_servo(self, servo_name, delta_deg):
        """Fine incremental step (+/-3°, +/-10°) with strict isolation & continuous gripper hold."""
        resolved = self._resolve_servo_name(servo_name)
        m = self.motors[resolved]
        with self.lock:
            self._isolate_joint_unlocked(resolved)
            self.active_jogs[resolved]["direction"] = 0
            target = m.clamp_degrees(self._float_angles[resolved] + float(delta_deg))
            self._float_angles[resolved] = target
            # On gripper: keep gentle continuous hold whenever closed (> 2 deg)
            # If user taps -3° to relieve stall, drop extra bias if stepping backward so stall stops immediately!
            if resolved == "gripper":
                if float(delta_deg) < 0:
                    m.clamp_holding = False
                apply_hold = (float(delta_deg) > 0 and target > 2.0)
            else:
                apply_hold = False
            final_deg = m.set_position(target, seconds=0, log=True, apply_hold_bias=apply_hold)
            self.angles[resolved] = int(final_deg)
            return {
                "servo": resolved,
                "channel": m.port,
                "angle": int(final_deg),
                "angles": self._angles_with_compat(),
                "clamp_holding": self.gripper.clamp_holding,
            }

    def lock_current_as_max(self, servo_name):
        resolved = self._resolve_servo_name(servo_name)
        cur_deg = max(5, int(round(self.angles[resolved])))
        return self.update_joint_config(resolved, {"max_deg": cur_deg})

    def jog_servo(self, servo_name, direction, speed_deg_per_sec=30.0):
        """
        Hold-to-move for ONE joint at a time (strict CH0 <-> CH1 isolation):
        - Moving CH1 keeps CH0 completely frozen still at its position (and vice versa).
        - On CH2 (gripper): when user releases the CLOSE (+) button after gripping an object,
          automatically engages continuous gentle clamping hold (+grip_hold_ticks) so the
          object stays firmly gripped without dropping!
        """
        resolved = self._resolve_servo_name(servo_name)
        m = self.motors[resolved]

        direction = 1 if int(direction) > 0 else (-1 if int(direction) < 0 else 0)
        speed = max(10.0, min(120.0, float(speed_deg_per_sec)))
        now = time.time()
        self._last_cmd_time = now

        # Continuous 360-degree servo mode on CH2 (if user's gripper servo is SG90-360 / MG90S-360)
        if resolved == "gripper" and m.continuous_360:
            neutral = int(round((m.min + m.max) / 2.0)) + m.adjust  # ~307 (1.5ms STOP)
            spin_offset = int(round(40 + (speed / 120.0) * 80))     # ~60..120 ticks away from neutral
            eff_dir = -direction if m.reverse else direction
            with self.lock:
                prev_dir = self.active_jogs[resolved]["direction"]
                if direction != 0:
                    self._isolate_joint_unlocked(resolved)
                self.active_jogs[resolved]["direction"] = direction
                self.active_jogs[resolved]["speed"] = speed
                self.active_jogs[resolved]["last_time"] = now
                if direction == 0:
                    # Stop spinning; if previously closing, keep tiny holding torque toward close side
                    if prev_dir > 0 and m.grip_hold_ticks > 0:
                        hold_dir = -1 if m.reverse else 1
                        hold_tick = max(102, min(512, neutral + hold_dir * max(6, m.grip_hold_ticks)))
                        m.active = True
                        m.clamp_holding = True
                        m._send_pwm(hold_tick)
                        print(f"[ARM] CH{m.port} (gripper 360°) CLAMP-HOLD (toff={hold_tick})")
                    else:
                        m.clamp_holding = False
                        m._send_pwm(0)
                        print(f"[ARM] CH{m.port} (gripper 360°) STOP")
                else:
                    m.active = True
                    m.clamp_holding = (direction > 0)
                    out_tick = max(102, min(512, neutral + eff_dir * spin_offset))
                    m._send_pwm(out_tick)
                    if prev_dir != direction:
                        print(f"[ARM] CH{m.port} (gripper 360°) {'QUAY PHAI (KEP)' if direction > 0 else 'QUAY TRAI (MO)'} -> toff={out_tick}")
                return {
                    "servo": resolved,
                    "channel": m.port,
                    "direction": direction,
                    "speed": speed,
                    "angle": self.angles[resolved],
                    "angles": self._angles_with_compat(),
                    "active": {n: self.motors[n].is_active() for n in self.JOINT_ORDER},
                    "clamp_holding": self.gripper.clamp_holding,
                    "pca9685_available": self.pca is not None,
                }

        with self.lock:
            prev_dir = self.active_jogs[resolved]["direction"]
            if direction != 0:
                self._isolate_joint_unlocked(resolved)
                if resolved == "gripper" and direction < 0:
                    m.clamp_holding = False
            else:
                # Stop motion immediately and HOLD exact current angle (gentle +4 tick hold ONLY on CH2 after clamping)
                self.active_jogs[resolved]["direction"] = 0
                self.active_jogs[resolved]["last_time"] = now
                m._abort_ramp = True
                if resolved == "gripper" and prev_dir > 0 and self.angles["gripper"] > 2:
                    m.clamp_holding = True
                    extra = m.grip_hold_ticks
                elif resolved == "gripper" and prev_dir < 0:
                    m.clamp_holding = False
                    extra = 0
                else:
                    # Preserve existing clamp_holding on duplicate dir=0 stop calls!
                    extra = m.grip_hold_ticks if (resolved == "gripper" and m.clamp_holding and self.angles["gripper"] > 2) else 0
                if m.is_active():
                    out_tick = m._compute_pwm_tick(m.position, extra_hold_ticks=extra)
                    m._send_pwm(out_tick)
                return {
                    "servo": resolved,
                    "channel": m.port,
                    "direction": 0,
                    "speed": 0,
                    "angle": self.angles[resolved],
                    "angles": self._angles_with_compat(),
                    "active": {n: self.motors[n].is_active() for n in self.JOINT_ORDER},
                    "clamp_holding": self.gripper.clamp_holding,
                    "pca9685_available": self.pca is not None,
                }

            self.active_jogs[resolved]["direction"] = direction
            self.active_jogs[resolved]["speed"] = speed
            self.active_jogs[resolved]["last_time"] = now

            if direction != 0 and prev_dir != direction:
                step = direction * max(3.0, speed * 0.08)
                new_f = m.clamp_degrees(self._float_angles[resolved] + step)
                self._float_angles[resolved] = new_f
                final_deg = m.set_position(new_f, seconds=0, log=True, apply_hold_bias=False)
                self.angles[resolved] = int(final_deg)

        with self.lock:
            return {
                "servo": resolved,
                "channel": m.port,
                "direction": direction,
                "speed": speed,
                "angle": self.angles[resolved],
                "angles": self._angles_with_compat(),
                "active": {n: self.motors[n].is_active() for n in self.JOINT_ORDER},
                "clamp_holding": self.gripper.clamp_holding,
                "pca9685_available": self.pca is not None,
            }

    def stop_servo(self, servo_name=None):
        """Immediately stops motion while KEEPING holding PWM active so servos stay strictly still."""
        with self.lock:
            if servo_name:
                try:
                    resolved = self._resolve_servo_name(servo_name)
                    self.active_jogs[resolved]["direction"] = 0
                    self.motors[resolved]._abort_ramp = True
                except ValueError:
                    pass
            else:
                self.sequence_abort = True
                for name in self.JOINT_ORDER:
                    self.active_jogs[name]["direction"] = 0
                    self.motors[name]._abort_ramp = True
            return self._angles_with_compat()

    def _jog_watchdog_loop(self):
        last_tick = time.time()
        last_keepalive = time.time()
        while True:
            time.sleep(0.04)
            now = time.time()
            dt = min(0.1, max(0.01, now - last_tick))
            last_tick = now

            engage_gripper_after_watchdog = False
            with self.lock:
                for name, jog in self.active_jogs.items():
                    d = jog["direction"]
                    if d == 0:
                        continue
                    if now - jog["last_time"] > 0.30:
                        prev_d = d
                        jog["direction"] = 0
                        m_stop = self.motors[name]
                        m_stop._abort_ramp = True
                        if name == "gripper" and prev_d > 0 and self.angles["gripper"] > 2:
                            m_stop.clamp_holding = True
                            extra = m_stop.grip_hold_ticks
                        elif name == "gripper" and prev_d < 0:
                            m_stop.clamp_holding = False
                            extra = 0
                        else:
                            extra = m_stop.grip_hold_ticks if (name == "gripper" and m_stop.clamp_holding and self.angles["gripper"] > 2) else 0
                        if m_stop.is_active():
                            m_stop._send_pwm(m_stop._compute_pwm_tick(m_stop.position, extra_hold_ticks=extra))
                        continue

                    m = self.motors[name]
                    if name == "gripper" and m.continuous_360:
                        continue
                    new_f = m.clamp_degrees(self._float_angles[name] + d * (jog["speed"] * dt))
                    self._float_angles[name] = new_f
                    new_int = int(round(new_f))
                    if new_int != self.angles[name]:
                        should_log = (new_int % 5 == 0)
                        final_deg = m.set_position(new_int, seconds=0, log=should_log, apply_hold_bias=False)
                        self.angles[name] = int(final_deg)

            if engage_gripper_after_watchdog:
                self.gripper.engage_gentle_clamp_hold()

            # Only refresh PCA9685 if chip suffered a brownout reset (SLEEP=1); do NOT auto-drop held arm!
            if (now - last_keepalive) >= 0.50:
                last_keepalive = now
                if self.pca is not None and hasattr(self.pca, "is_chip_reset") and self.pca.is_chip_reset():
                    self._refresh_locked_servos()

    def _refresh_locked_servos(self):
        """
        Periodically checks if PCA9685 suffered a brownout/EMI reset (SLEEP=1)
        and continuously refreshes holding PWM on every active joint so CH0 & CH1 stay
        rigidly locked at their exact position and CH2 maintains gentle continuous clamping force!
        """
        if self.pca is None:
            return
        try:
            chip_was_reset = False
            if hasattr(self.pca, "is_chip_reset") and self.pca.is_chip_reset():
                chip_was_reset = True
                print("[ARM AUTO-HEAL] Phat hien PCA9685 bi reset/nhieu nguon (SLEEP=1)! Dang khoi phuc 50Hz & khoa cung lai CH0/CH1/CH2...")
                self.pca.set_pwm_freq(self.frequency)

            with self.lock:
                any_moving = any(j["direction"] != 0 for j in self.active_jogs.values())
                if any_moving and not chip_was_reset:
                    return
                for name in self.JOINT_ORDER:
                    m = self.motors[name]
                    if not m.is_active():
                        continue
                    if name == "gripper" and m.continuous_360:
                        if m.clamp_holding and m.grip_hold_ticks > 0:
                            neutral = int(round((m.min + m.max) / 2.0)) + m.adjust
                            hold_dir = -1 if m.reverse else 1
                            m._send_pwm(max(90, min(570, neutral + hold_dir * max(6, m.grip_hold_ticks))))
                        continue
                    extra = m.grip_hold_ticks if (name == "gripper" and m.clamp_holding and m.get_position() > 2) else 0
                    out_tick = m._compute_pwm_tick(m.position, extra_hold_ticks=extra)
                    m._send_pwm(out_tick)
        except Exception as e:
            print(f"[ARM KEEPALIVE WARNING] I2C glitch ({e}) -> se tu ket noi lai...")
            try:
                self.pca.close()
            except Exception:
                pass
            self.pca = None

    def set_all_angles(self, elbow=0, shoulder=0, gripper=0, seconds=0.0):
        per_joint = float(seconds) / 3.0 if seconds > 0 else 0.0
        self.set_servo_angle("elbow", elbow, seconds=per_joint)
        self.set_servo_angle("shoulder", shoulder, seconds=per_joint)
        self.set_servo_angle("gripper", gripper, seconds=per_joint)

    def reset_home(self, seconds=0.75):
        """Smoothly returns all 3 joints (CH0, CH1, CH2) sequentially to default 0°."""
        self.stop_servo(None)
        per_joint = float(seconds) / 3.0 if seconds > 0 else 0.0
        for name in self.JOINT_ORDER:
            if name == "gripper":
                self.gripper.clamp_holding = False
            if self.motors[name].is_active() or self.angles[name] != self.motors[name].default_deg:
                self.set_servo_angle(name, self.motors[name].default_deg, seconds=per_joint)
            else:
                self.set_servo_angle(name, self.motors[name].default_deg, seconds=0)
        return self._angles_with_compat()

    def release_all(self, keep_gripper_clamp=False):
        return self.set_active(False, None, keep_gripper_clamp=keep_gripper_clamp)["angles"]

    def execute_pickup_sequence(self, force=False):
        """
        5-step pickup sequence for 3-servo arm (reserved for future Camera + OpenAI Vision).
        Skipped in manual mode unless force=True or auto_grasp_enabled=True.
        """
        if not force and not self.auto_grasp_enabled:
            print("[ARM SEQUENCE] Skipped: Manual Control Mode (waiting for Camera/OpenAI Vision trigger).")
            return False

        self.stop_servo(None)
        with self.lock:
            self.sequence_running = True
            self.sequence_abort = False

        try:
            steps = [
                ("Step 1: ZERO HOME (CH0=0, CH1=0, CH2=0)", {"elbow": 0, "shoulder": 0, "gripper": 0}, 0.6),
                ("Step 2: REACH (CH1 Chieu Cao + CH0 Vuon Dai)", {"shoulder": 60, "elbow": 80}, 0.8),
                ("Step 3: GRIP (CH2 Kep Chat + Giu Luc Lien Tuc)", {"gripper": 85}, 0.5),
                ("Step 4: LIFT (CH1 Nang Cao, CH0 & CH2 Giu Nguyen)", {"shoulder": 25}, 0.6),
                ("Step 5: RETURN ZERO (CH0=0, CH1=0, CH2=0)", {"elbow": 0, "shoulder": 0, "gripper": 0}, 0.8),
            ]
            for desc, targets, move_sec in steps:
                if self.sequence_abort:
                    print("[ARM SEQUENCE] Aborted by user.")
                    return False
                print(f"[ARM SEQUENCE] Executing {desc}")
                per_sec = move_sec / max(1, len(targets))
                for s_name, s_ang in targets.items():
                    if self.sequence_abort:
                        return False
                    self.set_servo_angle(s_name, s_ang, seconds=per_sec)
                time.sleep(0.15)

            print("[ARM SEQUENCE] Pickup sequence completed successfully!")
            return True
        finally:
            with self.lock:
                self.sequence_running = False

    def get_status(self):
        with self.lock:
            active_moving = {
                k: v["direction"] for k, v in self.active_jogs.items() if v["direction"] != 0
            }
            return {
                "angles": self._angles_with_compat(),
                "channels": dict(self.servo_channels),
                "labels": dict(self.servo_labels),
                "motors_active": {n: self.motors[n].is_active() for n in self.JOINT_ORDER},
                "gripper_clamp_holding": self.gripper.clamp_holding,
                "config": {n: self.motors[n].to_dict() for n in self.JOINT_ORDER},
                "active_jogs": active_moving,
                "auto_grasp_enabled": self.auto_grasp_enabled,
                "sequence_running": self.sequence_running,
                "pca9685_available": self.pca is not None,
                "hardware_mode": "REAL_PCA9685" if self.pca is not None else "SIMULATION",
                "backend": self.backend_name,
                "i2c_address": f"0x{self.i2c_address:02X}",
                "init_error": self.init_error,
            }


arm_driver = RoboticArmDriver()


if __name__ == "__main__":
    print("=" * 64)
    print("PCA9685 3-SERVO ARM SELF-TEST (CH0=VuonDai, CH1=ChieuCao, CH2=Kep)")
    print("=" * 64)
    st = arm_driver.get_status()
    print(f"Hardware Mode : {st['hardware_mode']} ({st['backend']} @ {st['i2c_address']})")
    if st["init_error"]:
        print(f"Init Error    : {st['init_error']}")
        sys.exit(1)

    print("\nTest doc lap tung kenh CH0 -> CH1 -> CH2 (0° -> 40° -> 0°):")
    for name in arm_driver.JOINT_ORDER:
        m = arm_driver.motors[name]
        print(f"  -> {m.label}: 0° -> 40° -> 0°")
        arm_driver.set_servo_angle(name, 40, seconds=0.5)
        time.sleep(0.3)
        arm_driver.set_servo_angle(name, 0, seconds=0.5)
        time.sleep(0.2)
    arm_driver.set_active(False)
    print("Hoan tat! Ca 3 kenh CH0..CH2 ve 0° va nha luc.")
