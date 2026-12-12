#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot Camera Driver & Live Streamer (Raspberry Pi OV5647 CSI Camera)
--------------------------------------------------------------------
Supports:
1. Picamera2 (Official library for libcamera on Raspberry Pi OS Bookworm/Bullseye).
2. OpenCV cv2.VideoCapture (V4L2 fallback).
3. Built-in OpenCV QR Code / Landmark detector for waypoint relocalization.
4. Threaded background capture for zero-latency MJPEG web streaming.
5. High-fidelity synthetic camera generator when running on PC / simulation.
"""

import io
import time
import threading
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Try importing Picamera2
HAS_PICAM2 = False
try:
    from picamera2 import Picamera2
    HAS_PICAM2 = True
except (ImportError, Exception):
    HAS_PICAM2 = False

# Try importing OpenCV
HAS_CV2 = False
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class RobotCamera:
    """
    Manages OV5647 CSI Camera on Raspberry Pi with Picamera2,
    OpenCV fallback, and dynamic synthetic simulation.
    """
    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.lock = threading.Lock()

        self.backend = "SIMULATION"
        self.picam2 = None
        self.cv_cap = None
        self.qr_detector = None
        if HAS_CV2:
            try:
                self.qr_detector = cv2.QRCodeDetector()
            except Exception:
                self.qr_detector = None

        self.last_frame_bytes = None
        self.last_frame_np = None
        self.last_detected_qr = None
        self.last_qr_time = 0
        self.is_running = False
        self.thread = None

        self._init_hardware()

    def _init_hardware(self):
        """Attempts to initialize Picamera2 or OpenCV capture."""
        # 1. Try Picamera2 (Best for OV5647 with libcamera stack on Raspberry Pi)
        if HAS_PICAM2:
            try:
                print("[CAMERA] Đang khởi tạo Picamera2 cho camera OV5647 (Headless Video mode)...")
                self.picam2 = Picamera2()
                # Use create_video_configuration (NOT create_preview_configuration) for headless streaming
                try:
                    config = self.picam2.create_video_configuration(
                        main={"size": (self.width, self.height), "format": "RGB888"}
                    )
                    self.picam2.configure(config)
                except Exception as ecfg:
                    print(f"[CAMERA] Video config warning: {ecfg}. Thử cấu hình still...")
                    config = self.picam2.create_still_configuration(
                        main={"size": (self.width, self.height), "format": "RGB888"}
                    )
                    self.picam2.configure(config)

                self.picam2.start()
                self.backend = "PICAMERA2"
                print(f"[CAMERA] ✅ Đã kết nối Camera CSI OV5647 qua Picamera2 ({self.width}x{self.height}@{self.fps}fps)!")
                return
            except Exception as e:
                print(f"[CAMERA] Picamera2 khởi tạo không thành công: {e}")
                if self.picam2:
                    try:
                        self.picam2.close()
                    except Exception:
                        pass
                self.picam2 = None

        # 2. Try OpenCV VideoCapture(0)
        if HAS_CV2:
            try:
                try:
                    print("[CAMERA] Dang thu ket noi OpenCV VideoCapture(0)...")
                except Exception:
                    pass
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_FPS, self.fps)
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None:
                        self.cv_cap = cap
                        self.backend = "OPENCV"
                        try:
                            print(f"[CAMERA] Da ket noi Camera qua OpenCV VideoCapture(0) ({self.width}x{self.height})!")
                        except Exception:
                            pass
                        return
                    cap.release()
            except Exception as e:
                try:
                    print(f"[CAMERA] OpenCV VideoCapture that bai: {e}")
                except Exception:
                    pass

        # 3. Fallback to Simulation mode
        self.backend = "SIMULATION"
        try:
            print("[CAMERA] Dang chay che do mo phong khung hinh Camera (Simulation Test Feed).")
        except Exception:
            pass


    def start(self):
        """Starts background frame grabber thread."""
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Stops camera and releases resources."""
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)

        if self.picam2:
            try:
                self.picam2.stop()
                self.picam2.close()
            except Exception:
                pass
            self.picam2 = None

        if self.cv_cap:
            try:
                self.cv_cap.release()
            except Exception:
                pass
            self.cv_cap = None

    def _capture_loop(self):
        """Continuously grabs frames, runs QR detection, and encodes to JPEG."""
        frame_interval = 1.0 / max(10, self.fps)
        while self.is_running:
            t_start = time.time()
            frame_bgr = None

            # Capture from hardware or simulator
            if self.backend == "PICAMERA2" and self.picam2:
                try:
                    frame_rgb = self.picam2.capture_array()
                    if frame_rgb is not None:
                        if HAS_CV2:
                            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                        else:
                            frame_bgr = frame_rgb[:, :, ::-1]
                except Exception as e:
                    # Don't flood console on frame drop
                    frame_bgr = None
            elif self.backend == "OPENCV" and self.cv_cap:
                try:
                    ret, frame_bgr = self.cv_cap.read()
                    if not ret:
                        frame_bgr = None
                except Exception as e:
                    frame_bgr = None

            if frame_bgr is None:
                # Generate dynamic synthetic image
                frame_bgr = self._generate_simulated_frame()
            else:
                # Lật 180 độ (xoay lại cho đúng chiều vì camera lắp ngược trên xe)
                try:
                    if HAS_CV2:
                        frame_bgr = cv2.flip(frame_bgr, -1)  # -1 = lật cả 2 trục (xoay 180 độ)
                    else:
                        frame_bgr = frame_bgr[::-1, ::-1, :]
                except Exception as e_flip:
                    pass

            # Run QR Code landmark detection if OpenCV available
            if HAS_CV2 and self.qr_detector is not None:
                try:
                    data, points, _ = self.qr_detector.detectAndDecode(frame_bgr)
                    if data:
                        with self.lock:
                            self.last_detected_qr = data.strip()
                            self.last_qr_time = time.time()

                        # Draw green bounding box & text
                        if points is not None and len(points) > 0:
                            pts = points[0].astype(int)
                            for i in range(len(pts)):
                                pt1 = tuple(pts[i])
                                pt2 = tuple(pts[(i + 1) % len(pts)])
                                cv2.line(frame_bgr, pt1, pt2, (0, 255, 0), 2)
                            cv2.putText(frame_bgr, f"QR: {data}", (pts[0][0], max(20, pts[0][1] - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                except Exception:
                    pass

            # Timestamp & HUD Overlay
            if HAS_CV2:
                ts_str = time.strftime("%H:%M:%S")
                cv2.putText(frame_bgr, f"OV5647 [{self.backend}] {ts_str}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (56, 189, 248), 2)
                if self.last_detected_qr and (time.time() - self.last_qr_time < 3.0):
                    cv2.putText(frame_bgr, f"LANDMARK: {self.last_detected_qr}", (10, 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (34, 197, 94), 2)

                # Encode to JPEG
                ret, jpeg_buffer = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ret:
                    with self.lock:
                        self.last_frame_bytes = jpeg_buffer.tobytes()
                        self.last_frame_np = frame_bgr
            else:
                # Convert BGR to RGB PIL for compression
                pil_img = Image.fromarray(frame_bgr[:, :, ::-1])
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=75)
                with self.lock:
                    self.last_frame_bytes = buf.getvalue()
                    self.last_frame_np = frame_bgr

            # Throttle loop to target FPS
            elapsed = time.time() - t_start
            sleep_time = max(0.005, frame_interval - elapsed)
            time.sleep(sleep_time)

    def _generate_simulated_frame(self):
        """Generates a high-tech synthetic frame when no physical camera is active."""
        h, w = self.height, self.width
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (20, 15, 11)  # Dark slate background in BGR

        if HAS_CV2:
            # Draw synthetic grid lines
            for x in range(0, w, 60):
                cv2.line(img, (x, 0), (x, h), (40, 30, 25), 1)
            for y in range(0, h, 60):
                cv2.line(img, (0, y), (w, y), (40, 30, 25), 1)

            # Central target reticle
            cx, cy = w // 2, h // 2
            cv2.circle(img, (cx, cy), 50, (56, 189, 248), 1)
            cv2.line(img, (cx - 70, cy), (cx + 70, cy), (56, 189, 248), 1)
            cv2.line(img, (cx, cy - 70), (cx, cy + 70), (56, 189, 248), 1)

            # Warehouse shelf mock box
            box_x1, box_y1 = cx - 120, cy - 60
            box_x2, box_y2 = cx + 120, cy + 60
            cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 200, 255), 2)
            cv2.putText(img, "KHO MINI - RACK VIEW", (box_x1 + 10, box_y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
            cv2.putText(img, "SIMULATED OV5647 CAM", (box_x1 + 15, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return img

    def get_frame_bytes(self):
        """Returns latest JPEG frame as bytes."""
        with self.lock:
            if self.last_frame_bytes:
                return self.last_frame_bytes

        # If not yet captured, create fallback
        mock = self._generate_simulated_frame()
        if HAS_CV2:
            _, buf = cv2.imencode('.jpg', mock)
            return buf.tobytes()
        else:
            pil_img = Image.fromarray(mock)
            b = io.BytesIO()
            pil_img.save(b, format="JPEG")
            return b.getvalue()

    def generate_mjpeg_stream(self):
        """Generator yielding MJPEG multipart stream for web browser <img>."""
        try:
            while self.is_running:
                frame_bytes = self.get_frame_bytes()
                if frame_bytes:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(0.05)  # 20 FPS is smooth, reliable, and prevents network saturation
        except (GeneratorExit, ConnectionResetError, BrokenPipeError):
            pass

    def get_status(self):
        """Returns camera status, backend, and latest detected QR."""
        with self.lock:
            has_qr = (self.last_detected_qr is not None) and (time.time() - self.last_qr_time < 4.0)
            return {
                "backend": self.backend,
                "is_running": self.is_running,
                "resolution": f"{self.width}x{self.height}",
                "detected_qr": self.last_detected_qr if has_qr else None,
                "last_qr_time": self.last_qr_time if has_qr else 0
            }


# Global singleton camera instance
robot_camera = RobotCamera(width=640, height=480, fps=25)
robot_camera.start()
