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
        self.last_raw_np = None
        self.last_ai_frame_bytes = None
        self.last_detections = []
        self.last_detected_qr = None
        self.last_qr_time = 0
        self.yolo_live_enabled = False
        self.ai_stream_viewers = 0
        self.stream_viewers = 0
        self._ai_pause_until = 0.0
        self._last_acquire_time = 0.0
        self._hw_lock = threading.Lock()
        self._idle_timer = None
        self.is_running = False
        self.thread = None
        self.yolo_thread = None

        # Lazy hardware initialization: camera only opens when a viewer connects
        self.backend = "IDLE"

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


    def pause_ai(self, seconds=0.8):
        """Temporarily pauses heavy YOLO CPU inference while user is actively driving/jogging."""
        self._ai_pause_until = max(self._ai_pause_until, time.time() + float(seconds))

    def acquire_viewer(self, is_ai=False):
        """Increment active viewer count and start camera hardware on demand."""
        with self._hw_lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self.stream_viewers += 1
            if is_ai:
                self.ai_stream_viewers += 1
            self._last_acquire_time = time.time()
            if not self.is_running:
                self._init_hardware()
                self.start()

    def release_viewer(self, is_ai=False):
        """Decrement active viewer count and release camera shortly after last viewer leaves."""
        with self._hw_lock:
            self.stream_viewers = max(0, self.stream_viewers - 1)
            if is_ai:
                self.ai_stream_viewers = max(0, self.ai_stream_viewers - 1)
            if self.stream_viewers == 0:
                if self._idle_timer is not None:
                    self._idle_timer.cancel()
                self._idle_timer = threading.Timer(0.6, self._stop_if_idle)
                self._idle_timer.daemon = True
                self._idle_timer.start()

    def _stop_if_idle(self):
        with self._hw_lock:
            self._idle_timer = None
            if self.stream_viewers == 0:
                self.stop()

    def force_stop(self):
        """Immediately stop camera and release hardware (ignores stale beacons right after a new viewer connects)."""
        with self._hw_lock:
            # Guard against late sendBeacon from an old page racing with a freshly opened /robot stream
            if (time.time() - self._last_acquire_time) < 0.65:
                return
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self.stream_viewers = 0
            self.ai_stream_viewers = 0
            self.stop()

    def start(self):
        """Starts background frame grabber thread and on-demand YOLO worker thread."""
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        self.yolo_thread = threading.Thread(target=self._yolo_loop, daemon=True)
        self.yolo_thread.start()

    def stop(self):
        """Stops camera and releases resources."""
        self.is_running = False
        if self.thread and self.thread.is_alive() and threading.current_thread() != self.thread:
            self.thread.join(timeout=1.0)
        self.thread = None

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

        self.backend = "IDLE"
        with self.lock:
            self.last_frame_bytes = None
            self.last_ai_frame_bytes = None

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
            elif self.backend == "PICAMERA2":
                # Lật 180 độ khi chạy camera CSI gắn ngược trên xe Raspberry Pi
                try:
                    if HAS_CV2:
                        frame_bgr = cv2.flip(frame_bgr, -1)
                    else:
                        frame_bgr = frame_bgr[::-1, ::-1, :]
                except Exception:
                    pass

            # Lưu bản raw sạch (chưa vẽ HUD) để YOLOv8 nhận diện chính xác nhất
            raw_clean = frame_bgr.copy() if frame_bgr is not None else None
            if raw_clean is not None:
                with self.lock:
                    self.last_raw_np = raw_clean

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
        self.acquire_viewer()
        try:
            while self.is_running:
                frame_bytes = self.get_frame_bytes()
                if frame_bytes:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(0.07)  # ~14 FPS keeps Wi-Fi latency low for real-time controls
        except (GeneratorExit, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            self.release_viewer()

    def _yolo_loop(self):
        """On-demand background YOLOv8 loop (yields CPU immediately during manual driving/arm jog)."""
        from robot.yolo_detector import yolo_detector
        while self.is_running:
            active = self.yolo_live_enabled or (self.ai_stream_viewers > 0)
            if not active or time.time() < self._ai_pause_until:
                time.sleep(0.20)
                continue

            t0 = time.time()
            frame_copy = None
            with self.lock:
                if self.last_raw_np is not None:
                    frame_copy = self.last_raw_np.copy()

            if frame_copy is not None and HAS_CV2:
                try:
                    dets = yolo_detector.detect(frame_copy)
                    annotated = yolo_detector.draw_detections(frame_copy, dets)
                    ret, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 68])
                    if ret:
                        with self.lock:
                            self.last_detections = dets
                            self.last_ai_frame_bytes = buf.tobytes()
                except Exception as e:
                    print(f"[CAMERA YOLO] Inference error: {e}")

            elapsed = time.time() - t0
            time.sleep(max(0.10, 0.45 - elapsed))

    def set_yolo_live(self, enabled: bool):
        self.yolo_live_enabled = bool(enabled)

    def scan_objects_now(self, conf_threshold=None):
        """Runs YOLOv8 immediately on the latest camera frame and returns detections + annotated JPEG."""
        from robot.yolo_detector import yolo_detector
        if conf_threshold is not None:
            yolo_detector.set_confidence(conf_threshold)

        frame_copy = None
        with self.lock:
            if self.last_raw_np is not None:
                frame_copy = self.last_raw_np.copy()
            elif self.last_frame_np is not None:
                frame_copy = self.last_frame_np.copy()

        if frame_copy is None:
            frame_copy = self._generate_simulated_frame()

        dets = yolo_detector.detect(frame_copy, conf_threshold=conf_threshold)
        if HAS_CV2:
            annotated = yolo_detector.draw_detections(frame_copy, dets)
            ret, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ret:
                with self.lock:
                    self.last_detections = dets
                    self.last_ai_frame_bytes = buf.tobytes()

        st = yolo_detector.get_status()
        return {
            "success": st["ready"],
            "backend": st["backend"],
            "inference_ms": st["last_inference_ms"],
            "count": len(dets),
            "detections": dets,
            "summary": yolo_detector.summarize_vietnamese(dets),
            "init_error": st["init_error"],
        }

    def get_ai_frame_bytes(self):
        """Returns latest YOLO-annotated JPEG frame (or raw frame if none yet)."""
        with self.lock:
            if self.last_ai_frame_bytes:
                return self.last_ai_frame_bytes
        return self.get_frame_bytes()

    def generate_ai_mjpeg_stream(self):
        """Live MJPEG stream with real-time YOLOv8 bounding boxes."""
        self.acquire_viewer(is_ai=True)
        try:
            while self.is_running:
                frame_bytes = self.get_ai_frame_bytes()
                if frame_bytes:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(0.15)
        except (GeneratorExit, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            self.release_viewer(is_ai=True)

    def get_status(self):
        """Returns camera status, backend, latest QR, and latest YOLO detections."""
        from robot.yolo_detector import yolo_detector
        with self.lock:
            has_qr = (self.last_detected_qr is not None) and (time.time() - self.last_qr_time < 4.0)
            return {
                "backend": self.backend,
                "is_running": self.is_running,
                "resolution": f"{self.width}x{self.height}",
                "detected_qr": self.last_detected_qr if has_qr else None,
                "last_qr_time": self.last_qr_time if has_qr else 0,
                "yolo_live": self.yolo_live_enabled or (self.ai_stream_viewers > 0),
                "yolo": yolo_detector.get_status(),
            }


# Global singleton camera instance (starts on demand when viewer opens /robot)
robot_camera = RobotCamera(width=640, height=480, fps=25)
