#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot AI Vision - Native High-Speed Camera Viewer & Object Detection
---------------------------------------------------------------------
Hiển thị màn hình Camera riêng biệt bằng OpenCV Native GUI (cv2.imshow),
hoàn toàn KHÔNG qua Web để triệt tiêu độ trễ (Zero-Lag / Realtime 30-60 FPS).

Tích hợp mô hình YOLOv8n (chạy trên NVIDIA GPU RTX 3050 nếu có)
để nhận diện đồ vật, người, hộp hàng, kiện hàng + Quét mã QR Landmark.

Cách sử dụng:
1. Mở webcam máy tính:
   python camera_native_ai_viewer.py
2. Xem luồng từ Robot Raspberry Pi (thay IP của Pi):
   python camera_native_ai_viewer.py --source http://192.168.1.50:5000/video_feed
3. Phím tắt trong cửa sổ camera:
   - 'q' hoặc ESC: Thoát
   - 'd': Bật / Tắt nhận diện AI (Toggle AI Detection)
   - 's': Chụp ảnh lưu màn hình (Snapshot)
   - 'f': Bật / Tắt toàn màn hình (Fullscreen)
"""

import sys
import os
import time
import argparse
from datetime import datetime

import cv2
import numpy as np

# Kiểm tra PyTorch và CUDA
try:
    import torch
    HAS_TORCH = True
    CUDA_OK = torch.cuda.is_available()
    DEVICE_NAME = torch.cuda.get_device_name(0) if CUDA_OK else "CPU"
except ImportError:
    HAS_TORCH = False
    CUDA_OK = False
    DEVICE_NAME = "CPU"

# Kiểm tra Ultralytics YOLO
HAS_YOLO = False
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


def parse_arguments():
    parser = argparse.ArgumentParser(description="Robot Native Camera & AI Object Detection Viewer")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Nguồn camera: '0' (Webcam/CSI), URL MJPEG (http://<pi_ip>:5000/video_feed), hoặc file video."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="Ngưỡng tin cậy nhận diện (Confidence threshold, mặc định 0.45)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Tên mô hình YOLO (yolov8n.pt là bản nano siêu nhẹ, tải tự động)"
    )
    return parser.parse_args()


class NativeCameraViewer:
    def __init__(self, source="0", conf_thresh=0.45, model_name="yolov8n.pt"):
        self.source_str = source
        self.conf_thresh = conf_thresh
        self.model_name = model_name
        self.enable_detection = True
        self.qr_detector = cv2.QRCodeDetector()

        # Parse source
        if self.source_str.isdigit():
            self.cap_source = int(self.source_str)
        else:
            self.cap_source = self.source_str

        # Khởi tạo mô hình AI
        self.model = None
        self._init_yolo_model()

    def _init_yolo_model(self):
        """Khởi tạo mô hình YOLOv8 trên GPU nếu có."""
        if not HAS_YOLO:
            print("[CẢNH BÁO] Chưa cài thư viện ultralytics. Nhận diện đồ vật sẽ bị tắt.")
            return

        try:
            target_device = "cuda:0" if CUDA_OK else "cpu"
            print(f"[AI VISION] Đang tải mô hình {self.model_name} lên thiết bị: {target_device} ({DEVICE_NAME})...")
            self.model = YOLO(self.model_name)
            self.model.to(target_device)
            print("[AI VISION] ✅ Tải mô hình YOLOv8 thành công! Đã sẵn sàng nhận diện đồ vật.")
        except Exception as e:
            print(f"[AI VISION] ⚠️ Lỗi khi khởi tạo YOLO: {e}. Chạy ở chế độ Camera thô.")
            self.model = None

    def run(self):
        print(f"\n[CAMERA] Đang mở nguồn video: {self.source_str}...")
        cap = cv2.VideoCapture(self.cap_source)

        if not cap.isOpened():
            print(f"[LỖI] Không thể kết nối tới nguồn camera: {self.source_str}")
            print("👉 Gợi ý:")
            print("   - Nếu dùng Webcam máy tính: Hãy đảm bảo không ứng dụng nào khác đang chiếm camera.")
            print("   - Nếu lấy stream từ Pi: Hãy đảm bảo Web server app.py trên Pi đang chạy.")
            return

        # Cấu hình độ phân giải nếu là webcam cục bộ
        if isinstance(self.cap_source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)

        window_name = "ROBOT VISION AI - ZERO LAG NATIVE MONITOR"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1024, 600)

        print("=" * 65)
        print("🎥 MÀN HÌNH CAMERA ĐỘ TRỄ THẤP ĐÃ KHỞI CHẠY!")
        print("  - Phím [Q] hoặc [ESC] : Đóng màn hình")
        print("  - Phím [D]             : Bật / Tắt nhận diện AI đồ vật")
        print("  - Phím [S]             : Lưu ảnh chụp màn hình (Snapshot)")
        print("=" * 65)

        prev_time = time.time()
        fps = 0.0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                # Nếu mất kết nối với luồng mạng, thử đọc lại
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            curr_time = time.time()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            detected_objects = []
            inf_time_ms = 0.0

            # 1. Nhận diện đồ vật bằng YOLOv8
            if self.enable_detection and self.model is not None:
                t0 = time.perf_counter()
                results = self.model.predict(
                    source=frame,
                    conf=self.conf_thresh,
                    verbose=False,
                    device=0 if CUDA_OK else "cpu"
                )
                inf_time_ms = (time.perf_counter() - t0) * 1000

                if len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes
                    names = self.model.names
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        cls_name = names.get(cls_id, f"obj_{cls_id}")
                        detected_objects.append((cls_name, conf))

                        # Tạo màu đặc trưng cho từng lớp
                        color = (
                            (cls_id * 53) % 255,
                            (cls_id * 97) % 255,
                            (cls_id * 181) % 255
                        )
                        # Đảm bảo màu sắc tươi sáng dễ nhìn
                        color = tuple(max(80, c) for c in color)

                        # Vẽ khung Bounding Box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{cls_name.upper()} {conf:.0%}"

                        # Vẽ nền nhãn
                        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                        top_label_y = max(y1, th + 8)
                        cv2.rectangle(
                            frame,
                            (x1, top_label_y - th - 6),
                            (x1 + tw + 8, top_label_y + 2),
                            color,
                            cv2.FILLED
                        )
                        cv2.putText(
                            frame,
                            label,
                            (x1 + 4, top_label_y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 0),
                            1,
                            cv2.LINE_AA
                        )

            # 2. Quét mã QR Code Landmark (Điểm mốc kho hàng)
            try:
                qr_data, points, _ = self.qr_detector.detectAndDecode(frame)
                if qr_data and points is not None and len(points) > 0:
                    pts = points[0].astype(int)
                    for i in range(len(pts)):
                        pt1 = tuple(pts[i])
                        pt2 = tuple(pts[(i + 1) % len(pts)])
                        cv2.line(frame, pt1, pt2, (0, 255, 0), 3)
                    cv2.putText(
                        frame,
                        f"LANDMARK: {qr_data}",
                        (pts[0][0], max(30, pts[0][1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA
                    )
            except Exception:
                pass

            # 3. Vẽ HUD Điều Khiển & Thông Số (Cyber-HUD)
            # Khung banner trên cùng
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 42), (15, 23, 42), cv2.FILLED)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            # Text FPS & Thông số
            status_text = (
                f"FPS: {fps:.1f} | Latency: {inf_time_ms:.1f}ms | "
                f"Hardware: {DEVICE_NAME} | "
                f"AI: {'ON' if self.enable_detection else 'OFF'} ({len(detected_objects)} vat the)"
            )
            cv2.putText(frame, status_text, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 1, cv2.LINE_AA)

            # Khung hướng dẫn góc dưới
            cv2.putText(
                frame,
                "[Q]: Thoat  |  [D]: Bat/Tat AI  |  [S]: Chup anh",
                (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA
            )

            # Hiển thị lên màn hình
            cv2.imshow(window_name, frame)

            # Bắt sự kiện bàn phím
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' hoặc ESC
                print("[CAMERA] Đã đóng cửa sổ camera.")
                break
            elif key == ord('d'):
                self.enable_detection = not self.enable_detection
                print(f"[AI] Trạng thái nhận diện: {'BẬT' if self.enable_detection else 'TẮT'}")
            elif key == ord('s'):
                fname = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(fname, frame)
                print(f"[SNAPSHOT] ✅ Đã lưu ảnh: {os.path.abspath(fname)}")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_arguments()
    viewer = NativeCameraViewer(
        source=args.source,
        conf_thresh=args.conf,
        model_name=args.model
    )
    viewer.run()
