#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 Object Detector (80 COCO Classes) for Smart Warehouse Robot
------------------------------------------------------------------
Dual-engine architecture optimized for BOTH Raspberry Pi 4B and PC:
  1. OpenCV DNN ONNX (robot/models/yolov8n.onnx):
     - Zero PyTorch dependency on Raspberry Pi!
     - Lightweight (~12 MB), fast C++ CPU inference via cv2.dnn.
  2. Ultralytics YOLOv8n (yolov8n.pt):
     - Automatic fallback if ultralytics is installed and ONNX file is absent.

Detects common objects: person (Người), bottle (Chai nước), cup (Cốc/Ly),
cell phone (Điện thoại), laptop, chair, backpack, book, scissors, etc.
"""

import os
import json
import time
import threading
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from ultralytics import YOLO as UltralyticsYOLO
    HAS_ULTRALYTICS = True
except Exception:
    HAS_ULTRALYTICS = False
    UltralyticsYOLO = None


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
DEFAULT_OIV7_ONNX_PATH = os.path.join(MODELS_DIR, "yolov8n_oiv7_320.onnx")
DEFAULT_OIV7_CLASSES_PATH = os.path.join(MODELS_DIR, "yolov8n_oiv7_classes.json")
DEFAULT_ONNX_PATH = os.path.join(MODELS_DIR, "yolov8n.onnx")
DEFAULT_PT_PATH = os.path.join(MODELS_DIR, "yolov8n.pt")
ROOT_PT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "yolov8n.pt")

# Open Images V7 high-priority box / package classes
OIV7_PRIMARY_BOX_IDS = {62, 130, 339, 54, 516, 355, 377, 503, 66, 318, 535, 57}

# Background / non-graspable classes to ignore when detecting warehouse boxes
OIV7_IGNORE_KEYWORDS = (
    "person", "man", "woman", "boy", "girl", "human", "clothing", "shirt", "trousers", "jeans",
    "jacket", "coat", "dress", "shoe", "footwear", "hat", "glasses", "hair", "hand", "arm", "leg", "face",
    "chair", "table", "desk", "couch", "sofa", "bed", "furniture", "shelf", "bookcase", "cabinet",
    "cupboard", "wardrobe", "window", "door", "wall", "floor", "ceiling", "stairs", "building", "house",
    "room", "curtain", "blinds", "tree", "plant", "flower", "car", "vehicle", "bicycle", "motorcycle",
    "television", "monitor", "laptop", "keyboard", "refrigerator", "washing machine", "sink", "toilet",
    "bathtub", "fireplace", "poster", "picture frame", "whiteboard", "mirror", "lamp", "light", "fan",
    "dog", "cat", "bird", "animal", "wheel", "tire"
)

# Standard 80 COCO classes in exact YOLOv8 index order
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]

# Vietnamese display names (for Web UI) + ASCII labels (for OpenCV putText)
COCO_VI = {
    "person": ("Người", "Nguoi"),
    "bicycle": ("Xe đạp", "Xe dap"),
    "car": ("Ô tô", "O to"),
    "motorcycle": ("Xe máy", "Xe may"),
    "airplane": ("Máy bay", "May bay"),
    "bus": ("Xe buýt", "Xe buyt"),
    "train": ("Tàu hỏa", "Tau hoa"),
    "truck": ("Xe tải", "Xe tai"),
    "boat": ("Thuyền", "Thuyen"),
    "traffic light": ("Đèn giao thông", "Den giao thong"),
    "bench": ("Ghế dài", "Ghe dai"),
    "bird": ("Chim", "Chim"),
    "cat": ("Mèo", "Meo"),
    "dog": ("Chó", "Cho"),
    "backpack": ("Ba lô", "Ba lo"),
    "umbrella": ("Ô / Dù", "O / Du"),
    "handbag": ("Túi xách", "Tui xach"),
    "tie": ("Cà vạt", "Ca vat"),
    "suitcase": ("Vali / Hộp", "Vali / Hop"),
    "sports ball": ("Quả bóng", "Qua bong"),
    "bottle": ("Chai nước", "Chai nuoc"),
    "wine glass": ("Ly thủy tinh", "Ly thuy tinh"),
    "cup": ("Cốc / Ly", "Coc / Ly"),
    "fork": ("Nĩa", "Nia"),
    "knife": ("Dao", "Dao"),
    "spoon": ("Thìa / Muỗng", "Thia"),
    "bowl": ("Bát / Tô", "Bat / To"),
    "banana": ("Chuối", "Chuoi"),
    "apple": ("Quả táo", "Qua tao"),
    "sandwich": ("Bánh mì kẹp", "Banh mi"),
    "orange": ("Quả cam", "Qua cam"),
    "carrot": ("Cà rốt", "Ca rot"),
    "pizza": ("Pizza", "Pizza"),
    "donut": ("Bánh donut", "Donut"),
    "cake": ("Bánh ngọt", "Banh ngot"),
    "chair": ("Ghế", "Ghe"),
    "couch": ("Ghế sofa", "Sofa"),
    "potted plant": ("Cây cảnh", "Cay canh"),
    "bed": ("Giường", "Giuong"),
    "dining table": ("Bàn", "Ban"),
    "tv": ("Màn hình / TV", "Man hinh / TV"),
    "laptop": ("Laptop", "Laptop"),
    "mouse": ("Chuột máy tính", "Chuot"),
    "remote": ("Điều khiển", "Dieu khien"),
    "keyboard": ("Bàn phím", "Ban phim"),
    "cell phone": ("Điện thoại", "Dien thoai"),
    "microwave": ("Lò vi sóng", "Lo vi song"),
    "oven": ("Lò nướng", "Lo nuong"),
    "refrigerator": ("Tủ lạnh", "Tu lanh"),
    "book": ("Sách", "Sach"),
    "clock": ("Đồng hồ", "Dong ho"),
    "vase": ("Lọ hoa", "Lo hoa"),
    "scissors": ("Kéo", "Keo"),
    "teddy bear": ("Gấu bông", "Gau bong"),
    "hair drier": ("Máy sấy tóc", "May say"),
    "toothbrush": ("Bàn chải", "Ban chai"),
}

# Distinct calm BGR box colors by class group
BOX_PALETTE = [
    (235, 99, 37),   # Blue
    (74, 163, 22),   # Green
    (6, 119, 217),   # Amber
    (38, 38, 220),   # Red
    (168, 85, 147),  # Plum
    (148, 130, 15),  # Teal
]


class YoloV8Detector:
    """Thread-safe YOLOv8n object detector with OpenCV ONNX + Ultralytics support."""

    def __init__(self, conf_threshold=0.12, iou_threshold=0.45, input_size=320, box_only=True):
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = int(input_size)
        self.box_only = bool(box_only)
        self.lock = threading.Lock()

        self.backend = "UNINITIALIZED"
        self.model_mode = "COCO"  # "OIV7_BOX" or "COCO"
        self.oiv7_names = {}
        self.oiv7_valid_ids = None
        self.model_path = None
        self.init_error = None
        self.cv_net = None
        self.ultra_model = None

        self.last_detections = []
        self.last_grasp_target = None
        self.last_valid_target = None
        self.last_valid_time = 0.0
        self.last_inference_ms = 0.0
        self.last_scan_time = 0.0

    def ensure_loaded(self) -> bool:
        """Lazy-loads lightweight ONNX detector (prefers YOLOv8n-OIV7 for Box detection)."""
        with self.lock:
            if self.cv_net is not None or self.ultra_model is not None:
                return True

            if HAS_CV2:
                try:
                    # Use max 2 threads so Raspberry Pi 4B keeps 2 CPU cores free for Flask, GPIO & I2C
                    cv2.setNumThreads(2)
                except Exception:
                    pass

            # 1. Prefer YOLOv8n-OIV7 320x320 ONNX (trained on Open Images V7 with native 'Box' class)
            if HAS_CV2 and os.path.exists(DEFAULT_OIV7_ONNX_PATH):
                try:
                    if os.path.exists(DEFAULT_OIV7_CLASSES_PATH):
                        with open(DEFAULT_OIV7_CLASSES_PATH, "r", encoding="utf-8") as f:
                            raw_names = json.load(f)
                            self.oiv7_names = {int(k): str(v) for k, v in raw_names.items()}
                    # Build graspable class index list: all OIV7 classes except people/furniture/background
                    valid = []
                    for cid, cname in self.oiv7_names.items():
                        low = cname.lower()
                        if cid in OIV7_PRIMARY_BOX_IDS or not any(kw in low for kw in OIV7_IGNORE_KEYWORDS):
                            valid.append(cid)
                    self.oiv7_valid_ids = np.array(sorted(valid), dtype=np.int32) if valid else None
                    net = cv2.dnn.readNetFromONNX(DEFAULT_OIV7_ONNX_PATH)
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self.cv_net = net
                    self.model_mode = "OIV7_BOX"
                    self.backend = "YOLOv8n-OIV7-Box (ONNX)"
                    self.model_path = DEFAULT_OIV7_ONNX_PATH
                    self.init_error = None
                    print(f"[YOLO] Loaded lightweight Box Detector (OIV7 ONNX 320x320): {DEFAULT_OIV7_ONNX_PATH}")
                    return True
                except Exception as e:
                    self.init_error = f"OIV7 ONNX load error: {e}"
                    print(f"[YOLO] OIV7 ONNX load failed, falling back to COCO: {e}")

            # 2. Fallback to OpenCV DNN COCO ONNX
            if HAS_CV2 and os.path.exists(DEFAULT_ONNX_PATH):
                try:
                    net = cv2.dnn.readNetFromONNX(DEFAULT_ONNX_PATH)
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self.cv_net = net
                    self.model_mode = "COCO"
                    self.backend = "YOLOv8n-ONNX (OpenCV)"
                    self.model_path = DEFAULT_ONNX_PATH
                    self.init_error = None
                    print(f"[YOLO] Loaded OpenCV ONNX model: {DEFAULT_ONNX_PATH}")
                    return True
                except Exception as e:
                    self.init_error = f"ONNX load error: {e}"
                    print(f"[YOLO] OpenCV ONNX load failed: {e}")

            # 3. Fallback to Ultralytics PyTorch YOLOv8n
            if HAS_ULTRALYTICS and UltralyticsYOLO is not None:
                try:
                    pt_path = DEFAULT_PT_PATH if os.path.exists(DEFAULT_PT_PATH) else (
                        ROOT_PT_PATH if os.path.exists(ROOT_PT_PATH) else "yolov8n.pt"
                    )
                    self.ultra_model = UltralyticsYOLO(pt_path)
                    self.model_mode = "COCO"
                    self.backend = "YOLOv8n (Ultralytics)"
                    self.model_path = pt_path
                    self.init_error = None
                    print(f"[YOLO] Loaded Ultralytics model: {pt_path}")
                    return True
                except Exception as e:
                    self.init_error = f"Ultralytics load error: {e}"
                    print(f"[YOLO] Ultralytics load failed: {e}")

            self.backend = "OFFLINE"
            if not self.init_error:
                self.init_error = "Chưa có file model nhận diện trong robot/models/."
            return False

    def set_confidence(self, conf: float):
        self.conf_threshold = max(0.15, min(0.90, float(conf)))

    def _letterbox(self, img_bgr, new_size):
        h, w = img_bgr.shape[:2]
        scale = min(new_size / w, new_size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
        pad_x = (new_size - nw) // 2
        pad_y = (new_size - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def _detect_onnx(self, frame_bgr, conf_thresh):
        h0, w0 = frame_bgr.shape[:2]
        inp_sz = self.input_size
        padded, scale, pad_x, pad_y = self._letterbox(frame_bgr, inp_sz)

        blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, size=(inp_sz, inp_sz), swapRB=True, crop=False)
        self.cv_net.setInput(blob)
        outputs = self.cv_net.forward()

        # YOLOv8 ONNX output shape: (1, 4+C, N) -> transpose to (N, 4+C)
        preds = np.squeeze(outputs)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        if self.model_mode == "OIV7_BOX" and self.box_only and self.oiv7_valid_ids is not None:
            # Score all graspable foreground classes (excluding people, furniture, walls, etc.)
            sub_scores = class_scores[:, self.oiv7_valid_ids]
            local_best = np.argmax(sub_scores, axis=1)
            confidences = sub_scores[np.arange(len(preds)), local_best]
            class_ids = self.oiv7_valid_ids[local_best]
        else:
            class_ids = np.argmax(class_scores, axis=1)
            confidences = class_scores[np.arange(len(preds)), class_ids]

        mask = confidences >= conf_thresh
        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        if len(boxes_xywh) == 0:
            return []

        nms_boxes = []
        nms_scores = []
        nms_cids = []

        for (cx, cy, bw, bh), cid, conf in zip(boxes_xywh, class_ids, confidences):
            x1 = int(round(((cx - bw / 2.0) - pad_x) / scale))
            y1 = int(round(((cy - bh / 2.0) - pad_y) / scale))
            x2 = int(round(((cx + bw / 2.0) - pad_x) / scale))
            y2 = int(round(((cy + bh / 2.0) - pad_y) / scale))

            x1 = max(0, min(w0 - 1, x1))
            y1 = max(0, min(h0 - 1, y1))
            x2 = max(0, min(w0 - 1, x2))
            y2 = max(0, min(h0 - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            nms_boxes.append([x1, y1, x2 - x1, y2 - y1])
            nms_scores.append(float(conf))
            nms_cids.append(int(cid))

        if not nms_boxes:
            return []

        idxs = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, conf_thresh, self.iou_threshold)
        detections = []
        if len(idxs) > 0:
            for i in np.array(idxs).flatten():
                bx, by, bw, bh = nms_boxes[i]
                area_ratio = round((bw * bh) / max(1.0, float(w0 * h0)), 4)
                # Filter out tiny noise (<1%) while ALLOWING close-up boxes up to 96% of frame
                if area_ratio < 0.01 or area_ratio > 0.96:
                    continue

                cid = nms_cids[i]
                if self.model_mode == "OIV7_BOX":
                    en_label = self.oiv7_names.get(cid, "Box")
                    vi_label, ascii_label = ("Hộp hàng", "Hop hang")
                else:
                    en_label = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"class_{cid}"
                    vi_label, ascii_label = COCO_VI.get(en_label, (en_label.title(), en_label.title()))

                cx_px = int(bx + bw / 2)
                cy_px = int(by + bh / 2)
                dx_norm = round((cx_px - (w0 / 2.0)) / max(1.0, (w0 / 2.0)), 3)
                if abs(dx_norm) <= 0.14:
                    alignment = "CENTERED"
                    guidance_vi = "Thẳng tâm — sẵn sàng gắp"
                elif dx_norm < -0.14:
                    alignment = "LEFT"
                    guidance_vi = "Hộp lệch trái — xoay nhẹ sang trái"
                else:
                    alignment = "RIGHT"
                    guidance_vi = "Hộp lệch phải — xoay nhẹ sang phải"

                detections.append({
                    "class_id": cid,
                    "label": en_label,
                    "label_vi": vi_label,
                    "label_ascii": ascii_label,
                    "is_box": (cid in OIV7_PRIMARY_BOX_IDS) if self.model_mode == "OIV7_BOX" else (en_label == "suitcase"),
                    "confidence": round(nms_scores[i], 3),
                    "bbox": [bx, by, bx + bw, by + bh],
                    "center": [cx_px, cy_px],
                    "dx_norm": dx_norm,
                    "area_ratio": area_ratio,
                    "alignment": alignment,
                    "guidance_vi": guidance_vi,
                })

        # Prioritize primary box classes, then highest confidence
        detections.sort(key=lambda d: (1 if d.get("is_box") else 0, d["confidence"]), reverse=True)
        return detections

    def _detect_ultralytics(self, frame_bgr, conf_thresh):
        results = self.ultra_model.predict(
            source=frame_bgr,
            conf=conf_thresh,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            verbose=False
        )
        detections = []
        if results and len(results) > 0:
            r = results[0]
            names = r.names or {}
            if r.boxes is not None:
                for b in r.boxes:
                    cid = int(b.cls[0].item())
                    conf = float(b.conf[0].item())
                    x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                    en_label = names.get(cid, COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"class_{cid}")
                    vi_label, ascii_label = COCO_VI.get(en_label, (en_label.title(), en_label.title()))
                    detections.append({
                        "class_id": cid,
                        "label": en_label,
                        "label_vi": vi_label,
                        "label_ascii": ascii_label,
                        "confidence": round(conf, 3),
                        "bbox": [x1, y1, x2, y2]
                    })
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def _detect_closeup_fallback(self, frame_bgr):
        """
        Close-range box fallback (<22 cm) when the box fills the camera view so YOLO loses whole-object context.
        Uses ultrasonic sensor distance + central foreground region / recent target memory.
        """
        h0, w0 = frame_bgr.shape[:2]
        dist_cm = None
        try:
            from robot.localizer import safety_monitor
            dist_cm = safety_monitor.get_status().get("distance_cm")
        except Exception:
            dist_cm = None

        is_very_close = (dist_cm is not None and 2.0 <= float(dist_cm) <= 22.0)
        recently_seen = (self.last_valid_target is not None and (time.time() - self.last_valid_time) <= 2.5)

        if not is_very_close and not recently_seen:
            return []

        # Estimate tight close-up box X-span using upper-middle band (y=10%..68%) to ignore floor glare
        bbox = None
        try:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            y_top = int(h0 * 0.10)
            y_bot = int(h0 * 0.68)
            band = cv2.GaussianBlur(gray[y_top:y_bot, :], (7, 7), 0)
            _, th = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=2)
            cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_area = 0
            band_area = max(1.0, float(w0 * (y_bot - y_top)))
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                area = cv2.contourArea(c)
                if bw > w0 * 0.85 or bw < w0 * 0.12 or area < (band_area * 0.08):
                    continue
                if area > best_area:
                    best_area = area
                    bbox = [x, int(h0 * 0.08), x + bw, int(h0 * 0.92)]
        except Exception:
            bbox = None

        if bbox is None:
            if self.last_valid_target is not None:
                bbox = list(self.last_valid_target["bbox"])
            else:
                bbox = [int(w0 * 0.25), int(h0 * 0.15), int(w0 * 0.75), int(h0 * 0.90)]

        x1, y1, x2, y2 = bbox
        cx_px = int((x1 + x2) / 2)
        cy_px = int((y1 + y2) / 2)
        dx_norm = round((cx_px - (w0 / 2.0)) / max(1.0, (w0 / 2.0)), 3)
        area_ratio = round(((x2 - x1) * (y2 - y1)) / max(1.0, float(w0 * h0)), 4)

        if is_very_close:
            guidance = "Hộp ở rất gần — sẵn sàng kẹp"
            alignment = "CENTERED" if abs(dx_norm) <= 0.20 else ("LEFT" if dx_norm < 0 else "RIGHT")
        else:
            alignment = "CENTERED" if abs(dx_norm) <= 0.16 else ("LEFT" if dx_norm < 0 else "RIGHT")
            guidance = "Thẳng tâm — sẵn sàng gắp" if alignment == "CENTERED" else (
                "Hộp lệch trái — xoay nhẹ sang trái" if alignment == "LEFT" else "Hộp lệch phải — xoay nhẹ sang phải"
            )

        return [{
            "class_id": 62,
            "label": "closeup_box",
            "label_vi": "Hộp hàng (cận cảnh)",
            "label_ascii": "Hop gan",
            "is_box": True,
            "is_closeup": True,
            "confidence": 0.90 if is_very_close else 0.50,
            "bbox": bbox,
            "center": [cx_px, cy_px],
            "dx_norm": dx_norm,
            "area_ratio": area_ratio,
            "alignment": alignment,
            "guidance_vi": guidance,
        }]

    def detect(self, frame_bgr, conf_threshold=None):
        """Runs YOLOv8 detection on a BGR numpy frame with close-range fallback."""
        if frame_bgr is None or not HAS_CV2:
            return []
        if not self.ensure_loaded():
            return []

        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        t0 = time.perf_counter()
        with self.lock:
            if self.cv_net is not None:
                dets = self._detect_onnx(frame_bgr, conf)
            elif self.ultra_model is not None:
                dets = self._detect_ultralytics(frame_bgr, conf)
            else:
                dets = []

            if dets:
                self.last_valid_target = dict(dets[0])
                self.last_valid_time = time.time()
            else:
                dets = self._detect_closeup_fallback(frame_bgr)

            self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.last_detections = dets
            self.last_grasp_target = dets[0] if dets else None
            self.last_scan_time = time.time()
            return list(dets)

    def draw_detections(self, frame_bgr, detections):
        """Draws clean bounding boxes and grasp center target marker onto a copy of frame_bgr."""
        if not HAS_CV2 or frame_bgr is None:
            return frame_bgr
        out = frame_bgr.copy()
        h, w = out.shape[:2]

        # Subtle center alignment line for gripper targeting
        if detections:
            cv2.line(out, (w // 2, 0), (w // 2, h), (203, 213, 225), 1, cv2.LINE_AA)

        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            is_primary = (idx == 0)
            color = (105, 150, 5) if is_primary else BOX_PALETTE[det.get("class_id", 0) % len(BOX_PALETTE)]
            pct = int(round(det["confidence"] * 100))
            lbl = det.get("label_ascii") or det.get("label", "Hop")
            text = f"{lbl} {pct}%"

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            if is_primary and "center" in det:
                cx, cy = det["center"]
                cv2.circle(out, (cx, cy), 5, color, -1)
                cv2.circle(out, (cx, cy), 10, color, 1, cv2.LINE_AA)

            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 8, y1)
            cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
            cv2.putText(out, text, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        return out

    def summarize_vietnamese(self, detections):
        """Returns a concise plain-Vietnamese summary string of detected boxes."""
        if not detections:
            return "Chưa thấy hộp hàng nào trước camera."
        top = detections[0]
        guidance = top.get("guidance_vi", "")
        counts = {}
        for d in detections:
            k = d["label_vi"]
            counts[k] = counts.get(k, 0) + 1
        parts = [f"{cnt} {name.lower()}" for name, cnt in counts.items()]
        summary = f"Đang thấy {', '.join(parts)}."
        if guidance:
            summary += f" {guidance}."
        return summary

    def get_status(self):
        return {
            "ready": self.cv_net is not None or self.ultra_model is not None,
            "backend": self.backend,
            "model_mode": self.model_mode,
            "model_path": self.model_path,
            "conf_threshold": self.conf_threshold,
            "input_size": self.input_size,
            "last_inference_ms": self.last_inference_ms,
            "last_count": len(self.last_detections),
            "detections": list(self.last_detections),
            "grasp_target": self.last_grasp_target,
            "init_error": self.init_error,
        }


yolo_detector = YoloV8Detector(conf_threshold=0.12, iou_threshold=0.45, input_size=320, box_only=True)
