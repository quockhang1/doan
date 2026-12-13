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
DEFAULT_ONNX_PATH = os.path.join(MODELS_DIR, "yolov8n.onnx")
DEFAULT_PT_PATH = os.path.join(MODELS_DIR, "yolov8n.pt")
ROOT_PT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "yolov8n.pt")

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

    def __init__(self, conf_threshold=0.35, iou_threshold=0.45, input_size=320):
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = int(input_size)
        self.lock = threading.Lock()

        self.backend = "UNINITIALIZED"
        self.model_path = None
        self.init_error = None
        self.cv_net = None
        self.ultra_model = None

        self.last_detections = []
        self.last_inference_ms = 0.0
        self.last_scan_time = 0.0

    def ensure_loaded(self) -> bool:
        """Lazy-loads YOLOv8 model on first scan to keep server startup instant."""
        with self.lock:
            if self.cv_net is not None or self.ultra_model is not None:
                return True

            # 1. Prefer OpenCV DNN ONNX (zero PyTorch needed — ideal for Raspberry Pi 4B)
            if HAS_CV2 and os.path.exists(DEFAULT_ONNX_PATH):
                try:
                    net = cv2.dnn.readNetFromONNX(DEFAULT_ONNX_PATH)
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self.cv_net = net
                    self.backend = "YOLOv8n-ONNX (OpenCV)"
                    self.model_path = DEFAULT_ONNX_PATH
                    self.init_error = None
                    print(f"[YOLO] Loaded OpenCV ONNX model: {DEFAULT_ONNX_PATH}")
                    return True
                except Exception as e:
                    self.init_error = f"ONNX load error: {e}"
                    print(f"[YOLO] OpenCV ONNX load failed: {e}")

            # 2. Fallback to Ultralytics PyTorch YOLOv8n
            if HAS_ULTRALYTICS and UltralyticsYOLO is not None:
                try:
                    pt_path = DEFAULT_PT_PATH if os.path.exists(DEFAULT_PT_PATH) else (
                        ROOT_PT_PATH if os.path.exists(ROOT_PT_PATH) else "yolov8n.pt"
                    )
                    self.ultra_model = UltralyticsYOLO(pt_path)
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
                self.init_error = "Chưa có file robot/models/yolov8n.onnx hoặc thư viện ultralytics."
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

        # YOLOv8 ONNX output shape: (1, 84, N) -> transpose to (N, 84)
        preds = np.squeeze(outputs)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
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
                cid = nms_cids[i]
                en_label = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"class_{cid}"
                vi_label, ascii_label = COCO_VI.get(en_label, (en_label.title(), en_label.title()))
                detections.append({
                    "class_id": cid,
                    "label": en_label,
                    "label_vi": vi_label,
                    "label_ascii": ascii_label,
                    "confidence": round(nms_scores[i], 3),
                    "bbox": [bx, by, bx + bw, by + bh]
                })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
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

    def detect(self, frame_bgr, conf_threshold=None):
        """Runs YOLOv8 detection on a BGR numpy frame and returns detection list."""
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
            self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.last_detections = dets
            self.last_scan_time = time.time()
            return list(dets)

    def draw_detections(self, frame_bgr, detections):
        """Draws clean bounding boxes and ASCII Vietnamese+English labels onto a copy of frame_bgr."""
        if not HAS_CV2 or frame_bgr is None:
            return frame_bgr
        out = frame_bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cid = det.get("class_id", 0)
            color = BOX_PALETTE[cid % len(BOX_PALETTE)]
            pct = int(round(det["confidence"] * 100))
            lbl = det.get("label_ascii") or det.get("label", "obj")
            text = f"{lbl} {pct}%"

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 8, y1)
            cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
            cv2.putText(out, text, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        return out

    def summarize_vietnamese(self, detections):
        """Returns a concise Vietnamese summary string of detected objects."""
        if not detections:
            return "Không phát hiện vật thể nào trong khung hình."
        counts = {}
        best_conf = {}
        for d in detections:
            k = d["label_vi"]
            counts[k] = counts.get(k, 0) + 1
            best_conf[k] = max(best_conf.get(k, 0.0), d["confidence"])
        parts = [f"• {name}: {cnt} (độ tin cậy {int(round(best_conf[name]*100))}%)" for name, cnt in counts.items()]
        return f"Phát hiện {len(detections)} vật thể ({self.backend}, {self.last_inference_ms}ms):\n" + "\n".join(parts)

    def get_status(self):
        return {
            "ready": self.cv_net is not None or self.ultra_model is not None,
            "backend": self.backend,
            "model_path": self.model_path,
            "conf_threshold": self.conf_threshold,
            "input_size": self.input_size,
            "last_inference_ms": self.last_inference_ms,
            "last_count": len(self.last_detections),
            "detections": list(self.last_detections),
            "init_error": self.init_error,
        }


yolo_detector = YoloV8Detector(conf_threshold=0.35, iou_threshold=0.45, input_size=320)
