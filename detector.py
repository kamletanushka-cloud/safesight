"""ONNX Runtime inference for the fine-tuned YOLOv8n SafeSight model.

Lightweight serving path: no PyTorch needed in production.
Preprocessing (letterbox), decoding and NMS are implemented explicitly.
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

from logic import CLASSES, is_violation

MODEL_PATH = os.environ.get("SAFESIGHT_MODEL", "models/safesight.onnx")
INPUT_SIZE = 640


class Detector:
    def __init__(self, model_path=MODEL_PATH):
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _preprocess(self, img_bgr):
        h, w = img_bgr.shape[:2]
        scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return blob[None], scale, pad_x, pad_y

    def detect(self, img_bgr, conf_threshold=0.4, iou_threshold=0.45):
        """img_bgr: numpy HxWx3 uint8 (OpenCV order). Returns detection dicts."""
        h, w = img_bgr.shape[:2]
        blob, scale, pad_x, pad_y = self._preprocess(img_bgr)
        output = self.session.run(None, {self.input_name: blob})[0]
        # YOLOv8 export shape: (1, 4 + num_classes, num_anchors)
        preds = np.squeeze(output, axis=0).T  # (anchors, 4 + classes)

        boxes, scores, class_ids = [], [], []
        for row in preds:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            if score < conf_threshold:
                continue
            cx, cy, bw, bh = row[:4]
            x1 = (cx - bw / 2 - pad_x) / scale
            y1 = (cy - bh / 2 - pad_y) / scale
            x2 = (cx + bw / 2 - pad_x) / scale
            y2 = (cy + bh / 2 - pad_y) / scale
            boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
            scores.append(score)
            class_ids.append(class_id)

        detections = []
        if boxes:
            # Per-class NMS so a Hardhat box never suppresses a Person box.
            keep = []
            for cid in set(class_ids):
                idxs = [i for i, c in enumerate(class_ids) if c == cid]
                sub_boxes = [boxes[i] for i in idxs]
                sub_scores = [scores[i] for i in idxs]
                chosen = cv2.dnn.NMSBoxes(
                    sub_boxes, sub_scores, conf_threshold, iou_threshold
                )
                if len(chosen):
                    keep.extend(idxs[int(j)] for j in np.array(chosen).flatten())
            for i in sorted(keep, key=lambda j: -scores[j]):
                x, y, bw, bh = boxes[i]
                label = CLASSES[class_ids[i]] if class_ids[i] < len(CLASSES) else str(class_ids[i])
                detections.append({
                    "label": label,
                    "confidence": round(scores[i], 3),
                    "box": [
                        int(max(0, min(w, round(x)))),
                        int(max(0, min(h, round(y)))),
                        int(max(0, min(w, round(x + bw)))),
                        int(max(0, min(h, round(y + bh)))),
                    ],
                    "violation": is_violation(label),
                })
        return detections
