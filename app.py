import base64
import io
import os
import tempfile
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from logic import match_compliance

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024

_detector = None


def get_detector():
    global _detector
    if _detector is None:
        from detector import Detector
        _detector = Detector()
    return _detector


def _parse_conf():
    try:
        conf = float(request.form.get("conf", 0.4))
    except (TypeError, ValueError):
        return None
    if not 0.05 <= conf <= 0.95:
        return None
    return conf


def _summarize(detections, ms, width, height):
    violations = [d for d in detections if d["violation"]]
    return {
        "detections": detections,
        "violations": len(violations),
        "safe": len(violations) == 0,
        "inference_ms": ms,
        "width": width,
        "height": height,
        "compliance": match_compliance(detections),
    }


@app.route("/")
def home():
    return send_from_directory("static", "index.html")


@app.route("/evaluation")
def evaluation():
    return send_from_directory("static", "evaluation.html")


@app.route("/how-it-works")
def how_it_works():
    return send_from_directory("static", "how-it-works.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "yolov8n-ppe-onnx"})


@app.route("/api/detect", methods=["POST"])
def detect():
    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "no image uploaded"}), 400
    conf = _parse_conf()
    if conf is None:
        return jsonify({"error": "conf must be between 0.05 and 0.95"}), 400
    try:
        img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    except Exception:
        return jsonify({"error": "could not read image file"}), 400
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    start = time.time()
    detections = get_detector().detect(img_bgr, conf_threshold=conf)
    ms = round((time.time() - start) * 1000)
    return jsonify(_summarize(detections, ms, img.width, img.height))


@app.route("/api/detect-video", methods=["POST"])
def detect_video():
    if "video" not in request.files or request.files["video"].filename == "":
        return jsonify({"error": "no video uploaded"}), 400
    conf = _parse_conf()
    if conf is None:
        return jsonify({"error": "conf must be between 0.05 and 0.95"}), 400
    suffix = os.path.splitext(request.files["video"].filename)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        request.files["video"].save(tmp.name)
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            return jsonify({"error": "could not read video file"}), 400
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if fps else 0
        if duration > 120:
            cap.release()
            return jsonify({"error": "video longer than 120 seconds"}), 400
        max_samples = 40
        step = max(1, total_frames // max_samples) if total_frames else 15
        timeline = []
        frame_idx = 0
        detector = get_detector()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0 and len(timeline) < max_samples:
                detections = detector.detect(frame, conf_threshold=conf)
                violations = [d for d in detections if d["violation"]]
                labels = {}
                for d in detections:
                    labels[d["label"]] = labels.get(d["label"], 0) + 1
                thumb = None
                if violations:
                    small = cv2.resize(frame, (320, max(1, int(320 * frame.shape[0] / frame.shape[1]))))
                    ok_enc, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok_enc:
                        thumb = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
                timeline.append({
                    "time_s": round(frame_idx / fps, 2),
                    "detections": len(detections),
                    "violations": len(violations),
                    "labels": labels,
                    "compliance": match_compliance(detections),
                    "thumbnail": thumb,
                })
            frame_idx += 1
        cap.release()
        return jsonify({
            "duration_s": round(duration, 2),
            "fps": round(fps, 2),
            "frames_sampled": len(timeline),
            "frames_with_violations": sum(1 for t in timeline if t["violations"] > 0),
            "max_violations_in_frame": max((t["violations"] for t in timeline), default=0),
            "timeline": timeline,
        })
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
