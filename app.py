import io
import os
import time
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from ultralytics import YOLO

app = Flask(__name__, static_folder="static")
model = YOLO("models/safesight.pt")

VIOLATIONS = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}


@app.route("/")
def home():
    return send_from_directory("static", "index.html")


@app.route("/evaluation")
def evaluation():
    return send_from_directory("static", "evaluation.html")


@app.route("/how-it-works")
def how_it_works():
    return send_from_directory("static", "how-it-works.html")


@app.route("/api/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "no image uploaded"}), 400
    conf = float(request.form.get("conf", 0.4))
    img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    start = time.time()
    results = model.predict(img, conf=conf, verbose=False)[0]
    ms = round((time.time() - start) * 1000)
    detections = []
    for box in results.boxes:
        cls = results.names[int(box.cls)]
        x1, y1, x2, y2 = [round(float(v)) for v in box.xyxy[0]]
        detections.append({
            "label": cls,
            "confidence": round(float(box.conf), 3),
            "box": [x1, y1, x2, y2],
            "violation": cls in VIOLATIONS,
        })
    violations = [d for d in detections if d["violation"]]
    return jsonify({
        "detections": detections,
        "violations": len(violations),
        "safe": len(violations) == 0,
        "inference_ms": ms,
        "width": img.width,
        "height": img.height,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    app.run(host="0.0.0.0", port=port, debug=True)