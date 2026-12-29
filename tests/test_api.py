import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app as app_module
from PIL import Image


class FakeDetector:
    def detect(self, img_bgr, conf_threshold=0.4):
        return [
            {"label": "Person", "confidence": 0.9, "box": [0, 0, 100, 300], "violation": False},
            {"label": "NO-Hardhat", "confidence": 0.88, "box": [30, 5, 70, 45], "violation": True},
        ]


def make_client(monkeypatch):
    monkeypatch.setattr(app_module, "_detector", FakeDetector())
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (120, 320), "white").save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_health(monkeypatch):
    client = make_client(monkeypatch)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


def test_pages_load(monkeypatch):
    client = make_client(monkeypatch)
    for path in ["/", "/evaluation", "/how-it-works"]:
        res = client.get(path)
        assert res.status_code == 200
        assert b"SafeSight" in res.data or b"Safe" in res.data


def test_detect_requires_image(monkeypatch):
    client = make_client(monkeypatch)
    res = client.post("/api/detect", data={})
    assert res.status_code == 400


def test_detect_rejects_bad_conf(monkeypatch):
    client = make_client(monkeypatch)
    res = client.post(
        "/api/detect",
        data={"image": (png_bytes(), "x.png"), "conf": "5"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_detect_rejects_non_image(monkeypatch):
    client = make_client(monkeypatch)
    res = client.post(
        "/api/detect",
        data={"image": (io.BytesIO(b"not an image"), "x.png")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_detect_returns_compliance(monkeypatch):
    client = make_client(monkeypatch)
    res = client.post(
        "/api/detect",
        data={"image": (png_bytes(), "x.png"), "conf": "0.4"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["violations"] == 1
    assert data["safe"] is False
    assert data["compliance"]["workers_detected"] == 1
    assert data["compliance"]["workers_with_violations"] == 1


def test_video_requires_file(monkeypatch):
    client = make_client(monkeypatch)
    res = client.post("/api/detect-video", data={})
    assert res.status_code == 400


def test_video_rejects_garbage(monkeypatch):
    client = make_client(monkeypatch)
    res = client.post(
        "/api/detect-video",
        data={"video": (io.BytesIO(b"garbage"), "x.mp4")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
