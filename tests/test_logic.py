import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from logic import is_violation, match_compliance


def det(label, box, conf=0.9):
    return {"label": label, "confidence": conf, "box": box, "violation": is_violation(label)}


def test_violation_labels():
    assert is_violation("NO-Hardhat")
    assert is_violation("NO-Safety Vest")
    assert is_violation("NO-Mask")
    assert not is_violation("Hardhat")
    assert not is_violation("Safety Vest")
    assert not is_violation("Person")


def test_compliant_worker():
    dets = [
        det("Person", [0, 0, 200, 500]),
        det("Hardhat", [60, 10, 140, 80]),
        det("Safety Vest", [40, 150, 160, 320]),
    ]
    result = match_compliance(dets)
    assert result["workers_detected"] == 1
    assert result["compliant_workers"] == 1
    assert result["workers_with_violations"] == 0
    assert result["workers"][0]["helmet"] == "worn"
    assert result["workers"][0]["vest"] == "worn"


def test_worker_missing_helmet():
    dets = [
        det("Person", [0, 0, 200, 500]),
        det("NO-Hardhat", [60, 10, 140, 80]),
        det("Safety Vest", [40, 150, 160, 320]),
    ]
    result = match_compliance(dets)
    assert result["workers_with_violations"] == 1
    assert result["compliant_workers"] == 0
    assert result["workers"][0]["compliant"] is False


def test_missing_beats_worn_when_both_detected():
    dets = [
        det("Person", [0, 0, 200, 500]),
        det("Hardhat", [60, 10, 140, 80]),
        det("NO-Hardhat", [65, 15, 135, 75]),
    ]
    result = match_compliance(dets)
    assert result["workers"][0]["helmet"] == "missing"
    assert result["workers_with_violations"] == 1


def test_two_workers_matched_separately():
    dets = [
        det("Person", [0, 0, 200, 500]),
        det("Person", [400, 0, 600, 500]),
        det("Hardhat", [60, 10, 140, 80]),
        det("NO-Safety Vest", [440, 150, 560, 320]),
    ]
    result = match_compliance(dets)
    assert result["workers_detected"] == 2
    assert result["compliant_workers"] == 1
    assert result["workers_with_violations"] == 1


def test_no_person_no_crash():
    result = match_compliance([det("NO-Hardhat", [0, 0, 50, 50])])
    assert result["workers_detected"] == 0
    assert result["total_violation_detections"] == 1


def test_empty_detections():
    result = match_compliance([])
    assert result["workers_detected"] == 0
    assert result["compliant_workers"] == 0
    assert result["workers"] == []


def test_unknown_worker_not_counted_compliant():
    result = match_compliance([det("Person", [0, 0, 200, 500])])
    assert result["workers"][0]["compliant"] is None
    assert result["compliant_workers"] == 0
