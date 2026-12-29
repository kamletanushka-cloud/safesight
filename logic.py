"""Pure PPE logic: violation flags and per-person compliance matching.

Kept dependency-free so it is unit-testable without the model.
"""

CLASSES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
    "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle",
]

VIOLATIONS = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}
HELMET_OK = {"Hardhat"}
HELMET_BAD = {"NO-Hardhat"}
VEST_OK = {"Safety Vest"}
VEST_BAD = {"NO-Safety Vest"}


def is_violation(label):
    return label in VIOLATIONS


def _center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _contains(person_box, point, margin=0.15):
    """Point inside person box expanded by margin fraction of its size."""
    w = person_box[2] - person_box[0]
    h = person_box[3] - person_box[1]
    return (
        person_box[0] - margin * w <= point[0] <= person_box[2] + margin * w
        and person_box[1] - margin * h <= point[1] <= person_box[3] + margin * h
    )


def _overlap_ratio(a, b):
    """Intersection area over the smaller box area."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def match_compliance(detections):
    """Match helmet/vest detections to Person boxes.

    A PPE item belongs to a person when its center falls inside the
    (slightly expanded) person box, or when it overlaps the person box
    substantially. Each item is assigned to its best-matching person only.

    Returns summary dict with per-worker status.
    """
    persons = [d for d in detections if d["label"] == "Person"]
    items = [d for d in detections if d["label"] in HELMET_OK | HELMET_BAD | VEST_OK | VEST_BAD]

    workers = []
    for i, p in enumerate(persons):
        workers.append({
            "worker": i + 1,
            "box": p["box"],
            "helmet": "unknown",
            "vest": "unknown",
            "compliant": None,
        })

    for item in items:
        best_idx, best_score = None, 0.0
        for i, p in enumerate(persons):
            score = _overlap_ratio(p["box"], item["box"])
            if _contains(p["box"], _center(item["box"])):
                score = max(score, 0.5)
            if score > best_score:
                best_idx, best_score = i, score
        if best_idx is None or best_score <= 0:
            continue
        w = workers[best_idx]
        if item["label"] in HELMET_OK:
            if w["helmet"] != "missing":
                w["helmet"] = "worn"
        elif item["label"] in HELMET_BAD:
            w["helmet"] = "missing"
        elif item["label"] in VEST_OK:
            if w["vest"] != "missing":
                w["vest"] = "worn"
        elif item["label"] in VEST_BAD:
            w["vest"] = "missing"

    compliant = 0
    violations = 0
    for w in workers:
        if w["helmet"] == "missing" or w["vest"] == "missing":
            w["compliant"] = False
            violations += 1
        elif w["helmet"] == "worn" or w["vest"] == "worn":
            w["compliant"] = True
            compliant += 1
        else:
            w["compliant"] = None

    total_violations = sum(1 for d in detections if is_violation(d["label"]))
    return {
        "workers_detected": len(persons),
        "compliant_workers": compliant,
        "workers_with_violations": violations,
        "total_violation_detections": total_violations,
        "workers": workers,
    }
