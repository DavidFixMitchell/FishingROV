"""Scoring used for FishingROV's still-image Test result (frozen v1.0 benchmark, IoU 0.30).

Same rules as the October 2026 replay:
- ground truth = reviewed labels with detector_eligible true and detector_class "scallop";
  "recessed" counts as king; maybe_scallop boxes count as scallops to find (object F1) but
  have no class of their own (class F1 covers king, queen and dead only);
- predictions are matched greedily in descending score order, each to the unused
  ground-truth box with the highest IoU, and count as found at IoU >= 0.30;
- object F1 ignores class; class F1 needs the matched box to have the same class;
- every Test frame is scored, including the ~91% with no scallop in them.

Code: MIT.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

OBJECT_CLASSES = ("king", "queen", "dead", "maybe_scallop")
TARGET_CLASSES = ("king", "queen", "dead")
EXPECTED_V1_SUPPORT = {"king": 105, "queen": 289, "dead": 200, "maybe_scallop": 287}


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    if inter <= 0:
        return 0.0
    area_a = max(1.0, a[2] - a[0]) * max(1.0, a[3] - a[1])
    area_b = max(1.0, b[2] - b[0]) * max(1.0, b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def load_ground_truth(master_path: Path, split: str = "test") -> Dict[str, Dict[str, Any]]:
    """source_key -> {asset_id, gt_boxes, gt_classes}, for every frame of the split."""
    master = json.loads(Path(master_path).read_text(encoding="utf-8"))
    by_asset: Dict[str, List[Dict[str, Any]]] = {}
    for label in master["labels"]:
        by_asset.setdefault(str(label["asset_id"]), []).append(label)
    frames: Dict[str, Dict[str, Any]] = {}
    for asset in master["assets"]:
        if asset.get("split") != split:
            continue
        boxes, classes = [], []
        for label in by_asset.get(str(asset["asset_id"]), []):
            if label.get("detector_eligible") is not True or label.get("detector_class") != "scallop":
                continue
            name = str(label.get("canonical_class", "")).strip().lower()
            name = "king" if name == "recessed" else name
            if name not in OBJECT_CLASSES:
                continue
            boxes.append([float(v) for v in label["effective_bbox_xyxy"]])
            classes.append(name)
        frames[str(asset["source_key"])] = {"asset_id": str(asset["asset_id"]), "gt_boxes": boxes, "gt_classes": classes}
    return frames


def support(frames: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    counts = {name: 0 for name in OBJECT_CLASSES}
    for frame in frames.values():
        for name in frame["gt_classes"]:
            counts[name] += 1
    return counts


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(frames: Dict[str, Dict[str, Any]], predictions: Dict[str, List[Dict[str, Any]]], iou_match: float = 0.30) -> Dict[str, Any]:
    missing = set(frames) - set(predictions)
    if missing:
        raise RuntimeError(f"{len(missing)} frames have no prediction row (e.g. {sorted(missing)[:2]}); score every frame")
    tp = {n: 0 for n in TARGET_CLASSES}
    predicted = {n: 0 for n in TARGET_CLASSES}
    truth = {n: 0 for n in TARGET_CLASSES}
    obj_tp = obj_pred = obj_gt = 0
    for key, frame in frames.items():
        gt_boxes, gt_classes = frame["gt_boxes"], frame["gt_classes"]
        preds = sorted(predictions[key], key=lambda p: p["score"], reverse=True)
        obj_gt += len(gt_boxes)
        obj_pred += len(preds)
        for name in gt_classes:
            if name in truth:
                truth[name] += 1
        for pred in preds:
            predicted[pred["label"]] += 1
        used: set[int] = set()
        for pred in preds:
            best, best_iou = -1, 0.0
            for index, box in enumerate(gt_boxes):
                if index in used:
                    continue
                overlap = bbox_iou(pred["bbox"], box)
                if overlap > best_iou:
                    best, best_iou = index, overlap
            if best < 0 or best_iou < iou_match:
                continue
            used.add(best)
            obj_tp += 1
            if gt_classes[best] in tp and pred["label"] == gt_classes[best]:
                tp[gt_classes[best]] += 1
    per_class = {}
    for name in TARGET_CLASSES:
        p = tp[name] / predicted[name] if predicted[name] else 0.0
        r = tp[name] / truth[name] if truth[name] else 0.0
        per_class[name] = {"tp": tp[name], "predicted": predicted[name], "ground_truth": truth[name],
                           "precision": p, "recall": r, "f1": _f1(p, r)}
    macro = sum(v["f1"] for v in per_class.values()) / len(TARGET_CLASSES)
    op = obj_tp / obj_pred if obj_pred else 0.0
    orc = obj_tp / obj_gt if obj_gt else 0.0
    return {"frames": len(frames), "iou_match": iou_match, "object_tp": obj_tp, "object_predicted": obj_pred,
            "object_ground_truth": obj_gt, "object_precision": op, "object_recall": orc, "object_f1": _f1(op, orc),
            "kqd_macro_f1": macro, "objective": 0.75 * macro + 0.25 * _f1(op, orc), "per_class": per_class}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
