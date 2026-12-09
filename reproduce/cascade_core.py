"""FishingROV scallop cascade v1: ONNX-only implementation (no torch, no pickle).

Same steps and settings as the frozen PyTorch replay used for FishingROV's still-image
Test result (Oct 2026), re-implemented with numpy, Pillow and onnxruntime:

1. Split a 1920x1080 frame into two 1080x1080 panels (x 0-1080 and 840-1920), resize each
   to 1280x1280 (Pillow bilinear) and run the D-FINE-X detector.
2. Decode the top 300 (query, class) pairs per panel, keep those scoring >= 0.05, map them
   back to the frame and merge the panels with seam-aware NMS (lr_nms.py).
3. Cut a square crop around each proposal (grey 114 padding at the frame edge), resize it
   to 441x441 (antialiased bilinear on float values), centre-crop 384x384, normalise with
   ImageNet statistics and run the SwinV2-B classifier.
4. Combine detector and classifier probabilities with the log-opinion pool and thresholds
   in operating_point.json.

Code: MIT. The detector weights it loads have UNCLEAR licence terms: see LICENSE.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

from lr_nms import seam_aware_nms_records

OBJECT_CLASSES = ("king", "queen", "dead", "maybe_scallop")
TARGET_CLASSES = ("king", "queen", "dead")
CLASSIFIER_CLASSES = ("dead", "king", "not_a_scallop", "queen")
REJECT_CLASS = "not_a_scallop"
PANELS = (("L", 0, 1080), ("R", 840, 1920))
DETECTOR_SIZE = 1280
CANDIDATE_FLOOR = 0.05
NUM_TOP_QUERIES = 300
CLS_SIZE = 384
CLS_RESIZE = int(CLS_SIZE * 1.15)  # 441
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EPSILON = 1.0e-6


def load_policy(path: Path) -> Dict[str, Any]:
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if policy.get("method") != "log_opinion_pool":
        raise RuntimeError(f"Unsupported policy method: {policy.get('method')}")
    if tuple(policy["detector_classes"]) != OBJECT_CLASSES or tuple(policy["classifier_classes"]) != CLASSIFIER_CLASSES:
        raise RuntimeError("operating_point.json class order does not match the released models")
    return policy


def make_session(path: Path, threads: int = 0) -> ort.InferenceSession:
    options = ort.SessionOptions()
    if threads > 0:
        options.intra_op_num_threads = threads
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(str(path), options, providers=providers)


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        image = np.array(opened.convert("RGB"), copy=True)
    if image.shape != (1080, 1920, 3):
        raise RuntimeError(f"Expected a 1920x1080 RGB frame at {path}, got {image.shape}")
    return image


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def detect_panel(session: ort.InferenceSession, panel: np.ndarray) -> List[Tuple[List[float], List[float], float]]:
    """Run D-FINE on one 1080x1080 panel. Returns (box xyxy in panel pixels, 4 class probs, score)."""
    resized = np.asarray(Image.fromarray(panel).resize((DETECTOR_SIZE, DETECTOR_SIZE), Image.Resampling.BILINEAR))
    tensor = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    logits, boxes = session.run(["pred_logits", "pred_boxes"], {"images": tensor})
    scores = _sigmoid(logits[0].astype(np.float32))  # (queries, classes)
    cx, cy, w, h = boxes[0].astype(np.float32).T
    xyxy = np.clip(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1), 0.0, 1.0)
    query_count, class_count = scores.shape
    flat = scores.reshape(-1)
    keep = min(NUM_TOP_QUERIES, flat.size)
    order = np.argsort(-flat, kind="stable")[:keep]
    side = panel.shape[1], panel.shape[0]
    scale = np.array([side[0], side[1], side[0], side[1]], dtype=np.float32)
    out = []
    for flat_index in order:
        score = float(flat[flat_index])
        if score < CANDIDATE_FLOOR:
            break
        query = int(flat_index // class_count)
        out.append(((xyxy[query] * scale).tolist(), scores[query].tolist(), score))
    return out


def _clip_box(box: Sequence[float], width: int, height: int):
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def propose(session: ort.InferenceSession, image: np.ndarray, policy: Dict[str, Any]) -> List[Dict[str, Any]]:
    height, width = image.shape[:2]
    seam = policy["seam_nms"]
    tolerance = int(seam["seam_tolerance_pixels"])
    boxes, scores, sources, seams, payloads = [], [], [], [], []
    for source, x_min, x_max in PANELS:
        for box, probs, score in detect_panel(session, image[0:1080, x_min:x_max]):
            mapped = _clip_box((box[0] + x_min, box[1], box[2] + x_min, box[3]), width, height)
            if mapped is None:
                continue
            boxes.append(mapped)
            scores.append(score)
            sources.append(source)
            seams.append((source == "L" and mapped[2] >= x_max - tolerance) or (source == "R" and mapped[0] <= x_min + tolerance))
            payloads.append({"detector_probs": [float(v) for v in probs], "source": source})
    merged = seam_aware_nms_records(boxes, scores, sources, seams, payloads, float(seam["iou"]), float(seam["containment"]))
    return [
        {"bbox": [int(v) for v in box], "detector_candidate_score": float(score),
         "detector_probs": payload["detector_probs"], "panel_source": payload["source"]}
        for box, score, payload in merged
    ]


def square_crop_with_pad(image: np.ndarray, x1: float, y1: float, x2: float, y2: float, fill: int = 114):
    height, width = image.shape[:2]
    left, top, right, bottom = [int(round(v)) for v in (x1, y1, x2, y2)]
    side = max(1, right - left, bottom - top)
    sx1 = int(round((left + right) / 2.0 - side / 2.0))
    sy1 = int(round((top + bottom) / 2.0 - side / 2.0))
    canvas = np.full((side, side, 3), fill, dtype=np.uint8)
    ix1, iy1, ix2, iy2 = max(0, sx1), max(0, sy1), min(width, sx1 + side), min(height, sy1 + side)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    canvas[iy1 - sy1: iy2 - sy1, ix1 - sx1: ix2 - sx1] = image[iy1:iy2, ix1:ix2]
    return canvas


def classifier_input(crop: np.ndarray) -> np.ndarray:
    """Resize(441) + CenterCrop(384) + Normalize, on float values like torchvision's antialiased resize."""
    rgb = crop.astype(np.float32) / 255.0
    channels = [np.asarray(Image.fromarray(rgb[:, :, c], mode="F").resize((CLS_RESIZE, CLS_RESIZE), Image.Resampling.BILINEAR))
                for c in range(3)]
    resized = np.stack(channels, axis=2)
    offset = int(round((CLS_RESIZE - CLS_SIZE) / 2.0))
    cropped = resized[offset: offset + CLS_SIZE, offset: offset + CLS_SIZE]
    return ((cropped - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def classify(session: ort.InferenceSession, image: np.ndarray, proposals: List[Dict[str, Any]]) -> None:
    input_name = session.get_inputs()[0].name
    for proposal in proposals:
        crop = square_crop_with_pad(image, *proposal["bbox"])
        if crop is None:
            raise RuntimeError(f"Could not crop proposal {proposal['bbox']}")
        logits = session.run(None, {input_name: classifier_input(crop)[None]})[0][0].astype(np.float64)
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        proposal["classifier_probs"] = probs.tolist()


def fuse(detector_probs: Sequence[float], classifier_probs: Sequence[float], policy: Dict[str, Any]) -> np.ndarray:
    det_index = {n: i for i, n in enumerate(OBJECT_CLASSES)}
    cls_index = {n: i for i, n in enumerate(CLASSIFIER_CLASSES)}
    det = np.maximum(np.asarray([detector_probs[det_index[n]] for n in (*TARGET_CLASSES, "maybe_scallop")], np.float64), EPSILON)
    cls = np.maximum(np.asarray([classifier_probs[cls_index[n]] for n in (*TARGET_CLASSES, REJECT_CLASS)], np.float64), EPSILON)
    det /= det.sum()
    cls /= cls.sum()
    biases = np.asarray([policy["biases"][n] for n in (*TARGET_CLASSES, "reject")], np.float64)
    logits = float(policy["detector_power"]) * np.log(det) + float(policy["classifier_power"]) * np.log(cls) + biases
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()


def apply_policy(proposals: Sequence[Dict[str, Any]], policy: Dict[str, Any]) -> List[Dict[str, Any]]:
    accepted = []
    for proposal in proposals:
        fused = fuse(proposal["detector_probs"], proposal["classifier_probs"], policy)
        best = int(fused[:3].argmax())
        score, reject = float(fused[best]), float(fused[3])
        if (max(proposal["detector_probs"]) < float(policy["detector_threshold"])
                or score < float(policy["score_threshold"])
                or score - reject < float(policy["target_minus_reject_margin"])):
            continue
        accepted.append({"bbox": proposal["bbox"], "label": TARGET_CLASSES[best], "score": score,
                         "reject_score": reject, "detector_probs": proposal["detector_probs"],
                         "classifier_probs": proposal["classifier_probs"]})
    accepted.sort(key=lambda item: item["score"], reverse=True)
    return accepted


class Cascade:
    def __init__(self, model_dir: Path, threads: int = 0):
        model_dir = Path(model_dir)
        self.policy = load_policy(model_dir / "operating_point.json")
        self.detector = make_session(model_dir / "dfine_x_1280.onnx", threads)
        self.classifier = make_session(model_dir / "swinv2b_384.onnx", threads)

    def run(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Returns (accepted detections, all proposals with their probabilities)."""
        proposals = propose(self.detector, image, self.policy)
        classify(self.classifier, image, proposals)
        return apply_policy(proposals, self.policy), proposals
