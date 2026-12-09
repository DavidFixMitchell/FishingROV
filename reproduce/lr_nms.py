"""NMS helpers for detections merged from overlapping left/right crops."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple


Box = Tuple[int, int, int, int]
DetectionPart = Tuple[str, Box, bool]


def _box_area(box: Box) -> int:
    return max(1, box[2] - box[0]) * max(1, box[3] - box[1])


def bbox_iou(first: Box, second: Box) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection <= 0:
        return 0.0
    first_area = _box_area(first)
    second_area = _box_area(second)
    return intersection / float(first_area + second_area - intersection)


def intersection_over_smaller(first: Box, second: Box) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection <= 0:
        return 0.0
    return intersection / float(min(_box_area(first), _box_area(second)))


def nms_xyxy(boxes: Sequence[Box], scores: Sequence[float], iou_thr: float) -> List[int]:
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length")
    order = sorted(range(len(boxes)), key=lambda index: scores[index], reverse=True)
    keep: List[int] = []
    while order:
        current = order.pop(0)
        keep.append(current)
        order = [
            index for index in order if bbox_iou(boxes[current], boxes[index]) < iou_thr
        ]
    return keep


def seam_aware_nms(
    boxes: Sequence[Box],
    scores: Sequence[float],
    sources: Sequence[str],
    seam_flags: Sequence[bool],
    iou_thr: float,
    containment_thr: float = 0.90,
) -> Tuple[List[Box], List[float]]:
    """Merge cross-crop duplicates without applying containment globally.

    A high containment pair is treated as a seam duplicate only when the
    detections came from opposite crops and at least one box touches its crop
    boundary. The larger box is kept because the smaller one is usually the
    clipped view. Original source boxes remain attached to merged detections so
    a later same-crop detection cannot inherit the wrong containment match.
    """
    merged = seam_aware_nms_records(
        boxes,
        scores,
        sources,
        seam_flags,
        [None] * len(boxes),
        iou_thr,
        containment_thr,
    )
    return [box for box, _score, _payload in merged], [score for _box, score, _payload in merged]


def seam_aware_nms_records(
    boxes: Sequence[Box],
    scores: Sequence[float],
    sources: Sequence[str],
    seam_flags: Sequence[bool],
    payloads: Sequence[Any],
    iou_thr: float,
    containment_thr: float = 0.90,
) -> List[Tuple[Box, float, Any]]:
    if not (len(boxes) == len(scores) == len(sources) == len(seam_flags) == len(payloads)):
        raise ValueError("detection fields must have the same length")

    kept: List[Tuple[Box, float, Tuple[DetectionPart, ...], Any]] = []
    order = sorted(range(len(boxes)), key=lambda index: scores[index], reverse=True)
    for candidate_index in order:
        candidate_box = boxes[candidate_index]
        candidate_score = float(scores[candidate_index])
        candidate_source = sources[candidate_index]
        candidate_seam = bool(seam_flags[candidate_index])
        suppressed = False

        candidate_payload = payloads[candidate_index]
        suppressed = False

        for kept_index, (kept_box, kept_score, kept_parts, kept_payload) in enumerate(kept):
            cross_crop_containment = any(
                part_source != candidate_source
                and (part_seam or candidate_seam)
                and intersection_over_smaller(part_box, candidate_box) >= containment_thr
                for part_source, part_box, part_seam in kept_parts
            )
            if (
                cross_crop_containment
            ):
                larger_box = (
                    candidate_box
                    if _box_area(candidate_box) > _box_area(kept_box)
                    else kept_box
                )
                kept[kept_index] = (
                    larger_box,
                    max(kept_score, candidate_score),
                    kept_parts + ((candidate_source, candidate_box, candidate_seam),),
                    candidate_payload if _box_area(candidate_box) > _box_area(kept_box) else kept_payload,
                )
                suppressed = True
                break

            if bbox_iou(kept_box, candidate_box) >= iou_thr:
                suppressed = True
                break

        if not suppressed:
            kept.append(
                (
                    candidate_box,
                    candidate_score,
                    ((candidate_source, candidate_box, candidate_seam),),
                    candidate_payload,
                )
            )

    kept.sort(key=lambda item: item[1], reverse=True)
    return [(item[0], item[1], item[3]) for item in kept]
