# Model Index

This is a sanitized public summary of models trained or tested for the
FishingROV prototype. It intentionally excludes private paths, device commands,
credentials, and large artifact locations.

This page lists what was tried, not how well it scored. Exact scores are withdrawn from
public material while results are rechecked; FishingROV's current summary (a detection score of
about half on held-out test images, empty seabed included) is on
[fishingrov.com](https://fishingrov.com).

> **Lesson on data leakage.** Early runs scored much higher using a *random frame split* of
> continuous survey video. Neighbouring video frames are near-identical, so that split leaks training
> content into validation and inflates the score. All later evaluation uses **station-disjoint**
> splits (training and test never share a survey location), and counts empty seabed at its natural
> share. We prefer the honest, harder number over a flattering one built on a flawed split.

## Training Runs (earlier models)

| Model | Role | Input / Dataset Style | Status |
| --- | --- | --- | --- |
| YOLOv5s 640 | Edge baseline | 640px letterboxed public-data derivative | Trained |
| YOLOv5s mosaic 640 | Edge mosaic detector | 640px mosaic tiles (clean, centred crops; scores on these are best-case, not comparable to full frames) | Trained |
| YOLOv5s mosaic 640, 4-class | Edge taxonomic/condition detector | 640px mosaic-tile derivative with dead/recessed/queen/king labels | Trained and exported; king class remains weak |
| YOLOv5s rectangular scout | Fast first-stage detector | 512x288 scout dataset | Trained and converted to RKNN |
| YOLO26x left/right 1280 | High-capacity teacher | 1280px left/right split panels | Full training run |
| YOLO26x left/right 1280, augmented | High-capacity teacher | 1280px left/right split panels + augmentation | Full training run; augmentation helped |

Since then the project has moved to a **D-FINE detector + SwinV2 classifier** cascade, with a
YOLOv5s scout + MobileNetV2 classifier pair for edge boards. In all, 100+ training runs across 7
model families (YOLO, D-FINE, RF-DETR, Cascade R-CNN, SwinV2, MobileNetV2 and vision-language
models). These newer models will be released as safetensors and ONNX once the data terms are clear
and the models are validated.

## Edge Deployment Status

| Model Family | Target | Status | Notes |
| --- | --- | --- | --- |
| 512x288 scout RKNN | Luckfox Aura / RV1126B | Working prototype | Stable enough for current first-stage scout testing. |
| 640x640 mosaic RKNN | Luckfox Aura / RV1126B | Working but slow for the intended use | Useful validation path, but no longer the preferred next architecture. |
| Legacy 640 RKNN candidates | Luckfox Aura / RV1126B | Mixed results | Some converted models loaded but produced no useful detections; invalid exports were discarded. |

## Current Direction

- Server / GPU path: D-FINE detector proposes, SwinV2 classifier decides king, queen, dead or not a
  scallop.
- Edge path: YOLOv5s scout detector followed by a MobileNetV2 classifier, as INT8 on Rockchip boards.
  The planned vehicle computer is an Orange Pi with an RK3588, the only candidate chip that can handle
  a side-by-side 4K stereo stream. Speed and accuracy need tuning on the real rig.

## Artifact Policy

Model weights and derivative datasets are not stored in this Git repository.
Public-data-derived artifacts are hosted on Hugging Face with CC BY 4.0
attribution to the Zenodo source dataset. FishingROV only uses outside footage
shared under CC0 or CC BY 4.0. Ultralytics YOLO-trained weights are AGPL-3.0.
