# Project Progress

This page summarizes work completed so far. The numbers below are preliminary
engineering results from the current research prototype, not a finished stock
assessment benchmark.

## Infrastructure Built

- Set up a CUDA training workstation with an RTX 3090 for larger teacher-model
  experiments.
- Built a conversion pipeline from VIAME/DIVE-style scallop annotations into
  YOLO-format datasets.
- Generated multiple dataset layouts for model comparison:
  - 640px letterboxed baseline datasets.
  - 640px tiled/mosaic edge datasets to preserve scallop detail.
  - 1280px left/right panel datasets for higher-capacity teacher models.
  - Augmented 1280px teacher datasets using flips and scale changes.
- Added scripts for composite RGB/depth frame preparation, rectangular scout
  dataset generation, and ONNX-to-RKNN conversion.

## Training Completed

Early runs (June to August 2026) trained YOLO11 and YOLO26x teachers and YOLOv5s edge students on
640px letterboxed, 640px mosaic and 1280px left/right panel derivatives of the public dataset. Exact
scores from that period are withdrawn: some used a random frame split that leaks near-identical video
frames between training and validation.

The current learning from these runs is that preserving image detail matters more
than simply shrinking full 1920x1080 frames into 640x640 inputs. Tiled/mosaic and
left/right panel datasets are more promising for small or partially buried
scallops.

Later work (September to November 2026) moved to a D-FINE + SwinV2 cascade, station-disjoint
evaluation with empty seabed counted, and human review of labels. FishingROV's current summary is a
detection score (F1) of about half on held-out test images, with plenty of room to improve; see
[fishingrov.com](https://fishingrov.com).

## Edge Deployment On Luckfox Aura

The project has moved beyond offline training into early on-device testing:

- Exported candidate models through ONNX and RKNN conversion flows.
- Validated a 512x288 INT8 scout model on the Aura runtime.
- Validated a 640x640 INT8 model as a second-stage mosaic/zoom candidate, but
  this path was slower than desired on the Aura.
- Tested a live two-stage architecture: fast scout pass followed by higher-detail
  mosaic/zoom confirmation.
- Confirmed that the scout-to-mosaic handoff works on live camera input, while
  identifying speed and box-alignment issues that make a classifier-based second
  stage more attractive.

Known remaining work:

- Improve box scale alignment in the mosaic/zoom view.
- Move more post-processing out of Python where possible.
- Validate on openly licensed or our own footage before making any operational claims.
- Add clearer public reproduction instructions for training and export.

## Current Architecture

- Server / GPU path: D-FINE detector -> SwinV2 classifier (king, queen, dead, not a scallop).
- Edge path: YOLOv5s scout detector -> MobileNetV2 classifier, INT8 on Rockchip boards. The first
  high-speed INT8 models already run on a Luckfox Aura test board; speed and accuracy need tuning on
  the real rig, with cameras fitted.

## Published Artifacts

Large artifacts are not stored in GitHub. Some derivative datasets and model
weights have been prepared or uploaded to Hugging Face so they can be shared
without bloating this source repository.

- Keep GitHub source-only: code, docs, configs, and small examples.
- Release derivative datasets under CC BY 4.0 when they are derived from the public UHI Shetland /
  St Andrews Zenodo dataset. Ultralytics YOLO-trained weights are AGPL-3.0.
- Only use outside footage shared under an open licence that can't be withdrawn (CC0 or CC BY 4.0).
- New model releases are safetensors and ONNX only (no pickle-based `.pt` or closed `.rknn` files);
  build RKNN yourself from the ONNX with `scripts/convert_onnx_to_rknn.py`.

Before linking public Hugging Face repositories from this README, each model or
dataset card should clearly state:

- the original Zenodo DOI: https://doi.org/10.5281/zenodo.10156830;
- that the artifact is a derivative work;
- the licence (CC BY 4.0 for data; AGPL-3.0 for Ultralytics-trained weights);
- what transformations were applied;
- that results are preliminary and research/prototype oriented;
- that credit does not imply endorsement by the dataset authors or survey bodies.
