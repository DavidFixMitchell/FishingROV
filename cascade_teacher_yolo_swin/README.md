---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
- object-detection
- image-classification
- cascade
- scallop
- underwater
- fisheries
---

# FishingROV Cascade Teacher Bundle (YOLO 1cls + SwinV2 384)

> **Status: earlier FishingROV model, kept public for transparency (card updated 6 Dec 2026).**
> It is not the current pipeline, and it is not a validated survey or stock-assessment tool.
> Results are provisional; see [Results](#results). Weights are hosted on Hugging Face as `.pt`
> files, which use Python pickle: load them only from the official FishingROV repository. Future
> releases will be safetensors and ONNX only.

Single-folder, repeatable bundle for FishingROV cascade feedback runs.

- Detector: Chungus YOLO 1cls (`chungus_1cls_best.pt`)
- Classifier: SwinV2-B 384 clean4 (`swinv2_384_best.pt`)
- Runner: config-driven video inference (`scripts/run_video.sh`)
- Outputs: VIAME CSV + DIVE JSON + attrs + run summary

This bundle supersedes prior split usage of older 1cls detector + SwinV2-256 references for cascade testing.

Detector geometry note:
- The detector is a YOLO26x 1280 square model trained on left/right 1280 px panels.
- Those panels overlap when split from 1080p frames so the crop preserves aspect ratio after scaling.
- This keeps the cascade simple while still passing the detector crops to the classifier.

Possible future improvement:
- A larger rectangular detector that can consume the entire frame in one pass, for example 2364x1344.
- That would reduce split-induced errors and simplify the cascade.
- One key benefit of the current cascade is that it can pass 100% of the scallop pixels to the classifier even while consuming 4k frames, assuming the detector can be trained to trigger reliably above 0.1 confidence at its native resolution.

## Script arguments (quick reference)

Use this section first if you are wiring the bundle into your own environment.

### `scripts/run_video.sh`

Usage:

```bash
bash scripts/run_video.sh /path/to/video.mp4 [optional_out_dir]
```

Arguments:
- `$1` (required): video file path
- `$2` (optional): output directory (defaults to `runs/video_YYYYmmdd_HHMMSS`)

Env override:
- `CONFIG=/path/to/config.json` to use a different mode config

### `scripts/run_images.sh`

Usage:

```bash
bash scripts/run_images.sh /path/to/images_dir [optional_out_dir]
```

Arguments:
- `$1` (required): folder containing images (`.jpg/.jpeg/.png/.bmp/.webp`)
- `$2` (optional): output directory

Env override:
- `CONFIG=/path/to/config.json` to use a different mode config

### `scripts/run_from_config.py`

Usage (video):

```bash
scripts/run_from_config.py --config config/mode_video_default.json --video-input /path/to/video.mp4
```

Usage (images):

```bash
scripts/run_from_config.py --config config/mode_video_default.json --images-dir /path/to/images
```

Arguments:
- `--config` (required): mode config JSON
- `--video-input` (required for video mode): input video path
- `--images-dir` (required for image mode): image-folder path
- `--out-dir` (optional): explicit output folder
- `--skip-convert` (optional flag): skip `dive convert` and `dive verify-dive-json`
- `--max-images` (optional): runtime override for max frames/images processed

Note:
- Provide exactly one of `--video-input` or `--images-dir`.

### `scripts/fetch_weights.sh`

Usage:

```bash
bash scripts/fetch_weights.sh
```

Behavior:
- Reads `weights.*.hf_url` and `weights.*.local` from config
- Downloads missing weights only

Env override:
- `CONFIG=/path/to/config.json` to fetch from a different config

## Dependencies and setup

### Python/runtime dependencies

- Python 3.11+
- `numpy`
- `torch`
- `ultralytics`
- `timm`
- `torchvision`
- `opencv-python`
- `Pillow`
- `pyyaml`

Install example:

```bash
python -m pip install numpy torch ultralytics timm torchvision opencv-python Pillow pyyaml
```

### Optional CLI dependency

- `dive` CLI is required only when conversion/verification is enabled.
- If `dive` is unavailable, run with `--skip-convert`.

### Paths you may need to change

Edit `config/mode_video_default.json`:
- `paths.python`: Python executable for your environment
- `paths.infer_script`: path to `infer_cascade_yolo_swin_to_viame.py`
- `paths.dive_bin`: dive binary name/path
- `weights.*.local`: local weight paths
- `weights.*.hf_url`: remote weight URLs

Public bundle default:
- `paths.python` is set to `python3` so the folder stays portable.
- If your system `python3` does not have the cascade dependencies, point `paths.python` at your own venv or interpreter.

## Hardware configuration and tuning

All hardware tuning is done in `config/mode_video_default.json` under `runtime` and `video`.

Main runtime knobs:
- `runtime.conf`: detector confidence threshold (default `0.1` for reported comparison)
- `runtime.imgsz`: detector inference size (higher = more compute, often better recall)
- `runtime.yolo_batch`: detector batch size
- `runtime.cls_batch`: classifier batch size
- `runtime.max_images`: cap on total processed frames/images (`0` = no cap)
- `video.fps_sample`: sampling rate for video frame extraction

Recommended starting points by hardware class:

- Low-memory CPU or small GPU:
  - set `runtime.yolo_batch=1`
  - set `runtime.cls_batch=2` to `4`
  - reduce `runtime.imgsz` (for example `960`)
  - reduce `video.fps_sample` if throughput is low
- Mid-range GPU:
  - keep `runtime.yolo_batch=1`
  - set `runtime.cls_batch=8` to `16`
  - keep `runtime.imgsz=1280` if memory allows
- High-memory GPU:
  - increase `runtime.cls_batch` first
  - optionally raise `runtime.yolo_batch` to `2` if stable
  - keep the detector at `runtime.conf=0.1` if you want comparability with card metrics

If running on different cameras or panel geometry, update:
- `runtime.left_xmin`, `runtime.left_xmax`
- `runtime.right_xmin`, `runtime.right_xmax`
- `runtime.roi_ymin`, `runtime.roi_ymax`

If matching/merge behavior needs adjustment, update:
- `runtime.merge_iou`

If class balance or operating point differs, update:
- `runtime.class_thresholds` (format: `king=...,queen=...,dead=...,not_a_scallop=...`)

## Results

This card no longer quotes scores. The figures it used to show were measured on a held-out set with
too few empty-seabed frames, which flatters precision, so they are withdrawn. FishingROV's current
summary is on the website: a detection score (F1) of about half on held-out test images, empty
seabed included. See [fishingrov.com](https://fishingrov.com). Treat any
output of this bundle as a proposal for a person to check.

## HF weights

Bundle repo:
- https://huggingface.co/FishingROV/cascade_teacher_yolo_swin

Direct weight links:
- Detector (Chungus 1cls): https://huggingface.co/FishingROV/cascade_teacher_yolo_swin/resolve/main/weights/chungus_1cls_best.pt
- Classifier (SwinV2 384): https://huggingface.co/FishingROV/cascade_teacher_yolo_swin/resolve/main/weights/swinv2_384_best.pt

## Contents

- `config/mode_video_default.json`: default runtime mode
- `scripts/run_video.sh`: one-command entrypoint
- `scripts/run_from_config.py`: config runner
- `scripts/fetch_weights.sh`: HF weight fetch helper
- `experimental/with_viame/cascade_teacher_yolo_swin.pipe`: experimental VIAME/KWIVER pipeline scaffold
- `experimental/with_viame/README.md`: outstanding requirements for drop-in DIVE compatibility
- `weights/chungus_1cls_best.pt` (local optional cache, ignored by git)
- `weights/swinv2_384_best.pt` (local optional cache, ignored by git)

## Experimental VIAME .pipe scaffold

If your goal is DIVE Web/Desktop pipeline integration, start with:

- `experimental/with_viame/cascade_teacher_yolo_swin.pipe`
- `experimental/with_viame/README.md`

Important:
- This `.pipe` is intentionally marked experimental and is not guaranteed drop-in across all VIAME builds.
- The README in that folder lists outstanding requirements to reach true drop-in compatibility.

## Dependencies

- Python 3.11+ with:
  - `numpy`
  - `torch`
  - `ultralytics`
  - `timm`
  - `torchvision`
  - `opencv-python`
  - `Pillow`
  - `pyyaml`
- DIVE CLI (`dive`) for optional conversion/verify.

## Quick run

```bash
bash scripts/run_video.sh /path/to/video.mp4
```

Optional explicit output directory:

```bash
bash scripts/run_video.sh /path/to/video.mp4 /path/to/output_dir
```

Run on an image folder:

```bash
bash scripts/run_images.sh /path/to/images_dir
```

Optional explicit output directory (images):

```bash
bash scripts/run_images.sh /path/to/images_dir /path/to/output_dir
```

## Import Into DIVE Desktop

The bundle exports a DIVE-ready JSON alongside the VIAME CSV. For the easiest desktop workflow:

1. Keep the source video and the cascade output folder together on your laptop.
2. Open the raw video in DIVE Desktop.
3. Import the generated `cascade_predictions.dive.json` from the same run folder.
4. If you want to inspect or re-import the raw annotation source, the matching VIAME CSV is `cascade_predictions.viame.csv`.

Notes:
- The detections are linked to the video by the source image/frame identifiers written into the CSV before conversion.
- Folder name alone is not the key; the DIVE JSON is the safest import target for overlaying predictions on the matching video.
- If you only have the VIAME CSV, it should still be tied to the same source video/frame stream, but the converted DIVE JSON is the recommended desktop import path.

## Credits and data source

Derived from the openly released dataset of the UHI Shetland and University of St Andrews scallop study:

- Harlow L, Ovchinnikova K, James M (2023). *Data for Scallop (Pecten maximus) Identification in Natural Marine Habitats: A NetHarn Model Approach.* Zenodo. [doi:10.5281/zenodo.10156830](https://doi.org/10.5281/zenodo.10156830). CC BY 4.0.
- Harlow L, Ovchinnikova K, James M (2025). *Neural network-based identification for scallops (Pecten maximus) in natural marine habitats.* PLOS ONE. [doi:10.1371/journal.pone.0327824](https://doi.org/10.1371/journal.pone.0327824).

The images come from drop-down video surveys collected by NatureScot (then Scottish Natural Heritage) and Marine Scotland, in the EMFF-funded project *Engaging the Fishing Industry in Marine Environmental Survey and Monitoring* (Pasco et al. 2021, Scottish Marine and Freshwater Science Vol 12 No 3, [doi:10.7489/12365-1](https://doi.org/10.7489/12365-1)).

**Changes made:** frames split into left/right panels, labels converted to YOLO format and adapted to king, queen, dead and not a scallop; detector and classifier trained on the derived data.

FishingROV is an independent project. It uses this published data under its open licence. It is not a collaboration with, and is not endorsed by, the dataset authors, their institutions, NatureScot or Marine Scotland. Credit here does not imply endorsement.

## Licence

Two sets of terms apply (updated 28 Nov 2026; earlier versions of this card listed CC BY 4.0 only):

- **Model weights and code: AGPL-3.0.** The detector weights (`chungus_1cls_best.pt`) were trained with Ultralytics YOLO, so treat the bundle as AGPL-3.0. The SwinV2 classifier (`swinv2_384_best.pt`) is built with timm (Apache-2.0) from ImageNet-pretrained weights; ImageNet's terms are for research use, and whether they carry through to fine-tuned weights is unclear. Ultralytics states that "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default" ([ultralytics.com/license](https://www.ultralytics.com/license)). Use in closed-source or proprietary products needs an Ultralytics Enterprise licence.
- **Training data: CC BY 4.0.** Any reuse must keep the attribution in *Credits and data source* above.

This is a plain-language summary, not legal advice.
