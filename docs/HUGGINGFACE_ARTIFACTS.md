# Hugging Face Artifacts

FishingROV uses Hugging Face ([huggingface.co/FishingROV](https://huggingface.co/FishingROV)) to host
model weights and derived datasets, so this Git repository stays source-only.

These are **earlier, provisional research outputs**, kept public for transparency. Each card carries a
status box, caveats, the full credit to the source dataset and a licence section. Newer models (the
D-FINE + SwinV2 cascade and the edge pair) will follow once the data terms are clear and the models
are validated.

## Current public inventory (checked 6 Dec 2026 against the Hugging Face API)

### Models

| Repository | What it is | Licence |
|---|---|---|
| [cascade_teacher_yolo_swin](https://huggingface.co/FishingROV/cascade_teacher_yolo_swin) | Earlier YOLO 1cls + SwinV2 384 cascade bundle (code in `cascade_teacher_yolo_swin/` here) | AGPL-3.0 |
| [scallop_yolo26x_lr_1280_aug](https://huggingface.co/FishingROV/scallop_yolo26x_lr_1280_aug) | YOLO26x teacher detector, 1280px left/right panels, augmented | AGPL-3.0 |
| [scallop_yolo26x_lr_1280_v2](https://huggingface.co/FishingROV/scallop_yolo26x_lr_1280_v2) | YOLO26x teacher detector, 1280px left/right panels | AGPL-3.0 |
| [scallop_yolov5s_640_model](https://huggingface.co/FishingROV/scallop_yolov5s_640_model) | YOLOv5s 640 edge baseline, with ONNX and RKNN exports | AGPL-3.0 |
| [yolov5s_scallop_mosaic_640](https://huggingface.co/FishingROV/yolov5s_scallop_mosaic_640) | YOLOv5s 640 mosaic-tile detector | AGPL-3.0 |
| [classifier_swinv2b_256](https://huggingface.co/FishingROV/classifier_swinv2b_256) | SwinV2-B 256 crop classifier | MIT (weights; training data CC BY 4.0) |

### Datasets

| Repository | What it is | Licence |
|---|---|---|
| [scallop_lr_teacher_640](https://huggingface.co/datasets/FishingROV/scallop_lr_teacher_640) | Left/right panel teacher dataset | CC BY 4.0 |
| [scallop_yolov5s_mosaic_640](https://huggingface.co/datasets/FishingROV/scallop_yolov5s_mosaic_640) | 640px mosaic-tile dataset (archive) | CC BY 4.0 |
| [scallop_yolov5s_mosaic_640_4class](https://huggingface.co/datasets/FishingROV/scallop_yolov5s_mosaic_640_4class) | 640px mosaic-tile dataset, 4 classes (archive) | CC BY 4.0 |
| [scallop_mosaic_640_quantization_sample](https://huggingface.co/datasets/FishingROV/scallop_mosaic_640_quantization_sample) | Calibration sample for INT8 quantisation | CC BY 4.0 |

All datasets are derived from the UHI Shetland / University of St Andrews Zenodo dataset
([doi:10.5281/zenodo.10156830](https://doi.org/10.5281/zenodo.10156830), CC BY 4.0). Models trained
with Ultralytics YOLO are AGPL-3.0 under Ultralytics' terms.

## A note on file formats

The earlier repositories hold `.pt`, TorchScript and `.rknn` files. `.pt` and TorchScript files use
Python pickle, which can run code when loaded, so only load them from the official FishingROV
repositories. **New releases will be safetensors and ONNX only**, with a `SHA256SUMS.txt`. Build RKNN
files yourself from the ONNX with `scripts/convert_onnx_to_rknn.py`.
