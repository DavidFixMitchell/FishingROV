# FishingROV

**Open-source seabed vision for Scotland's scallop grounds.**

FishingROV is building a low-cost 4K stereo underwater camera rig and open machine vision models
that find, measure and classify scallops on the seabed, so fishers, scientists and communities can
see what is down there without dredging it first.

🌐 **Website:** [fishingrov.com](https://fishingrov.com) · 🤗 **Models:** [huggingface.co/FishingROV](https://huggingface.co/FishingROV) · ✉️ fishingROV@gmail.com

> **Status: early research prototype.** Results are provisional and summarised. This is not a
> validated survey method or a stock assessment. Use the code as a starting point, not a finished product.
>
> **Please check our work:** [`reproduce/`](reproduce/) reproduces our headline result from public data.
> Independent review is welcome, and we'll publish corrections: fishingROV@gmail.com.

## What it does

A two-stage pipeline looks at seabed survey images:

1. a **detector** proposes every possible scallop;
2. a **classifier** labels each crop **king**, **queen**, **dead** or **not a scallop**. The
   "not a scallop" class teaches the pipeline what to reject.

Models propose and people decide: no label is accepted without a person checking it.

There are three pipelines, each with its own models and settings for its job:

| Pipeline | Tuned for | Status |
|---|---|---|
| Pseudo-labelling of new footage | Recall (miss as few scallops as possible); people confirm or correct every proposal | Built, waiting for new footage |
| Edge, on the vehicle | Small INT8 models on a low-cost Rockchip board | First high-speed INT8 models run on a Luckfox Aura (RV1126B) test board. Speed and accuracy need tuning on the real rig |
| Stock assessment | F1 (balance of finding scallops and avoiding false alarms) | A possible future use, not a primary goal of the project, but it could help advance the field. It would need a properly validated, frozen model |

## Progress so far

- **Detection score: object F1 0.48** (0.4828) on all 5,642 held-out test images of the public dataset,
  empty seabed included, with plenty of room to improve. Test frames come from different survey
  stations from the training frames. It's provisional: scored against our own reviewed labels, with
  small samples (95% interval about 0.40 to 0.56). **Anyone can check it** with [`reproduce/`](reproduce/)
  and our [reviewed labels](https://huggingface.co/datasets/FishingROV/scallop_reviewed_labels_v1).
  How our labels differ from the originals, the estimated label errors, the small samples and our own
  mistakes are set out in [LABELS_AND_EVALUATION.md](https://huggingface.co/datasets/FishingROV/scallop_reviewed_labels_v1/blob/main/LABELS_AND_EVALUATION.md). Please read it before quoting the number.
  An earlier version of our public material showed higher scores measured only on frames containing
  scallops, or on a random frame split that leaks near-identical video frames between training and
  test. That was our mistake, and those numbers are withdrawn.
- **100+ training runs across 7 model families:** YOLO, D-FINE, RF-DETR, Cascade R-CNN, SwinV2,
  MobileNetV2 and vision-language models. None of the vision-language models we tested came close to
  the trained cascade.
- **Models are public** on [Hugging Face](https://huggingface.co/FishingROV). The current D-FINE +
  SwinV2 cascade is [scallop-cascade-v1](https://huggingface.co/FishingROV/scallop-cascade-v1)
  (safetensors and ONNX only). It is released so people can check our work: **the detector weights'
  licence terms are unclear**, so read its card before using them. The edge pair will follow.

The main limit is data: more labelled footage from more kinds of ground, especially commercially
dredged ground. Phase 1 of the project (seeking funding) builds the 4K stereo rig and collects it.
See the [website](https://fishingrov.com) for the roadmap.

> *A note from David:* I'm not a machine vision specialist or a marine biologist. These results are provisional and
> summarised, and would benefit from professional or public scrutiny.

## Repository contents

| Path | What it is |
|---|---|
| `reproduce/` | **Check our work:** scripts that reproduce the Test result (object F1 0.4828) from public data. See its README |
| `scripts/zenodo_to_yolo.py` | Convert the Zenodo VIAME CSV annotations and frames into a YOLO-style dataset |
| `scripts/viame_to_yolo_composite.py` | Convert VIAME annotations into labels for a 640×640 RGB/depth composite frame |
| `scripts/make_composite_frames.py` | Build RGB/depth composite frames |
| `scripts/generate_rect_scout_dataset.py` | Remap a YOLO dataset to a fixed rectangular scout input such as 512×288 |
| `scripts/convert_onnx_to_rknn.py` | Convert ONNX models to RKNN for Rockchip boards (needs RKNN Toolkit2) |
| `cascade_teacher_yolo_swin/` | Inference bundle for the earlier YOLO + SwinV2 cascade (weights on Hugging Face) |
| `docs/MODEL_INDEX.md` | Model families tried, and their deployment status |
| `docs/PROJECT_PROGRESS.md` | What has been built so far |
| `docs/HUGGINGFACE_ARTIFACTS.md` | What is on Hugging Face, and under which licence |
| `docs/data/DATA_ACCESS.md` | Data sources, attribution and our data rules |

**Not included:** survey video or images, training datasets, model weights, private paths,
credentials or machine-specific setup. Large files live on Hugging Face, not in Git.

## Data and credit

FishingROV's models are trained on the openly published scallop dataset from UHI Shetland and the
University of St Andrews, with its classes adapted for training:

- Harlow L, Ovchinnikova K, James M (2023). *Data for Scallop (Pecten maximus) Identification in
  Natural Marine Habitats: A NetHarn Model Approach.* Zenodo.
  [doi:10.5281/zenodo.10156830](https://doi.org/10.5281/zenodo.10156830). CC BY 4.0.
- Harlow L, Ovchinnikova K, James M (2025). *Neural network-based identification for scallops
  (Pecten maximus) in natural marine habitats.* PLOS ONE.
  [doi:10.1371/journal.pone.0327824](https://doi.org/10.1371/journal.pone.0327824). CC BY 4.0.

The imagery in that dataset comes from NatureScot and Marine Scotland drop-down video surveys. Thank
you to the authors for releasing the dataset under CC BY 4.0: that choice is the reason FishingROV
could start again as an open project. **Credit does not imply endorsement** of FishingROV by any
person or organisation named here. Full credits: [fishingrov.com/credits.html](https://fishingrov.com/credits.html).

**Our data rule:** we only use outside footage shared under an open licence that can't be withdrawn
(CC0 or CC BY 4.0), so anyone can build on the results, including commercially.

## Licences

- **Code** in this repository: [MIT](LICENSE).
- **Models:** each Hugging Face card states its licence. Models trained with Ultralytics YOLO are
  **AGPL-3.0** (Ultralytics' terms). Other weights follow their card and any upstream licence.
- **Derived datasets:** CC BY 4.0, with attribution to the source dataset above.

## Get involved

We would like to hear from funders, fishers and skippers, researchers and agencies, and makers and
volunteers, including anyone who can share openly licensed seabed footage or help check labels.
Email **fishingROV@gmail.com**, or open an issue.
