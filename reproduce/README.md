# Check our work: the still-image Test result (object F1 0.48)

These scripts reproduce FishingROV's headline result, **object F1 0.4828** on all 5,642 held-out frames of
the open Zenodo scallop dataset's `Test files` split (empty seabed included), from public data only.
They are the same files as in the model repository on Hugging Face; the full guide, with caveats, is
[`REPRODUCE.md`](https://huggingface.co/FishingROV/scallop-cascade-v1/blob/main/REPRODUCE.md) there.

You need three public downloads:

```bash
pip install -r reproduce/requirements.txt huggingface_hub
hf download FishingROV/scallop-cascade-v1 --local-dir cascade                      # models, settings, saved outputs
hf download FishingROV/scallop_reviewed_labels_v1 --repo-type dataset --local-dir labels   # reviewed labels
# and the images: Zenodo doi:10.5281/zenodo.10156830 ("Test files"), for route B only
# or, for route B, the checked JPG copy (skips the Zenodo download and zenodo_to_jpg.py):
hf download FishingROV/scallop_zenodo_jpg_reviewed_v1 --repo-type dataset --include "images/Test files/*" --local-dir zenodo_jpg
#   then use --jpg-root zenodo_jpg/images
```

**A. Re-score our saved outputs** (seconds, any computer):

```bash
python reproduce/rescore_reference.py --labels labels/data/reviewed/benchmark_test_v1.0.json \
    --proposals cascade/reference/test_v1.0_proposals_2026-11-18.jsonl --policy cascade/operating_point.json
# -> Object F1 0.4828 (P 0.654, R 0.383)
```

**B. Rerun the models on the images** (about an hour on one GPU with onnxruntime-gpu; about 2 days on a CPU):

```bash
python reproduce/zenodo_to_jpg.py --source-root zenodo_scallop --output-root zenodo_scallop_JPG \
    --splits "Test files" --verify labels/data/source_jpg_sha256.txt
python reproduce/reproduce_test_v1.py --jpg-root zenodo_scallop_JPG \
    --labels labels/data/reviewed/benchmark_test_v1.0.json --models cascade --out runs/test_v1
```

Our own full rerun with the public files gave object F1 0.4828 again (K/Q/D macro F1 0.4520 against
0.4535 in the reference run).

**How the settings were chosen:** the tuning that produced `operating_point.json`, with a check that
re-runs it in about 30 seconds on CPU, is in [`tuning/`](https://huggingface.co/FishingROV/scallop-cascade-v1/tree/main/tuning) in the model repository.

**Read before quoting:** it is a provisional result on one public dataset, scored against our own reviewed
labels, with small samples (12 Test stations; a 95% station-resampled interval of 0.40 to 0.56).
[`LABELS_AND_EVALUATION.md`](https://huggingface.co/datasets/FishingROV/scallop_reviewed_labels_v1/blob/main/LABELS_AND_EVALUATION.md) in the labels repository sets out how our labels differ from the originals,
the estimated label errors and our own mistakes.

Licence: these scripts are MIT. The detector weights they run have unclear licence terms; see the model
card before using them for anything beyond checking.
