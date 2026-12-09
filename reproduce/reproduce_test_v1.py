#!/usr/bin/env python3
"""Run the released ONNX cascade on all 5,642 Zenodo Test frames and score it (full rerun).

Needs: the Test frames rebuilt as JPG (zenodo_to_jpg.py), the reviewed labels
(benchmark_test_v1.0.json), and this repository's ONNX files. No torch, no pickle.

Speed: about 25-35 s per frame on a 6-thread CPU (about 2 days for the full split). With
onnxruntime-gpu on a CUDA GPU it is far faster. The run writes one line per frame and
resumes where it stopped, so it can be interrupted. Use --max-images for a quick check.

    python reproduce/reproduce_test_v1.py \
        --jpg-root data/zenodo_scallop_JPG --labels benchmark_test_v1.0.json --out runs/test_v1

Expected: object F1 close to 0.48 (the 18 Nov 2026 PyTorch replay gave 0.4828). The ONNX
models run in full precision and the reference used mixed precision, so a handful of
borderline decisions can differ; see REPRODUCE.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cascade_core import Cascade, read_rgb  # noqa: E402
from scoring import EXPECTED_V1_SUPPORT, evaluate, load_ground_truth, read_jsonl, support  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jpg-root", type=Path, required=True, help="folder holding 'Test files/' as rebuilt JPGs")
    parser.add_argument("--labels", type=Path, required=True, help="benchmark_test_v1.0.json")
    parser.add_argument("--models", type=Path, default=HERE.parent, help="folder with the .onnx files and operating_point.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=0, help="onnxruntime CPU threads (0 = default)")
    parser.add_argument("--max-images", type=int, default=0, help="only the first N frames (sorted by name); 0 = all")
    args = parser.parse_args()

    frames = load_ground_truth(args.labels)
    counts = support(frames)
    if counts != EXPECTED_V1_SUPPORT:
        print(f"WARNING: label support {counts} differs from the frozen v1.0 benchmark {EXPECTED_V1_SUPPORT}")
    keys = sorted(frames)
    if args.max_images > 0:
        keys = keys[: args.max_images]
    missing = [k for k in keys if not (args.jpg_root / k).with_suffix(".jpg").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Test frames missing under {args.jpg_root}, e.g. {missing[0]}")

    args.out.mkdir(parents=True, exist_ok=True)
    pred_path = args.out / "predictions.jsonl"
    done = {row["source_key"] for row in read_jsonl(pred_path)} if pred_path.exists() else set()
    cascade = Cascade(args.models, args.threads)
    started = time.monotonic()
    todo = [k for k in keys if k not in done]
    with pred_path.open("a", encoding="utf-8") as handle:
        for index, key in enumerate(todo, 1):
            accepted, proposals = cascade.run(read_rgb((args.jpg_root / key).with_suffix(".jpg")))
            handle.write(json.dumps({"source_key": key, "predictions": accepted, "proposals": proposals}) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(todo):
                rate = (time.monotonic() - started) / index
                print(f"{len(done) + index}/{len(keys)} frames, {rate:.1f} s/frame, ~{rate * (len(todo) - index) / 3600:.1f} h left", flush=True)

    rows = {row["source_key"]: row["predictions"] for row in read_jsonl(pred_path)}
    scored = {k: frames[k] for k in keys}
    result = evaluate(scored, {k: rows[k] for k in keys})
    (args.out / "score.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if len(keys) == len(frames):
        print(f"\nObject F1 {result['object_f1']:.4f}. Reference (18 Nov 2026 PyTorch replay): 0.4828.")
    else:
        print(f"\nPartial run ({len(keys)} of {len(frames)} frames): not comparable with the full-split result.")


if __name__ == "__main__":
    main()
