#!/usr/bin/env python3
"""Re-score FishingROV's saved Test proposals without running any model (seconds, CPU).

reference/test_v1.0_proposals_2026-11-18.jsonl holds every detector proposal on the 5,642
Zenodo Test frames, with the detector and classifier probabilities from the 18 Nov 2026
bundle replay (PyTorch, mixed precision). This script applies operating_point.json to them
and scores the result against the reviewed v1.0 labels. Expected: object F1 0.4828.

Change the thresholds in a copy of operating_point.json (--policy) to see how the result moves.

    python reproduce/rescore_reference.py --labels benchmark_test_v1.0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scoring import EXPECTED_V1_SUPPORT, evaluate, load_ground_truth, read_jsonl, support  # noqa: E402


def load_policy(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True, help="benchmark_test_v1.0.json (reviewed labels)")
    parser.add_argument("--proposals", type=Path, default=HERE.parent / "reference/test_v1.0_proposals_2026-11-18.jsonl")
    parser.add_argument("--policy", type=Path, default=HERE.parent / "operating_point.json")
    parser.add_argument("--iou", type=float, default=0.30)
    args = parser.parse_args()

    # Policy maths only: imported here so this script needs numpy but not onnxruntime.
    import numpy as np  # noqa: F401
    from cascade_core import apply_policy  # needs onnxruntime installed; see requirements.txt

    policy = load_policy(args.policy)
    frames = load_ground_truth(args.labels)
    counts = support(frames)
    if counts != EXPECTED_V1_SUPPORT:
        print(f"WARNING: label support {counts} differs from the frozen v1.0 benchmark {EXPECTED_V1_SUPPORT}")
    predictions = {row["source_key"]: apply_policy(row["proposals"], policy) for row in read_jsonl(args.proposals)}
    result = evaluate(frames, predictions, args.iou)
    print(json.dumps(result, indent=1))
    print(f"\nObject F1 {result['object_f1']:.4f} (P {result['object_precision']:.3f}, R {result['object_recall']:.3f}); "
          f"K/Q/D macro F1 {result['kqd_macro_f1']:.4f}. Reference (18 Nov 2026): object F1 0.4828.")


if __name__ == "__main__":
    main()
