"""Stream-inspect and audit verified Turkmen speech datasets on Hugging Face.

Usage:
    python -m src.data.discover_datasets --preview-samples 3
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List

DEFAULT_DATASETS: List[Dict[str, Any]] = [
    {"id": "derkar00/turkmen-tts-clean", "config": None, "split": "train", "gated": False},
    {"id": "rozumov/TurkmenSpeech", "config": None, "split": "train", "gated": False},
    {"id": "derkar00/turkmen-conversational-speech", "config": "taze_youtube", "split": "train", "gated": True},
    {"id": "TalTechNLP/voxlingua107_wds", "config": "tk", "split": "train", "gated": False},
]


def inspect_hf_dataset(ds_id: str, config: str | None, split: str, preview_samples: int = 2) -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Please install `datasets`: pip install datasets") from exc

    token = os.environ.get("HF_TOKEN")
    print(f"\n=== Inspecting {ds_id} (config={config}, split={split}) ===")
    try:
        kwargs: Dict[str, Any] = {"split": split, "streaming": True}
        if token:
            kwargs["token"] = token
        if config:
            ds = load_dataset(ds_id, config, **kwargs)
        else:
            ds = load_dataset(ds_id, **kwargs)

        print("Features:", list(ds.features.keys()) if getattr(ds, "features", None) else "dynamic")
        for idx, row in enumerate(ds):
            if idx >= preview_samples:
                break
            summary = {}
            for k, v in row.items():
                if k in ("audio", "path") and isinstance(v, dict):
                    arr = v.get("array")
                    sr = v.get("sampling_rate")
                    dur = round(len(arr) / sr, 2) if arr is not None and sr else None
                    summary[k] = {"sampling_rate": sr, "duration_sec": dur}
                else:
                    s = str(v)
                    summary[k] = s[:120] + ("..." if len(s) > 120 else "")
            print(f"  Sample {idx}: {summary}")
    except Exception as exc:
        print(f"  [Skipped / Error]: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Turkmen speech datasets via streaming.")
    parser.add_argument("--preview-samples", type=int, default=2)
    args = parser.parse_args()

    for entry in DEFAULT_DATASETS:
        inspect_hf_dataset(
            ds_id=entry["id"],
            config=entry["config"],
            split=entry["split"],
            preview_samples=args.preview_samples,
        )


if __name__ == "__main__":
    main()
