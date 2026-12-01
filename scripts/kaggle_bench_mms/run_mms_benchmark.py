"""Kaggle GPU (<=0.05h GPU!) script to run the Baseline MMS-VITS Benchmark on Golden Eval Set."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    repo_dir = Path("/tmp/turkmen-tts-lab")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)

    subprocess.run(
        ["git", "clone", "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git", str(repo_dir)],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers", "faster-whisper", "jiwer", "soundfile", "scipy", "numpy"],
        check=True,
    )

    out_dir = Path("/kaggle/working/benchmark")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.eval.benchmark_tts",
            "--backend",
            "mms_baseline",
            "--out-dir",
            str(out_dir),
            "--device",
            "cuda",
        ],
        cwd=str(repo_dir),
        check=True,
    )

    report = json.loads((out_dir / "mms_baseline" / "benchmark_report.json").read_text(encoding="utf-8"))
    print("MMS BASELINE SUMMARY:", json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
