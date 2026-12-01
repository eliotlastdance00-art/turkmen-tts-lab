"""Kaggle CPU-only (0 GPU Hours) runner to build the clean Turkmen TTS corpus.

Attach NO GPU accelerator when running this script on Kaggle!
Outputs `/kaggle/working/tk_clean_corpus/` ready to save as a Kaggle Dataset.
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    repo_dir = Path("/kaggle/working/turkmen-tts-lab")
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git", str(repo_dir)],
            check=True,
        )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(repo_dir / "requirements.txt"), "pyarrow"],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.build_clean_corpus",
            "--out-dir",
            "/kaggle/working/tk_clean_corpus",
            "--rozumov-hours",
            "15.0",
            "--min-snr",
            "18.0",
        ],
        cwd=str(repo_dir),
        check=True,
    )


if __name__ == "__main__":
    main()
