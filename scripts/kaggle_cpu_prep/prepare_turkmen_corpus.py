"""Kaggle CPU-only (0 GPU Hours) kernel to build & package the clean Turkmen TTS corpus.

Runs on Kaggle CPU (`enable_gpu: false`) so 0.00h of the 30h/week GPU quota are consumed.
Outputs clean `.tar.gz` archives + CSV manifests into `/kaggle/working/` ready to save
as a Kaggle Dataset for Week 1 GPU benchmarking.
"""

import shutil
import subprocess
import sys
import tarfile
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
        [sys.executable, "-m", "pip", "install", "-q", "soundfile", "librosa", "scipy", "pandas", "pyarrow", "huggingface_hub"],
        check=True,
    )

    out_corpus = Path("/tmp/tk_clean_corpus")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.build_clean_corpus",
            "--out-dir",
            str(out_corpus),
            "--rozumov-hours",
            "12.0",
            "--min-snr",
            "18.0",
        ],
        cwd=str(repo_dir),
        check=True,
    )

    # Copy lightweight CSV/JSON manifests directly to /kaggle/working and archive wavs cleanly
    work_dir = Path("/kaggle/working")
    for fname in ["metadata.csv", "train.csv", "val.csv", "corpus_stats.json"]:
        shutil.copy2(out_corpus / fname, work_dir / fname)

    archive_path = work_dir / "tk_clean_wavs_24k.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(out_corpus / "wavs", arcname="wavs")

    print(f"Done! Archive: {archive_path} ({archive_path.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
