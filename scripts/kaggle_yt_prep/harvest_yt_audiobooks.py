"""Kaggle CPU-only (0 GPU Hours) YouTube Audiobook Harvester for Turkmen Stage 2 Studio Voices.

Downloads curated Turkmen audiobook narrations (Batyr Çaryýew, Setdar Abdyýew, Gülälek Hezretgulyýewa),
segments them with Silero VAD (2.5s - 12.0s, 150ms natural breath padding), filters by SNR >= 20 dB,
and packages clean 24 kHz WAVs + manifest into `/kaggle/working/`.
"""

import json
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
        [sys.executable, "-m", "pip", "install", "-q", "yt-dlp", "silero-vad", "librosa", "soundfile", "scipy"],
        check=True,
    )

    raw_dir = Path("/tmp/yt_raw")
    curated_dir = Path("/tmp/yt_curated")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.collect_media",
            "--urls",
            str(repo_dir / "configs" / "turkmen_youtube_sources.txt"),
            "--out-dir",
            str(raw_dir),
        ],
        cwd=str(repo_dir),
        check=False,
    )

    wavs = list(raw_dir.glob("*.wav"))
    print(f"Downloaded {len(wavs)} YouTube WAV files.")
    if not wavs:
        Path("/kaggle/working/yt_status.json").write_text(
            json.dumps({"downloaded_wavs": 0, "note": "YouTube blocked IP or no wavs downloaded"}),
            encoding="utf-8",
        )
        return

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.audio_pipeline",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(curated_dir),
            "--skip-asr",
        ],
        cwd=str(repo_dir),
        check=True,
    )

    work_dir = Path("/kaggle/working")
    for fname in ["manifest.jsonl"]:
        if (curated_dir / fname).exists():
            shutil.copy2(curated_dir / fname, work_dir / fname)
    if (raw_dir / "download_manifest.jsonl").exists():
        shutil.copy2(raw_dir / "download_manifest.jsonl", work_dir / "download_manifest.jsonl")

    archive_path = work_dir / "tk_yt_audiobooks_24k.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        if (curated_dir / "wavs").exists():
            tar.add(curated_dir / "wavs", arcname="wavs")

    print(f"Done! Packaged YouTube audiobook segments -> {archive_path}")


if __name__ == "__main__":
    main()
