"""Multi-platform Turkmen audio collector for YouTube, TikTok/Reels, and Podcasts.

Important Engineering Note on Music / Spotify / Songs:
- Spoken podcasts, audiobooks, interviews, and news are ideal for TTS.
- Singing tracks (even after Demucs vocal isolation) introduce melodic pitch contours
  and vibrato that degrade speaking TTS prosody. Keep separated song vocals in a
  separate `singing/` bucket and NEVER mix them directly into Stage 2 speaking TTS!

Usage:
    python -m src.data.collect_media --urls urls.txt --out-dir data/raw/youtube --platform youtube
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import List


def check_binary(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required binary `{name}` not found on PATH.")


def download_audio_with_ytdlp(urls: List[str], out_dir: Path, max_downloads: int | None = None) -> List[Path]:
    check_binary("yt-dlp")
    check_binary("ffmpeg")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "metadata"
    meta_dir.mkdir(exist_ok=True)

    output_template = str(out_dir / "%(extractor)s_%(id)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "--ignore-errors",
        "--no-overwrites",
        "--extract-audio",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "--postprocessor-args",
        "ffmpeg:-ac 1 -ar 24000",
        "--write-info-json",
        "-o",
        output_template,
    ]
    if max_downloads is not None:
        cmd.extend(["--max-downloads", str(max_downloads)])
    cmd.extend(urls)

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=False)

    # Move .info.json files cleanly into metadata/
    for info_file in out_dir.glob("*.info.json"):
        target = meta_dir / info_file.name
        info_file.replace(target)

    wavs = sorted(out_dir.glob("*.wav"))
    manifest_path = out_dir / "download_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for wav in wavs:
            info_path = meta_dir / f"{wav.stem}.info.json"
            record = {"audio_path": str(wav), "stem": wav.stem}
            if info_path.exists():
                try:
                    info = json.loads(info_path.read_text(encoding="utf-8"))
                    record.update(
                        {
                            "title": info.get("title"),
                            "uploader": info.get("uploader"),
                            "channel_id": info.get("channel_id"),
                            "webpage_url": info.get("webpage_url"),
                            "duration": info.get("duration"),
                        }
                    )
                except json.JSONDecodeError:
                    pass
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(wavs)} WAV files and manifest -> {manifest_path}")
    return wavs


def separate_vocals_demucs(wav_path: Path, out_dir: Path, model: str = "htdemucs") -> Path:
    """Extract clean vocals stem (useful for TikTok/Reels with background music)."""
    check_binary("demucs")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "demucs",
        "--two-stems=vocals",
        "-n",
        model,
        "-o",
        str(out_dir),
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    vocals_path = out_dir / model / wav_path.stem / "vocals.wav"
    return vocals_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect spoken Turkmen media via yt-dlp.")
    parser.add_argument("--urls", type=Path, required=True, help="Text file with one URL/channel/playlist per line.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/media"))
    parser.add_argument("--max-downloads", type=int, default=None)
    parser.add_argument("--separate-vocals", action="store_true", help="Run Demucs vocal separation (for TikTok/Reels).")
    args = parser.parse_args()

    urls = [
        line.strip()
        for line in args.urls.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not urls:
        raise ValueError(f"No URLs found in {args.urls}")

    wavs = download_audio_with_ytdlp(urls, args.out_dir, max_downloads=args.max_downloads)
    if args.separate_vocals:
        sep_dir = args.out_dir / "demucs_vocals"
        for wav in wavs:
            vocals = separate_vocals_demucs(wav, sep_dir)
            print(f"Separated vocals -> {vocals}")


if __name__ == "__main__":
    main()
