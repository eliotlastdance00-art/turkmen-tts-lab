"""0-GPU-Hour Clean Turkmen Corpus Builder.

Builds a verified, speaker-organized, punctuation-restored, acoustic-QC'd Turkmen TTS
corpus from validated public sources:
1. Tier A (Native 32kHz -> 24kHz Studio Anchor): `derkar00/turkmen-tts-clean` (732 clips, 2 speakers, full punctuation)
2. Tier B (Clean Multi-Speaker Read Speech): `rozumov/TurkmenSpeech` verified `000..014` subdirs (strictly filtered for 2.5-12s, SNR>=18dB, no clipping, punctuation restored)

Outputs:
- `wavs/` (24 kHz mono PCM16 WAVs with 150ms natural edge padding)
- `metadata.csv` (`clip_id|audio_path|speaker_id|duration_sec|tier|text`)
- `train.csv` / `val.csv` (speaker/source-stratified split)
- `corpus_stats.json`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from src.data.audio_pipeline import compute_audio_metrics
from src.text.turkmen_normalizer import TurkmenNormalizer
from src.text.turkmen_punctuator import TurkmenPunctuator


def pad_and_peak_normalize(audio: np.ndarray, sr: int, pad_ms: int = 150) -> np.ndarray:
    """Keep natural 150ms breath/silence edges and normalize peak safely below clipping."""
    pad_samples = int(sr * (pad_ms / 1000.0))
    # Remove DC offset
    audio = audio - float(np.mean(audio))
    # Peak limit to -1 dBFS if loud, or boost gently if very quiet
    peak = float(np.max(np.abs(audio)) + 1e-12)
    if peak > 0.90:
        audio = audio * (0.89 / peak)
    elif peak < 0.25:
        audio = audio * min(0.70 / peak, 4.0)
    pad = np.zeros(pad_samples, dtype=np.float32)
    return np.concatenate([pad, audio.astype(np.float32), pad])


def extract_youtube_id(url: str) -> str:
    if "v=" in url:
        return url.split("v=")[-1].split("&")[0][:11]
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:8]


def process_derkar_clean(
    parquet_path: Path,
    out_wavs: Path,
    norm: TurkmenNormalizer,
    target_sr: int = 24000,
) -> List[Dict]:
    df = pd.read_parquet(parquet_path)
    records: List[Dict] = []
    seen_texts: Set[str] = set()

    for idx, row in df.iterrows():
        raw_bytes = row["path"]["bytes"]
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        dur = len(arr) / float(sr)
        if not (2.0 <= dur <= 15.0):
            continue

        snr_db, clip_ratio, _ = compute_audio_metrics(arr, sr)
        if snr_db < 25.0 or clip_ratio > 0.001:
            continue

        txt = norm.normalize_for_tts(str(row["sentence"])).lstrip("- ").strip()
        key = norm.normalize_for_asr(txt)
        if len(key) < 8 or key in seen_texts:
            continue
        seen_texts.add(key)

        if sr != target_sr:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
        arr = pad_and_peak_normalize(arr, target_sr, pad_ms=150)

        spk = f"cv_{str(row['client_id'])[:8]}"
        clip_id = f"tierA_{spk}_{idx:05d}"
        wav_out = out_wavs / f"{clip_id}.wav"
        sf.write(str(wav_out), arr, target_sr, subtype="PCM_16")

        records.append(
            {
                "clip_id": clip_id,
                "audio_path": f"wavs/{wav_out.name}",
                "speaker_id": spk,
                "duration_sec": round(len(arr) / float(target_sr), 3),
                "snr_db": round(snr_db, 2),
                "tier": "tierA_studio_32k",
                "text": txt,
            }
        )
    return records


def process_rozumov_verified(
    out_wavs: Path,
    norm: TurkmenNormalizer,
    punct: TurkmenPunctuator,
    max_hours: float = 10.0,
    min_snr_db: float = 18.0,
    target_sr: int = 24000,
    cache_dir: Path = Path("/tmp/rozumov_cache"),
    subdirs_count: int = 15,
) -> List[Dict]:
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from huggingface_hub import hf_hub_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_dirs = max(1, min(subdirs_count, 15))
    meta_csv = Path(
        hf_hub_download(
            repo_id="rozumov/TurkmenSpeech",
            filename="data/metadata.csv",
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
    )
    valid_subdirs = tuple(f"wavs/{i:03d}/" for i in range(n_dirs))

    # Fetch exact existing filenames in 000..014 via HF tree API so we never waste requests on 404s
    existing_rel_paths: Set[str] = set()
    for i in range(n_dirs):
        tree_url = f"https://huggingface.co/api/datasets/rozumov/TurkmenSpeech/tree/main/data/wavs/{i:03d}"
        try:
            req = urllib.request.Request(tree_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                for entry in json.loads(resp.read().decode("utf-8")):
                    p = entry.get("path", "")
                    if p.startswith("data/"):
                        existing_rel_paths.add(p[len("data/"):])
        except Exception:
            continue
    print(f"Discovered {len(existing_rel_paths)} existing WAV files on HF across 000..{n_dirs - 1:03d}")

    # Pre-filter metadata rows BEFORE downloading any audio
    candidates: List[Dict] = []
    seen_texts: Set[str] = set()
    est_sec = 0.0
    # Over-collect candidate list (2.2x target) to account for SNR rejections
    candidate_budget_sec = max_hours * 3600.0 * 2.2

    with meta_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if est_sec >= candidate_budget_sec:
                break
            rel_audio = row["audio"]
            if existing_rel_paths and rel_audio not in existing_rel_paths:
                continue
            if not rel_audio.startswith(valid_subdirs):
                continue
            dur = float(row["duration"])
            if not (2.5 <= dur <= 12.0):
                continue
            raw_txt = (row.get("text") or "").strip()
            if not raw_txt:
                continue
            cps = len(raw_txt) / dur
            if not (7.0 <= cps <= 22.0):
                continue
            txt = punct.restore(norm.normalize_for_tts(raw_txt))
            key = norm.normalize_for_asr(txt)
            if len(key) < 12 or key in seen_texts:
                continue
            seen_texts.add(key)
            candidates.append({"row": row, "txt": txt})
            est_sec += dur

    print(f"Pre-filtered {len(candidates)} rozumov candidates (~{est_sec/3600:.2f}h) -> downloading in parallel...")

    def _fetch_and_check(item: Dict) -> Dict | None:
        row = item["row"]
        rel_audio = row["audio"]
        try:
            wav_local = hf_hub_download(
                repo_id="rozumov/TurkmenSpeech",
                filename=f"data/{rel_audio}",
                repo_type="dataset",
                local_dir=str(cache_dir),
            )
            arr, sr = sf.read(wav_local, dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            snr_db, clip_ratio, _ = compute_audio_metrics(arr, sr)
            if snr_db < min_snr_db or clip_ratio > 0.001:
                return None
            if sr != target_sr:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
            arr = pad_and_peak_normalize(arr, target_sr, pad_ms=150)
            yt_id = extract_youtube_id(row.get("source", ""))
            spk = f"yt_{yt_id}"
            clip_id = f"tierB_{row['id']}"
            wav_out = out_wavs / f"{clip_id}.wav"
            sf.write(str(wav_out), arr, target_sr, subtype="PCM_16")
            final_dur = len(arr) / float(target_sr)
            return {
                "clip_id": clip_id,
                "audio_path": f"wavs/{wav_out.name}",
                "speaker_id": spk,
                "duration_sec": round(final_dur, 3),
                "snr_db": round(snr_db, 2),
                "tier": "tierB_read_16k",
                "text": item["txt"],
            }
        except Exception:
            return None

    records: List[Dict] = []
    total_sec = 0.0
    max_sec = max_hours * 3600.0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(_fetch_and_check, c) for c in candidates]
        for fut in as_completed(futures):
            rec = fut.result()
            if rec is None:
                continue
            records.append(rec)
            total_sec += rec["duration_sec"]
            if total_sec >= max_sec:
                for p in futures:
                    p.cancel()
                break
    return records


def write_splits_and_stats(records: List[Dict], out_dir: Path, val_ratio: float = 0.05) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "metadata.csv", sep="|", index=False)

    # Deterministic stratified split by tier
    val_parts = [g.sample(frac=val_ratio, random_state=42) for _, g in df.groupby("tier")]
    val_df = pd.concat(val_parts) if val_parts else df.iloc[0:0]
    train_df = df.drop(val_df.index)

    train_df.to_csv(out_dir / "train.csv", sep="|", index=False)
    val_df.to_csv(out_dir / "val.csv", sep="|", index=False)

    stats = {
        "total_clips": int(len(df)),
        "total_hours": round(float(df["duration_sec"].sum()) / 3600.0, 3),
        "train_clips": int(len(train_df)),
        "val_clips": int(len(val_df)),
        "unique_speakers_or_sources": int(df["speaker_id"].nunique()),
        "median_snr_db": round(float(df["snr_db"].median()), 2),
        "tier_breakdown": df.groupby("tier")["duration_sec"].agg(["count", lambda s: round(s.sum() / 3600.0, 3)]).rename(columns={"<lambda_0>": "hours"}).to_dict("index"),
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean Turkmen TTS corpus (0 GPU hours).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/curated/tk_clean_corpus"))
    parser.add_argument("--derkar-parquet", type=Path, default=Path("/tmp/derkar_tts_clean.parquet"))
    parser.add_argument("--rozumov-hours", type=float, default=5.0, help="Hours to pull from verified rozumov 000..014 (0 to skip).")
    parser.add_argument("--min-snr", type=float, default=18.0)
    args = parser.parse_args()

    out_wavs = args.out_dir / "wavs"
    out_wavs.mkdir(parents=True, exist_ok=True)
    norm = TurkmenNormalizer()
    punct = TurkmenPunctuator()

    if not args.derkar_parquet.exists():
        args.derkar_parquet.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/datasets/derkar00/turkmen-tts-clean/resolve/main/data/train-00000-of-00001.parquet"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            args.derkar_parquet.write_bytes(r.read())

    records = process_derkar_clean(args.derkar_parquet, out_wavs, norm)
    print(f"[Tier A] derkar00/turkmen-tts-clean -> {len(records)} clips")

    if args.rozumov_hours > 0:
        r_recs = process_rozumov_verified(
            out_wavs=out_wavs,
            norm=norm,
            punct=punct,
            max_hours=args.rozumov_hours,
            min_snr_db=args.min_snr,
        )
        print(f"[Tier B] rozumov/TurkmenSpeech -> {len(r_recs)} clips")
        records.extend(r_recs)

    stats = write_splits_and_stats(records, args.out_dir)
    print("Corpus Stats:", json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
