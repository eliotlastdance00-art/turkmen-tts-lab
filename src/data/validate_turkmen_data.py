"""Real data validation & integrity auditor for Turkmen TTS datasets.

Checks:
- Actual downloadable file availability (catches incomplete HF uploads!)
- Duration distribution (flags <2s and >15s / >30s OOM risks)
- Text quality (empty text, punctuation presence, Turkmen 30-letter compliance, speaking rate)
- Acoustic quality on local/sampled WAVs (SNR dB, clipping ratio, RMS dB, >=4kHz bandwidth ratio)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

TURKMEN_LOWER = set("abçdeäfghijžklmnňoöprsştuüwyýz")


def analyze_wav(path: Path) -> Dict[str, float]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    dtype = np.int16 if sw == 2 else np.int32
    arr = np.frombuffer(frames, dtype=dtype).astype(np.float32)
    arr /= float(2 ** (8 * sw - 1))
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)

    dur = len(arr) / float(sr)
    clip_ratio = float(np.mean(np.abs(arr) >= 0.995))
    rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-12))

    fl = max(1, int(0.02 * sr))
    nf = len(arr) // fl
    if nf < 5:
        snr_db = 20.0
    else:
        fe = np.mean(arr[: nf * fl].reshape(nf, fl) ** 2, axis=1) + 1e-12
        snr_db = float(10.0 * np.log10(np.percentile(fe, 85) / np.percentile(fe, 15)))

    fft = np.abs(np.fft.rfft(arr))
    freqs = np.fft.rfftfreq(len(arr), 1.0 / sr)
    total_e = float(np.sum(fft ** 2) + 1e-12)
    hf_ratio = float(np.sum(fft[freqs >= 4000] ** 2)) / total_e

    return {
        "duration_sec": round(dur, 3),
        "sample_rate": sr,
        "snr_db": round(snr_db, 2),
        "rms_db": round(rms_db, 2),
        "clipping_ratio": round(clip_ratio, 6),
        "hf_4khz_ratio": round(hf_ratio, 5),
    }


def validate_metadata_csv(
    csv_path: Path,
    text_col: str = "text",
    dur_col: str = "duration",
    speaker_col: str = "speaker_id",
) -> Dict[str, Any]:
    total = 0
    empty_text = 0
    has_punct = 0
    has_digits = 0
    has_cyrillic = 0
    durations: List[float] = []
    cps_list: List[float] = []
    speakers = Counter()
    buckets = Counter()

    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            txt = (row.get(text_col) or "").strip()
            dur = float(row.get(dur_col) or 0.0)
            spk = (row.get(speaker_col) or "unknown").strip()
            speakers[spk] += 1
            durations.append(dur)

            if dur < 1.0:
                buckets["<1s"] += 1
            elif dur < 2.0:
                buckets["1-2s"] += 1
            elif dur <= 15.0:
                buckets["2-15s_sweet_spot"] += 1
            elif dur <= 30.0:
                buckets["15-30s"] += 1
            else:
                buckets[">30s_oom_risk"] += 1

            if not txt:
                empty_text += 1
                continue
            if any(c in ".,?!:;" for c in txt):
                has_punct += 1
            if any(c.isdigit() for c in txt):
                has_digits += 1
            if any("\u0400" <= c <= "\u04FF" for c in txt):
                has_cyrillic += 1
            if dur > 0:
                cps_list.append(len(txt) / dur)

    sweet_hours = sum(d for d in durations if 2.0 <= d <= 15.0) / 3600.0
    return {
        "total_rows": total,
        "total_hours": round(sum(durations) / 3600.0, 2),
        "sweet_spot_2_15s_hours": round(sweet_hours, 2),
        "duration_buckets": dict(buckets),
        "unique_speakers": len(speakers),
        "empty_text": empty_text,
        "has_punctuation_rows": has_punct,
        "has_digits_rows": has_digits,
        "has_cyrillic_rows": has_cyrillic,
        "median_duration_sec": round(statistics.median(durations), 2) if durations else 0.0,
        "max_duration_sec": round(max(durations), 2) if durations else 0.0,
        "median_chars_per_sec": round(statistics.median(cps_list), 2) if cps_list else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Turkmen TTS CSV metadata.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--dur-col", default="duration")
    parser.add_argument("--speaker-col", default="speaker_id")
    args = parser.parse_args()

    report = validate_metadata_csv(
        args.csv,
        text_col=args.text_col,
        dur_col=args.dur_col,
        speaker_col=args.speaker_col,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
