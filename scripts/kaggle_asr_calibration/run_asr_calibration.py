"""Kaggle GPU kernel: calibrate the dual-ASR agreement filter (Issue #11, step 11b).

Clips with a human transcript:
- Tier A (all 724 train + val clips of corpus v1; Common Voice volunteer speech)
- Common Voice 17.0 test clips of Golden Eval v2 (117 after the Turkmen-letter filter)
Three ASRs transcribe every clip:
- primary   `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` (trained on mamed0v/TurkmenSpeech)
- mms_ft    `Pirnazar/mms-1b-turkmen`                     (trained on the same data)
- mms_base  `facebook/mms-1b-all` + `tuk-script_latin`    (MMS data, independent of it)
Outputs per-clip transcripts and, for each candidate second ASR, a threshold table.
Caveat: calibration audio is read Common Voice speech, not audiobooks or YouTube.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

TK_REPO_URL = "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git"
TK_REPO_REF = "main"
TK_REPO = Path("/tmp/turkmen-tts-lab")
OUT_DIR = Path("/kaggle/working/asr_calibration")
THRESHOLDS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]
BAD_CER_LEVELS = [0.10, 0.15]


def find_one(name: str) -> Path:
    matches = list(Path("/kaggle/input").rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return matches[0]


def extract_tier_a(tar_path: Path, dest: Path) -> None:
    with tarfile.open(tar_path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if Path(m.name).name.startswith("tierA_")]
        tar.extractall(dest, members=members, filter="data")


def main() -> None:
    if TK_REPO.exists():
        shutil.rmtree(TK_REPO)
    subprocess.run(["git", "clone", "--branch", TK_REPO_REF, TK_REPO_URL, str(TK_REPO)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper>=1.0.3", "jiwer>=3.0.4"], check=True)
    sys.path.insert(0, str(TK_REPO))

    from src.data.asr_agreement import ClipTranscripts, score_clip, threshold_table
    from src.eval.build_eval_set import has_only_turkmen_letters
    from src.eval.asr import CtcASR, TurkmenASR
    from src.eval.audio_io import load_mono, resample
    from src.eval.eval_set import load_eval_set
    from src.eval.metrics import EditCounts, corpus_rate, utterance_edit_counts
    from src.text.turkmen_normalizer import TurkmenNormalizer

    norm = TurkmenNormalizer()
    data_in = find_one("tk_clean_wavs_24k.tar.gz").parent
    eval_csv = find_one("golden_eval_v2.csv")
    tier_a_root = Path("/tmp/tier_a")
    extract_tier_a(data_in / "tk_clean_wavs_24k.tar.gz", tier_a_root)

    clips = []  # (clip_id, source, text, audio_path)
    for split in ("train.csv", "val.csv"):
        with (data_in / split).open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="|"):
                if r["tier"].startswith("tierA"):
                    clips.append((r["clip_id"], "tierA", r["text"], tier_a_root / r["audio_path"]))
    for item in load_eval_set(eval_csv):
        # the Kaggle eval dataset still holds the 3 sentences with non-Turkmen letters (PR #14)
        if item.source == "cv" and has_only_turkmen_letters(item.text):
            clips.append((item.id, "cv_test", item.text, eval_csv.parent / item.ref_audio))
    print(f"Calibration clips: {len(clips)}")

    asrs = {
        "primary": TurkmenASR(device="cuda"),
        "mms_ft": CtcASR("Pirnazar/mms-1b-turkmen", device="cuda"),
        "mms_base": CtcASR("facebook/mms-1b-all", target_lang="tuk-script_latin", device="cuda"),
    }
    timing = {name: 0.0 for name in asrs}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for clip_id, source, text, path in clips:
        audio, sr = load_mono(path)
        audio_16k = resample(audio, sr)
        rec = {"clip_id": clip_id, "source": source, "audio_sec": round(len(audio) / sr, 3), "reference": norm.normalize_for_asr(text)}
        for name, asr in asrs.items():
            t0 = time.perf_counter()
            raw = asr.transcribe(audio_16k)
            timing[name] += time.perf_counter() - t0
            rec[f"{name}_raw"] = raw
            rec[name] = norm.normalize_for_asr(raw)
        records.append(rec)

    with (OUT_DIR / "transcripts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()), delimiter="|")
        writer.writeheader()
        writer.writerows(records)

    def asr_cer(name: str, source: str | None = None) -> float:
        counts = []
        for r in records:
            if r["reference"] and (source is None or r["source"] == source):
                c, _ = utterance_edit_counts(r["reference"], r[name])
                counts.append(EditCounts(c.errors, c.ref_len))
        return round(100 * corpus_rate(counts), 2)

    report = {
        "n_clips": len(records),
        "audio_hours": round(sum(r["audio_sec"] for r in records) / 3600, 3),
        "asr_seconds": {k: round(v, 1) for k, v in timing.items()},
        "asr_cer_pct_vs_human": {
            name: {"all": asr_cer(name), "tierA": asr_cer(name, "tierA"), "cv_test": asr_cer(name, "cv_test")} for name in asrs
        },
        "pairs": {},
    }
    for second in ("mms_ft", "mms_base"):
        rows = [
            score_clip(ClipTranscripts(r["clip_id"], r["source"], r["reference"], r["primary"], r[second]))
            for r in records
            if r["reference"]
        ]
        report["pairs"][f"primary+{second}"] = {
            f"bad_cer>{b}": threshold_table(rows, THRESHOLDS, bad_cer=b) for b in BAD_CER_LEVELS
        }
    (OUT_DIR / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_clips", "audio_hours", "asr_seconds", "asr_cer_pct_vs_human")}, indent=2))


if __name__ == "__main__":
    main()
