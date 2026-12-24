"""Kaggle GPU kernel: corpus v2 manifest for the YouTube audiobook clips (Issue #11, step 11c).

Input: kernel output of `eliotalderson00/tk-tts-yt-audiobooks-cpu`
(`tk_yt_audiobooks_24k.tar.gz` with wavs/ + v1 `manifest.jsonl`, Silero VAD segments, 24 kHz).
For every clip found in the tar:
- primary ASR  `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` (faster-whisper)
- second ASR   `Pirnazar/mms-1b-turkmen` (CTC); 11b chose it: lower label CER than
  `facebook/mms-1b-all` at the same kept fraction (docs/CORPUS_V2.md)
- `clip_report` QC: SNR, clipping, effective bandwidth, LUFS, DNSMOS P.835
- WavLM-SV x-vector; `spk_centroid_sim` = similarity to its audiobook's mean voice
No clip is dropped. Outputs (`/kaggle/working/yt_corpus_v2/`):
- `manifest_v2.jsonl`: one row per clip (`src.data.corpus_v2.manifest_v2_row`)
- `report.json`: timing, distributions per narrator, hours per filter combination
Audio is not copied; training mounts the input kernel's tar next to this manifest.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

TK_REPO_URL = "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git"
TK_REPO_REF = "main"
TK_REPO = Path("/tmp/turkmen-tts-lab")
WAV_ROOT = Path("/tmp/yt_wavs")
OUT_DIR = Path("/kaggle/working/yt_corpus_v2")
TIME_BUDGET_SEC = 10.5 * 3600  # Kaggle GPU sessions stop at 12 h; keep time to write outputs
INTER_THRESHOLDS = [0.06, 0.08, 0.10, 0.12, 0.15]
DNSMOS_MIN = [None, 3.0, 3.2]  # Emilia keeps OVRL >= 3.0 (arXiv 2407.05361)
SPK_SIM_LEVELS = [0.0, 0.8, 0.9]  # exploratory grid; the cut is chosen after reading the distribution


def find_one(name: str) -> Path:
    matches = list(Path("/kaggle/input").rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return matches[0]


def clean(value):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    started = time.perf_counter()
    if TK_REPO.exists():
        shutil.rmtree(TK_REPO)
    subprocess.run(["git", "clone", "--branch", TK_REPO_REF, TK_REPO_URL, str(TK_REPO)], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "faster-whisper>=1.0.3", "jiwer>=3.0.4", "onnxruntime", "pyloudnorm"],
        check=True,
    )
    sys.path.insert(0, str(TK_REPO))

    from src.data.corpus_v2 import centroid_similarity, corpus_report, manifest_v2_row
    from src.data.qc.clip_report import clip_report
    from src.data.qc.dnsmos import MODEL_URL, DnsmosP835
    from src.eval.asr import CtcASR, TurkmenASR
    from src.eval.audio_io import load_mono, resample
    from src.eval.audio_scorers import SpeakerSimilarity
    from src.eval.build_eval_set import has_only_turkmen_letters
    from src.text.turkmen_normalizer import TurkmenNormalizer

    tar_path = find_one("tk_yt_audiobooks_24k.tar.gz")
    v1_rows = [json.loads(line) for line in (tar_path.parent / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(WAV_ROOT, filter="data")
    wav_lookup = {p.name: p for p in WAV_ROOT.rglob("*.wav")}
    items = [(r, wav_lookup[Path(r["audio_path"]).name]) for r in v1_rows if Path(r["audio_path"]).name in wav_lookup]
    print(f"v1 manifest rows: {len(v1_rows)} | wavs in tar: {len(wav_lookup)} | clips to process: {len(items)}")

    onnx_path = Path("/tmp/sig_bak_ovr.onnx")
    urllib.request.urlretrieve(MODEL_URL, onnx_path)
    dnsmos = DnsmosP835.from_onnx(str(onnx_path))
    norm = TurkmenNormalizer()
    primary = TurkmenASR(device="cuda")
    secondary = CtcASR("Pirnazar/mms-1b-turkmen", device="cuda")
    speaker = SpeakerSimilarity(device="cuda")

    timing = {"primary_asr": 0.0, "secondary_asr": 0.0, "qc": 0.0, "speaker": 0.0}
    rows, embeddings = [], []
    stopped_early = False
    for i, (v1, wav_path) in enumerate(items):
        if time.perf_counter() - started > TIME_BUDGET_SEC:
            stopped_early = True
            print(f"Time budget reached after {i} clips; writing partial outputs")
            break
        audio, sr = load_mono(wav_path)
        audio_16k = resample(audio, sr)

        t0 = time.perf_counter()
        primary_raw = primary.transcribe(audio_16k)
        t1 = time.perf_counter()
        secondary_raw = secondary.transcribe(audio_16k)
        t2 = time.perf_counter()
        qc = {k: clean(v) for k, v in clip_report(audio, sr, dnsmos=dnsmos).items()}
        t3 = time.perf_counter()
        embeddings.append((v1["clip_id"], v1["source_file"], speaker.embed(audio_16k)))
        t4 = time.perf_counter()
        timing["primary_asr"] += t1 - t0
        timing["secondary_asr"] += t2 - t1
        timing["qc"] += t3 - t2
        timing["speaker"] += t4 - t3

        primary_norm = norm.normalize_for_asr(primary_raw)
        rows.append(
            manifest_v2_row(
                v1,
                qc,
                primary_raw=primary_raw,
                primary_norm=primary_norm,
                secondary_norm=norm.normalize_for_asr(secondary_raw),
                turkmen_letters_only=has_only_turkmen_letters(primary_raw),
            )
        )
        if i % 500 == 0:
            print(f"{i}/{len(items)} clips | {time.perf_counter() - started:.0f} s")

    sims = centroid_similarity(embeddings)
    for r in rows:
        r["spk_centroid_sim"] = round(sims[r["clip_id"]], 4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "manifest_v2.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "n_v1_rows": len(v1_rows),
        "stopped_early": stopped_early,
        "seconds": {k: round(v, 1) for k, v in timing.items()} | {"total": round(time.perf_counter() - started, 1)},
        **corpus_report(rows, INTER_THRESHOLDS, DNSMOS_MIN, SPK_SIM_LEVELS),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_clips", "audio_hours", "hours_by_speaker", "seconds", "fullband_fraction_by_speaker")}, indent=2))


if __name__ == "__main__":
    main()
