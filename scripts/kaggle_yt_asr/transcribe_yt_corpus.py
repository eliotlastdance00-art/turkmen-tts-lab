"""Dual-ASR consensus transcription & punctuation restoration for 16.15h YouTube 24kHz corpus.

Mounts `eliotalderson00/tk-tts-yt-audiobooks-cpu` (`tk_yt_audiobooks_24k.tar.gz` + `manifest.jsonl`),
runs GPU batch ASR with:
  1. Primary: `Pirnazar/whisper-large-v3-turbo-turkmen` (PyTorch transformers fp16)
  2. Secondary: `facebook/mms-1b-all` (adapter `tuk`)
Filters strictly on:
  - `passed_qc == True` and `snr_db >= 18.0`
  - `6.0 <= chars/sec <= 22.0`
  - `inter_asr_cer <= 0.12` (cross-model consensus gate to eliminate hallucinations)
Normalizes & restores Turkmen punctuation (`. , ? !`) and writes `train.csv` / `val.csv` + stats.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd


def install_deps() -> None:
    pkgs = [
        "transformers>=4.46.0",
        "accelerate>=0.34.0",
        "jiwer>=3.0.4",
        "soundfile",
        "librosa",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def extract_yt_corpus(data_in: Path, out_wavs: Path) -> list[dict]:
    tar_path = data_in / "tk_yt_audiobooks_24k.tar.gz"
    manifest_path = data_in / "manifest.jsonl"
    assert tar_path.exists(), f"Missing {tar_path}"
    assert manifest_path.exists(), f"Missing {manifest_path}"

    out_wavs.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(out_wavs)

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    clean_rows = [r for r in rows if r.get("passed_qc") and float(r.get("snr_db", 0.0)) >= 18.0]
    print(f"Loaded {len(rows)} manifest rows -> {len(clean_rows)} passed QC & SNR>=18dB")
    return clean_rows


def main() -> None:
    install_deps()

    repo_dir = Path("/tmp/turkmen-tts-lab")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    subprocess.run(["git", "clone", "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git", str(repo_dir)], check=True)
    sys.path.insert(0, str(repo_dir))

    import jiwer
    import librosa
    import soundfile as sf
    import torch
    from transformers import AutoModelForCTC, AutoProcessor, pipeline
    from src.text.turkmen_normalizer import TurkmenNormalizer
    from src.text.turkmen_punctuator import TurkmenPunctuator

    candidates = [
        Path("/kaggle/input/tk-tts-yt-audiobooks-cpu"),
        Path("/kaggle/input/kernels/eliotalderson00/tk-tts-yt-audiobooks-cpu"),
    ]
    data_in = next((c for c in candidates if c.exists()), None)
    if data_in is None:
        raise FileNotFoundError("Missing tk-tts-yt-audiobooks-cpu input mount")

    extract_root = Path("/tmp/yt_extract")
    rows = extract_yt_corpus(data_in, extract_root)

    # Resolve extracted wav paths (tar stores wavs under wavs/ or relative path)
    wav_lookup = {p.name: p for p in extract_root.rglob("*.wav")}
    print(f"Indexed {len(wav_lookup)} extracted WAV files")

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    whisper_asr = pipeline(
        "automatic-speech-recognition",
        model="Pirnazar/whisper-large-v3-turbo-turkmen",
        device=device,
        torch_dtype=dtype,
    )

    mms_id = "facebook/mms-1b-all"
    mms_proc = AutoProcessor.from_pretrained(mms_id, target_lang="tuk")
    mms_model = AutoModelForCTC.from_pretrained(mms_id, target_lang="tuk", ignore_mismatched_sizes=True)
    if torch.cuda.is_available():
        mms_model = mms_model.to("cuda").eval()

    norm = TurkmenNormalizer()
    punct = TurkmenPunctuator()

    src_to_speaker = {
        "youtube_xmdHL11xHdw.wav": "spk_setdar_abdyyew",
        "youtube_UOwbsF_i8xg.wav": "spk_setdar_abdyyew",
        "youtube_NS2wlILQSLQ.wav": "spk_setdar_abdyyew",
        "youtube_HInl3M-fBnQ.wav": "spk_setdar_abdyyew",
        "youtube_4jFaStJ-e3I.wav": "spk_batyr_caryyew",
        "youtube_89jXY4GPJq4.wav": "spk_batyr_caryyew",
        "youtube_eR-PeR6rlyY.wav": "spk_batyr_caryyew",
        "youtube_7G-MGumfkH0.wav": "spk_batyr_caryyew",
        "youtube_SSSl-mzrHJs.wav": "spk_batyr_caryyew",
    }

    accepted: list[dict] = []
    rejected_cer = 0
    rejected_rate = 0

    batch_size = 16
    valid_items = []
    for r in rows:
        fname = Path(r["audio_path"]).name
        if fname in wav_lookup:
            valid_items.append((r, wav_lookup[fname]))

    for start in range(0, len(valid_items), batch_size):
        chunk = valid_items[start : start + batch_size]
        arrays_16k = []
        for _, wp in chunk:
            arr, sr = sf.read(wp, dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            arrays_16k.append(arr)

        w_outs = whisper_asr(arrays_16k, batch_size=len(arrays_16k))

        # MMS CTC secondary verification
        inputs = mms_proc(arrays_16k, sampling_rate=16000, return_tensors="pt", padding=True)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            logits = mms_model(**inputs).logits
        pred_ids = torch.argmax(logits, dim=-1)
        mms_texts = mms_proc.batch_decode(pred_ids)

        for (r, wp), w_out, m_txt in zip(chunk, w_outs, mms_texts):
            w_raw = (w_out.get("text") or "").strip()
            w_norm = norm.normalize(w_raw).lower()
            m_norm = norm.normalize(m_txt).lower()
            if not w_norm or not m_norm:
                continue

            dur = float(r["duration_sec"])
            cps = len(w_norm) / max(dur, 0.1)
            if cps < 6.0 or cps > 22.0:
                rejected_rate += 1
                continue

            cer = float(jiwer.cer(m_norm, w_norm))
            if cer > 0.12:
                rejected_cer += 1
                continue

            final_text = punct.restore(norm.normalize(w_raw))
            spk = src_to_speaker.get(r["source_file"], "spk_yt_other")
            accepted.append(
                {
                    "clip_id": r["clip_id"],
                    "audio_path": f"wavs/{wp.name}",
                    "speaker_id": spk,
                    "source_file": r["source_file"],
                    "duration_sec": round(dur, 3),
                    "snr_db": round(float(r["snr_db"]), 2),
                    "inter_asr_cer": round(cer, 4),
                    "chars_per_sec": round(cps, 2),
                    "tier": "tierA_yt_studio_24k",
                    "text": final_text,
                }
            )

        if (start // batch_size) % 25 == 0:
            print(f"Processed {min(start + batch_size, len(valid_items))}/{len(valid_items)} | accepted={len(accepted)}")

    out_dir = Path("/kaggle/working/yt_labeled")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(accepted)
    df.to_csv(out_dir / "metadata.csv", sep="|", index=False)

    val_parts = [g.sample(frac=0.05, random_state=42) for _, g in df.groupby("speaker_id")] if len(df) else []
    val_df = pd.concat(val_parts) if val_parts else df.iloc[0:0]
    train_df = df.drop(val_df.index)
    train_df.to_csv(out_dir / "train.csv", sep="|", index=False)
    val_df.to_csv(out_dir / "val.csv", sep="|", index=False)

    stats = {
        "input_clean_clips": len(valid_items),
        "accepted_clips": int(len(df)),
        "accepted_hours": round(float(df["duration_sec"].sum()) / 3600.0, 3) if len(df) else 0.0,
        "rejected_cer": rejected_cer,
        "rejected_rate": rejected_rate,
        "speakers": df.groupby("speaker_id")["duration_sec"].agg(["count", lambda s: round(s.sum() / 3600.0, 3)]).rename(columns={"<lambda_0>": "hours"}).to_dict("index") if len(df) else {},
    }
    (out_dir / "yt_labeled_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Dual-ASR Stats:", json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
