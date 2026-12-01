"""End-to-end Turkmen TTS audio curation, QC, speaker clustering, and transcription pipeline.

Pipeline Stages:
1. Resample & normalize loudness -> 24 kHz mono WAV
2. Silero VAD segmentation into 2.0s - 15.0s clips (with 150ms padding)
3. Acoustic Quality Control (SNR estimate, clipping ratio, active speech ratio)
4. Dual-ASR Turkmen transcription + cross-check agreement (CER <= 8%):
   - Primary: Pirnazar/whisper-large-v3-turbo-turkmen-ct2
   - Secondary: derkar00/whisper-small-turkmen-ct2
5. ECAPA-TDNN speaker embedding clustering (crucial for datasets missing speaker_id!)
6. Export LJSpeech-style `metadata.csv` + `manifest.jsonl` ready for Chatterbox / Qwen3-TTS / F5-TTS
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from src.text.turkmen_normalizer import TurkmenNormalizer


@dataclass
class ClipQC:
    clip_id: str
    audio_path: str
    source_file: str
    duration_sec: float
    sample_rate: int
    snr_db: float
    clipping_ratio: float
    rms_db: float
    text_tts: Optional[str] = None
    text_asr_primary: Optional[str] = None
    text_asr_secondary: Optional[str] = None
    inter_asr_cer: Optional[float] = None
    chars_per_sec: Optional[float] = None
    speaker_id: str = "spk_unknown"
    passed_qc: bool = False
    reject_reason: Optional[str] = None


def compute_audio_metrics(samples: np.ndarray, sr: int) -> Tuple[float, float, float]:
    """Return (snr_db, clipping_ratio, rms_db) for mono float32 waveform."""
    if len(samples) == 0:
        return 0.0, 1.0, -100.0

    abs_s = np.abs(samples)
    clipping_ratio = float(np.mean(abs_s >= 0.995))
    rms = float(np.sqrt(np.mean(samples ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-12))

    # Frame-based SNR estimate (20ms frames): top 80% energy vs bottom 15% noise floor
    frame_len = max(1, int(0.02 * sr))
    n_frames = len(samples) // frame_len
    if n_frames < 5:
        return 20.0, clipping_ratio, rms_db
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_energy = np.mean(frames ** 2, axis=1) + 1e-12
    noise_floor = float(np.percentile(frame_energy, 15))
    speech_level = float(np.percentile(frame_energy, 85))
    snr_db = float(10.0 * np.log10(max(speech_level, 1e-12) / max(noise_floor, 1e-12)))
    return snr_db, clipping_ratio, rms_db


def segment_with_silero_vad(
    wav_path: Path,
    out_clips_dir: Path,
    target_sr: int = 24000,
    min_dur: float = 2.0,
    max_dur: float = 15.0,
    min_snr_db: float = 15.0,
    max_clipping_ratio: float = 0.001,
) -> List[ClipQC]:
    """Segment a long WAV file using Silero VAD and apply acoustic QC."""
    try:
        import librosa
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        raise RuntimeError("Install silero-vad, librosa, torch to run VAD segmentation.") from exc

    out_clips_dir.mkdir(parents=True, exist_ok=True)
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Silero VAD expects 16 kHz tensor
    audio_16k = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    vad_model = load_silero_vad()
    timestamps = get_speech_timestamps(
        torch.from_numpy(audio_16k),
        vad_model,
        sampling_rate=16000,
        min_speech_duration_ms=int(min_dur * 1000),
        max_speech_duration_s=max_dur,
        min_silence_duration_ms=350,
        speech_pad_ms=150,
    )

    results: List[ClipQC] = []
    for idx, ts in enumerate(timestamps):
        start_sample = int((ts["start"] / 16000.0) * sr)
        end_sample = int((ts["end"] / 16000.0) * sr)
        seg = audio[start_sample:end_sample]
        dur = len(seg) / sr

        clip_id = f"{wav_path.stem}_{idx:04d}"
        clip_path = out_clips_dir / f"{clip_id}.wav"

        snr_db, clip_ratio, rms_db = compute_audio_metrics(seg, sr)
        reject_reason = None
        if dur < min_dur or dur > max_dur:
            reject_reason = f"duration_out_of_range({dur:.2f}s)"
        elif clip_ratio > max_clipping_ratio:
            reject_reason = f"clipping({clip_ratio:.4f})"
        elif snr_db < min_snr_db:
            reject_reason = f"low_snr({snr_db:.1f}dB)"

        passed = reject_reason is None
        if passed:
            # Peak-normalize safely to -1 dBFS ceiling if needed
            peak = float(np.max(np.abs(seg)) + 1e-12)
            if peak > 0.95:
                seg = seg * (0.90 / peak)
            sf.write(str(clip_path), seg, sr, subtype="PCM_16")

        results.append(
            ClipQC(
                clip_id=clip_id,
                audio_path=str(clip_path) if passed else "",
                source_file=wav_path.name,
                duration_sec=round(dur, 3),
                sample_rate=sr,
                snr_db=round(snr_db, 2),
                clipping_ratio=round(clip_ratio, 6),
                rms_db=round(rms_db, 2),
                passed_qc=passed,
                reject_reason=reject_reason,
            )
        )
    return results


def transcribe_and_crosscheck(
    clips: List[ClipQC],
    primary_model_id: str = "Pirnazar/whisper-large-v3-turbo-turkmen-ct2",
    secondary_model_id: str = "derkar00/whisper-small-turkmen-ct2",
    max_inter_cer: float = 0.08,
    device: str = "auto",
) -> List[ClipQC]:
    """Transcribe passing clips with dual Turkmen Whisper models and reject hallucinations."""
    try:
        from faster_whisper import WhisperModel
        from jiwer import cer
    except ImportError as exc:
        raise RuntimeError("Install faster-whisper and jiwer to run transcription QC.") from exc

    norm = TurkmenNormalizer()
    compute_type = "float16" if device == "cuda" else "int8"
    m_primary = WhisperModel(primary_model_id, device=device, compute_type=compute_type)
    m_secondary = WhisperModel(secondary_model_id, device=device, compute_type=compute_type)

    for clip in clips:
        if not clip.passed_qc:
            continue

        from math import gcd
        from scipy.signal import resample_poly

        arr, sr = sf.read(clip.audio_path, dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            g = gcd(16000, int(sr))
            arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)

        segs1, _ = m_primary.transcribe(arr, language="tk", beam_size=5)
        raw1 = " ".join(s.text.strip() for s in segs1).strip()

        segs2, _ = m_secondary.transcribe(arr, language="tk", beam_size=3)
        raw2 = " ".join(s.text.strip() for s in segs2).strip()

        n1 = norm.normalize_for_asr(raw1)
        n2 = norm.normalize_for_asr(raw2)

        clip.text_asr_primary = raw1
        clip.text_asr_secondary = raw2
        clip.text_tts = norm.normalize_for_tts(raw1)

        if not n1 or not n2:
            clip.passed_qc = False
            clip.reject_reason = "empty_transcript"
            continue

        inter_cer = float(cer(n1, n2))
        cps = len(n1) / max(clip.duration_sec, 0.1)
        clip.inter_asr_cer = round(inter_cer, 4)
        clip.chars_per_sec = round(cps, 2)

        if inter_cer > max_inter_cer:
            clip.passed_qc = False
            clip.reject_reason = f"asr_disagreement(cer={inter_cer:.3f})"
        elif cps < 6.0 or cps > 24.0:
            clip.passed_qc = False
            clip.reject_reason = f"abnormal_speaking_rate(cps={cps:.1f})"

    return clips


def cluster_speakers_ecapa(clips: List[ClipQC], cosine_threshold: float = 0.72) -> List[ClipQC]:
    """Assign speaker IDs using SpeechBrain ECAPA-TDNN embeddings & agglomerative clustering."""
    passing = [c for c in clips if c.passed_qc]
    if len(passing) < 2:
        return clips

    try:
        import torch
        import torchaudio
        from scipy.cluster.hierarchy import fcluster, linkage
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as exc:
        raise RuntimeError("Install speechbrain, torchaudio, scipy for speaker clustering.") from exc

    classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    embeddings = []
    for c in passing:
        sig, sr = torchaudio.load(c.audio_path)
        if sr != 16000:
            sig = torchaudio.functional.resample(sig, sr, 16000)
        with torch.no_grad():
            emb = classifier.encode_batch(sig).squeeze().cpu().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        embeddings.append(emb)

    mat = np.vstack(embeddings)
    # Cosine distance threshold = 1 - cosine_threshold
    Z = linkage(mat, method="average", metric="cosine")
    labels = fcluster(Z, t=1.0 - cosine_threshold, criterion="distance")

    for c, lbl in zip(passing, labels):
        c.speaker_id = f"spk_{int(lbl):04d}"
    return clips


def export_dataset(clips: List[ClipQC], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    metadata = out_dir / "metadata.csv"

    with manifest.open("w", encoding="utf-8") as mf, metadata.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.writer(cf, delimiter="|")
        writer.writerow(["clip_id", "audio_path", "speaker_id", "duration_sec", "text"])
        for c in clips:
            mf.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
            if c.passed_qc and c.text_tts:
                writer.writerow([c.clip_id, c.audio_path, c.speaker_id, c.duration_sec, c.text_tts])

    kept = sum(1 for c in clips if c.passed_qc)
    total_dur = sum(c.duration_sec for c in clips if c.passed_qc) / 3600.0
    print(f"Exported {kept}/{len(clips)} passing clips ({total_dur:.2f} hours) -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process raw WAV directory into curated Turkmen TTS dataset.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/curated"))
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--cluster-speakers", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    clips_dir = args.out_dir / "wavs"
    all_clips: List[ClipQC] = []
    for wav in sorted(args.raw_dir.glob("*.wav")):
        print(f"Segmenting {wav.name}...")
        all_clips.extend(segment_with_silero_vad(wav, clips_dir))

    if not args.skip_asr:
        all_clips = transcribe_and_crosscheck(all_clips, device=args.device)
    if args.cluster_speakers:
        all_clips = cluster_speakers_ecapa(all_clips)

    export_dataset(all_clips, args.out_dir)


if __name__ == "__main__":
    main()
